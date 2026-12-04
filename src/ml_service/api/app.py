"""Application factory: lifespan (startup/shutdown), request-id middleware, routes, errors."""

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from logging import getLogger
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from ml_service.api.classifier import Classifier, IntentClassifier
from ml_service.api.errors import REQUEST_ID_HEADER, StartupError, register_error_handlers
from ml_service.api.inference import InferenceRunner
from ml_service.api.routes import router
from ml_service.api.services import Services
from ml_service.config import Settings, get_settings
from ml_service.db.repository import load_intent_names
from ml_service.db.session import create_db_engine, session_scope
from ml_service.logging_setup import configure_logging

logger = getLogger(__name__)

# a client-supplied id is echoed into logs and headers, so only a conservative shape is accepted
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def create_app(classifier: Classifier | None = None) -> FastAPI:
    """Build the app; `classifier` replaces the real model (used by tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        configure_logging(settings.logging)
        engine = create_db_engine(settings.database.path)
        loaded: Classifier | None = None
        try:
            loaded = classifier or await asyncio.to_thread(_load_classifier, settings)
            intent_ids = _check_intents(engine, loaded)
            runner = InferenceRunner(
                loaded, settings.api.request_timeout_seconds, settings.serving.max_pending_requests
            )
        except BaseException:
            # a failed start must not leave the database or the weights open
            await _release(loaded, engine)
            raise
        app.state.services = Services(settings, loaded, runner, engine, intent_ids)
        logger.info("Service ready")
        try:
            yield
        finally:
            # uvicorn has already stopped accepting and waited for in-flight requests (bounded by
            # api.shutdown_timeout_seconds); now release resources, worker first
            logger.info("Shutting down")
            await runner.shutdown()
            await _release(loaded, engine)

    app = FastAPI(title="Banking intent classifier", version="1", lifespan=lifespan)
    app.middleware("http")(_request_id_middleware)
    register_error_handlers(app)
    app.include_router(router)
    return app


def _load_classifier(settings: Settings) -> Classifier:
    serving = settings.serving
    model_dir = serving.model_root / settings.mlflow.registered_model_name / serving.model_version
    return IntentClassifier(model_dir, serving.model_version, serving.device)


def _check_intents(engine: Engine, classifier: Classifier) -> dict[str, int]:
    """The database and the model must agree on which id means which intent."""
    try:
        with session_scope(engine) as session:
            stored = load_intent_names(session)
    except SQLAlchemyError as exc:
        raise StartupError(
            "Cannot read the intents table: has the database been created by ETL?"
        ) from exc
    expected = dict(enumerate(classifier.manifest.intent_names))
    if stored != expected:
        raise StartupError(
            "The database intents do not match the model's: the model was trained on a different "
            "dataset than the one loaded by ETL"
        )
    return {name: intent_id for intent_id, name in stored.items()}


async def _release(classifier: Classifier | None, engine: Engine) -> None:
    engine.dispose()
    if classifier is not None:
        await asyncio.to_thread(classifier.close)


async def _request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    supplied = request.headers.get(REQUEST_ID_HEADER, "")
    request_id = supplied if _VALID_REQUEST_ID.fullmatch(supplied) else uuid4().hex
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers[REQUEST_ID_HEADER] = request_id
    return response
