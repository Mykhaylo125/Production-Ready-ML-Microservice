"""Application factory: lifespan (startup/shutdown), middleware, routes, error handlers."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from logging import getLogger
from time import perf_counter

from fastapi import FastAPI
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from ml_service.api.classifier import Classifier, IntentClassifier
from ml_service.api.errors import StartupError, register_error_handlers
from ml_service.api.health import router as health_router
from ml_service.api.inference import InferenceRunner
from ml_service.api.middleware import request_middleware
from ml_service.api.routes import router
from ml_service.api.services import Services
from ml_service.config import Settings, get_settings
from ml_service.db.repository import load_intent_names
from ml_service.db.session import create_db_engine, session_scope

logger = getLogger(__name__)


def create_app(classifier: Classifier | None = None) -> FastAPI:
    """Build the app; `classifier` replaces the real model (used by tests)."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        # the stack releases what was acquired so far, in reverse order, both after a failed
        # start and at shutdown
        async with AsyncExitStack() as cleanup:
            services = await _start(cleanup, classifier)
            fastapi_app.state.services = services
            logger.info(
                "Service ready: profile %s, model v%s on %s",
                services.settings.app_env,
                services.classifier.manifest.version,
                services.classifier.device,
            )
            yield
            # normally already set by the drain (see api/__main__.py); this covers a stop without it
            fastapi_app.state.shutting_down = True
            # uvicorn has already stopped accepting and waited for in-flight requests (bounded by
            # api.shutdown_timeout_seconds); what follows is the cleanup
            logger.info("Shutting down")
        logger.info("Service stopped")

    app = FastAPI(title="Banking intent classifier", version="1", lifespan=lifespan)
    app.state.shutting_down = False  # read by /ready
    app.middleware("http")(request_middleware)
    register_error_handlers(app)
    app.include_router(health_router)
    app.include_router(router)
    return app


async def _start(cleanup: AsyncExitStack, injected: Classifier | None) -> Services:
    """Open the database, load the model, start the worker; register how to undo each step."""
    settings = get_settings()

    engine = create_db_engine(settings.database.path)
    cleanup.callback(engine.dispose)

    classifier = injected or await asyncio.to_thread(_load_classifier, settings)
    cleanup.push_async_callback(asyncio.to_thread, classifier.close)
    _check_intents(engine, classifier)

    runner = InferenceRunner(
        classifier, settings.api.request_timeout_seconds, settings.serving.max_pending_requests
    )
    cleanup.push_async_callback(runner.shutdown)  # runs first: the worker stops before the model
    return Services(settings, classifier, runner, engine)


def _load_classifier(settings: Settings) -> Classifier:
    serving = settings.serving
    model_dir = serving.model_root / settings.mlflow.registered_model_name / serving.model_version
    started = perf_counter()
    classifier = IntentClassifier(model_dir, serving.model_version, serving.device)
    load_seconds = round(perf_counter() - started, 2)  # includes the warm-up forward pass
    logger.info("Model loaded in %.2f s", load_seconds, extra={"load_seconds": load_seconds})
    return classifier


def _check_intents(engine: Engine, classifier: Classifier) -> None:
    """The database and the model must agree on which id means which intent."""
    try:
        with session_scope(engine) as session:
            stored = load_intent_names(session)
    except SQLAlchemyError as exc:
        raise StartupError(
            f"Cannot read the intents table ({type(exc).__name__}): has ETL created the database?"
        ) from exc
    if stored != dict(enumerate(classifier.manifest.intent_names)):
        raise StartupError(
            "The database intents do not match the model's: the model was trained on a different "
            "dataset than the one loaded by ETL"
        )
