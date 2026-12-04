"""Run blocking model inference without blocking the event loop.

Why a dedicated single-thread executor instead of the alternatives:
- calling the model inside `async def` would freeze every other request while it runs;
- a plain `def` endpoint runs in Starlette's shared ~40-thread pool: many concurrent forward
  passes would fight over the same cores and nothing bounds the wait;
- a process pool would copy the model per worker and add serialization for no gain here.
One worker thread runs forward passes one at a time (torch releases the GIL, so the event loop
stays responsive); requests queue up to a cap and beyond it fail fast with a 503.

Caveat: asyncio can stop waiting for a thread but cannot kill it. After a timeout the forward pass
still finishes in the background; the single worker and the pending cap bound how much of that
abandoned work can pile up.
"""

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from logging import getLogger
from threading import Lock

from ml_service.api.classifier import Classifier, RawPrediction
from ml_service.api.errors import InferenceTimeoutError, ServiceOverloadedError

logger = getLogger(__name__)


class InferenceRunner:
    def __init__(self, classifier: Classifier, timeout_seconds: float, max_pending: int) -> None:
        self._classifier = classifier
        self._timeout = timeout_seconds
        self._max_pending = max_pending
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        self._pending = 0
        self._lock = Lock()  # the counter is also touched from the worker thread

    async def predict(self, text: str) -> RawPrediction:
        with self._lock:
            if self._pending >= self._max_pending:
                raise ServiceOverloadedError("Too many requests are waiting for the model")
            self._pending += 1
        future = self._executor.submit(self._classifier.predict, text)
        # released when the work really ends (done, failed or cancelled before it started), not
        # when a timed-out caller stops waiting, so abandoned work still counts against the cap
        future.add_done_callback(self._release)
        try:
            return await asyncio.wait_for(asyncio.wrap_future(future), self._timeout)
        except TimeoutError as exc:
            raise InferenceTimeoutError(
                f"The model did not answer within {self._timeout:g} s"
            ) from exc

    def _release(self, _future: Future[RawPrediction]) -> None:
        with self._lock:
            self._pending -= 1

    async def shutdown(self) -> None:
        """Let the running forward pass finish, drop queued ones; off the loop since it joins."""
        await asyncio.to_thread(self._executor.shutdown, wait=True, cancel_futures=True)
        logger.info("Inference worker stopped")
