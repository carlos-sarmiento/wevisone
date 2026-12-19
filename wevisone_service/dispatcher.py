"""Single GPU worker thread that batches concurrent requests."""

from __future__ import annotations

import queue
import threading
from concurrent.futures import Future

import structlog

from .engine import Engine, Job, Prediction

log = structlog.get_logger()


class QueueFull(Exception):
    pass


class Dispatcher:
    """Owns all GPU work. Jobs waiting when the worker frees up are batched
    together (up to max_batch), so vLLM decodes concurrent requests jointly
    and a lone request never waits for a batching window."""

    def __init__(self, engine: Engine, *, max_batch: int, max_pending: int) -> None:
        self.engine = engine
        self.max_batch = max_batch
        self.max_pending = max_pending
        self._queue: queue.Queue[tuple[Job, Future[Prediction]] | None] = queue.Queue()
        self._outstanding = 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="wevisone-gpu", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=10)

    @property
    def outstanding(self) -> int:
        return self._outstanding

    def submit(self, job: Job) -> Future[Prediction]:
        with self._lock:
            if self._outstanding >= self.max_pending:
                raise QueueFull()
            self._outstanding += 1
        future: Future[Prediction] = Future()
        # A caller that gives up (request timeout, client gone) cancels the
        # future. Free its slot at once instead of when the worker reaches
        # it, so abandoned work cannot keep later requests at 429.
        future.add_done_callback(self._release_if_cancelled)
        self._queue.put((job, future))
        return future

    def _release_if_cancelled(self, future: Future[Prediction]) -> None:
        if future.cancelled():
            with self._lock:
                self._outstanding -= 1

    def _run(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                return
            batch = [first]
            while len(batch) < self.max_batch:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._queue.put(None)
                    break
                batch.append(item)
            # Cancelled jobs already released their slot in
            # _release_if_cancelled; a running future can no longer be
            # cancelled, so each slot is released exactly once.
            live = [(job, fut) for job, fut in batch if fut.set_running_or_notify_cancel()]
            try:
                if live:
                    self._execute(live)
            finally:
                with self._lock:
                    self._outstanding -= len(live)

    def _execute(self, live: list[tuple[Job, Future[Prediction]]]) -> None:
        """Run a batch. If the whole batch fails (for example vLLM rejecting
        one over-length prompt), rerun each job alone so only the bad
        request fails."""
        try:
            outcomes = self.engine.run_batch([job for job, _ in live])
            if len(outcomes) != len(live):
                raise RuntimeError("engine returned the wrong number of predictions")
        except Exception as exc:  # noqa: BLE001
            if len(live) == 1:
                log.exception("job_failed", task=live[0][0].task)
                live[0][1].set_exception(exc)
                return
            log.warning("batch_failed_retrying_singly", size=len(live), error=f"{type(exc).__name__}: {exc}")
            for item in live:
                self._execute([item])
            return
        for (job, fut), outcome in zip(live, outcomes):
            if isinstance(outcome, BaseException):
                log.error("job_failed", task=job.task, error=f"{type(outcome).__name__}: {outcome}")
                fut.set_exception(outcome)
            else:
                fut.set_result(outcome)
