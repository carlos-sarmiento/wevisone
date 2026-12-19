from __future__ import annotations

import threading
from concurrent.futures import CancelledError

import pytest
from pydantic import ValidationError

from wevisone_service.config import Settings
from wevisone_service.dispatcher import Dispatcher, QueueFull
from wevisone_service.engine import Job, Prediction


@pytest.mark.parametrize("revision", ["main", "v1.0", "6b44a45", "6B44A45873B4BBC7DCA383922504430DC60ECA23"])
def test_hf_revision_must_be_a_full_commit(monkeypatch, revision):
    monkeypatch.setenv("WEVISONE_HF_REVISION", revision)
    with pytest.raises(ValidationError, match="40-character"):
        Settings()


def test_default_hf_revision_is_a_full_commit():
    assert len(Settings().hf_revision) == 40


class BlockingEngine:
    def __init__(self) -> None:
        self.gate = threading.Event()
        self.started = threading.Event()
        self.ran: list[str] = []

    def run_batch(self, jobs: list[Job]) -> list[Prediction]:
        self.started.set()
        self.gate.wait(5)
        self.ran.extend(job.query or "" for job in jobs)
        return [Prediction(text="None", input_tokens=1, output_tokens=1) for _ in jobs]


def job(query: str) -> Job:
    return Job(task="referring", query=query, image=None, max_new_tokens=16)  # type: ignore[arg-type]


def test_cancelled_request_frees_its_slot_at_once():
    engine = BlockingEngine()
    dispatcher = Dispatcher(engine, max_batch=1, max_pending=2)  # type: ignore[arg-type]
    dispatcher.start()
    try:
        running = dispatcher.submit(job("running"))
        assert engine.started.wait(5)
        queued = dispatcher.submit(job("abandoned"))
        with pytest.raises(QueueFull):
            dispatcher.submit(job("rejected"))
        # The HTTP handler timed out and cancelled its future.
        assert queued.cancel()
        assert dispatcher.outstanding == 1
        replacement = dispatcher.submit(job("replacement"))
        engine.gate.set()
        assert running.result(5).text == "None"
        assert replacement.result(5).text == "None"
        with pytest.raises(CancelledError):
            queued.result(0)
        assert "abandoned" not in engine.ran
        assert dispatcher.outstanding == 0
    finally:
        engine.gate.set()
        dispatcher.stop()
