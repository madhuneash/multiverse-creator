"""One background job at a time, so the UI stays live while the local LLM works."""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class Job:
    kind: str
    label: str
    progress: float = 0.0
    message: str = "Starting"
    status: str = "running"  # running | done | failed
    result: Any = None
    error: str = ""
    history: list[str] = field(default_factory=list)
    stop: threading.Event = field(default_factory=threading.Event)

    def update(self, progress: float, message: str) -> None:
        self.progress = max(0.0, min(1.0, progress))
        if message != self.message:
            self.history = [*self.history[-49:], message]
        self.message = message

    @property
    def running(self) -> bool:
        return self.status == "running"


class JobRunner:
    def __init__(self) -> None:
        self.job: Job | None = None
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return bool(self.job and self.job.running)

    def start(self, kind: str, label: str, fn: Callable[[Job], Any]) -> bool:
        """Start fn(job) in a thread. Returns False if something is already running."""
        with self._lock:
            if self.busy:
                return False
            job = self.job = Job(kind, label)

        def run() -> None:
            try:
                job.result = fn(job)
                job.status = "done"
            except Exception as e:
                log.exception("%s failed", label)
                job.error = str(e) or type(e).__name__
                job.status = "failed"

        threading.Thread(target=run, daemon=True, name=kind).start()
        return True
