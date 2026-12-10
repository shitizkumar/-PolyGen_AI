"""Worker lifecycle and metrics for the durable generation queue."""

from logging import getLogger
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic, perf_counter
from typing import Callable

from backend.job_store import Claim, JobInput, JobStore

logger = getLogger(__name__)
JobHandler = Callable[[Claim], dict]
POLL_SECONDS = 0.05


class GenerationJobs:
    def __init__(self, workers: int, pending: int, history: int, *, path: Path | None = None,
                 capacity: int | None = None, lease: float = 60, attempts: int = 3):
        self._scratch = TemporaryDirectory(prefix="polygen-jobs-") if path is None else None
        database = path if path is not None else Path(self._scratch.name) / "jobs.sqlite3"
        total = capacity if capacity is not None else workers + pending
        self.store = JobStore(database, total, history, lease, attempts)
        self._workers = workers
        self._lifecycle = Lock()
        self._state = Lock()
        self._threads: list[Thread] = []
        self._heartbeat: Thread | None = None
        self._stop = Event()
        self._work_available = Event()
        self._end_heartbeat = Event()
        self._active: set[str] = set()
        self._listeners: dict[str, Callable[[], None]] = {}
        self._completed = 0
        self._seconds = 0.0
        self._started = False

    def start(self, handler: JobHandler):
        with self._lifecycle:
            if self._started:
                return
            self.store.initialize()
            self._stop.clear()
            self._end_heartbeat.clear()
            self._threads = [
                Thread(target=self._work, args=(handler,), name=f"polygen-job-{index}", daemon=True)
                for index in range(self._workers)
            ]
            if self._threads:
                self._heartbeat = Thread(target=self._renew, name="polygen-job-lease", daemon=True)
                self._heartbeat.start()
                for thread in self._threads:
                    thread.start()
            self._started = True

    def stop(self, grace: float = 15):
        with self._lifecycle:
            self._stop.set()
            self._work_available.set()
            deadline = monotonic() + grace
            for thread in self._threads:
                thread.join(max(0, deadline - monotonic()))
            self._end_heartbeat.set()
            if self._heartbeat:
                self._heartbeat.join(timeout=4)
            # A live thread can finish its existing claim, but this instance must not restart.
            self._started = any(thread.is_alive() for thread in self._threads)

    def _work(self, handler: JobHandler):
        while not self._stop.is_set():
            try:
                claim = self.store.claim()
            except sqlite3.Error:
                logger.exception("Could not claim a generation job")
                self._stop.wait(1)
                continue
            if claim is None:
                self._work_available.wait(POLL_SECONDS)
                self._work_available.clear()
                continue
            with self._state:
                self._active.add(claim.token)
            started = perf_counter()
            try:
                try:
                    outcome = handler(claim)
                except Exception:
                    logger.exception("Unexpected generation job failure")
                    outcome = {"status": "failed", "error": {
                        "status_code": 500, "detail": "Generation failed.",
                    }}
                if self.store.finish(claim, outcome):
                    with self._state:
                        listener = self._listeners.pop(claim.id, None)
                    if listener:
                        listener()
            except (sqlite3.Error, RuntimeError, TypeError, ValueError):
                logger.exception("Could not persist generation job outcome")
            finally:
                with self._state:
                    self._active.discard(claim.token)
                    self._completed += 1
                    self._seconds += perf_counter() - started

    def _renew(self):
        while not self._end_heartbeat.wait(self.store.lease / 3):
            with self._state:
                tokens = tuple(self._active)
            if tokens:
                try:
                    self.store.renew(tokens)
                except sqlite3.Error:
                    logger.exception("Could not renew generation job leases")

    def enqueue(self, payload: JobInput, owner=None) -> str:
        identifier = self.store.enqueue(payload, owner)
        self._work_available.set()
        return identifier

    def enqueue_routed(self, *args):
        answer = self.store.enqueue_routed(*args)
        self._work_available.set()
        return answer

    def listen(self, job_id: str, callback: Callable[[], None]):
        with self._state:
            self._listeners[job_id] = callback

    def unlisten(self, job_id: str):
        with self._state:
            self._listeners.pop(job_id, None)

    def get(self, job_id: str) -> dict | None:
        return self.store.get(job_id)

    def metrics(self) -> tuple[int, int, int, float]:
        queued, running = self.store.counts()
        with self._state:
            return queued, running, self._completed, self._seconds
