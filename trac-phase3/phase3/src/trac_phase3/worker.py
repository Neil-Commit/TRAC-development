from collections import deque
from dataclasses import replace
from threading import Event, Lock, Thread
from time import monotonic
from typing import Protocol
from .contracts import WorkerEvent, WorkerHealth, State


class WorkerAdapter(Protocol):
    name: str
    ttl: float
    wake: Event
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def health(self) -> WorkerHealth: ...
    def poll_events(self) -> list[WorkerEvent]: ...


class Worker:
    """Each worker owns one bounded output queue and one execution thread."""
    def __init__(self, name, ttl, latest=False):
        self.name, self.ttl, self.latest = name, ttl, latest
        self.lock, self.done = Lock(), Event()
        self.thread = None
        self.pending = deque()
        self.status = WorkerHealth(State.STOPPED, 0.)
        self.wake = Event()

    def start(self):
        if self.thread and self.thread.is_alive():
            raise RuntimeError(f"{self.name} still running")
        with self.lock:
            count = self.status.restarts + int(self.thread is not None)
            self.status = WorkerHealth(State.STARTING, monotonic(), restarts=count)
            self.pending.clear()
            self.done.clear()
        self.thread = Thread(target=self._main, name=self.name, daemon=True)
        self.thread.start()

    def _main(self):
        try:
            self.run()
            if not self.done.is_set():
                raise RuntimeError("unexpected worker exit")
        except Exception as exc:
            with self.lock:
                self.status = replace(self.status, state=State.FAULT, error=str(exc)[:500] or type(exc).__name__)
        finally:
            with self.lock:
                if self.status.state != State.FAULT:
                    self.status = replace(self.status, state=State.STOPPED)
            self.wake.set()

    def run(self):
        raise NotImplementedError

    def emit(self, payload=None, stamp=None):
        now = monotonic()
        with self.lock:
            if self.done.is_set():
                return
            seq = self.status.sequence + 1
            self.status = WorkerHealth(State.HEALTHY, now, "", self.status.restarts, seq)
            if payload is not None:
                if self.latest:
                    self.pending.clear()
                if len(self.pending) >= 32:
                    raise RuntimeError("worker queue overflow")
                self.pending.append(WorkerEvent(self.name, seq, now if stamp is None else stamp, payload))
        self.wake.set()

    def poll_events(self):
        with self.lock:
            events = list(self.pending)
            self.pending.clear()
            return events

    def health(self):
        with self.lock:
            h = self.status
        if h.state == State.HEALTHY and monotonic() - h.last_event >= self.ttl:
            return replace(h, state=State.STALE, error="heartbeat expired")
        return h

    def stop(self):
        self.done.set()
        if self.thread:
            self.thread.join(2)
            if self.thread.is_alive():
                raise RuntimeError(f"{self.name} shutdown timed out")
