"""Spawn native camera and speech libraries in separate, restartable processes."""
from dataclasses import replace
from multiprocessing import get_context
from threading import Thread
from time import monotonic
from .contracts import State, WorkerHealth, WorkerEvent
from .worker import Worker


def _child(factory, cfg, sender, done):
    try:
        worker = factory(cfg, None)
        worker.done = done

        def emit(payload=None, stamp=None):
            now = monotonic()
            sender.send((now, now if stamp is None else stamp, payload))

        worker.emit = emit
        worker.run()
    except Exception as exc:
        sender.send(str(exc)[:500] or type(exc).__name__)
    finally:
        sender.close()


class ProcessWorker(Worker):
    def __init__(self, name, factory, cfg):
        super().__init__(name, cfg[name + "_ttl_s"], latest=name == "tracking")
        self.factory, self.cfg = factory, cfg
        self.process = None
        self.ctx = get_context("spawn")

    def start(self):
        if self.process is not None:
            raise RuntimeError("Stop previous generation first")
        receiver, sender = self.ctx.Pipe(duplex=False)
        self.cancel = self.ctx.Event()
        with self.lock:
            generation = self.status.restarts + int(self.thread is not None)
            self.pending.clear()
            self.status = WorkerHealth(State.STARTING, monotonic(), restarts=generation)
        proc = self.ctx.Process(target=_child, name=self.name, daemon=True,
                                args=(self.factory, self.cfg, sender, self.cancel))
        proc.start()
        sender.close()
        self.process = proc
        self.thread = Thread(target=self._receive, args=(receiver, generation), daemon=True)
        self.thread.start()

    def _receive(self, receiver, generation):
        try:
            with receiver:
                while True:
                    message = receiver.recv()
                    if isinstance(message, str):
                        raise RuntimeError(message)
                    now, stamp, payload = message
                    with self.lock:
                        if self.status.restarts != generation:
                            return
                        seq = self.status.sequence + 1
                        if payload is not None:
                            if self.latest:
                                self.pending.clear()
                            if len(self.pending) >= 32:
                                raise RuntimeError("Process event overflow")
                            self.pending.append(WorkerEvent(self.name, seq, stamp, payload))
                        self.status = WorkerHealth(State.HEALTHY, now, "", generation, seq)
                    self.wake.set()
        except Exception as exc:
            with self.lock:
                if generation == self.status.restarts:
                    self.status = replace(self.status, state=State.FAULT,
                                          error=str(exc)[:500] or "Worker process exited")
            self.wake.set()

    def health(self):
        h = super().health()
        if self.process and not self.process.is_alive() and h.state != State.FAULT:
            return replace(h, state=State.FAULT, error="Worker exited")
        if h.state == State.STARTING and monotonic() - h.last_event > 30:
            return replace(h, state=State.STALE, error="Startup timeout")
        return h

    def stop(self):
        proc = self.process
        if proc is None:
            return
        self.cancel.set()
        proc.join(1)
        if proc.is_alive():
            proc.terminate()
            proc.join(.5)
        if proc.is_alive():
            proc.kill()
            proc.join(.5)
        if proc.is_alive():
            raise RuntimeError("Cannot stop worker")
        self.thread.join(.5)
        proc.close()
        self.process = None
        with self.lock:
            self.pending.clear()
            self.status = replace(self.status, state=State.STOPPED)
