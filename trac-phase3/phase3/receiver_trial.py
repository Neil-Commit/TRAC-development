"""Cross-check the Python adapter against the native bench receiver executable."""
from pathlib import Path
from subprocess import Popen, PIPE
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from trac_phase3.actuators.uart import UART
from trac_phase3.contracts import ActuatorCommand, State
from trac_phase3.uart_protocol import REQUEST, STOP, decode


class Native:
    def __init__(self, path, *args, **kwargs):
        self.process = Popen([path], stdin=PIPE, stdout=PIPE)
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.process.stdin.close()
        self.process.wait(timeout=2)

    def write(self, data):
        self.sent.append(decode(data))
        self.process.stdin.write(data)
        self.process.stdin.flush()
        return len(data)

    def read(self, size):
        return self.process.stdout.readline().replace(b"\r\n", b"\n")


def main(path):
    device = Native(path)
    output = UART({"serial_port": path}, lambda *a, **kw: device)
    output.connect()
    try:
        deadline = monotonic() + 3
        seq = 0
        while monotonic() < deadline:
            sleep(.025)
            health = output.health()
            if health.state == State.FAULT:
                raise RuntimeError(health.error)
            if health.state == State.HEALTHY:
                seq += 1
                output.apply(ActuatorCommand(seq, .12, -.08, monotonic()+.25))
                if output.feedback().acknowledged >= 8:
                    break
        else:
            raise RuntimeError("No acknowledgement")
    finally:
        output.close()
    if device.process.returncode or not any(x.kind == REQUEST for x in device.sent) or device.sent[-1].kind != STOP:
        raise RuntimeError("Receiver trial failed")
    print("Native receiver verified handshake, bench velocity requests, acknowledgements and stop")


if __name__ == "__main__":
    main(sys.argv[1])
