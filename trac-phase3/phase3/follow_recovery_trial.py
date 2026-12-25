"""Inject occasional expired camera frames into a rendered drive trial."""
from dataclasses import replace
import drive_trial
import trac_phase3.actuators.webots as adapter

original = adapter.unpack_frame
count = 0


def delayed(packet):
    global count
    seq, stamp, w, h, fov, size, feedback = original(packet)
    count += 1
    if count % 8 == 0:
        stamp -= .4
        feedback = replace(feedback, timestamp=stamp)
        print("TRIAL injected expired camera frame", seq, flush=True)
    return seq, stamp, w, h, fov, size, feedback


if __name__ == "__main__":
    adapter.unpack_frame = delayed
    drive_trial.main()
    print("TRIAL processed frames", count, flush=True)
