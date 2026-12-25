"""Opt-in host-time trace for Webots integration checks."""
from os import environ
from time import monotonic


def motion_trace(stage, **fields):
    if environ.get("TRAC_MOTION_TRACE") == "1":
        detail = " ".join(f"{name}={value!r}" for name, value in fields.items())
        print(f"TRACE {monotonic():.3f} {stage} {detail}", flush=True)
