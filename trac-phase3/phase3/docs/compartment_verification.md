# TRAC Phase 3.1 verification

Tested on Windows with Python 3.11.9, Webots R2025a and offline Vosk. The source baseline was a clean checkout of a54242d4aa850ba01c1a0e346e13967cea366445. The cabinet geometry came from the separate TRAC-supervisor preview.

## Automated checks

| Suite | Baseline | Final |
|---|---|---|
| Phase 0.1 | No tracked tests in this checkout | 301 passed using the separate development test suite against unchanged tracking code |
| Phase 1.1 | 294 passed | 296 passed |
| Phase 3 | 69 passed | 113 passed |

Coverage includes command translation, stale data and invalid positions, simultaneous requests, interrupted actions, identity conflicts, emergency stop, timeout, reconnect, simulated pose readback, the in-memory output and the local socket link. A Tk smoke test populated all three drawer labels, displayed 37% opening and cleared the labels on a missing snapshot. The bridge restart check used simulated device fields in a unit test.

## Rendered Webots cabinet

The cabinet trial used rendered camera frames, the original tracking worker and a stationary test mannequin with tag 0. The test used Windows synthesized audio with Vosk and the normal wake, command and intent mapping code. A scripted worker injected the recognized intents. The audio bypassed microphone capture. Separate recognition checks succeeded for all eight phrases.

- FOLLOW produced wheel targets of 5 rad/s on each side. Engine access stopped the wheels before extending the drawer. Webots reported 0.270 m for each drawer in turn and 0 m after each closure.
- FOLLOW and a chassis request were rejected while the engine drawer was open. The inventory request returned the simulated report.
- STOP during electrical extension produced HALTED. The supervisor first reported 37% and the Webots bridge held at 0.1056 m after command transport. A new electrical request completed extension. Explicit closure left wheels stopped until a fresh FOLLOW.
- Two separate scripted text trials disconnected the supervisor during extension and retraction. The bridge held 0.0816 m and 0.1932 m respectively, with both wheel targets zero during the 0.75 s observation after connection loss.
- The original workshop passed the scripted FOLLOW, STOP, FOLLOW and disconnect sequence. Both wheel targets ended at zero.

The initial cabinet trial detected residual chassis motion during braking. A single sample near zero could occur while the body rocked. The bridge now requires a 160 ms continuous settling interval before confirming stationarity. The final trials passed after this change. Webots rescaled the original 1184-pixel tag texture to 2048 pixels and still verified the tag. Expected connection errors appear in the intentional disconnect logs.

## Scope

These tests cover virtual wheel commands and visual drawer translation. The cabinet uses the original box collision body. The drawers have no simulated load, contact detection, pinch protection or physical end switches. Inventory is simulated. Camera visibility can be lost during stationary access. The wake word does not identify the speaker.

Live microphone commands, live webcam inference, Linux execution, UART, physical actuators, obstacle avoidance and physical safety were not verified. No new real-camera performance claims follow from these trials.
