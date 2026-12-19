# TRAC Phase 3: Webots robot supervisor simulation

Phase 3 connects the existing Phase 0.1 tracking pipeline and Phase 1.1 offline voice recognizer through a fail-closed supervisor. The supervisor is the only source of movement commands. The Webots controller starts with zero wheel speed and stops on stale commands, disconnects, invalid commands, or bridge errors. The microphone remains a real local microphone. The rendered Webots camera image is the only tracking input; the moving mannequin's simulator position is not read by tracking.


## Contents

- `webots/worlds/trac_workshop.wbt`: caddy, virtual camera, wheeled chassis, moving mannequin with AprilTag ID 0, and workshop objects.
- `webots/controllers/trac_bridge/trac_bridge.py`: Webots camera transport and supervisor-only wheel actuation.
- `src/trac_phase3/arbiter.py`: fail-closed follow, stop, worker-health, stale tracking, and simulated compartment policy.
- `src/trac_phase3/service.py`: local supervisor dashboard and per-worker process terminals.
- `src/trac_phase3/runtime.py` starts and monitors the workers. The dashboard reads its decisions.
- `config/supervisor.json` sets the phase folders, camera parameters and tracking limits.
- `config/workers.yaml` selects the worker adapters and simulated output.

## Running the supervisor

Start in `trac-phase3/phase3`. Use Python 3.11 and Webots R2025a. The tracking and voice folders stay at the repository root. Keep the MediaPipe file in `trac-phase0/models/pose_landmarker_lite.task` and the offline Vosk model in `trac-phase1_1/models/vosk-model-small-en-us-0.15/`.

Windows PowerShell

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --input webots
~~~

Linux with Tk and PortAudio installed

~~~sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py --input webots
~~~

Set the Webots Python command to the absolute path of that interpreter. Open [trac_workshop.wbt](webots/worlds/trac_workshop.wbt) and run in real time. The world starts the bridge. The dashboard starts tracking and voice. The bridge uses the same computer and local port 8765.

Wait for healthy workers, tag 0 and `TAG_VERIFIED`. Once STOP is the only blocker, say “Track, follow”. Say “Track, stop” to stop. Allow for the 1.5 s voice cooldown. Use the dashboard emergency stop if a command is missed. Reset clears the emergency latch. A new FOLLOW is still needed. Selecting a simulated compartment blocks following until “Track, cancel” and another FOLLOW.

Use `--input webcam` for the laptop camera and simulated output. Check the calibration for that camera first. Use `--headless` for terminal output. The original `python -m trac_phase3.service` entry point also works when `src` is on the Python path.

## Camera and tag settings

The world camera is 1280×720, horizontal FOV 1.4 rad (80.2°). Webots derives vertical FOV from resolution and horizontal FOV.

The adapter computes pinhole intrinsics from resolution and FOV with zero distortion. The old calibration JSON is retained for reference. The tag is 36h11 ID 0 with a 100.2 mm black square. The camera mount is at `0.28 0 1.0` m. Change the last coordinate of `DEF MOUNT` for height trials and `desired_distance_m` for following distance. Both default to 1 m. The wheel radius is 0.10 m and the wheel centers are 0.48 m apart.

## Worker checks

The bridge starts at zero. Wheel commands expire after at most 0.30 s. Stale tracking, worker failure, reconnects and restarts require a new FOLLOW. Uncertain association or tag loss holds motion at zero until Phase 0.1 permits movement again. The identity check keeps its original five-frame recovery.

LiDAR is disabled by default. The simulated adapter needs explicit test samples. To add Phase 2, register a worker for the same LiDAR role in `registry.py`, publish `ObstacleObservation` with the capture time on the host monotonic clock, then enable the adapter in YAML. Any enabled feed must be fresh. Mark it required to prevent startup if disabled. The 0.45 m stop threshold and 0.50 s expiry are provisional.

## Tests

Use the same interpreter for `python -m pytest -q tests`. Close the dashboard before running `python drive_trial.py "path/to/webots"`. The trial uses scripted voice input. Windows also supports `--synthetic-speech` for offline Vosk. To regenerate camera samples, launch the world in a dedicated process with `TRAC_RENDER_TRIAL=1`. This replaces the local trial images in `docs/captures` and exits. Clear the variable before normal use, then run `python check_captures.py`.

## Limits

The rendered mannequin and camera are simulation inputs. See the [verification report](docs/verification_report.md) for measured limits. ROS 2 and physical LiDAR, motors and solenoids remain future work.
