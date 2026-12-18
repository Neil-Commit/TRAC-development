# TRAC Phase 3: Webots robot supervisor simulation

Phase 3 connects the existing Phase 0.1 tracking pipeline and Phase 1.1 offline voice recognizer through a fail-closed supervisor. The supervisor is the only source of movement commands. The Webots controller starts with zero wheel speed and stops on stale commands, disconnects, invalid commands, or bridge errors. The microphone remains a real local microphone. The rendered Webots camera image is the only tracking input; the moving mannequin's simulator position is not read by tracking.

This is simulation software. It does not implement ROS 2, LiDAR obstacle avoidance, UART, physical actuators, or a physical safety case.

## Contents

- `webots/worlds/trac_workshop.wbt`: caddy, virtual camera, wheeled chassis, moving mannequin with AprilTag ID 0, and workshop objects.
- `webots/controllers/trac_bridge/trac_bridge.py`: Webots camera transport and supervisor-only wheel actuation.
- `src/trac_phase3/arbiter.py`: fail-closed follow, stop, worker-health, stale tracking, and simulated compartment policy.
- `src/trac_phase3/service.py`: local supervisor dashboard and per-worker process terminals.
- `config/webots_calibration.json`: ideal pinhole intrinsics derived from camera settings; this is not a physical calibration.

## Camera and tag settings

The world camera is 1280×720, horizontal FOV 1.4 rad (80.2°). Webots derives vertical FOV from resolution and horizontal FOV. The calibration uses square pixels, `fx=fy=(1280/2)/tan(1.4/2)=759.8 px`, centered principal point `(639.5,359.5)`, and zero lens distortion. The AprilTag is family `tag36h11`, ID 0, printed black-square side 100.2 mm. Phase 0.1 settings retain the 1.0 m desired following distance, 0.5 m minimum distance, and 5 valid-frame reacquisition requirement. The Phase 0.1 pose model file must be installed at `review_archives/phase0/trac-phase0/models/pose_landmarker_lite.task`.

The camera is mounted 1.0 m above the floor and looks along the robot's +X direction. Click the Webots 3D view while the simulation is playing. Hold W/S to move the mechanic along +/-X or A/D along +/-Y. Release the keys to hold position. Directions stay fixed in the workshop as the robot turns. Following still requires the voice command and verified tracking.

The dashboard's camera preview includes a top-down view of the calibrated horizontal field of view. Yellow marks the configured following distance and red marks the configured minimum safe distance. The green point shows the measured tag position when within the plot. The numeric range is camera-derived. The navigation policy controls the actual command, including the hold band around the desired distance.

## Local setup (Windows and Linux)

Requirements: Webots R2025a or later, Python 3.10–3.12 supported by the installed MediaPipe/Vosk wheels, a working microphone, Phase 0.1 and Phase 1.1 source folders at the configured paths, the Phase 0.1 MediaPipe pose model, and the Phase 1.1 Vosk model. Python package availability varies by OS and Python version; use a supported Python release rather than the experimental 3.14 environments bundled with the archives.

Create a virtual environment from the workspace root:

```powershell
py -3.11 -m venv phase3/.venv
phase3/.venv/Scripts/python -m pip install --upgrade pip
phase3/.venv/Scripts/python -m pip install -r phase3/requirements.txt
phase3/.venv/Scripts/python -m pip install -e phase3
```

Linux:

```sh
python3.11 -m venv phase3/.venv
phase3/.venv/bin/python -m pip install --upgrade pip
phase3/.venv/bin/python -m pip install -r phase3/requirements.txt
phase3/.venv/bin/python -m pip install -e phase3
```

Install PortAudio using the operating system package manager if `sounddevice` cannot load it (for Debian/Ubuntu, `sudo apt install libportaudio2`). Install Phase 0.1's MediaPipe model and Phase 1.1's Vosk model using their existing setup instructions. Confirm the selected microphone is usable with Phase 1.1 before starting the supervisor.

The Webots controller runs under Webots' configured Python interpreter. In Webots, set the Python command to the same virtual environment interpreter (Tools → Preferences → Python command; Windows path `phase3/.venv/Scripts/python.exe`, Linux path `phase3/.venv/bin/python`). Open `phase3/webots/worlds/trac_workshop.wbt` and start the simulation.

Then in a terminal from the workspace root:

```powershell
phase3/.venv/Scripts/python -m trac_phase3.service --config phase3/config/supervisor.json
```

```sh
PYTHONPATH=phase3/src phase3/.venv/bin/python -m trac_phase3.service --config phase3/config/supervisor.json
```

The dashboard has separate tracking, voice, Webots, and supervisor terminals plus a central action log. Enter `"input": "webcam"` in `config/supervisor.json` to retain standalone webcam capture; the same Phase 0.1 pipeline processes both sources. In webcam mode Webots is not required for frames, but the wheel bridge remains simulation-only.

FOLLOW is initially disarmed. A valid FOLLOW intent is accepted only while tracking, voice, and Webots are healthy. STOP, missing/uncertain tag association, stale results, bridge loss, and worker failure produce zero virtual velocity. After a worker fault, following stays disarmed until a new FOLLOW command. Compartment intents update simulated state only and are accepted with movement stopped.

## Verification

Run unit checks from the workspace root:

```sh
python -m pytest phase3/tests
```

The unit checks cover fail-closed arbitration, STOP, stale/uncertain tracking, worker restart, and differential-drive conversion. These checks do not replace running the rendered Webots camera and microphone trials. Record rendered-frame results separately from physical webcam results in `docs/verification_report.md`.

## Limits

The shared extraction directories are source inputs and are configured through `config/supervisor.json`; change those paths if relocated. Webots uses an ideal pinhole camera and an illustrative mannequin, so MediaPipe pose reliability must be measured in the actual rendered camera view. No physical obstacle avoidance, LiDAR, motor, solenoid, or robot safety behavior is claimed.
