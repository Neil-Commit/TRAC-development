# TRAC Phase 3: Webots robot supervisor simulation

Phase 3 connects the existing Phase 0.1 tracking pipeline and Phase 1.1 offline voice recognizer through a fail-closed supervisor. The supervisor is the only source of movement commands. The Webots controller starts with zero wheel speed and stops on stale commands, disconnects, invalid commands, or bridge errors. The microphone remains a real local microphone. The rendered Webots camera image is the only tracking input; the moving mannequin's simulator position is not read by tracking.


## Contents

- `webots/worlds/trac_workshop.wbt`: caddy, virtual camera, wheeled chassis, moving mannequin with AprilTag ID 0, and workshop objects.
- `webots/controllers/trac_bridge/trac_bridge.py`: Webots camera transport and supervisor-only wheel actuation.
- `src/trac_phase3/arbiter.py`: fail-closed follow, stop, worker-health, stale tracking, and simulated compartment policy.
- `src/trac_phase3/service.py`: local supervisor dashboard and per-worker process terminals.
- `config/webots_calibration.json`: ideal pinhole intrinsics derived from camera settings; this is not a physical calibration.

## Camera and tag settings

The world camera is 1280×720, horizontal FOV 1.4 rad (80.2°). Webots derives vertical FOV from resolution and horizontal FOV.

## Limits

The shared extraction directories are source inputs and are configured through `config/supervisor.json`; change those paths if relocated. Webots uses an ideal pinhole camera and an illustrative mannequin, so MediaPipe pose reliability must be measured in the actual rendered camera view. No physical obstacle avoidance, LiDAR, motor, solenoid, or robot safety behavior is claimed.
