# TRAC Phase 3: Webots robot supervisor simulation

OpenCV AprilTag and MediaPipe Pose provide the following baseline. See [person detector diagnostics](docs/camera_migration.md) for the optional OpenCV DNN comparison.

Phase 3 connects the existing Phase 0.1 tracking pipeline and Phase 1.1 offline voice recognizer through a fail-closed supervisor. The supervisor is the only source of movement commands. The Webots controller starts with zero wheel speed and stops on stale commands, disconnects, invalid commands, or bridge errors. The microphone remains a real local microphone. The rendered Webots camera image is the only tracking input; the moving mannequin's simulator position is not read by tracking.


## Phase 0.1 tracking refinement

The assigned tag and its associated pose are both required for forward motion. Current tag pixels govern centering. The Webots profile records the [last observed position](docs/webots_lop.md), holds for three seconds after tag loss and then scans in place. See [the underlying tracking states](docs/tracking_refinement.md).

## Independent Webots control and camera channels

See [actuator transport and recovery verification](docs/actuator_separation.md). The Webots profile retains FOLLOW during temporary same-session data gaps, while holding velocity at zero until current tracking and feedback are valid. STOP, emergency stop, faults, process restarts and control reconnects still require a new FOLLOW. The following target is explicitly 1.0 m. Pose loss can stop the robot before that distance.

Reload Webots and restart the supervisor together after updating. Control uses local port 8765 and camera delivery uses 8766. The camera channel must match the current controller session.

## Operator dashboard

The default dashboard shows the current state, most recent voice command, target status, permitted movement, reason, bridge status and a rolling command console. Open Diagnostic Mode for worker logs, raw telemetry, the camera and pose data, microphone selection and worker restart controls. The camera preview is idle when Diagnostic Mode is closed.

A FOLLOW received while the Webots bridge is healthy and the tracker is the only startup or freshness blocker waits up to three seconds for valid tracking. Wheels stay stopped while it waits. STOP, a fault or restart cancels the request. After a brief tag loss, Webots can search in place and resumes an armed FOLLOW only after stable verification. See [the startup regression report](docs/webots_follow_recovery.md).

## Microphone and mechanic controls

In Diagnostic Mode, choose a microphone in the dropdown, then click Apply. This stops following, restarts voice recognition and requires a fresh FOLLOW. Refresh reloads available inputs. The selection lasts for this run. For a headless session, use --list-microphones and then --microphone with the device index or name.

Click the Webots 3D view to give it keyboard focus. W/S moves the mechanic away from or toward the starting robot direction, A/D moves sideways, and Q/E turns the mechanic around the vertical axis. Release the keys to stop. Interactive mode leaves the mechanic stationary until keys are pressed. Scripted trials keep their fixed mannequin.

The Webots camera sends raw BGRA frames over localhost. The original 1280×720 view remains the default. For the optional [Camera Module 3 Wide mock and test results](docs/wide_camera_verification.md), use `--profile webots --camera-profile imx708-wide-1080p --launch-webots <executable>`. Preview rendering is limited to 5 fps. Pose uses a 512-pixel maximum side with a 480-pixel retry. Expired frames are discarded with zero output while awaiting fresh data. Relaunch the bridge and supervisor together after updating.

## Pi deployment and local profiles

See [Pi deployment](docs/pi_deployment.md), [UART bench protocol](docs/uart_protocol.md) and [verification results](docs/pi_verification.md). Webots is optional. Use the source tree with its sibling Phase 0 and Phase 1 directories. The Pi UART profile accepts only an output-disabled bench receiver.

