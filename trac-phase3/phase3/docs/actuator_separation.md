# Webots actuator transport and 1 m following

## Cause of repeated disconnections

The previous bridge put camera payloads, actuator feedback and supervisor replies in one request/reply exchange. A slow image therefore delayed actuator telemetry. The old half-second exchange deadline could drop the control socket, and an expired command reply also raised a protocol exception. A reconnect changed the actuator generation and correctly cleared FOLLOW, even when the underlying problem was delayed image delivery.

Pose unavailability is a separate cause of zero motion. This update preserves the tag-plus-associated-pose rule and does not convert a missing pose into permission to follow.

## Changes

- Control telemetry and supervisor replies use local TCP port 8765. Latest-only camera delivery uses 8766. Both ends must be updated together.
- Each new control connection has a session identifier. The camera handshake and every accepted image must belong to the active control session. Another open world cannot supply camera frames for this controller.
- Control feedback is published from each Webots physics step and exchanged at approximately 20 Hz, independently of camera transmission. The camera sender keeps one pending image, sends at about 10 fps, and discards expired images. It cannot authorize wheels.
- Command leases remain at most 300 ms. Expired replies produce zero wheel speed and hold drawers without forcing a reconnect. Actuator health still expires after 500 ms using the original measurement timestamp. A 1.5 s socket receive deadline tolerates a delayed exchange without extending either safety deadline.
- The Webots profile enables resume_after_data_gap. Temporary same-session stale tracking, camera gaps or stale feedback hold zero velocity while preserving the operator's FOLLOW intent. Motion can resume only after all existing safety checks pass with fresh data.
- STOP, CANCEL, emergency stop, worker faults, worker restarts, actuator faults and actual control reconnects still require a new FOLLOW. Hardware profiles reject automatic data-gap recovery.
- config/webots.json explicitly sets desired_distance_m to 1.0. This was also the inherited default. The robot advances only with valid, centered tag-plus-pose tracking beyond that estimate. At or below 1 m it requests zero forward speed. It does not reverse if the person approaches it.

The 1 m value is the tracker’s horizontal camera-to-tag range estimate, not clearance from the robot bumper or the person's feet. Camera offset, calibration, filtering and physical braking must be considered separately for hardware.

No Phase 0.1 or Phase 1.1 files, world dimensions, camera mount, microphone selection, mechanic controls or UART behavior were changed by this update.

## Verification

All tests below used the separate working copy on the development laptop. Webots rendered images were processed by the existing AprilTag and MediaPipe pipeline. Ground-truth actor positions were used only to move the test actor, never as tracking observations.

| Check | Result |
|---|---|
| Phase 3 automated suite | 161 passed |
| Camera absent while live control feedback continues | Control stays healthy, epoch stays zero, expired motion becomes zero |
| Control reply delayed 450 ms | Motion lease expires to zero while the same socket stays connected |
| Original feedback timestamp stops advancing | Actuator health becomes stale without refreshing old measurements |
| Camera from another controller session | Rejected without breaking the healthy control session |
| Temporary tracking gap | Zero velocity, FOLLOW retained, fresh valid tracking can resume |
| STOP, emergency, fault, actuator fault or restart | FOLLOW cleared and recovery alone cannot move |
| Hardware profile with automatic recovery enabled | Configuration rejected |
| Rendered cabinet ordinary-motion trial | 30.046 s with one FOLLOW, actuator epoch 0, FOLLOW remained armed |
| Inside-distance checks during moving-actor trial | All 243 observations at or below 1 m requested zero forward velocity |
| Rendered straight approach, original 1 m camera mount | Estimated range 1.001782 m after about seven seconds of authorized approach, TAG_VERIFIED, requested 0.00156 m/s forward and zero turn |
| Supervisor shutdown in cabinet trial | Bridge reported zero wheel targets and stopped drawers |

The nearest range in the moving-actor trial was approximately 0.739 m. The actor deliberately walked toward the stationary robot inside the hold zone. This is not a measurement of stopping overshoot or guaranteed separation.

The straight approach used Windows-generated speech recognized by offline Vosk. The moving-actor trial used a scripted Phase 1 command intent. Neither trial exercised a live microphone or webcam. The approach result is a sample near the setpoint, not a precision stop measurement. The bridge logs connection errors after intentional supervisor shutdown, followed by zero-output confirmation.

## Local retest

Close the old supervisor, reload the updated Webots world/controller, then launch from trac-phase3/phase3 with the existing Python environment.

~~~powershell
python run.py --profile webots
~~~

Use the same interpreter configured in Webots. Open webots/worlds/trac_cabinet.wbt, run in real time, and wait for healthy workers and valid tracking. Say "Track, follow" once. Click the Webots view for WASD movement and Q/E turning. Temporary perception holds should recover when tracking is valid again without another FOLLOW. STOP, emergency, actual faults and restarts intentionally require a new FOLLOW.

For reproducible checks, use the same environment from the phase3 directory.

~~~powershell
python -m pytest -q tests
python actuator_soak_trial.py "C:/path/to/webots.exe"
python drive_trial.py "C:/path/to/webots.exe" --synthetic-speech --approach 1.0 --bridge-port 18765
~~~

The soak uses control port 18860 and camera port 18861 in an isolated Webots process. The approach uses 18765 and 18766. Wait for each trial to exit. Synthetic speech requires Windows. Interactive microphone operation remains cross-platform.

## Limits

Pose reliability near 1 m remains a real constraint. The current camera can crop the person at close range. If the associated pose becomes unavailable, forward motion stops even if the AprilTag remains visible. Earlier approach trials observed this boundary. This change does not guarantee continuous motion through missing pose or target loss.

A delayed Webots physics loop can still make measured actuator feedback stale. The bridge then holds zero output until valid current information returns. Actual worker crashes and control connection loss still disarm FOLLOW.

This is simulation verification. No Raspberry Pi, UART hardware, physical motor, obstacle avoidance or real-robot safety claims follow from these results.
