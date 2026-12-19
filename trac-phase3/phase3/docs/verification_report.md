# Phase 3 Webots adapter verification report

Initial verification on 2026-11-30. Phase 0.1 migration verified on 2026-12-18.

## Modular supervisor update

The Windows review copy uses the committed Phase 0.1 source and the Phase 1.1 fixes. The voice suite passed 294 tests and the supervisor passed 69. The identity test renders the tag and supplies scripted torso landmarks. Motion stays at zero through four conflict frames and the fifth stable frame permits movement.

In the workshop, offline Vosk recognized synthetic FOLLOW, STOP and FOLLOW. Both wheel targets went from 0 to 5 to 0 to 5 rad/s, then returned to zero when the supervisor closed. These are target rates. The following sections preserve the earlier migration record.

In the earlier supervisor workspace, 12 stationary Webots camera buffers matched the native PNGs after BGR conversion. Phase 0.1 detected ID 0 in 10 images and verified the person in four. A moving approach with 1.0 m camera height and target lost verification at 1.313 m. With 1.2 m height and a 1.3 m target, the robot held position at 1.291 m with verified association. Both settings changed together. Each approach was run once.

## Phase 0.1 migration

The attached Phase 0.1 source archive already contained the patch. Reversing and reapplying the patch in an isolated checkout reproduced every archived file byte for byte. The reported 301-test run was attempted on Python 3.12.16. Missing Python OpenCV stopped collection. In separate runs, 57 configuration and navigation tests passed, and 68 target-memory and association tests passed with scripted inputs and an import-only OpenCV shim.

Phase 3 now requires a `TAG_VERIFIED` observation, an unambiguous association, a fresh human-pose result, a valid calibrated tag pose and a navigation decision outside the stop states. Identity conflict invalidates the tracking event and zeros both velocities. The worker logs the stable-frame count when available and flags the first frame of a person change. The arbiter still consumes only a normalized `Tracking` event. The voice worker supplies the configured model path to the Phase 1.1 Vosk constructor and continues to use the local microphone.

## Evidence by input source

| Input source | Result |
| --- | --- |
| Scripted Phase 0.1 → Phase 3 | The real pipeline, normalizer and arbiter were exercised with injected tag observations, metric tag poses and scripted human-pose results. The conflict stopped on the first frame, ambiguity reset progress to zero, the fifth consecutive stable frame returned the target to `TAG_VERIFIED`, and tag loss during a second conflict returned `TARGET_LOST` and zero motion. |
| Synthetic OpenCV | In the earlier session, the Phase 0.1 detector identified ID 0 in a generated 1280×720 frame. The migration session lacked Python OpenCV and did not rerun that check. |
| Webots rendered camera | Pending. Webots and `models/pose_landmarker_lite.task` were unavailable in the migration environment. Live MediaPipe inference and rendered-camera performance remain unverified. |
| Real webcam | The project owner previously observed useful pose association at about 1 m or farther. The 1 m following target is near that observed reliability boundary. No webcam trials were run during this migration. |
| Live microphone | Pending. A scripted test used Phase 1.1's listening engine and Vosk adapter with fake audio and speech recognition. It passed the configured model path and delivered both FOLLOW and STOP intents. Live recognition was unavailable. |

Tracking and voice run as supervised worker threads inside the local dashboard process. Exceptions, stale output, microphone loss, and a complete supervisor-process exit are fail-closed; workers are not yet independently restartable OS processes. Restarting the full dashboard creates a fresh disarmed arbiter, and the bridge watchdog zeros the wheels while it is disconnected.

## Checks included

- Pure supervisor checks: starts stopped, FOLLOW only moves with valid current tracking, STOP latches zero, stale/uncertain data returns zero, and worker restart disarms following.
- Differential-drive wheel conversion checks against the world geometry (wheel radius 0.10 m, track width 0.48 m).
- The camera packet decoder rejects buffers with dimensions or byte counts that do not match BGRA.
- On Python 3.12.16, the Phase 3 source, tests and bridge compiled successfully. All 20 Phase 3 tests passed, including the invalid-frame gates, identity-conflict diagnostics, normalized events at the arbiter and disarming on worker restart.

## Original trial checklist

1. Confirm visible tag ID 0 is detected in Webots rendered images at 0.7 m, 1.0 m, and 1.3 m; compare estimates against the known world setup only for evaluation, never as tracking input.
2. Speak wake word plus FOLLOW into the real microphone; verify movement only after tag/pose association is valid.
3. Speak STOP; verify both motor velocities immediately return to zero.
4. Cover/remove tag, obscure the mannequin, force stale frames, terminate tracking or voice, and disconnect the bridge; verify zero velocity in every case.
5. Move the camera up/down and forward/back while repeating pose checks. The prior laptop observation says pose association becomes useful at about 1 m, so expect results near the 1 m following target to be sensitive to framing.
6. Save sample rendered camera frames and record detection ID, pose association status, distance, and command/velocity outcome.
7. Reintroduce the assigned tag on a different person, then interrupt the replacement association or hide the tag mid-conflict. Record first-frame wheel speeds, the progress reset and the return to `TARGET_LOST`. Repeat with a consistent replacement long enough to complete the configured stable-frame count.

## Verdict

The supervisor is ready for further simulation trials. Live human speech, real webcam performance, Linux execution and physical hardware remain unverified.
