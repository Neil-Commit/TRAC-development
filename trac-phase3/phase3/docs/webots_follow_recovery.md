# Phase 3 Webots following recovery

The later [Webots tag recovery update](webots_tag_recovery.md) adds bounded rotation during tag loss. This report records the earlier startup fix.

## Reproduced failure

The previous successful Webots trial sent FOLLOW only after tracking was ready. The same supervisor discarded FOLLOW if the bridge and voice worker were healthy but the first tracking observation had yet to arrive. The cabinet then kept the STOP latch set after tracking became valid. A second FOLLOW passed, reached both wheel motors and moved the chassis.

The regression trial reproduced that sequence with the cabinet world and Vosk. It briefly withheld rendered camera frames at startup, sent a recognized FOLLOW, then released the frames. The previous code returned “Command blocked until ready” and remained stopped. The motor names, velocity-control setup, differential wheel conversion and command transport all worked after the second FOLLOW. This isolates a startup and tracking-freshness failure mode. It does not establish why every previous interactive attempt stopped.

## Behavior

In the Webots profile, if tracking is the only startup or freshness blocker, a current FOLLOW can wait for up to three seconds. It only arms once the supervisor receives valid tracking and the existing blockers clear. A pending request expires or is cancelled on STOP, emergency stop, a fault, a reset or a connection generation change. The existing command leases and worker deadlines still govern motion. A lost tag in Webots holds both wheels at zero, including when Phase 0.1 offers a pose-only search suggestion. An already armed FOLLOW can resume when stable tag-and-pose verification returns.

The dashboard updates six status fields in place and appends semantic changes to a fixed-height rolling console. It keeps the current decision visible between updates and follows new console entries only when the reader is at the end. Diagnostic Mode opens a separate window for logs, raw observations, wheel targets, estimated tag coordinates, pose landmarks and camera preview. Microphone selection and worker restart controls are available there. Only enabling diagnostics enables preview delivery to the dashboard. Cabinet commands and drawer interlocks remain available, with drawer details under Telemetry and payloads.

## Webots verification

Windows-generated audio passed through the existing offline Vosk recognizer. Webots supplied rendered images to the normal AprilTag and MediaPipe pipeline. The test fed W through the same mechanic movement routine used by the keyboard. It then hid and restored the marker in the actual scene. Chassis position was read only to verify movement.

The Phase 3 suite passed all 170 tests, including pending-command expiry, STOP, emergency, worker faults, restarts and tag loss with a valid pose-only suggestion.

| Stage | Observed result |
|---|---|
| FOLLOW before first frame | Original code rejected it. Updated code waited at zero and activated it after valid tracking returned. |
| Supervisor to Webots | A matching traced decision carried 0.50 m/s linear and zero angular velocity. The bridge converted it to 5 rad/s on each wheel. |
| Motors and chassis | Both configured motors were in velocity mode. The chassis advanced about 0.45 m before the first STOP in the dashboard trial. |
| STOP | Both motor targets reached zero about 62 ms after a recognized STOP reached the supervisor in the dashboard trial. |
| Rendered tag hidden | Both motor targets reached zero about 203 ms after hiding the tag, including camera detection time. The restored marker allowed stable association and following again. |
| Diagnostic Mode | Enabled and disabled during armed FOLLOW, with the preview rendered and the worker generations unchanged. |
| Normal dashboard | A final 61.8-second run kept the same console widget, window geometry and console height. Incoming messages left the scroll position alone while the reader was at the top. |
| Supervisor disconnect | The bridge reported zero wheel targets and stopped drawers. A separate Vosk drive trial also stopped from nonzero targets on both voice STOP and supervisor shutdown. |

The 1 m setpoint is unchanged. Pose association can still become unavailable when the mechanic is cropped near the setpoint. STOP times here are measured software and simulator response times. The test used synthesized speech and scripted key input through the existing motion routine, so it does not measure live microphone or OS keyboard behavior.

## Run or repeat

Start the working copy from the Phase 3 directory with the existing Python 3.11 environment that has Vosk and the tracking dependencies. Set Webots to the same Python executable. Reload the updated trac_cabinet.wbt and use real-time simulation.

~~~powershell
python run.py --profile webots
~~~

Click the Webots 3D view for WASD and Q/E. The main dashboard shows when the bridge is connected and when both tag and pose are valid. Say “Track, follow” and “Track, stop” to exercise both commands.

Set TRAC_MOTION_TRACE=1 before launching both programs for transition logs. Voice and arbiter logs include the decision ID, tracking status and authorized velocities. Bridge logs include receipt of the matching decision and conversion to wheel rates. The stepping thread logs motor targets and chassis position. Normal launches leave these traces off.

The Windows regression trial uses isolated local ports 18870 and 18871 and exits Webots after verification.

~~~powershell
python -m pytest -q tests
python mechanic_follow_trial.py "C:/path/to/webots.exe" --dashboard
~~~
