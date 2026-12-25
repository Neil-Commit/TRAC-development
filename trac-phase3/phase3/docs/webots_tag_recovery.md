# Webots tag centering, corner recovery and front-facing cabinet

The current [LOP sweep](webots_lop.md) adds a three-second hold, chooses its first direction using the last verified target position, and returns to the starting heading. The results below describe the earlier sweep.

The Webots profile uses the assigned AprilTag’s current horizontal image position to center the camera. If the tag is in view and the skeleton is missing or uncertain, the robot can rotate toward the tag at up to 0.22 rad/s. Translation remains zero. The center deadband and hysteresis prevent repeated reversals when the tag is nearly centered. This mode needs a fresh image and a usable tag range at or beyond 0.5 m. An identity conflict or multiple visible people block it. Normal following still requires stable tag and pose verification and uses the 1.0 m setpoint.

With FOLLOW armed and a recently established target lost from the rendered image, the robot turns up to 25° toward the last observed side and then sweeps the other way. The two legs share a 180° total travel budget. The supervisor caps search at 0.20 rad/s and 22 seconds and uses Webots chassis yaw to track actual rotation. STOP, emergency stop, an actuator or worker fault, stale data, or a drawer interlock halt the search. A completed or interrupted sweep waits for renewed verified tracking. The feature is configured only in the Webots profile.

## Corner behavior

On a visible 90° walking path, TRAC can pause forward movement, recenter the tag, and follow again once it verifies the person. With the target fully behind an opaque wall, its position cannot be inferred from the camera. The robot may look around in place within the bounded sweep and then hold. Following past a fully hidden corner would require a separate obstacle-aware navigation policy and clearance sensing. The current controller uses rendered camera images for all target observations. The measured simulator yaw is used only to bound rotation.

## Cabinet orientation

The cabinet shell, roof trim and drawer assembly rotate together by 180° around the chassis vertical axis. The drawer faces now point in the robot’s forward direction. Drawers extend along their existing cabinet-local axis, which now points forward in world space. Camera mount and optical axis, wheel and caster locations, drive direction, and the centered chassis collision box retain their original placement.

## Verification

All 184 Phase 3 tests passed. The rendered recovery trial checked close-range centering in both directions, following a visible perpendicular path, reversing the search direction under wall occlusion, stopping after 178.3° of measured sweep with zero forward command, reacquiring the verified tag and pose, and interrupting an active search with STOP. One earlier run saw the tag after the sweep while MediaPipe still reported no person. TRAC held position. The final trial moved the actor farther back into full-body view, where verification returned. The cabinet trial exercised all three drawers and confirmed that wheel commands stay at zero during drawer access.

Reload the updated trac_cabinet.wbt and restart the supervisor together using the same Python 3.11 environment. Run the supervisor with the Webots profile. Diagnostic Mode shows the current rotation decision, yaw feedback and tracking observation. The rendered acceptance trial uses isolated ports 18878 and 18879 and Vosk-recognized synthesized audio.

~~~powershell
python -m pytest -q tests
python tag_recovery_trial.py "C:/path/to/webots.exe"
python cabinet_trial.py "C:/path/to/webots.exe"
~~~
