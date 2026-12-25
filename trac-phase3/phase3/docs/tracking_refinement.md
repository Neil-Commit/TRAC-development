# Phase 0.1 tracking refinement

## Causes found in the existing code

- Navigation allowed forward motion until a smoothed 60 degree tag bearing. The Webots camera has an 80.2 degree horizontal field of view, approximately 40.1 degrees per side. The old forward cutoff therefore lay outside the visible image. Smoothing further delayed steering during sharp changes.
- The supplied screenshot reports no person detected while the tag remains visible. The hard association gate correctly stops. The current 1280 by 720, 1.4 rad horizontal-FOV camera has about 50.7 degrees of vertical view. With its 1 m-high mount, at 1 m range it sees approximately 0.53 to 1.47 m above the floor, cropping the model's head and lower legs. This framing is a concrete limitation, although it does not establish how much clipping a real pose model can tolerate. Mount and following-distance trials remain necessary.
- Every association interruption reset navigation acquisition. Short inference misses therefore repeatedly required a new stable sequence.
- Existing PERSON_PREDICTED observations always produced zero motion, and the supervisor rejected all missing-tag movement. There was no bounded reacquisition action.
- Actual actuator disconnects separately latch FOLLOW off. Tracking refinements do not clear that latch or override STOP. A recovered connection still needs a new FOLLOW.

The detector, tag pose solver, pose backend, association algorithm and identity-conflict memory remain unchanged. A separate tracking policy applies the new Phase 0.1 rules around the original navigation decisions. Tag-only Phase 0 retains its existing policy.

## States and transitions

| State | Output and transition |
|---|---|
| TAG_AND_POSE_VALID | Exactly one plausible association to the assigned tag. Acquire the configured number of independent pose results. Advance only when centered and beyond the following distance. |
| TAG_VISIBLE_POSE_INVALID | Zero linear and angular velocity. The reason starts with Tag visible, person association unavailable. |
| TAG_LOST_POSE_REACQUIRE | Zero forward velocity. Slow rotation only toward the prior pose while its continuity, confidence, uniqueness and freshness remain valid. |
| TARGET_LOST_OR_AMBIGUOUS | Zero velocity. Forget search permission until stable tag-plus-pose verification. |
| DISTANCE_HOLD | Valid target retained with zero forward velocity. Centering may rotate in place unless the minimum safe-distance stop applies. |

Steering uses the tag's current horizontal image position. Crossing the center band immediately inhibits forward velocity. Sharp turns or a marker corner near the image edge latch rotation until the tag returns to the center band. Steering uses smoothing, hysteresis, a direction-change reset and the existing angular cap. The tag pose continues supplying metric distance.

The 150 ms pose-loss debounce never permits motion with a missing association. It preserves acquisition history only for a brief empty pose result following an established single-person pair, with the tag continuously visible. The returning association must match the previous torso geometry. Ambiguity, spatial mismatch, stale results, multiple-person history and tag loss discard this shortcut. Longer losses require normal stable reacquisition.

During tag loss, no new target is initialized. A second visible person, lost pose, failed geometry gate or stale result permanently ends that search episode. Search cannot start without earlier stable tag-plus-pose verification. Phase 3 permits this narrow rotation exception only while FOLLOW is armed, with current observations and an expiry bounded by both pose and search deadlines.

## Configuration

Edit the tracking section in trac-phase0/config/trac_config.yaml.

| Parameter | Default |
|---|---|
| center_deadband | 0.10 |
| center_hysteresis | 0.03 |
| turn_threshold | 0.35 |
| frame_edge_margin | 0.08 |
| pose_loss_debounce_s | 0.15 s |
| reacquire_timeout_s | 1.0 s maximum |
| reacquire_max_rps | 0.20 rad/s |
| reacquire_min_confidence | 0.70 |
| reacquire_gate_scale | 0.35 torso lengths |
| reacquire_shape_error | 0.20 normalized torso units |

Center thresholds use half-image width, so 0.10 corresponds to 64 pixels at 1280 width. Edge margin uses full-image width. Existing navigation settings control angular caps, smoothing, minimum and following distance, distance hysteresis and stable-frame count. Existing human_pose settings control inference interval, input size and maximum pose age. Confidence and continuity checks may stop search before its maximum timeout. Phase 3 also enforces a 0.30 rad/s absolute search ceiling.

The following target stays at one metre. The UI explicitly states the observed pose reliability limitation near that distance. Raising distance or changing the mount requires trials. The legacy stop_on_uncertain_person=False setting cannot bypass Phase 0.1's new hard association requirement.

## Diagnostics

Both standalone tracking and the supervisor preview show active state, tag ID, visibility, image position, range, pose availability, association score, ambiguity, center thresholds and requested velocities. The supervisor shows the full stop or movement reason, the FOLLOW latch and loss counters. Tag-loss, usable-pose-loss, stale-pose and stale-frame episodes include counts and accumulated duration. Counters belong to the current tracking-worker lifetime. Processing-expired results are explicitly labelled and held at zero.

## Verification

The final Windows tracker suite passed 326 tests and the supervisor passed 150 tests. Voice code is unchanged in this update.

| Scenario | Evidence |
|---|---|
| Straight following | Rendered AprilTag tests and actual Webots camera with MediaPipe |
| Slow left and right turns | Rendered markers with scripted pose results |
| Sharp left and right turns | Rendered markers including abrupt position changes |
| Tag visible, pose unavailable | Zero output within and after debounce |
| Tag absent, same plausible pose visible | Bounded rotation only; stable return to tag following |
| Tag absent, multiple people visible | Stop and search permission revoked |
| Both lost | Stop; a later pose alone cannot restart search |
| Left and right frame edges | Forward velocity zero, correct steering sign |
| Inside distance hold zone | Valid state retained with zero forward output |
| Stale data, identity conflicts and invalid search commands | Tracker and supervisor regression tests |

The software-rendered tests run real OpenCV AprilTag detection and distance estimation with explicit pose fixtures. They do not validate live skeleton inference during sharp turns. The Webots straight trial used rendered camera images, actual MediaPipe and synthetic Vosk FOLLOW, STOP and FOLLOW, followed by a disconnect stop. Wheel targets reached 5 rad/s and returned to zero. The final diagnostic overlay and dashboard also passed rendering checks.

## Limitations

No live webcam, live turning user, Pi benchmark or physical robot trial was performed. Reacquisition uses geometric pose continuity and cannot provide biometric identification or distinguish every visually indistinguishable replacement. It stops on detected ambiguity and never permits forward travel without the assigned tag and its associated pose.

The screenshot's real no-person condition will still stop TRAC, as required. The code cannot make an unreliable pose result valid. Validate camera framing, focus, distance and a moving second person before changing operating settings.

## Run

Restart the supervisor and reload Webots after transferring the complete tracking update, then use the existing launch.

~~~sh
python run.py --profile webots
~~~

Give a fresh FOLLOW after readiness. Microphone selection and WASD/QE controls remain available.
