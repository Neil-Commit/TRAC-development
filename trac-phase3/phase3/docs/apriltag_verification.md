# AprilTag reliability and pose scheduling

## Changes

The webcam and Webots workers still use OpenCV AprilTag 36h11 and MediaPipe Pose. The optional person detector is diagnostic only. Phase 1.1 and the supervisor's motion rules are unchanged.

* Decode the full camera image using subpixel refinement. If the assigned ID is missing, allow one more decode with OpenCV's AprilTag refinement. Use a 2x enlarged region around the recent badge with a bounded displacement estimate, or the full image when that region is unavailable. Restore original pixel coordinates before range estimation. The retry can only supply a fresh decode. A duplicated assigned ID blocks motion.
* The Webots camera remains 1280 x 720 with a 1.4 rad horizontal field of view. The cabinet's ID 0 marker remains 100.2 mm across. Its center and backing moved from 1.22 m to 1.17 m above the floor because a close turn clipped the top edge. Camera and motor geometry are unchanged.
* Detect tags every processed frame. Schedule pose separately. Webots uses a 512 px maximum side and a nominal 100 ms interval while acquiring, turning and during early loss. Stable, centered following uses 180 ms, distance hold 250 ms, and idle 400 ms after the 2 s prediction window. The scheduler can request an earlier update to protect the existing 500 ms age limit. Actual spacing depends on frame arrivals and inference time.
* Repeated empty pose results at the same camera angle can persist for a stationary rendered mechanic. With a ranged tag, after two empty inferences, vary the full-image margin by 1.1% per side on a later scheduled capture, cycling back to zero above 10%. Keep the successful setting until another pair of misses or tag range loss. Map landmarks back to camera pixels. This adds no second pose call on a frame. There is no confidence or age override.
* Open **Diagnostic Mode → Camera and pose**. Green outlines indicate primary detection, yellow outlines a retry, and an orange box the retry region. The HUD separates primary misses, recoveries, actual tag loss, duplicate IDs, missing poses, failed associations, conflicts and stale data. Counts and seconds describe episodes. Tag and pose Hz measure processed frames and completed inferences. The skipped count measures scheduler deferrals.

## Rendered comparison

Windows, Python 3.11.9, OpenCV 4.14.0. The comparison used identical saved pixels for each detector. Each size had 77 combinations of seven distances (0.7, 1, 1.3, 2, 3, 4 and 5 m) and eleven yaw angles (-75° to 75°), plus 37 lateral positions at 2 m. Retry history resets between distances. These counts describe a stress test, not a live dropout probability.

| Badge at revised height | Previous decodes | Updated decodes | Updated valid ranges |
| --- | ---: | ---: | ---: |
| 100.2 mm | 86/114 | 97/114 | 97/114 |
| 120 mm | 91/114 | 99/114 | 99/114 |
| 150 mm | 94/114 | 100/114 | 100/114 |

At the original height, the 100.2 mm badge improved from 87 to 98 of 114. On the saved 32-frame route the original decoder saw 15 of 16 visible markers and the update saw all 16. Neither detector reported a tag on the other 16 frames.

For the revised 100.2 mm badge, median / 95th percentile decode time was 29.4 / 37.3 ms before and 5.4 / 28.5 ms after. The local retry recovered one view. Most of the gain came from the new primary method. A missing tag can still require two full-image passes. Across the 48 common valid on-axis distance and yaw views, mean absolute range error increased from 0.45 to 1.68 cm and the 95th percentile from 1.46 to 8.62 cm. Do not treat this as improved ranging.

At 1 m the revised badge decoded in all 11 views with about 6 mm mean absolute error. At 2 m the count rose from 7 to 11, at 3 m from 6 to 9 and at 4 m from 4 to 7. Neither detector decoded any of the eleven 5 m views. Both decoded all 37 lateral positions. Complete cropping, extreme yaw, low pixel count and physical occlusion remain failure cases.

## Pose replay and integrated results

The replay used 100 ms capture timestamp increments and synchronous inference to count work independently of thread timing. The previous settings used the original AprilTag method and 640 px pose. Fixed used the updated tag detector and 512 px pose. Adaptive used the new Webots settings. The saved route is the original rendered sequence. Stable, idle and return segments repeated frames 0, 23 and 0 respectively.

| Segment | Inferences previous / fixed / adaptive | Verified frames previous / fixed / adaptive | Positive linear requests previous / fixed / adaptive |
| --- | --- | --- | --- |
| Stable 50 | 50 / 50 / 27 | 50 / 50 / 50 | 46 / 46 / 46 |
| Route 32 | 32 / 32 / 31 | 10 / 11 / 11 | 2 / 4 / 3 |
| Absent 50 | 50 / 50 / 26 | 0 / 0 / 0 | 0 / 0 / 0 |
| Return 12 | 12 / 12 / 8 | 12 / 12 / 12 | 8 / 8 / 8 |

Stable replay consumed 3.69 / 2.91 / 1.84 process CPU seconds respectively. On the changing route it used 2.19 / 2.00 / 2.02 s. The stable savings do not generalize to every scene. On the route one fewer frame requested forward motion with adaptive scheduling than with updated fixed scheduling. These are local replay measurements, not real-time frame rates or Pi performance.

Live Webots results with rendered camera input and synthesized speech through Vosk where applicable

* Both close turns rotated without translation. Perpendicular alignment resumed following. Full occlusion produced a 156.1° total sweep, return to heading and hold. A later STOP cancelled the next scan.
* Mirrored blind corners held zero wheel targets for 3 s. Left and right LOP errors were 0.004 and 0.020 m. Total angular travel was 157.4° and 158.3°, ending within 0.52° and 0.57° of the starting heading. Both recorded 0.000 m drift to the displayed precision. No driving toward the LOP.
* Early versions lost the left pose at rest and one right scan was interrupted. The final trials passed separately. This is not a long-duration reliability guarantee.
* At a 1 m setpoint, the final approach stopped at an estimated 1.03 m with the tag centered and person association unavailable. This was a pose hold, not a confirmed distance hold. Earlier configurations held as far out as 1.16 m.
* The optional OpenCV person detector tab ran but reported no person in its first four samples. FOLLOW, STOP, FOLLOW and supervisor shutdown produced wheel targets of 5, 0, 5 and 0 rad/s on both wheels. The tab never authorizes movement.
* Dashboard and drawer integration runs passed during tuning. Diagnostic Mode toggled during active following, the dashboard remained stable for 61.4 s, tag hiding stopped translation and restoration permitted following. Drawer tests included opening, rejection of FOLLOW while open, mid-travel STOP, closing and fresh FOLLOW.

The automated suites passed 337 Phase 0 tests, 296 Phase 1.1 tests and 198 Phase 3 tests. No physical camera, live microphone, physical motors, LiDAR or Raspberry Pi were tested.

## Controls and replay

Tag options live in the Phase 0 configuration under `tag`. To compare with the previous detector, set `refinement: apriltag` and `fallback_enabled: false`. The retry region expires after 0.30 s and its radius uses `roi_padding_factor` (3). Phase 0's `human_pose` section defines the intervals. To restore fixed-rate pose in `config/webots.json`, disable `adaptive_inference` and set `inference_max_side_px` to 640. Set `retry_margin` to zero to disable padding independently.

Run from the Phase 3 directory with the local Python 3.11 environment, the pose and Vosk models installed, and a Webots controller configured for Python 3.11. Close other instances of this world before automated trials. The following commands assume a Webots executable path in `$wb` and a Python executable in `$py`.

~~~powershell
& $py .\drive_trial.py $wb --synthetic-speech --bridge-port 18896
& $py .\drive_trial.py $wb --synthetic-speech --bridge-port 18896 --approach 1.0
& $py .\tag_recovery_trial.py $wb
& $py .\blind_corner_trial.py $wb --side both
& $py .\cabinet_trial.py $wb --synthetic-speech
& $py .\mechanic_follow_trial.py $wb --dashboard
~~~

For the optional rendered matrix, create a fresh output directory containing an empty `tag_matrix` folder. Set `TRAC_RGB_EVAL_DIR` to its parent, start the cabinet world in Webots batch mode, then clear the variable before interactive use. Only this evaluation mode varies marker size and actor position. The tracking worker does not read simulation truth.
