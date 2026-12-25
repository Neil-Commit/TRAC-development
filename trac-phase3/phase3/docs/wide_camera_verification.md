# Camera Module 3 Wide in Webots

## Run the working copy

Close older TRAC supervisors and worlds first. In PowerShell on the development laptop, run

```powershell
$base = "$HOME\OneDrive\Documents\ChatGPT\TRAC development\TRAC-pi-deployment"
Set-Location "$base\working-copy\trac-phase3\phase3"
$py = "$base\detector-validation\.venv\Scripts\python.exe"
$wb = "$env:LOCALAPPDATA\Programs\Webots\msys64\mingw64\bin\webots.exe"
& $py .\run.py --profile webots --camera-profile imx708-wide-1080p --launch-webots $wb --telemetry
```

Use a running simulation. In Diagnostic Mode → Camera and pose, check the preset, 1920 × 1080 resolution, 102° horizontal field and tracking rates. The preview stays 640 × 360. Select the microphone before saying “Track, follow”. Click the Webots scene to use WASD and Q/E. Check close approaches, lateral reversals and “Track, stop”.

Change the preset by restarting both processes and giving a fresh FOLLOW. The launcher passes `TRAC_CAMERA_PROFILE` to the controller. For manual launches set that variable to the same value in both environments before starting the cabinet world and supervisor. Mismatched frame geometry is rejected. No additional packages are needed for an existing Webots setup.

## What the mock represents

The camera uses an ideal 16:9 pinhole projection with square pixels. The Wide profile uses the [Raspberry Pi camera hardware specifications](https://www.raspberrypi.com/documentation/accessories/camera.html) for the 102° horizontal view. This gives about 69.6° vertical in Webots. The advertised 120° diagonal is not the horizontal setting. The physical board is represented visually at the original camera location, 0.28 m forward and 1.0 m high, level. The camera sees a 100.2 mm AprilTag 36h11, ID 0. The detector uses the actual image size, focal length `width / (2 tan(horizontal FOV / 2))`, centered principal point and zero distortion. Changing pose input scale does not change the image used to measure the tag.

The mock does not reproduce lens distortion, focus, exposure, HDR, noise, rolling shutter, sensor processing, RAW10 or Pi throughput. Calibrate the real module at the intended focus and resolution separately. No robot hardware or Pi was tested.

## Camera comparison

Webots R2025a on Windows. Each preset used 77 range/yaw views (0.7–5 m, ±75°) and 37 lateral positions at 2 m. All seven found the assigned tag at 37/37 lateral positions and in a separate 16/16 visible route frames, with zero detections in 16 hidden frames. Range error below is mean absolute axial error for accepted range/yaw estimates. Detector times are indicative laptop replay timings including fallback attempts, collected while other rendering work was in progress.

| Preset | Pixels | Horizontal view | Target fps | Valid tag / 114 | Range error | Median / p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| webots-default | 1280 × 720 | 80.2° | 10 | 97 | 19.8 mm | 5.7 / 33.9 |
| imx708-standard | 1920 × 1080 | 66° | 15 | 103 | 15.0 mm | 11.7 / 77.5 |
| imx708-wide-720p | 1280 × 720 | 102° | 15 | 87 | 19.2 mm | 5.9 / 31.3 |
| imx708-wide-864p | 1536 × 864 | 102° | 15 | 96 | 23.9 mm | 7.7 / 46.6 |
| imx708-wide-1080p | 1920 × 1080 | 102° | 15 | 97 | 20.2 mm | 11.5 / 67.2 |
| imx708-wide-3mp | 2304 × 1296 | 102° | 10 | 99 | 25.9 mm | 17.5 / 111.6 |
| imx708-wide-native | 4608 × 2592 | 102° | 2 | 102 | 10.8 mm | 62.3 / 380.7 |

The native preset is restricted to offline captures. The other rates are requests rounded to simulation steps. 1080p Wide matched the original tag count while improving the view of the torso. Wider framing at the original 720p reduced tag detail. If 1080p is too expensive, try 864p first.

At 1080p, PNG encoding took about 67 ms per frame and decoding another 17 ms in a local comparison. Initial live scans ended early under load. The controller now sends uncompressed BGRA through the existing localhost camera channel with one pending frame and independent control feedback. This costs about 8.3 MB per 1080p frame, roughly 125 MB/s at 15 fps. Tracking and control expiry limits remain in force. The Pi profile does not use this transport.

## Tracking changes

- AprilTag detection, ID selection, fallback and range estimation remain in place. Pose landmarks are mapped back into original image coordinates. Pose association checks the corresponding tag capture before falling back to bounded time matching. Earlier-session and wrong-size results cannot authorize motion.
- In `config/webots.json`, near mode enters at 1.25 m and leaves above 1.40 m. Fast updates target a 100 ms interval. Stable views can skip inference. A steady centered badge can use 512- or 480-pixel full-frame inputs with a configurable 10% border. Two distinct misses, including a single unmatched skeleton, trigger a different sample on a later capture. One capture never triggers two pose inferences.
- Horizontal speed above 0.35 image half-widths per second prioritizes turn updates with 6% padding. A discontinuous jump over 0.2 half-widths resets the turn window. Shoulder-only evidence remains diagnostic. Ambiguity, stale data and missing association cannot authorize forward travel.
- At an estimated 1.0005 m, the previous controller could keep requesting about 0.00039 m/s. The Webots profile now enters hold with a 5 mm tolerance on the filtered distance. The target remains 1.0 m and the restart threshold remains 1.10 m. Other profiles default to zero added tolerance.
- With an off-center visible tag, the existing supervisor can center in place. A hidden badge still means no forward translation. The three-second LOP wait and bounded return sweep remain in effect. Driving to the LOP stays deferred.

## Verification

Seven mount settings, ten ranges and three lateral positions produced 210 views per camera in the original and Wide comparison. With the original level mount at 1.0 m height, the 1.0–1.3 m subset went from 0/12 verified with the original projection to 12/12 with Wide 1080p before pose tuning. Pitching the original camera up 10° gave 10/12. The Wide mock keeps the level mount. Below 1 m, the level Wide view still missed all nine 0.7–0.9 m samples in that sweep.

The same rendered Wide images were replayed through the saved Phase 0.1 baseline and final code with MediaPipe Pose Lite, synchronous inference and 100 ms frame timestamps. Lateral and yaw groups use both directions at 1.0, 1.3 and 2.0 m. They share the turnaround frame from each 33-frame sequence. Counts measure verification, not the number of frames authorized for motion.

| Scenario | Tag detections before and after | Verified before | Verified after |
| --- | ---: | ---: | ---: |
| Lateral movement and reversal | 102/102 | 81/102 | 95/102 |
| Turn to 90° and back | 94/102 | 72/102 | 75/102 |
| 1.0–1.3 m near views | 12/12 | 12/12 | 12/12 |
| Stationary 2 m | 50/50 | 50/50 | 50/50 |

The stationary replay used 27 pose inferences in 50 frames in both versions. No replay frame requested forward movement with a missing tag or unverified person. A badge viewed edge-on can disappear completely. These small, repeated scenarios were also used for tuning and do not estimate field accuracy.

The first five 22-second cabinet approaches never sustained a verified hold. MediaPipe could repeatedly return a skeleton that failed association without triggering a resample. Once that was corrected, verified frames increased but submillimeter range differences still caused a nonzero request. The first pass with the tolerance held in 5/5 runs, verifying 408/445 samples in the 0.90–1.30 m band. Limiting close-range resampling to a steady outline improved the turn replay. In the final five approaches, 506/589 near samples were verified, a lower share than in the earlier pass. All five achieved at least one continuous second of verified DISTANCE_HOLD with FOLLOW armed and zero wheel targets at an estimated 1.001 m. These are correlated samples from one simulated mannequin. Short pauses remain possible.

Live Wide tests on the cabinet world passed close left/right rotation, perpendicular alignment, a 156.4° total return sweep, resumption with a verified target and STOP during a second search. Both blind corners held for 3.0 s and returned within 0.57° of the original heading, with 0.000 m reported chassis drift and no forward command. Left and right LOP errors were 0.026 m and 0.037 m respectively.

The dashboard ran for 61.9 s with diagnostic toggling, STOP, a fresh FOLLOW and hidden/restored badge checks. Cabinet tests covered all three drawers and motion interlocks. The workshop drive test covered the optional detector tab, Vosk FOLLOW and STOP with synthetic speech, renewed FOLLOW and zero wheel targets on supervisor exit. The workshop badge sits 5 cm higher than the cabinet badge. Only the cabinet trial was used to score the verified one-meter hold.

Python 3.11.9 regression suites passed all 854 tests (352 tracking, 296 voice and 206 supervisor). No live microphone, real camera, Raspberry Pi, UART or physical mobility was exercised.

## Repeat the live checks

Exit the interactive session first. Use the PowerShell paths above. Run each test separately with Webots in real time. The scripts use the project's speech fixtures or simulated worker events. These checks do not validate a live microphone.

```powershell
$env:TRAC_CAMERA_PROFILE = "imx708-wide-1080p"
& $py .\mechanic_follow_trial.py $wb --near
& $py .\tag_recovery_trial.py $wb
& $py .\blind_corner_trial.py $wb --side left
& $py .\blind_corner_trial.py $wb --side right
& $py .\cabinet_trial.py $wb --synthetic-speech
& $py .\drive_trial.py $wb --synthetic-speech --bridge-port 18896
& $py .\mechanic_follow_trial.py $wb --dashboard
Remove-Item Env:TRAC_CAMERA_PROFILE
```

For offline rendering set `TRAC_RGB_EVAL_DIR` to a fresh capture directory in the Webots launch environment. Create the optional subdirectories `pose`, `turns`, `tag_matrix` and `standard_badge` for the corresponding sweeps with the normal badge. Start `webots/worlds/trac_cabinet.wbt` without the supervisor. The evaluation controller exits after saving the images. Clear the variable before live operation. Scene coordinates are used only to stage tests and evaluate errors. Tracking receives rendered pixels.
