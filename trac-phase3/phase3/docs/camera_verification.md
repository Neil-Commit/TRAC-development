# Person detector verification

Phase 3 was tested on Windows 11 with Python 3.11.9, OpenCV 4.14.0 and MediaPipe 1.5.0.
The fresh baseline environment passed `pip check`. Torch, TorchVision and Ultralytics were absent.

## Automated and live Webots tests

- 198 Phase 3 tests, 326 Phase 0.1 tests and 296 Phase 1.1 tests passed. The Phase 3 total includes five focused diagnostic cases and excludes the retired experimental motion tests.
- The live Webots drive trial opened the real Diagnostic Mode tab and displayed a fresh result from the rendered camera while the standard tracking worker remained in control. Synthesized speech went through Vosk. FOLLOW generated wheel targets of 5.00 rad/s on both wheels, STOP returned both to zero, a fresh FOLLOW moved again, and disconnect returned the wheels to zero.
- A separate approach with the 1.00 m target and the diagnostic tab open stopped at an estimated 1.31 m. The assigned tag remained visible and the pose was uncertain. The detector did not override that hold. With diagnostics disabled, a second run held at an estimated 1.12 m with the same pose-uncertain reason. These are single runs and do not establish an effect from running diagnostics.

## Rendered replay

The same 32 saved route frames and five fixed-distance frames were replayed with the baseline and the detector. The baseline provides the already computed AprilTag detections to the comparison.

| Measure | Route | Five fixed distances |
| --- | ---: | ---: |
| Assigned tag observed | 15 / 32 | 5 / 5 |
| Baseline pose verified | 10 / 32 | 1 / 5 |
| Detector found an upper-body region | 25 / 32 | 1 / 5 |
| Unique detector-to-tag match | 7 / 32 | 1 / 5 |
| Four-frame stable detector match | 1 / 32 | Single independent frames |
| Whole pose pipeline median / p95 | 66.9 / 77.4 ms | 68.4 / 72.4 ms |
| Extra detector pass median / p95 | 30.2 / 36.6 ms | 30.3 / 33.1 ms |

The detector associated the 3.0 m sample. It found no region on the 0.7, 1.0, 1.3, and 2.0 m samples.
EfficientDet-Lite0 also returned zero person detections across this set at the tested 0.25 score threshold.
The timings are local wall times. The detector pass uses the baseline tag result and omits tag detection.
These figures do not measure the speed of a replacement pipeline or the cost on a Raspberry Pi.

Keep the detector diagnostic-only. The recorded route contains a single mechanic, and the ambiguity checks for multiple people used synthetic inputs. Real webcam footage, live microphone commands, multi-person workshop trials, and Pi performance remain unverified.


## Isolated CPU and memory sample

The same 37 images were replayed three times in separate Python processes. Both runs included
image decoding and AprilTag detection. Windows CPU time sums activity across cores. Peak
working set includes the process and its imported libraries.

| Vision pass | Wall time | CPU time | Peak working set |
| --- | ---: | ---: | ---: |
| AprilTag + MediaPipe Pose pipeline | 10.09 s | 10.23 s | 205.2 MiB |
| AprilTag + OpenCV DNN person detector | 6.14 s | 18.02 s | 97.7 MiB |

The detector finished sooner and used less memory in this replay, while consuming more CPU
time with the default OpenCV threading. These trials did not measure combined application load.

## Repeat the verification

Use the Python environment and ONNX path from the [setup guide](camera_migration.md). In PowerShell replace the image folder and Webots executable with the paths on your machine.

```powershell
$webots = "$env:LOCALAPPDATA\Programs\Webots\msys64\mingw64\bin\webots.exe"
& $python -m pytest -q
& $python .\camera_replay.py .\evaluation-frames --person-detector-model $model --csv .\detector-replay.csv
& $python .\drive_trial.py $webots --synthetic-speech --bridge-port 18896 --person-detector-model $model
& $python .\drive_trial.py $webots --approach 1.0 --bridge-port 18897 --person-detector-model $model
```

The RGB capture hook can regenerate the replay fixture. Launch `trac_cabinet.wbt` with `TRAC_RGB_EVAL_DIR` set to an output directory and wait for the controller to finish capturing.
