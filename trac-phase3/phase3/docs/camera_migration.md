# Person detector diagnostics

Phase 3 uses OpenCV AprilTag and MediaPipe Pose in `webots` and `laptop`.
The Webots profile retains the 1 m following target, voice/drawer behavior, and LOP scan.
The retired `webots-camera` command now points to the standard Webots profile.

The optional OpenCV DNN detector uses the OpenCV Zoo MediaPipe person detection model on the CPU.
It supplies upper-body regions and confidence scores to the Person detector tab. The tab compares
these regions with the assigned AprilTag and shows the pose baseline status for the same frame.
Four recent observations of a unique nearby match are needed to show a stable match. Tag loss,
overlap from another candidate, or a long gap resets the count. Closing Diagnostic Mode stops
submitting frames. The detector uses a single pending frame and results expire after 600 ms.
All movement and drawer commands continue to use the baseline supervisor inputs.

## Install and run on Windows

Run from `working-copy/trac-phase3/phase3` in PowerShell.

```powershell
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python .\run.py --profile webots
```

For the optional comparison, download the pinned [OpenCV Zoo model](https://huggingface.co/opencv/person_detection_mediapipe/tree/531b6da). The model directory is distributed under the [Apache 2.0 license](https://github.com/opencv/opencv_zoo/blob/main/models/person_detection_mediapipe/LICENSE). Store it outside the source checkout.

```powershell
$model = Join-Path $env:LOCALAPPDATA 'TRAC\models\person_detection_mediapipe_2023mar.onnx'
New-Item -ItemType Directory -Path (Split-Path $model) -Force | Out-Null
$url = 'https://huggingface.co/opencv/person_detection_mediapipe/resolve/531b6da/person_detection_mediapipe_2023mar.onnx'
Invoke-WebRequest $url -OutFile $model
$expected = '47FD5599D6FA17608F03E0EB0AE230BAA6E597D7E8A2C8199FE00ABEA55A701F'
if ((Get-FileHash -Algorithm SHA256 $model).Hash -ne $expected) { throw 'Model checksum mismatch' }
& $python .\run.py --profile webots --person-detector-model $model
```

Use one supervisor at a time. Open `webots/worlds/trac_cabinet.wbt` in Webots, set the simulation
to real time, enable **Diagnostic Mode**, and select **Person detector**. The overlay marks the
assigned tag and candidate upper-body regions. For a real webcam, use `--profile laptop`.
A missing model path gives a launch error when the optional flag is present. An invalid ONNX model
is reported in the comparison tab and the baseline continues.

## Install and run on Linux

From the same Phase 3 directory, with Python 3.11, Tk, and the existing audio dependencies
available, run the following. Keep the existing Phase 0.1 pose model and Phase 1.1 Vosk model setup.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
model="$HOME/.local/share/trac/models/person_detection_mediapipe_2023mar.onnx"
mkdir -p "$(dirname "$model")"
curl -fL 'https://huggingface.co/opencv/person_detection_mediapipe/resolve/531b6da/person_detection_mediapipe_2023mar.onnx' -o "$model"
printf '%s  %s\n' '47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f' "$model" | sha256sum -c -
.venv/bin/python run.py --profile webots --person-detector-model "$model"
```

Launch the world in a separate shell with `webots --mode=realtime webots/worlds/trac_cabinet.wbt`.
The baseline starts with `--profile webots` alone. The stock Pi profiles do not use this comparison.
See [verification](camera_verification.md) for the Windows replay and live Webots trials.
