# TRAC on Raspberry Pi 5

This build supports sensor trials and an ESP32 bench with all physical outputs disabled. Keep the repository layout. Run from trac-phase3/phase3. The existing desktop commands and both Webots worlds remain available.

## Choose the runtime

| Profile | Camera | Actuator | Execution | Recovery after target loss |
|---|---|---|---|---|
| laptop | OpenCV webcam | In memory | Threads | Existing stable tracking recovery |
| webots | Rendered camera | Webots | Threads | Existing stable tracking recovery |
| pi-sensors | Picamera2 | Observation and simulated requests | Processes | Fresh FOLLOW |
| pi-uart | Picamera2 | Output-disabled receiver | Processes | Fresh FOLLOW and healthy link |

A profile overrides supervisor.json and workers.yaml. The original --input webcam and --input webots options select the equivalent desktop profiles. A selected Pi profile disables preview, drawer operation and synthetic LiDAR. Both Pi profiles require a running tracking and voice worker. The hardware UART path rejects any controller advertising enabled output. Select the profile explicitly. Camera selection alone cannot open serial hardware.

Tracking and voice run in separate spawned processes on the Pi. Only observations and health messages cross bounded OS pipes. The main process owns decisions and the UART thread. One pending camera image and one pending pose image can replace their predecessors. The microphone has five ordered blocks in supervisor mode. A discontinuity or expired block faults that worker. A restart builds a fresh recognizer and resets its queue. Use the local dashboard to restart a worker or restart the service when headless. Automatic restart is disabled.

## Install and check

Start with a 64-bit Raspberry Pi OS Lite installation whose system Python is 3.10 through 3.12. Python 3.11 is the first candidate. Confirm with uname -m and python3 --version. The project excludes Python 3.13. Use the OS Python compatible with libcamera. Check that rpicam-hello --list-cameras lists the installed sensor.

~~~sh
sudo apt update
sudo apt install python3-venv python3-picamera2 libportaudio2
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install -r requirements-pi.txt
python -m pip check
python -m sounddevice
~~~

The Pi requirement set is a candidate. [MediaPipe 0.10.18](https://pypi.org/project/mediapipe/0.10.18/#files) publishes ARM64 Linux wheels for these Python versions. Validate all transitive dependencies, NumPy compatibility and camera imports on the board. Check which cv2 module is loaded. Avoid installing additional OpenCV wheel variants. Keep the installed versions and OS image identifier with the results.

The [Picamera2 manual](https://pip-assets.raspberrypi.com/categories/786-raspberry-pi-camera-module-3/documents/RP-008156-DS-7-picamera2-manual.pdf) explains system package access, camera timestamps and the RGB888 array order for OpenCV. The source copies BGR pixels before releasing the request and maps the sensor boot clock into host monotonic time, subtracting exposure. Confirm actual color order and capture age on the Pi. The laptop webcam supplies an approximate read timestamp only.

Keep pose_landmarker_lite.task under trac-phase0/models and vosk-model-small-en-us-0.15 under trac-phase1_1/models. Use the Phase 1.1 download script if the offline model is missing. Enter a unique substring of the clip microphone name in both Pi JSON profiles. Test 16 kHz mono PCM16. The initial profile uses continuous wake recognition with 100 ms blocks. The tool inventory remains unavailable on the Pi until actual sensors are integrated.

## Calibrate Camera Module 3 Wide

Use the final mount and lens setting. Both profiles start at 640 by 480, 15 fps and manual lens position 1.0. These are trial settings. Check the focus before collecting views. Measure the actual tag black square and set size_mm in the Phase 0 config. The Webots tag size and field of view apply only to the simulator.

Use a flat printed checkerboard and measure one square. For an 8 by 5 inner-corner pattern with 30 mm squares, run the following.

~~~sh
python calibrate_pi.py --cols 8 --rows 5 --square-mm 30
python check_pi.py
python run.py --profile pi-sensors --headless --telemetry
~~~

Collect 18 well-lit views at varied angles and distances, including corners and edges. The tool rejects an existing output file, invalid calibration or RMS over 1.5 pixels. The tracker checks image dimensions and matching lens position. Use a fresh calibration path in both profiles for every crop, camera, focus or resolution change. Recheck known distances independently. The Pi adapter cannot detect a physical camera swap or an unrecorded crop change.

Compare the 640 by 480 profile to 960 by 540 and 1280 by 720 if the tag is too small. Start with 5 pose submissions per second, a maximum side of 480 pixels and two people. Keep the 0.5 second pose age limit. Test at 0.8, 1.0, 1.3, 1.5 and 2 metres with different camera heights and a second person. The laptop observation near one metre has not been validated on the Wide camera.

## Profile on the 4 GB board

Run each trial with a new log file. Use the benchmark in place of the ordinary supervisor so only one program opens the devices.

~~~sh
python benchmark_pi.py sensors.jsonl --seconds 600
python benchmark_pi.py sustained.jsonl --seconds 3600
python benchmark_pi.py sustained.jsonl --summary
python benchmark_pi.py uart.jsonl --profile pi-uart --seconds 600
~~~

Record idle OS memory and temperature, then test camera, tracking and voice separately using their standalone checks. Compare against combined sensor operation, telemetry and finally the UART bench. The recorder stores per-decision timings and periodic Linux /proc measurements. CPU seconds are cumulative. Divide the difference between consecutive samples by wall time for cores used. PSS and RSS are in KiB. Check swap, temperature and throttling flags, and measure peak and steady usage. Compare frame sequence gaps, capture age, pose count and busy drops, event replacements, supervisor gaps, ack age and the summary percentiles. Missing ticks mean the recorder fell behind. Review worker health and verified observations before interpreting an idle run.

Audio timing measures the final captured block through arbitration. Measure the full spoken STOP latency separately. Record sleeve noise, nearby voices, recognition misses, false accepts and close-range failures. Measure actual hardware disable timing with an independent instrument before any powered trial. The host benchmark cannot measure mechanical stopping distance.

The headless option avoids Tk. Use --telemetry for one status line per second among the logs over SSH. Keep log rotation enabled and avoid streaming full images. There is no remote control server.

## Staged release checks

1. Run the laptop profile with webcam and microphone. Check explicit STOP, fresh voice requests, tag loss and identity change. Keep Webots as an optional regression test.
2. Run pi-sensors with the actual camera and microphone. Verify calibration, voice, frame timing, heat, stable memory and sustained operation without stale data masking slow inference.
3. Run pi-uart using the [bench protocol](uart_protocol.md). Verify timeouts and acknowledgements with actuator power disconnected.
4. Physical mobility requires a future output-capable firmware and adapter, configured motor limits, independent stop hardware, local IR inhibition and confirmed compartment interlocks. Validate on a stand before controlled low-speed floor trials. Require measured stop time and distance within the design limits.
5. Future ROS 2 work should publish validated, timestamped obstacle observations. Make the scan mandatory when active, test a stale-scan stop first, then introduce constrained navigation proposals. Keep mapping outside arbitration.
