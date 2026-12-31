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

## Stage 1.2.1 tracking and recovery

Use the same `--pi-preset` for calibration, checks, service and benchmarks. Start with economy. Compare the next size if the marker is small or flickers. Each preset has a separate calibration file. Keep the camera and pose settings together in `config/pi-tracking.json`.

| Preset | Camera at 15 fps | Pose long side | Fastest pose interval | Recovery side | Retry padding step |
| --- | --- | --- | --- | --- | --- |
| economy | 640 × 480 | 384 px | 250 ms | 480 px | 1.0% |
| balanced | 960 × 540 | 480 px | 200 ms | 384 px | 1.1% |
| detail | 1280 × 720 | 480 px | 200 ms | 384 px | 1.1% |

The JSON arrays use the order above with separate width and height, seconds for intervals and fractions for padding. After two empty pose submissions, scheduled frames try brighter and darker inputs. A single detection retains the successful gain. Tag loss, ambiguity, identity changes, multiple people and gaps over 500 ms clear the retry history. The full view stays intact and the confidence checks stay fixed. Economy also retries a small missing marker at twice the scale and restores the original pixel coordinates before estimating distance.

The Pi tracking process limits OpenCV to one thread. MediaPipe and Vosk have their own workers. Measure actual throughput on the board. The tracker prioritizes AprilTag processing, defers extra detection attempts under load and adapts pose inference to the target state. Keep the two-person check and 0.5 s pose age limit. Test at 0.8, 1.0, 1.3, 1.5 and 2 metres with different camera heights, sharp turns and a second person. Pose reliability near one metre remains unverified on the physical Wide camera.

1. Arm FOLLOW on a stable target. A fresh assigned tag can guide limited centering during a brief loss of pose. Forward requests require valid association.
2. Losing the tag stops translation. Check the recorded camera-relative range and bearing, then observe the three-second wait. A brief unverified sighting during the wait keeps both wheels stopped and preserves the deadline. A verified return can end the wait early. The current sensor and UART profiles have no chassis odometry. When the wait expires without a target, the supervisor holds and requires a new FOLLOW after verification.
3. The simulated feedback trial supplies measured position and yaw, plus a known camera offset. Only with these inputs can the supervisor calculate a world position and request a bounded in-place search, 40° each side and back to the original heading. STOP, faults and invalid feedback take priority. There is no drive to the last observation.
4. Leave `camera_forward_m` unset on the Pi until the mount is measured and a synchronized odometry source exists. UART v1 supplies no localization. Physical output remains disabled.

Run these optional desktop checks from the Phase 3 directory with the path to the Webots executable. Replay feeds rendered images into the Pi worker. The corner trial uses virtual wheels and simulated chassis feedback. Repeat with each preset.

~~~sh
python pi_replay_trial.py "<webots-executable>" --pi-preset economy --rounds 2
python blind_corner_trial.py "<webots-executable>" --pi-preset balanced --side both
python tag_recovery_trial.py "<webots-executable>" --camera-load --diagnostics
~~~

Replay reports functional checks and tracking quality separately. Add `--require-quality` to fail the command when any round misses a target. Straight scenes require 95% tag visibility and 90% stable frames. Turns require stability on 75% of visible frames. The hidden scene permits zero detections. Check acquisition delay and gaps even on passing runs.

The Pi corner trial requests measured chassis feedback every 25 ms. Ordinary Webots uses 50 ms. The supervisor interpolates same-session readings bracketing capture within 50 ms on each side, otherwise it uses the closest reading within 50 ms. A late sample can complete the last verified observation at loss. An unsynchronized observation cannot authorize a scan. Corner quality targets are at most 10 cm position error and 3 cm drift. Review the measured return error and the zero-wheel wait separately.

The timing diagnostics distinguish source sequence gaps, transport, decode, queueing and processing. The load trial adds a controlled delay to camera delivery. A skipped frame can result from replacing an old image with a newer one. Use capture age and pose age to evaluate freshness.

## Profile on the 4 GB board

Run each trial with a new log file. Use the benchmark in place of the ordinary supervisor so only one program opens the devices.

~~~sh
python benchmark_pi.py sensors.jsonl --pi-preset economy --seconds 600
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
