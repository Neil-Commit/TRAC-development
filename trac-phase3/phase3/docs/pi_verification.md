# Pi deployment verification

The separate build starts from the clean Git checkout at a54242d4aa850ba01c1a0e346e13967cea366445 plus the approved Phase 3.1 cabinet changes. It keeps the original folder names. The review patches include both updates. Run them from the Git root only after checking the baseline.

## Windows results

| Check | Outcome |
|---|---|
| Starting point | 301 external Phase 0.1 tests, 296 Phase 1.1 tests and 113 Phase 3.1 tests passed |
| Final suites | Tracking source unchanged. The 301 tests came from the separate development suite. All 296 voice tests and 124 supervisor tests passed |
| Pi import boundary | Both Pi profiles constructed without loading Webots, its controller, the Webots wire module or Tk |
| Fault handling | Worker process crash, hang, startup failure, restart, old timing, audio loss, UART loss and controller inhibits covered with tests and fixtures |
| Dashboard | Tk label update, clearing missing state, telemetry and benchmark summary smoke checks passed |
| UART | Python adapter completed handshake, acknowledgements, velocity requests and STOP against the C++ receiver compiled with MinGW. Native assertions checked expiry, replay, corruption, wrong session and inhibit |
| Original workshop | Rendered scripted drive and disconnect passed |
| Cabinet, text commands | Full scripted sequence including final FOLLOW passed |
| Cabinet, synthetic Vosk, original 0.25 s delay | Two runs completed drawer access and then timed out waiting for person verification. A separate unmodified Phase 3.1 copy reproduced the same failure. The tag remained visible, the pose detector reported no person and requested velocity remained zero |
| Cabinet, synthetic Vosk, short 0.05 s delay | Full sequence passed, including fresh FOLLOW and disconnect |

The optional approach delay changes how long the robot follows before the first drawer request. It does not change the association rules. The timing comparison does not establish the cause of the tracking loss. Keep the default trial in regression testing. The test microphone is synthetic and the image is rendered.

~~~sh
python cabinet_trial.py "path/to/webots" --synthetic-speech
python cabinet_trial.py "path/to/webots" --synthetic-speech --approach-seconds 0.05
~~~

## Hardware work outstanding

The Windows environment had a native C++ compiler and no target Arduino/ESP-IDF build toolchain. The portable receiver was compiled. The ESP32 sketch, watchdog configuration, board USB behavior and electrical outputs still need target validation. The receiver has no motor, servo, emergency input or IR pin mapping. Physical outputs remain unavailable. No claims of real stopping distance or obstacle avoidance follow from these tests.

The Pi OS dependency set, actual Wide camera output, focus and calibration, live clip microphone, Linux process timing, memory headroom and thermal behavior remain unmeasured. Complete the [Pi trials](pi_deployment.md) and [bench checklist](uart_protocol.md) before considering mobility.


## Subsequent controls update

The supervisor suite now passes 128 tests. See [controls verification](controls_verification.md) for the microphone selector, compressed frame transport, keyboard controls and new rendered results. Earlier timing-dependent pose failures above describe the preceding build.
