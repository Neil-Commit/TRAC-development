# Working-copy microphone, camera and keyboard update

The screenshot showed actuator STALE, Camera frame expired, repeated peer-closed messages and stale person association. The previous bridge copied 1280 by 720 BGRA data at every 32 ms physics step. Each raw image was 3.69 MB, and an old frame triggered a connection reset and a half-second backoff.

The bridge now sends lossless PNG at about 10 fps. Tracking decodes the original image dimensions. The server supports the earlier raw format for tests. Both endpoints discard an expired frame while holding zero output and waiting for fresh input. Invalid packets, disconnection and command expiry still stop output. The Webots profile reduces pose input to a 640-pixel maximum side without changing confidence or age limits. Preview rendering is limited to 5 fps. Tracking algorithms and velocity limits are unchanged.

The dashboard enumerates input devices, allows refresh and applies a selection by stopping output and restarting voice. A fresh FOLLOW is required. CLI --list-microphones and --microphone provide startup selection. Explicit indices also work on the Pi. Selection is per run.

Normal Webots sessions use WASD for world-axis translation and Q/E for yaw rotation of the mechanic. The mechanic stays still when no keys are held. The Webots 3D viewport needs keyboard focus. These keys never command the robot wheels. Q/E turns the character horizontally while it stays upright.

## Verification

- All 128 supervisor tests passed, including stale-frame recovery over the same connection, lossless image decoding, microphone restart interlocks and mechanic mapping.
- A Tk smoke test enumerated five local input devices, selected the last entry, checked its queued index and refreshed missing state.
- The rendered workshop passed synthetic Vosk FOLLOW, STOP, FOLLOW and supervisor disconnect, with wheel targets 0, 5, 0, 5 and 0 rad/s on each side.
- The rendered cabinet passed synthetic speech with a 0.05-second initial approach, all three drawer cycles, mid-travel STOP and final FOLLOW.
- Neither rendered run logged Camera frame expired or peer closed before deliberate supervisor shutdown.
- Physical keyboard interaction and a live microphone switch were not exercised end to end. Pi hardware and runtime performance remain unverified.

## Updating

The separate working-copy is updated. Exit the supervisor and reload the Webots world before relaunching.

Use controls-review for a small patch relative to the previously delivered Pi working copy. Use github-review for the complete combined update against Git commit a54242d. The two alternatives have different baselines. Do not apply both.


## FOLLOW recovery correction

The current suite passes 129 tests. The subsequent [FOLLOW latch fix](follow_verification.md) corrects a false actuator disconnect caused by one rejected image. The last accepted feedback keeps its original expiry.
