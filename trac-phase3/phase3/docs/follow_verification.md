# FOLLOW latch recovery fix

The screenshot showed healthy verified tracking, a healthy actuator, all drawers closed, STOP latched and an old Following enabled response. The previous expired-frame branch marked the actuator disconnected and erased drawer feedback. A single rejected image could therefore trigger a required rearm even when recent valid actuator data was still available.

The branch now drops the image and returns zero velocity while preserving the last accepted feedback with its original timestamp. It does not refresh health from the rejected image. Sustained feedback loss, actual socket failure, worker faults, emergency stops and stale tracking still inhibit movement and require a fresh FOLLOW as applicable. Command and feedback deadlines are unchanged.

When FOLLOW is cleared because of a fault or reset, the command response now says why and asks for a new FOLLOW. The dashboard also shows the current Follow latch as ARMED or STOPPED. Microphone and keyboard behavior are unchanged.

## Verification

All 129 supervisor tests passed. The new regression covers a previously healthy connection, accepted FOLLOW, an expired image, zero reply, unchanged feedback timestamp, restored velocity on a fresh image and a sustained-loss stop requiring rearm.

A rendered drive trial on isolated bridge port 18765 deliberately aged every eighth camera frame by 400 ms. It processed 23 frames, reached nonzero wheel targets after FOLLOW, stopped after spoken STOP, moved after a new FOLLOW and stopped on supervisor disconnect. Synthetic speech was recognized through Vosk. This is simulation evidence.

An earlier attempt shared the default port with another Webots instance and could not complete its second approach due to person-association failure. That run is retained in follow-delay-trial.txt. The new --bridge-port option isolates the repeat. Normal launches keep the default port.

To repeat the isolated check, run from phase3.

~~~sh
python follow_recovery_trial.py "path/to/webots" --synthetic-speech --bridge-port 18765
~~~

The updated working copy is ready to relaunch. Close the supervisor and reload the Webots world to load both ends of the change, then issue a fresh FOLLOW. No manual live microphone or keyboard session was performed for this fix. Raspberry Pi performance remains unverified.
