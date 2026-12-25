# Last observed position in Webots

While FOLLOW is armed, Phase 3 records the assigned AprilTag’s last verified position in the workshop plane. The rendered camera packet carries the chassis position and yaw sampled at capture. The supervisor projects the tag’s horizontal bearing and range from that pose, accounting for the camera’s 0.28 m forward offset. The pose travels with its image even when camera frames are dropped, and the frame and live actuator feedback must belong to the same bridge session.

The first fresh image without the assigned tag freezes the record and starts a three-second hold. Both wheels stay at zero while the tag remains hidden. A visible tag with uncertain pose can steer in place and cannot update the LOP. A fully verified return ends the wait and permits normal following. A short visible glimpse without verification keeps the same wait deadline and sweep budget.

After the hold, TRAC saves its starting heading and uses the LOP to choose the first scan direction. The scan checks about 40° on that side and 40° on the opposite side, then returns to the starting heading and holds. The three legs travel about 160° in total under the 180° rotation budget and 22-second scan deadline. There is no forward or reverse command during lost-tag recovery.

## Recovery pauses in Stage 1.1

In live Webots profiles at least 1920 pixels wide, the primary AprilTag decoder runs on every processed frame. When a full-frame miss with its extra retry takes longer than one configured frame period, the worker defers the next extra retry for 150 ms. A primary detection immediately restores normal local retries. A fleeting tag detectable only by the second decoder could be missed during this interval. Offline single-frame analysis and the physical camera profiles retain their existing behavior.

In Webots, a tracking sample aged 350 ms or chassis feedback aged 250 ms stops rotation. During an active wait or sweep, the supervisor can retain the saved position, deadline, heading and scan leg while the wheels are stopped. The wait and scan clocks keep running. Fresh yaw changes count toward the rotation budget even while stopped.

The defaults in `config/webots.json` allow two pauses (`pause_limit`), each shorter than 0.50 s (`pause_s`) and together shorter than 0.75 s (`pause_total_s`). Resuming requires three distinct newer camera captures (`resume_frames`), fresh feedback since the pause and the same bridge session. A repeated frame never advances the count. The chassis must stay within 3° and 0.03 m of the previous reference (`pause_yaw_deg`, `pause_drift_m`).

Tracking aged 500 ms, an unavailable camera, a changed session, invalid localization, excessive drift, an identity conflict, multiple people, a failed worker or an interlock prevents resumption. STOP and emergency stop disarm FOLLOW. After cancellation TRAC holds until verification returns, with a new FOLLOW required after disarming. A timeout or rotation limit also stops the scan. Only a measured return within 1° counts as completion.

The dashboard distinguishes pauses, cancellation and completion. Enable `TRAC_MOTION_TRACE=1` to inspect transitions, including sample ages, processing time, heading, angular travel, session and cause. A pause may resume on the same leg. A cancellation never starts a new sweep on the same lost target.

Driving toward the saved point is deferred until obstacle-aware navigation is available with LiDAR.

## Running the corner check

Use the Phase 3 working copy and the same Python 3.11 environment for Webots and the supervisor. The operator view shows the saved coordinates, countdown and scan direction. Command preview records when the LOP was locked, the hold, the first scan direction, the reversal and the return to the starting heading. Diagnostic Mode includes the capture time and actuator localization.

~~~powershell
python -m pytest -q tests
python blind_corner_trial.py "C:/path/to/webots.exe" --side both
python tag_recovery_trial.py "C:/path/to/webots.exe" --diagnostics
foreach ($leg in 'wait', 'first', 'opposite', 'return') {
    python tag_recovery_trial.py "C:/path/to/webots.exe" --delay $leg
}
~~~

The trial imports two walls and walks the mechanic along an approach and a perpendicular departure. Both sides use the rendered camera, AprilTag, pose tracking and supervisor. The test records the actual marker position at capture time for comparison, and uses the applied wheel targets to verify the hold and rotation. Actor ground truth is kept in the trial harness. Only chassis localization and rendered images go to the supervisor. The isolated tests use ports 18882–18885 and synthesized FOLLOW through Vosk.

All 193 Phase 3 tests passed. The rendered corner trials held the zero-motion command for three seconds, scanned both sides, and returned to the starting heading without issuing a forward command.

| Blind corner | Scan order | Total rotation | Final heading error |
| --- | --- | ---: | ---: |
| Left | Left → right → return | 157.6° | 0.55° |
| Right | Right → left → return | 158.3° | 0.54° |

An earlier right-corner run cancelled before scanning when the tracker reported an ambiguous pose. The right-corner retry verified the full sweep and return. Unit tests also cover a glimpse during the wait, verified reacquisition, and interruptions by STOP, stale input or connection change.

The rendered recovery regression also passed reacquisition after a completed sweep, STOP during a new sweep, and zero output on disconnect. The cabinet regression passed all three drawers and the wheel interlock during access.
