# Stage 1.3.1 Webots cabinet

The supervisor opens `webots/worlds/trac_cabinet.wbt`. The legacy workshop world remains a separate test fixture. Configuration lives in `config/supervisor.json`. Keep the static world and the configuration in sync and run `python -m pytest tests/test_cabinet_geometry.py` after edits.

| Measurement | Value | Basis |
| --- | --- | --- |
| Overall width × length, drawers closed | 609.6 × 762 mm | 24 × 30 in including hubs and handles |
| Roof height | 914.4 mm | 36 in from floor, excluding controls and camera |
| Drawer depth | 381 mm | 15 in from front panel to back of tray, excluding grip |
| Extension | 270 mm | Existing slide travel, 111 mm of tray retained |
| Drive track and wheel diameter | 480 mm and 200 mm | Existing simulation |
| Camera offset and height | 280 mm forward, 1,170 mm above floor | Level, 255.6 mm above roof |
| Ball caster centres | 300 mm fore and aft | Assumed symmetric support spacing |
| Chassis mass | 22 kg | Existing simulation, excludes wheels and casters |

## Reference frames

The base origin is the floor projection of the drive axle midpoint. Positive X points forward through the drawers, positive Y left, positive Z up. Left turns have positive yaw. Wheels are at (0, ±0.24, 0.10) m. The camera is at (0.28, 0, 1.17) m. The rotated cabinet uses negative local X for drawer extension. Future LiDAR needs a measured transform from the base. Leave the physical Pi camera offset unset until calibrated with synchronized odometry.

The closed footprint extends ±0.381 m longitudinally and ±0.3048 m laterally. A centred, level 1.0 m tag range corresponds to about 0.899 m between bumper and tag plane. This does not measure the nearest part of a person. The optical calibration, tag size and follow policy are unchanged.

## Camera placement

The centred lens is level with the simulated mechanic’s badge. It sits 101 mm behind the bumper. Keeping the camera level preserves the existing range calculation. The drawer stack sits above the drive wheels. The lower front panel covers the space below the drawers.

To compare mounts, create a `mounts` subdirectory in an empty evaluation directory. Set `TRAC_RGB_EVAL_DIR` to the parent of `mounts` and `TRAC_CAMERA_PROFILE` to `imx708-wide-1080p` before launching the world in an isolated Webots process. The trial captures seven heights, five distances and three lateral positions, then exits. Clear the evaluation variable before normal operation. Use `drive_trial.py --height` for an optical override during a drive trial. Normal trials use the configured height.

## Motion and clearance

At 0.50 m/s the targets are 5 rad/s on both wheels. A 0.20 rad/s left turn requests −0.48 and +0.48 rad/s. The dashboard and Webots use the same differential-drive conversion. A common scale limits both targets to 10 rad/s. The simulation limits increases to 20 rad/s² per wheel, sends zero before reversal and applies zero targets immediately on STOP. Actual coasting and braking depend on physics.

The closed rectangular footprint sweeps a radius of 0.4879 m about the axle before clearance allowances. The blind-corner trial uses the original wall at 0.58 m lateral offset and checks the rotated rectangle against both panels. The larger 45-inch cabinet remains a negative unit case. These checks score the test only. The supervisor has no obstacle sensor or autonomous clearance check.

Drawer positions control the stationary interlock. Drawer extension is visual and does not add moving contact bodies or shift the simulated mass. The collision envelope represents the closed cabinet, mast and top equipment. There is no autonomous drive to the last observation. Physical travel, braking, stability under load and drawer clearance require hardware measurements.
