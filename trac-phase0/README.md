# TRAC Phase 0.1: AprilTag tracking and navigation-decision + Now with skeletal pose tracking support

> **Outdated README will update at a later time.**

Phase0 for the thesis prototype TRAC, a person-followign robotic tool carrier. This will run
on a computer (not exclusive to raspberry pi) with a camera, detect the AprilTag, estimate location of user,
show the navigational decision TRAC *would* make

> **Adapter for supervisor.**

## What Phase 0 does

- Detects tags with OpenCV `DICT_APRILTAG_36h11`
- Only the **assigned tag ID** (configurable) can affect navigation
- With a valid camera calibration, estimates the assigned tag's position, distance, and angle using
  `solvePnP` with `SOLVEPNP_IPPE_SQUARE`.
- Shows the decision state, the reason, simulated linear/angular commands, and a top-down
  **NAVIGATION DECISION** panel.

## Setup

Dependencies: `opencv-python` (>= 4.7, for the `ArucoDetector` API), `numpy`, `PyYAML`, `Pillow`.

## Limitations

- Visual simulation only
- A single flat tag gives a noisy pose at long range or steep viewing angles; reliable range depends on
  tag size, camera resolution, lighting, and focus. A single square tag also has an inherent
  planar-pose ambiguity at near-frontal views, which the reprojection check helps catch
- The tag must be fully visible and flat; glare, motion blur, and partial occlusion cause dropouts, which
  are handled by stopping
- Calibration is valid only for the same camera, focus, and resolution. Recalibrate if you change them hehe
- Control uses distance and bearing only, with no model of the robot's dynamics

## Phase 0.1 tracking states

The person-aware pipeline now uses explicit verification, pose-invalid, bounded tag-reacquisition, lost/ambiguous and distance-hold states. Image centering inhibits forward motion before the tag reaches the frame edge. 
