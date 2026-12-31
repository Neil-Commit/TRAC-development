"""Optional status for local or SSH log readers. No frame data or control input."""
from time import monotonic
import json


def status(runtime, snapshot):
    d, health, samples = snapshot[:3]
    fb = runtime.feedback
    now = monotonic()
    lop = d.last_observed_position
    tracking = samples.get("tracking")
    p = tracking.payload if tracking else None
    ttl = runtime.cfg.get("pose_settings", {}).get("max_pose_age_s")
    return json.dumps(dict(profile=runtime.cfg["profile"], id=d.decision_id, reason=d.reason,
                           timing=getattr(runtime, "timing", None),
                           frame_gap=p.frame_gap if p else None, interval_ms=p.interval_ms if p else None,
                           delivery_ms=p.delivery_ms if p else None, queue_ms=p.queue_ms if p else None,
                           decode_ms=p.decode_ms if p else None, stable=p.stable_tag_pose if p else False,
                           preset=runtime.cfg.get("pi_preset"), tag=p.tag_id if p else None,
                           pose_age_s=now-p.pose_expires+ttl if p and p.pose_expires and ttl else None,
                           localization=getattr(fb, "localization", None) is not None or getattr(fb, "yaw_rad", None) is not None,
                           follow=runtime.engine.state.follow if hasattr(runtime, "engine") else None,
                           distance_m=p.distance_m if p else None, tracking_state=p.tracking_state if p else None,
                           tag_method=p.tag_method if p else None, pose_ms=p.pose_ms if p else None,
                           lop=vars(lop) if lop else None, lop_age_s=now-lop.captured if lop else None,
                           reference=("camera" if lop.x_m is None else "world" if runtime.cfg["profile"] == "webots"
                                      else "odometry") if lop else None,
                           wait_s=max(0., d.scan_not_before-now) if d.scan_not_before is not None else None,
                           recovery=d.recovery, progress=vars(d.recovery_progress) if d.recovery_progress else None,
                           velocity=[d.forward_mps, d.turn_rps], max_gap_s=runtime.max_gap,
                           workers={k: v.state.value for k, v in health.items()},
                           sample_age_s={k: now-v.timestamp_monotonic for k, v in samples.items()},
                           ack=getattr(fb, "acknowledged", None), feedback_age_s=now-fb.timestamp if fb else None,
                           enabled=getattr(fb, "enabled", None), drops=snapshot[-1]))
