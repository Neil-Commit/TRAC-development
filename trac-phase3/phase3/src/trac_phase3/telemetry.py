"""Optional status for local or SSH log readers. No frame data or control input."""
from time import monotonic
import json


def status(runtime, snapshot):
    d, health, samples = snapshot[:3]
    fb = runtime.feedback
    now = monotonic()
    return json.dumps(dict(profile=runtime.cfg["profile"], id=d.decision_id, reason=d.reason,
                           recovery=d.recovery, progress=vars(d.recovery_progress) if d.recovery_progress else None,
                           velocity=[d.forward_mps, d.turn_rps], max_gap_s=runtime.max_gap,
                           workers={k: v.state.value for k, v in health.items()},
                           sample_age_s={k: now-v.timestamp_monotonic for k, v in samples.items()},
                           ack=getattr(fb, "acknowledged", None), feedback_age_s=now-fb.timestamp if fb else None,
                           enabled=getattr(fb, "enabled", None), drops=snapshot[-1]))
