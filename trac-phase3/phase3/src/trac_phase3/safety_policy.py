from .contracts import State, bounded, number


def tracking_blocks(t, tag, now):
    if t.identity_conflict or t.person_changed:
        yield "identity_conflict", t.reason
    if t.ambiguous or not t.person_verified or t.status != "TAG_VERIFIED":
        yield "association", t.reason or "person uncertain"
    if not t.tag_visible or t.tag_id != tag:
        yield "tag", "assigned tag unavailable"
    if (not number(t.distance_m) or t.distance_m <= 0 or not number(t.angle_deg)
            or abs(t.angle_deg) >= 90 or now >= t.pose_expires):
        yield "pose", "invalid or expired pose"
    if not t.valid or not bounded(t.suggested_forward_mps, t.suggested_turn_rps):
        yield "navigation", t.reason or "navigation stopped"


def unhealthy(health, limits, now):
    for name, limit in limits.items():
        h = health.get(name)
        if h is None or h.state != State.HEALTHY or not 0 <= now - h.last_event < limit:
            yield name, f"{name} {h.error or h.state.value if h else 'missing'}"
