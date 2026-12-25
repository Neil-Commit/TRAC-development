from .contracts import State, bounded, number


def tracking_blocks(t, tag, now, *, allow_pose_search=True):
    if t.tracking_state in ("TAG_VISIBLE_POSE_INVALID","TARGET_LOST_OR_AMBIGUOUS"):
        yield "association", t.reason or "Person association unavailable"
        return
    if t.tracking_state == "DISTANCE_HOLD" and t.suggested_forward_mps != 0.:
        yield "navigation", "Forward command forbidden in distance hold"
        return
    if t.tracking_state == "TAG_LOST_POSE_REACQUIRE":
        if not allow_pose_search:
            yield "tag", "Assigned tag lost"
            return
        if (not t.reacquire_authorized or t.tag_visible or t.reference_tag_id != tag
                or t.status != "PERSON_PREDICTED" or t.identity_conflict or t.person_changed
                or t.ambiguous or not t.person_visible or t.num_people != 1 or not t.valid
                or not number(t.association_confidence) or t.association_confidence < .7
                or not number(t.reacquire_expires) or now >= t.reacquire_expires
                or not number(t.pose_expires) or now >= t.pose_expires
                or t.suggested_forward_mps != 0. or not bounded(0.,t.suggested_turn_rps)
                or abs(t.suggested_turn_rps) > .3):
            yield "reacquire", "Pose-assisted tag search unavailable or expired"
        return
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
