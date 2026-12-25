"""Common diagnostics for standalone tracking and the supervisor preview."""
def torso_diagnostics(result):
    """Display evidence only. Never pass a shoulder estimate to the motion policy."""
    from .human_pose import HIPS, SHOULDERS
    pose, target = result.pose_result, result.target
    if not pose or not target or not result.tracking or not result.tracking.pose_available:
        return "No fresh torso", ()
    points = []
    for person in pose.poses:
        points.append(tuple(person.visible(name, result.landmark_threshold) for name in SHOULDERS + HIPS))
    if len(points) != 1:
        return "Multiple poses", points
    left, right, lh, rh = points[0]
    if left and right and lh and rh:
        return "Full torso", points
    if (left or right) and (lh or rh):
        return "Partial torso", points
    if left and right and not (lh or rh):
        if (pose.frame_id == result.frame_id and result.assigned and not result.tracking.ambiguous
                and target.since_verified_s is not None and target.since_verified_s <= .5):
            x, y = result.assigned.center
            shoulder_y = (left.y + right.y) / 2
            if min(left.x, right.x) <= x <= max(left.x, right.x) and 0 < y - shoulder_y < abs(left.x - right.x):
                return "Shoulder match (diagnostic only)", points
        return "Shoulders only", points
    return "Incomplete torso", points


def lines(result):
    snap = result.tracking
    if snap is None:
        return []
    tag = result.assigned
    x = f"{tag.center[0]:.0f},{tag.center[1]:.0f}" if tag else "--"
    distance = f"{result.pose.distance_m:.2f}m" if result.pose else "--"
    age = f"{result.target.pose_age_s:.2f}s" if result.target and result.target.pose_age_s is not None else "--"
    confidence = f"{snap.confidence:.2f}" if snap.confidence is not None else "--"
    command = result.decision.command
    width = "--" if tag is None else f"{max(tag.corners[:, 0])-min(tag.corners[:, 0]):.0f}"
    ms = result.pose_stats.last_inference_ms if result.pose_stats else 0.
    events = {name: f"{count}/{duration:.1f}s" for name, count, duration, _ in snap.events}
    def counts(*names):
        return "  ".join(f"{name} {events.get(name, '--')}" for name in names)

    detail = result.target.pose_detail if result.target else ""
    sync = result.target.sync_error_s if result.target else None
    delta = "--" if sync is None else f"{sync*1000:.0f}ms"
    return [f"{snap.state.value}   {result.tag_method.upper()}   Tag {result.tag_hz:.1f} Hz / {result.tag_ms:.1f} ms",
            f"Tag {tag.tag_id if tag else '--'} xy {x} width {width}px range {distance}   "
            f"Center +/-{snap.center_deadband:.2f} turn {snap.turn_threshold:.2f}",
            f"Pose {snap.pose_available} age {age} association {confidence} ambiguous {snap.ambiguous}",
            f"{detail or 'No tag match'}  Sync {delta}  Tag speed {result.tag_velocity:+.2f} half-widths/s",
            f"Pose {result.pose_mode} {result.pose_hz:.1f} Hz / {ms:.1f} ms   skipped {result.pose_skipped}   "
            f"Request {command.linear_mps:.2f} m/s {command.angular_rps:+.2f} rad/s",
            counts("primary_miss", "recovered", "tag_loss", "duplicate"),
            counts("pose_loss", "association_loss", "conflict"),
            counts("stale_pose", "stale_frame") + "   Near 1m pose can be unreliable."]


def overlay(image, result):
    import cv2
    snap = result.tracking
    if snap is None:
        return
    h,w = image.shape[:2]
    for threshold,color in ((snap.center_deadband,(255,210,50)),(snap.turn_threshold,(60,160,255))):
        for sign in (-1,1):
            x = round(w/2*(1+sign*threshold))
            cv2.line(image,(x,0),(x,h),color,1)
    if result.retry_box is not None:
        x, y, right, bottom = result.retry_box
        a = int(x*w/result.frame_size[0]), int(y*h/result.frame_size[1])
        b = int(right*w/result.frame_size[0]), int(bottom*h/result.frame_size[1])
        cv2.rectangle(image, a, b, (0, 140, 255), 1)
    if result.assigned is not None:
        import numpy as np
        corners = result.assigned.corners * [w/result.frame_size[0],h/result.frame_size[1]]
        color = (50, 230, 50) if result.tag_method == "primary" else (0, 230, 255)
        cv2.polylines(image,[corners.astype(np.int32)],True,color,1)
    quality, people = torso_diagnostics(result)
    for person in people:
        points = []
        color = (80, 220, 80) if len(people) == 1 and result.target.person and not snap.ambiguous else (0, 180, 255)
        for lm in person:
            if lm and 0 <= lm.x < result.frame_size[0] and 0 <= lm.y < result.frame_size[1]:
                point = round(lm.x*w/result.frame_size[0]), round(lm.y*h/result.frame_size[1])
                cv2.circle(image, point, 3, color, -1)
                points.append(point)
        if len(points) == 4:
            for a,b in ((0,1), (1,3), (3,2), (2,0)):
                cv2.line(image, points[a], points[b], color, 1)
    cv2.putText(image, quality, (max(0,w-250),h-10), cv2.FONT_HERSHEY_SIMPLEX,.4,(240,240,240),1,cv2.LINE_AA)
    content = lines(result)
    if (w, h) == (640, 360):
        cv2.rectangle(image,(211,h-75),(w,h-25),(24,24,24),-1)
        for i,line in enumerate(content[5:]):
            width = cv2.getTextSize(line,cv2.FONT_HERSHEY_SIMPLEX,.34,1)[0][0]
            scale = .34 * min(1., (w-222)/max(1,width))
            cv2.putText(image,line,(216,h-62+i*16),cv2.FONT_HERSHEY_SIMPLEX,scale,(230,235,240),1,cv2.LINE_AA)
        content = content[:5]
    cv2.rectangle(image,(0,0),(w,min(h,13+len(content)*16)),(24,24,24),-1)
    for i,line in enumerate(content):
        color = (90, 90, 255) if i == 0 and snap.ambiguous else (230, 235, 240)
        cv2.putText(image,line[:100],(5,17+i*16),cv2.FONT_HERSHEY_SIMPLEX,.36,color,1,cv2.LINE_AA)
