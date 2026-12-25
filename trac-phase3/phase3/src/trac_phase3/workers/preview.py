"""Bounded display channel. No images enter the decision engine."""
import math


def render(frame, result, nav):
    import cv2
    img = cv2.resize(frame, (640, 360))
    cal = result.calibration
    origin = (99, 338)
    scale = 75 / nav.desired_distance_m
    cv2.rectangle(img, (0, 171), (210, 359), (25, 25, 25), -1)

    def point(distance, bearing):
        return (origin[0] + round(scale * distance * math.sin(bearing)),
                origin[1] - round(scale * distance * math.cos(bearing)))

    if cal is not None:
        left = math.atan2(-cal.cx, cal.fx)
        right = math.atan2(frame.shape[1] - cal.cx, cal.fx)
        for angle in (left, right):
            cv2.line(img, origin, point(1.9 * nav.desired_distance_m, angle), (220, 220, 220), 1)
        for distance, color in ((nav.desired_distance_m, (0, 220, 255)), (nav.min_safe_distance_m, (60, 60, 255))):
            radius = round(scale * distance)
            cv2.ellipse(img, origin, (radius, radius), 0, -90 + math.degrees(left),
                        -90 + math.degrees(right), color, 2)
        if result.pose is not None:
            pos = point(result.pose.distance_m, math.radians(result.pose.angle_deg))
            if 0 <= pos[0] <= 210 and 171 <= pos[1] <= 338:
                cv2.circle(img, pos, 4, (80, 255, 80), -1)
    for i, label in enumerate((f"Follow {nav.desired_distance_m:.2f} m", f"Minimum {nav.min_safe_distance_m:.2f} m",
                               f"Tag {result.pose.distance_m:.2f} m" if result.pose else "Tag range unavailable")):
        cv2.putText(img, label, (5, 187 + 17*i), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    ((0, 220, 255), (60, 60, 255), (80, 255, 80))[i], 1, cv2.LINE_AA)
    if result.tracking is not None:
        from trac.tracking_display import overlay
        overlay(img, result)
    return cv2.imencode(".ppm", img)[1].tobytes()
