from .base import LocalizationSample


def chassis(feedback):
    if feedback.position_xy is None or feedback.yaw_rad is None:
        return feedback
    return LocalizationSample(feedback.timestamp, feedback.bridge_session, feedback.applied_id,
                              *feedback.position_xy, feedback.yaw_rad)
