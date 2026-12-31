from dataclasses import replace
from math import pi, radians, remainder
from types import SimpleNamespace
import json
import pytest

from trac_phase3.arbiter import DecisionEngine
from trac_phase3.contracts import ActuatorFeedback, Intent
from trac_phase3.localization.base import LocalizationSample
from trac_phase3.registry import load_config, validate_profile
from trac_phase3.telemetry import status
from test_supervisor import track, health, say, stopped


def tick(e, now, *, lost=False, pose=True, command=None, yaw=None, delay=0., age=0.,
         session=3, restart=0, fault=False, connected=True, estop=False, sequence=None, **changes):
    seq = sequence or round(now * 1000)
    stamp = now - age
    event = track(stamp, seq)
    valid = pose and not lost
    fields = dict(frame_seq=seq, person_verified=valid, valid=valid, stable_tag_pose=valid,
                  tag_visible=not lost, tag_id=None if lost else 0, center_error=None if lost else 0.,
                  distance_m=None if lost else 1.5, angle_deg=None if lost else 12.,
                  association_confidence=.92 if valid else None, num_people=int(valid),
                  tracking_state="TAG_AND_POSE_VALID" if valid else (
                      "TARGET_LOST_OR_AMBIGUOUS" if lost else "TAG_VISIBLE_POSE_INVALID"))
    fields.update(changes)
    events = [replace(event, payload=replace(event.payload, **fields))]
    if command:
        events.append(say(command, now - .001))
    loc = None if yaw is None else LocalizationSample(now-delay, session, round((now-delay)*1000), 0., 0., yaw)
    fb = ActuatorFeedback(now, session, seq, True, False, emergency=estop, localization=loc)
    return e.decide(events, health(now, restart), {"voice":"lost"} if fault else {}, connected, now, fb)


def armed(measured=False, profile="pi-sensors", yaw=None):
    cfg = load_config(profile=profile)
    if measured:
        cfg["tag_recovery"]["camera_forward_m"] = .23
        yaw = yaw or 0.
    e = DecisionEngine(cfg, {"tracking": .6, "voice": 1.5})
    stopped(tick(e, 10., yaw=yaw))
    assert tick(e, 10.1, command=Intent.FOLLOW, yaw=yaw).forward_mps > 0
    return e


@pytest.mark.parametrize("name,width,height,rate", [
    ("economy",640,480,.25), ("balanced",960,540,.2), ("detail",1280,720,.2)])
@pytest.mark.parametrize("profile", ["pi-sensors", "pi-uart"])
def test_pi_presets(name, width, height, rate, profile):
    from trac.config import load_config as tracking_config
    cfg = load_config(profile=profile, pi_preset=name)
    assert (cfg["camera_width"], cfg["camera_height"]) == (width,height)
    assert cfg["pi_calibration"].name == f"pi-wide-{width}x{height}.json"
    assert cfg["camera_fps"] == 15 and not cfg["preview"] and cfg["execution"] == "process"
    c = tracking_config(cfg["phase0_root"] / "config/trac_config.yaml")
    pose = replace(c.human_pose, **cfg["pose_settings"])
    pose.validate()
    assert pose.adaptive_inference and pose.inference_interval_s == rate
    assert pose.max_people == 2 and pose.max_pose_age_s == .5


@pytest.mark.parametrize("profile", ["webots", "laptop", None])
def test_preset_never_leaks(profile):
    with pytest.raises(ValueError):
        load_config(profile=profile, pi_preset="economy")


@pytest.mark.parametrize("key,value", [("wait_s",2), ("pause_s",.6), ("center_rate_rps",.22),
                                      ("resume_frames",1), ("camera_forward_m",float("nan"))])
def test_pi_recovery_limits(key, value):
    cfg = load_config(profile="pi-sensors")
    cfg["tag_recovery"][key] = value
    with pytest.raises(ValueError):
        validate_profile(cfg)


@pytest.mark.parametrize("profile", ["pi-sensors", "pi-uart"])
@pytest.mark.parametrize("error,expected", [(-.6,.15),(.6,-.15),(.02,0.)])
def test_pi_center_without_advance(profile, error, expected):
    e = armed(profile=profile)
    d = tick(e,10.2, pose=False, center_error=error)
    assert d.forward_mps == 0 and d.turn_rps == pytest.approx(expected)
    assert d.recovery == "centering" and not e.state.follow
    stopped(tick(e,10.3))
    assert tick(e,10.4, command=Intent.FOLLOW).forward_mps > 0


def test_camera_only_no_guessed_heading_or_blind_motion():
    e = armed()
    start = tick(e,10.2,lost=True)
    lop = start.last_observed_position
    assert lop.x_m is lop.y_m is None
    assert (lop.bearing_deg,lop.range_m,lop.confidence) == (12.,1.5,.92)
    assert start.scan_not_before == pytest.approx(13.2)
    data = json.loads(status(SimpleNamespace(cfg=e.cfg, feedback=None, max_gap=0.),
                             (start, health(), e.samples, 0)))
    assert data["reference"] == "camera" and data["lop"]["x_m"] is None
    for i in range(1,30):
        d = tick(e,10.2+i/10,lost=True)
        stopped(d)
        assert d.recovery == "search_wait" and d.last_observed_position == lop
    d = tick(e,13.21,lost=True)
    stopped(d)
    assert d.recovery_progress.cause == "NO_LOCALIZATION"
    hold = tick(e,14.,lost=True)
    stopped(hold)
    assert hold.recovery == "search_hold" and hold.reason == d.reason
    stopped(tick(e,14.1))
    assert tick(e,14.2,command=Intent.FOLLOW).forward_mps > 0


def test_stop_clears_completed_hold():
    e = armed()
    stopped(tick(e,10.2,lost=True))
    stopped(tick(e,13.21,lost=True))
    d = tick(e,13.3,lost=True,command=Intent.STOP)
    stopped(d)
    assert not d.recovery and not d.last_observed_position


@pytest.mark.parametrize("top,bottom,expected", [(180.69228,206.32423,1.0), (194.69228,214.32423,1.3)])
def test_centered_wide_tag_geometry(top, bottom, expected):
    import numpy as np
    from trac.config import PoseConfig
    from trac.pose import compute_pose

    f = 320 / np.tan(radians(51))
    k = np.array([[f,0,319.5],[0,f,239.5],[0,0,1.]])
    x = 306.69229 if expected == 1. else 309.69229
    corners = [[x,top],[639-x,top],[639-x+.0191,bottom],[x-.0191,bottom]]
    result = compute_pose(corners, 0, .1, k, np.zeros(5), PoseConfig(.1,6.,3.))
    assert result.pose.distance_m == pytest.approx(expected, abs=.03)
    assert result.pose.reprojection_error_px < .1


def test_pose_retry_preserves_frame_and_resets_on_multiple_people():
    import numpy as np
    from trac_phase3.workers.tracking_adapter import PoseRetry

    seen = []

    def detect(frame, stamp):
        seen.append((int(frame[0,0,0]), stamp))
        return [1,2] if stamp == 4 else []

    source = PoseRetry(SimpleNamespace(detect=detect))
    frame = np.full((8,8,3), 100, np.uint8)
    results = [source.detect(frame, i) for i in range(6)]
    assert seen == [(100,0),(100,1),(150,2),(150,3),(60,4),(100,5)]
    assert results[4] == [1,2] and np.all(frame == 100)


def test_small_frame_retry_restores_original_corner_coordinates():
    import numpy as np
    from trac.detector import AprilTagDetector
    from trac.config import TagConfig
    from trac_phase3.workers.tracking_adapter import paced_detector

    class MockDetector(AprilTagDetector):
        @staticmethod
        def _decode(decoder, gray):
            if gray.shape == (480,640):
                return []
            assert gray.shape == (960,1280)
            return [SimpleNamespace(corners=np.array([[40.5,20.5]], dtype=float))]

    detector = paced_detector(MockDetector, TagConfig(), 15, upscale=True)
    gray = np.zeros((480,640), np.uint8)
    assert not detector._decode(detector._detector, gray)
    tags = detector._decode(detector._fallback, gray)
    np.testing.assert_allclose(tags[0].corners, [[20.,10.]])


def test_missing_camera_sequence_cannot_authorize_follow():
    e = armed()
    stopped(tick(e,10.2,frame_seq=0))
    stopped(tick(e,10.3))


def test_loss_can_align_the_last_verified_frame_before_lock():
    e = armed(True)
    d = tick(e,10.18,yaw=0.,delay=.07)
    assert d.last_observed_position.x_m is None
    waiting = tick(e,10.22,lost=True,yaw=.01)
    assert waiting.recovery == "search_wait" and waiting.last_observed_position.x_m is not None
    assert waiting.last_observed_position.captured == d.last_observed_position.captured
    later = tick(e,10.29,lost=True,yaw=.02)
    assert later.last_observed_position == waiting.last_observed_position
    stopped(later)


def test_pose_retry_keeps_successful_gain_until_reset():
    import numpy as np
    from trac_phase3.workers.tracking_adapter import PoseRetry
    frames = []

    def detect(frame, stamp):
        frames.append(frame[0,0,0])
        return [1] if stamp >= 3 else []

    retry = PoseRetry(SimpleNamespace(detect=detect))
    pixels = np.full((4,4,3), 100, np.uint8)
    for stamp in (1,2,3,4,505):
        retry.detect(pixels, stamp)
    retry.reset()
    retry.detect(pixels, 506)
    assert frames == [100,100,150,150,100,100]


def test_pose_retry_ignores_previous_person_after_reset():
    import numpy as np
    from trac_phase3.workers.tracking_adapter import PoseRetry
    values = []

    def detect(frame, stamp):
        values.append(frame[0,0,0])
        return [1] if stamp >= 3 else []

    retry = PoseRetry(SimpleNamespace(detect=detect))
    pixels = np.full((4,4,3), 100, np.uint8)
    for stamp in (1,2,3):
        retry.detect(pixels, stamp)
    retry.reset()
    retry.detect(pixels, 4)
    assert values == [100,100,150,100]


@pytest.mark.parametrize("scene,frames,visible,stable,ok", [
    ("range_1.0",100,100,0,False), ("range_1.0",100,95,90,True),
    ("range_2.0",100,94,91,False), ("range_2.0",100,100,89,False),
    ("turns",100,80,60,True), ("turns",100,80,59,False), ("turns",100,0,0,False),
    ("route_012",20,0,0,True), ("route_012",20,1,0,False), ("turns",0,0,0,False)])
def test_rendered_quality_gates(scene, frames, visible, stable, ok):
    from pi_replay_trial import quality
    assert quality(scene, frames, visible, stable) is ok


def test_webots_frame_preserves_source_sequence_and_timestamp():
    from queue import Queue
    from trac_phase3.cameras.webots import WebotsCamera
    frames = Queue(1)
    camera = WebotsCamera(frames)
    for seq in (28,32):
        frames.put((1., 2, 2, bytes(16), (0.,0.,0.), 5, seq, 1.02))
        sample = camera.read_latest(.01)
        assert (sample.sequence, sample.captured, sample.received) == (seq,1.,1.02)
        assert sample.bridge_session == 5 and sample.decode_ms >= 0


def test_missing_or_unsynchronized_odometry_never_starts_sweep():
    e = armed(True)
    stopped(tick(e,10.2,lost=True,yaw=0.))
    stopped(tick(e,10.3,lost=True))
    assert not e.tag_recovery.pending
    e = armed(True)
    d = tick(e,10.3,yaw=0.,age=.1)
    assert d.last_observed_position.x_m is None
    for i in range(40):
        d = tick(e,10.4+i/10,lost=True,yaw=0.)
        stopped(d)
    assert d.recovery_progress.cause == "NO_LOCALIZATION"


def test_late_odometry_locks_only_the_next_synchronized_frame():
    e = armed()
    e.cfg["tag_recovery"]["camera_forward_m"] = .23
    assert tick(e,10.2,yaw=0.,age=.07).last_observed_position.x_m is None
    d = tick(e,10.3,yaw=0.,center_error=.02)
    assert d.last_observed_position.x_m is not None
    stopped(tick(e,10.4,lost=True,yaw=0.))
    d = tick(e,10.5,yaw=0.)
    stopped(d)
    assert d.recovery_progress.cause == "TARGET_REACQUIRED_NEW_FOLLOW_REQUIRED"


def test_pi_rejects_foreign_capture_pose():
    e = armed()
    stopped(tick(e,10.2, capture_pose=(5.,0.,0.)))
    assert not e.state.follow


def test_unverified_glimpse_does_not_reset_deadline_or_replace_lop():
    e = armed()
    d = tick(e,10.2,lost=True)
    glance = tick(e,11.8,pose=False,center_error=.6)
    assert glance.last_observed_position == d.last_observed_position
    assert glance.recovery == "search_wait" and glance.forward_mps == glance.turn_rps == 0
    assert tick(e,12.,lost=True).scan_not_before == d.scan_not_before


@pytest.mark.parametrize("bad", [
    dict(command=Intent.STOP), dict(command=Intent.CANCEL), dict(command=Intent.OPEN_ENGINE),
    dict(estop=True), dict(fault=True), dict(restart=1), dict(connected=False),
    dict(session=8), dict(ambiguous=True), dict(num_people=2), dict(identity_conflict=True),
    dict(person_changed=True), dict(tag_id=1), dict(distance_m=.4), dict(age=.51), dict(frame_seq=0)])
def test_recovery_never_overrides_stop(bad):
    e = armed()
    assert tick(e,10.2,lost=True).recovery == "search_wait"
    stopped(tick(e,10.3,pose=False,center_error=.7,**bad))
    stopped(tick(e,10.4,pose=False,center_error=.7))
    stopped(tick(e,10.5))


@pytest.mark.parametrize("start", [0., radians(175.), radians(-175.)])
def test_measured_pi_sweep_and_return(start):
    e = armed(True, yaw=start)
    yaw = start
    legs = set()
    for i in range(340):
        d = tick(e,10.2+i/10,lost=True,yaw=yaw)
        assert not d.forward_mps and abs(d.turn_rps) <= .15
        if i < 30:
            assert d.recovery == "search_wait"
        if d.recovery == "search_hold":
            break
        if d.turn_rps:
            legs.add(d.recovery_progress.leg)
        yaw = remainder(yaw + d.turn_rps * .1, 2*pi)
    assert legs == {0,1,2} and d.recovery_progress.outcome == "complete"
    assert abs(remainder(yaw-start, 2*pi)) <= radians(1)
    assert d.last_observed_position.x_m is not None
    stopped(tick(e,10.3+i/10,yaw=yaw))


def test_virtual_odometry_samples_once_per_clock_tick():
    from blind_corner_trial import sample_odometry
    from trac_phase3.localization.odometry import Odometry
    feedback = SimpleNamespace(bridge_session=3, timestamp=10., position_xy=(0.,0.), yaw_rad=0.)
    first = sample_odometry(feedback, None)
    feedback.yaw_rad = .004
    assert sample_odometry(feedback, first) is first
    feedback.bridge_session = 5
    assert sample_odometry(feedback, first).session == 5
    feedback.bridge_session = 3
    feedback.timestamp += .032
    second = sample_odometry(feedback, first)
    assert second.sequence > first.sequence and second.yaw_rad == .004
    history = Odometry()
    history.observe(first, 3, 10.)
    with pytest.raises(ValueError, match="SEQUENCE_ERROR"):
        history.observe(replace(first, yaw_rad=.004), 3, 10.01)
    with pytest.raises(ValueError, match="STALE"):
        history.observe(first, 3, 10.51)


def test_measured_delay_does_not_restore_forward_motion():
    e = armed(True)
    for i in range(32):
        tick(e, 10.2+i/10, lost=True, yaw=0.)
    d = tick(e,13.4,lost=True,yaw=0.,age=.36)
    assert d.recovery == "search_paused" and not d.motion_authorized
    for i in range(1,3):
        stopped(tick(e,13.4+i/10,lost=True,yaw=0.))
    d = tick(e,13.7,lost=True,yaw=0.)
    assert d.recovery == "search" and d.forward_mps == 0.
    stopped(tick(e,13.8,lost=True,yaw=0.,command=Intent.STOP))
    stopped(tick(e,13.9,lost=True,yaw=0.))
