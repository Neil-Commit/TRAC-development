from dataclasses import replace
import pytest
from trac_phase3.safety_policy import tracking_blocks
from trac_phase3.event_bus import valid_payload
from test_supervisor import armed, track, health, workshop


def sample():
    p = track(10.).payload
    return replace(p,tag_visible=False,tag_id=None,reference_tag_id=0,
                   person_verified=False,person_visible=True,num_people=1,status="PERSON_PREDICTED",
                   distance_m=None,angle_deg=None,suggested_forward_mps=0.,suggested_turn_rps=.15,
                   tracking_state="TAG_LOST_POSE_REACQUIRE",reacquire_authorized=True,
                   reacquire_expires=10.4,association_confidence=.9)


def test_supervisor_allows_bounded_search_only_after_follow():
    e = armed()
    p = sample()
    assert valid_payload(p)
    assert not list(tracking_blocks(p,0,10.2))
    d = e.decide([replace(track(10.2),payload=p)],health(10.2),{},True,10.2,workshop(10.2))
    assert d.forward_mps == 0 and d.turn_rps == .15
    assert d.expires <= 10.4
    assert list(tracking_blocks(p,0,10.4))


@pytest.mark.parametrize("changes",[
    {"suggested_forward_mps":.01},{"suggested_turn_rps":.31},{"num_people":2},
    {"person_visible":False},{"ambiguous":True},{"identity_conflict":True},
    {"person_changed":True},{"association_confidence":.5},{"reference_tag_id":1},
    {"tag_visible":True},{"reacquire_authorized":False},{"pose_expires":9.},
    {"reacquire_expires":9.},{"status":"TARGET_LOST"},{"valid":False},
])
def test_bad_search_never_authorizes_motion(changes):
    assert list(tracking_blocks(replace(sample(),**changes),0,10.2))


def test_legacy_prediction_cannot_enter_search():
    assert list(tracking_blocks(replace(sample(),tracking_state="",reacquire_authorized=False),0,10.2))


def test_rendered_pipeline_search_and_processing_expiry():
    from trac_phase3.registry import load_config
    from trac_phase3.workers.tracking_adapter import normalize
    import sys
    sys.path.insert(0,str(load_config()["phase0_root"]/"tests"))
    from test_pipeline_pose import Harness, person_at
    h = Harness()
    for _ in range(6):
        r = h.step(tags=[(0,.35,2.,15.)],people=[person_at(.35,2.)])
    r = h.step(tags=[],people=[person_at(.35,2.)])
    observation = normalize(r,r.frame_time,.5,0)
    assert observation.reacquire_authorized and observation.suggested_turn_rps < 0
    assert observation.suggested_forward_mps == 0 and valid_payload(observation)
    assert not list(tracking_blocks(observation,0,r.frame_time))
    expired = normalize(r,r.frame_time+.6,.5,0)
    assert not expired.valid and expired.suggested_turn_rps == 0
    assert expired.reason == "Pose result expired during processing"
    assert expired.tracking_state == "TARGET_LOST_OR_AMBIGUOUS"


@pytest.mark.parametrize("state",["TAG_VISIBLE_POSE_INVALID","TARGET_LOST_OR_AMBIGUOUS","DISTANCE_HOLD"])
def test_stop_and_hold_states_cannot_carry_forward_motion(state):
    observation = replace(track(10.).payload,tracking_state=state)
    assert observation.suggested_forward_mps > 0
    assert list(tracking_blocks(observation,0,10.1))
