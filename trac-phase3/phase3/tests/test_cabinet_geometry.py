from math import hypot, pi
import re

import pytest

from drawers import CLOSED_X
from recovery_trial_scene import panel_gap
from trac_phase3.contracts import ActuatorCommand
from trac_phase3.geometry import differential_wheel_speeds, ramp_wheels
from trac_phase3.registry import ROOT, load_config
from trac_phase3.wire import decode_reply, pack_reply


WORLD = (ROOT / "webots/worlds/trac_cabinet.wbt").read_text(encoding="utf-8")
ROBOT = WORLD.split("DEF TRAC Robot {")[1].split("DEF MECHANIC Pose")[0]
CFG = load_config(profile="webots")
BODY = CFG["cabinet_geometry"]
WHEELS = CFG["wheel_geometry"]


def test_closed_footprint_and_collision_envelope():
    length, width = BODY["length_m"], BODY["width_m"]
    assert (length,width) == pytest.approx((30*.0254,24*.0254))
    roof = BODY["roof_height_m"]
    assert roof == pytest.approx(36*.0254)
    assert "translation -0.07325 0 0.9064" in ROBOT and "size 0.5265 0.5456 0.016" in ROBOT
    assert .9064+.016/2 == pytest.approx(roof)
    bounds = ROBOT.split("boundingObject Group")[1]
    assert f"size {length} {width} 0.7044" in bounds
    assert "translation 0 0 0.5622" in bounds
    assert .5622+.7044/2 == pytest.approx(roof)
    assert hypot(length/2,width/2) == pytest.approx(.4879,abs=.0001)
    for sign in (-1,1):
        assert f"translation {sign*.353} 0 0.098" in ROBOT
        assert f"size 0.056 {width} 0.016" in ROBOT
        assert .353+.056/2 == pytest.approx(length/2)
        assert f"-0.351 {sign*width/2} 0.102" in ROBOT
        assert f"anchor {sign*BODY['caster_offset_m']} 0 0.045" in ROBOT
        assert f"translation {sign*BODY['caster_offset_m']} 0 0.045" in ROBOT


def test_drawer_box_depth_and_extension_clearance():
    assert ROBOT.count("USE TRAY") == 2
    assert "translation 0.369 0 -0.009" in ROBOT and "size 0.009 0.502 0.094" in ROBOT
    assert "translation -0.003 0 0 rotation" in ROBOT and "-0.262 -0.0045 -0.06" in ROBOT
    assert BODY["drawer_depth_m"] == pytest.approx(.369+.009/2+.003+.0045)
    assert BODY["drawer_depth_m"] == pytest.approx(15*.0254)
    assert BODY["drawer_depth_m"] - CFG["compartments"]["travel_m"] == pytest.approx(.111)
    assert abs(CLOSED_X)+.027 <= BODY["length_m"]/2
    assert CLOSED_X+.3735 < .046-.026/2
    assert ROBOT.count("rotation 0 0 1 3.141592653589793") >= 1
    for name in CFG["compartments"]["mapping"].values():
        match = re.search(rf"DEF {name} Pose {{ translation (\S+) 0 (\S+)", ROBOT)
        assert float(match[1]) == pytest.approx(CLOSED_X)
        assert float(match[2]) - .062 > 2*WHEELS["wheel_radius_m"]
        assert float(match[2]) + .062 < BODY["roof_height_m"]-.016


def test_axes_and_camera():
    r, half = WHEELS["wheel_radius_m"], WHEELS["track_width_m"]/2
    assert half+.0415 < BODY["width_m"]/2
    assert ROBOT.count(f"maxVelocity {WHEELS['max_wheel_rps']:g} ") == 2
    assert ROBOT.count(f"boundingObject Cylinder {{ radius {r:.2f} height") == 2
    for y in (half,-half):
        assert f"anchor 0 {y} {r:.2f}" in ROBOT
        assert f"translation 0 {y} {r:.2f}" in ROBOT
    forward = BODY["camera_forward_m"]
    height = BODY["camera_height_m"]
    assert BODY["roof_height_m"] < height == 1.17
    assert f"DEF CAMERA_BOARD Pose {{ translation {forward} 0 {height} " in ROBOT
    assert "translation 0.153 0 1.038" in ROBOT and "height 0.168 " in ROBOT
    assert BODY["length_m"]/2-forward == pytest.approx(.101)
    assert CFG["tag_recovery"]["camera_forward_m"] == forward
    assert f"DEF MOUNT Camera {{ translation {forward} 0 {BODY['camera_height_m']} " in ROBOT
    assert load_config(profile="pi-sensors")["tag_recovery"]["camera_forward_m"] is None


@pytest.mark.parametrize("v,w,expected", [
    (.5,0.,(5.,5.)), (0.,.2,(-.48,.48)), (0.,-.2,(.48,-.48)), (0.,0.,(0.,0.))])
def test_dashboard_and_motor_targets_agree(v,w,expected):
    packet = pack_reply(1, ActuatorCommand(1,v,w,10.2),10.)
    assert decode_reply(packet,1,10.1)[1] == pytest.approx(expected)
    assert differential_wheel_speeds(v,w,**WHEELS) == pytest.approx(expected)


def test_rate_limit_preserves_curvature_and_stop_is_immediate():
    rates = differential_wheel_speeds(1.,1.,**WHEELS)
    assert max(rates) == 10.
    assert rates[0]/rates[1] == pytest.approx(.76/1.24)
    assert ramp_wheels((0.,0.),(-.48,.48),.32) == pytest.approx((-.32,.32))
    assert ramp_wheels((5.,5.),(0.,0.),.32) == (0.,0.)
    assert ramp_wheels((5.,5.),(-.48,.48),.32) == (0.,0.)


@pytest.mark.parametrize("sign", [-1,1])
def test_short_cabinet_clears_original_corner(sign):
    panel = (1.72,sign*.62,1.80,.08)
    assert panel_gap(.69,0.,0.,1.143,.6096,panel) > 0
    assert panel_gap(.69,0.,sign*pi/4,1.143,.6096,panel) < 0
    for degrees in range(181):
        assert panel_gap(.69,0.,sign*degrees*pi/180,BODY["length_m"],BODY["width_m"],panel) > 0
