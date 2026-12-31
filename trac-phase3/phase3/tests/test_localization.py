from dataclasses import replace
from math import pi

import pytest

from trac_phase3.localization.base import LocalizationSample
from trac_phase3.localization.odometry import Odometry


@pytest.mark.parametrize("bad", [
    {"timestamp": .2}, {"timestamp": 1.2}, {"timestamp": 1.}, {"valid": False}, {"session": 2},
    {"x_m": 1.}, {"y_m": float("nan")}, {"yaw_rad": pi}, {"sequence": 1}, {"sequence": -1}])
def test_reject_invalid_odometry(bad):
    history = Odometry()
    sample = LocalizationSample(1., 1, 1, 0., 0., 0.)
    history.observe(sample, 1, 1.)
    with pytest.raises(ValueError):
        history.observe(replace(replace(sample, timestamp=1.1, sequence=2), **bad), 1, 1.1)
    assert list(history.samples) == [sample]


def test_capture_time_alignment_wrap_and_expiry():
    history = Odometry()
    sample = LocalizationSample(1., 1, 1, 0., 0., pi-.02)
    history.observe(sample, 1, 1.)
    history.observe(sample, 1, 1.1)
    history.observe(replace(sample, timestamp=1.1, sequence=2, x_m=.04, yaw_rad=-pi+.02), 1, 1.1)
    assert len(history.samples) == 2
    assert history.at_capture(1.01) == (0., 0., pi-.02)
    assert history.at_capture(1.09) == (.04, 0., -pi+.02)
    assert history.at_capture(.90) is None
    with pytest.raises(ValueError):
        history.observe(history.samples[-1], 1, 1.61)


@pytest.mark.parametrize("changes,code", [
    (dict(timestamp=1.), "TIMESTAMP_ERROR"), (dict(sequence=1), "SEQUENCE_ERROR"),
    (dict(session=2), "SESSION_CHANGED"), (dict(x_m=.13), "POSITION_JUMP"),
    (dict(yaw_rad=-.23), "YAW_JUMP"), (dict(timestamp=.5), "STALE")])
def test_localization_rejection_reason(changes, code):
    history = Odometry()
    first = LocalizationSample(1., 1, 1, 0., 0., 0.)
    history.observe(first, 1, 1.)
    second = replace(first, timestamp=1.1, sequence=2)
    with pytest.raises(ValueError, match="LOCALIZATION_"+code):
        history.observe(replace(second, **changes), 1, 1.1)
    assert list(history.samples) == [first]


@pytest.mark.parametrize("sign", [-1, 1])
def test_capture_interpolation_crosses_wrap_without_extrapolation(sign):
    history = Odometry()
    history.observe(LocalizationSample(1., 3, 1, 0., 0., sign*(pi-.04)), 3, 1.)
    history.observe(LocalizationSample(1.08, 3, 2, .06, -.02, -sign*(pi-.04)), 3, 1.08)
    x,y,yaw = history.at_capture(1.04)
    assert (x,y,abs(yaw)) == pytest.approx((.03,-.01,pi))
    assert history.method == "interpolated"
    assert history.at_capture(1.08) == (.06,-.02,-sign*(pi-.04))
    assert history.method == "exact"
    assert history.at_capture(1.12) == (.06,-.02,-sign*(pi-.04))
    assert history.method == "nearest"
    assert history.at_capture(1.131) is None
    assert history.method == "unsynchronized"
    assert history.at_capture(float("nan")) is None
