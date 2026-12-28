"""Limit checks (with user-supplied limits) and checks that judge one recording on its own."""

import json

import numpy as np
import pytest

from rdq import synthetic as syn
from rdq.report import audit

BAD = ("critical", "warning")


def _write(tmp_path, eps):
    return syn.write_dataset(tmp_path / "ds", eps)


def _limits(eps, fps=30):
    x = np.concatenate([e["state"] for e in eps])
    lo, hi = x.min(0), x.max(0)
    r = hi - lo
    sp = np.max(np.concatenate([np.abs(np.diff(e["state"], axis=0)) * fps for e in eps]), 0)
    return {"fps": fps, "observation.state": {"min": list(lo - 0.025 * r), "max": list(hi + 0.025 * r),
                                              "max_speed": list(1.25 * sp)}}


def _checks(res, ep=None):
    return {f["check"] for f in res["findings"] if f["severity"] in BAD and (ep is None or not f["episodes"] or ep in f["episodes"])}


@pytest.fixture
def three():
    return syn.make_episodes(n_episodes=3, length=240, seed=5, lag=2)


def test_clean_small_set_is_quiet_with_limits(tmp_path, three):
    res = audit(_write(tmp_path, three), limits=_limits(three))
    assert not [f for f in res["findings"] if f["severity"] in BAD and not f["check"].startswith(("tasks.", "stats."))]


def test_over_limit_and_speed(tmp_path, three):
    lim = _limits(three)
    eps = [dict(e) for e in three]
    eps[1]["state"] = eps[1]["state"].copy()
    eps[1]["state"][100:130, 2] = lim["observation.state"]["max"][2] + 5
    found = _checks(audit(_write(tmp_path, eps), limits=lim), 1)
    assert "values.over_limit" in found
    assert "values.speed_over_limit" in found


def test_limits_file_by_joint_name(tmp_path, three):
    lim = _limits(three)
    joints = {f"j{i}": {"min": lo, "max": hi, "max_speed": sp} for i, (lo, hi, sp) in
              enumerate(zip(lim["observation.state"]["min"], lim["observation.state"]["max"],
                            lim["observation.state"]["max_speed"]))}
    eps = [dict(e) for e in three]
    eps[0]["state"] = eps[0]["state"].copy()
    eps[0]["state"][50:90, 0] = lim["observation.state"]["min"][0] - 3
    path = tmp_path / "limits.json"
    path.write_text(json.dumps({"fps": 30, "joints": joints}))
    assert "values.under_limit" in _checks(audit(_write(tmp_path, eps), limits=str(path)), 0)


def test_single_recording_sign_flip_and_copy(tmp_path):
    one = syn.make_episodes(n_episodes=1, length=300, seed=8, lag=2)
    e = dict(one[0])
    e["state"] = e["state"].copy()
    e["state"][:, 1] *= -1
    assert "units.sign_flipped" in _checks(audit(_write(tmp_path / "a", [e])))
    e = dict(one[0])
    e["state"] = e["action"].copy()
    assert "sync.state_copies_action" in _checks(audit(_write(tmp_path / "b", [e])))


def test_single_recording_frozen_joint(tmp_path):
    one = syn.make_episodes(n_episodes=1, length=300, seed=9, lag=2)
    e = dict(one[0])
    e["state"] = e["state"].copy()
    e["state"][120:160, 3] = e["state"][120, 3]
    assert {"values.frozen_channel", "values.stuck_at_limit"} & _checks(audit(_write(tmp_path, [e])))


def test_slow_clock_against_frame_rate(tmp_path, three):
    eps = [dict(e) for e in three]
    eps[2]["timestamp"] = eps[2]["timestamp"] * 1.03
    assert "time.clock_rate" in _checks(audit(_write(tmp_path, eps)), 2)


def test_limit_names_match_safely():
    from rdq.limits import _per_channel

    names = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "gripper.pos"]
    got = _per_channel({"elbow_flex": {"max": 1}, "gripper": {"max": 100}, "shoulder_pan": {"max": 2},
                        "shoulder_lift": {"max": 3}}, names)
    assert list(got["max"]) == [2, 3, 1, 100]
    # one unknown name: only the matched joint gets its limit, nothing is placed by guesswork
    got = _per_channel({"elbow_flex": {"max": 1}, "zzz": {"max": 9}, "a": {"max": 5}, "b": {"max": 6}}, names)
    assert got["max"][2] == 1 and np.isnan(got["max"][[0, 1, 3]]).all()
