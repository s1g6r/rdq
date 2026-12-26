"""The per-channel consistency checks catch the fault they are built for and stay quiet on clean data."""

import numpy as np
import pytest

from rdq import synthetic as syn
from rdq.checks import run_checks
from rdq.dataset import load_dataset

BAD = ("critical", "warning")


def _load(tmp_path, eps):
    return load_dataset(syn.write_dataset(tmp_path / "ds", eps))


def _alarms(ds):
    return {(f.check, e) for f in run_checks(ds) if f.severity in BAD for e in (f.episodes or [None])}


@pytest.fixture
def clean():
    return syn.make_episodes(n_episodes=20, length=200, seed=3, lag=2)


def test_clean_is_quiet(tmp_path, clean):
    assert not _alarms(_load(tmp_path, clean))


def _with(clean, i, fn):
    eps = [dict(e) for e in clean]
    eps[i] = fn(dict(eps[i]))
    return eps


def _hits(tmp_path, eps, i):
    return {c for c, e in _alarms(_load(tmp_path, eps)) if e in (i, None)}


def test_degrees_in_one_episode(tmp_path, clean):
    def f(e):
        e["state"] = e["state"].copy()
        e["state"][:, 1] = e["state"][:, 1] * 180 / np.pi
        return e
    assert "units.action_state_scale" in _hits(tmp_path, _with(clean, 5, f), 5)


def test_sign_flip(tmp_path, clean):
    def f(e):
        e["state"] = e["state"].copy()
        e["state"][:, 2] *= -1
        return e
    assert "units.sign_flipped" in _hits(tmp_path, _with(clean, 7, f), 7)


def test_swapped_joints(tmp_path, clean):
    def f(e):
        e["state"] = e["state"][:, [1, 0, 2, 3, 4, 5]].copy()
        return e
    assert "units.channels_swapped" in _hits(tmp_path, _with(clean, 4, f), 4)


def test_state_copied_from_action(tmp_path, clean):
    def f(e):
        e["state"] = e["action"].copy()
        return e
    assert "sync.state_copies_action" in _hits(tmp_path, _with(clean, 9, f), 9)


def test_frozen_joint(tmp_path, clean):
    def f(e):
        e["state"] = e["state"].copy()
        n = len(e["state"])
        e["state"][n // 4: n // 2, 1] = e["state"][n // 4, 1]
        return e
    assert "values.frozen_channel" in _hits(tmp_path, _with(clean, 3, f), 3)


def test_zero_dropout(tmp_path, clean):
    def f(e):
        e["state"] = e["state"].copy()
        e["state"][:, 0] += 100  # keep this joint far from zero in every episode
        return e
    eps = [f(dict(e)) for e in clean]
    eps[6] = dict(eps[6])
    eps[6]["state"] = eps[6]["state"].copy()
    eps[6]["state"][50:80, 0] = 0.0
    assert {"values.zero_dropout", "values.frozen_channel"} & _hits(tmp_path, eps, 6)


def test_glued_recordings(tmp_path, clean):
    def f(e):
        other = clean[0]
        h = len(e["state"]) // 2
        m = len(other["state"]) // 2
        n = h + len(other["state"]) - m
        e["state"] = np.vstack([e["state"][:h], other["state"][m:]])
        e["action"] = np.vstack([e["action"][:h], other["action"][m:]])
        e["timestamp"] = np.arange(n) / 30
        return e
    assert "episodes.discontinuity" in _hits(tmp_path, _with(clean, 8, f), 8)


def test_repeated_chunk(tmp_path, clean):
    def f(e):
        idx = np.r_[0:120, 80:len(e["state"])]
        e["state"], e["action"] = e["state"][idx], e["action"][idx]
        e["timestamp"] = np.arange(len(idx)) / 30
        return e
    assert "episodes.repeated_frames" in _hits(tmp_path, _with(clean, 10, f), 10)


def test_clock_in_milliseconds(tmp_path, clean):
    def f(e):
        e["timestamp"] = e["timestamp"] * 1000
        return e
    assert "time.wrong_unit" in _hits(tmp_path, _with(clean, 2, f), 2)


def test_slow_clock(tmp_path, clean):
    def f(e):
        e["timestamp"] = e["timestamp"] * 1.03
        return e
    assert "time.clock_rate" in _hits(tmp_path, _with(clean, 11, f), 11)


def test_hdf5_and_zarr_are_read(tmp_path, clean):
    h5py = pytest.importorskip("h5py")
    zarr = pytest.importorskip("zarr")
    from rdq.report import audit

    d = tmp_path / "h5"
    d.mkdir()
    for i, e in enumerate(clean):
        with h5py.File(d / f"episode_{i}.hdf5", "w") as f:
            f.attrs["fps"] = 30
            f.create_dataset("observations/qpos", data=e["state"])
            f.create_dataset("action", data=e["action"] * (180 / np.pi if i == 5 else 1))
    res = audit(d)
    assert res["dataset"]["episodes"] == len(clean)
    assert any(f["check"] == "units.action_state_scale" and 5 in f["episodes"] for f in res["findings"])

    root = zarr.open(str(tmp_path / "rb.zarr"), mode="w")
    root.attrs["fps"] = 30
    root.create_dataset("data/state", data=np.concatenate([e["state"] for e in clean]))
    root.create_dataset("data/action", data=np.concatenate([e["action"] for e in clean]))
    root.create_dataset("meta/episode_ends", data=np.cumsum([len(e["state"]) for e in clean]))
    res = audit(tmp_path / "rb.zarr")
    assert res["dataset"]["episodes"] == len(clean)
    assert not [f for f in res["findings"] if f["severity"] in BAD]
