"""Joint, speed and force limits supplied by the user, and the checks that use them.

A robot's joints have a range they cannot leave and a top speed; motors have a force they cannot
exceed. rdq cannot know these from the data alone, so they can be passed in with ``--limits FILE``
(JSON or YAML) or ``audit(..., limits=...)``. Any of these layouts works:

    # by joint name (names as in the dataset's feature names; matched without case)
    {"fps": 30,
     "joints": {"shoulder_pan": {"min": -1.9, "max": 1.9, "max_speed": 3.1}, ...},
     "efforts": {"shoulder_pan": {"max": 4.0}}}

    # as a list, in channel order (names optional)
    {"joints": [{"name": "shoulder_pan", "min": -1.9, "max": 1.9, "max_speed": 3.1}, ...]}

    # per feature, one number per channel
    {"observation.state": {"min": [...], "max": [...], "max_speed": [...]},
     "observation.effort": {"min": [...], "max": [...]}}

Speeds are in units per second of the position unit. ``fps``, if given, overrides the dataset's
frame rate for the speed and clock checks. Joint limits apply to the measured position
('observation.state'); effort limits to a feature named like effort/force/torque/current.

With limits, rdq reports a joint over or under its limit, a speed over the limit, a force over
its limit, a joint parked exactly at a limit while the others move, a joint that never moves at
all although its limits show a moving joint, and values that overshoot the limits by a unit
factor (degrees where the limits are radians).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .checks import CRITICAL, WARNING, Finding, Thresholds, _eps, _names_list
from .dataset import Dataset

EFFORT_WORDS = ("effort", "force", "torque", "current")


def load_limits(src) -> dict:
    """Read a limits file (JSON or YAML) or take a dict; returns the raw dict."""
    if src is None:
        return {}
    if isinstance(src, dict):
        return src
    p = Path(src)
    text = p.read_text()
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        return yaml.safe_load(text) or {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml

        return yaml.safe_load(text) or {}


def _channel_names(ds: Dataset, key: str) -> list[str]:
    names = _names_list(ds.features.get(key, {}))
    index = ds.channel_index.get(key)
    width = next((ep.features[key].shape[1] for ep in ds.episodes.values() if key in ep.features), 0)
    out = []
    for d in range(width):
        src = index[d] if index and d < len(index) else d
        out.append(str(names[src]) if names and src < len(names) else f"dim {src}")
    return out


def _norm(name: str) -> str:
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


_SUFFIXES = ("position", "positions", "pos", "angle", "joint", "rad", "deg", "state", "qpos", "value")


def _core(name: str) -> str:
    n = _norm(name)
    changed = True
    while changed:
        changed = False
        for suf in _SUFFIXES:
            if n.endswith(suf) and len(n) > len(suf) + 1:
                n, changed = n[: -len(suf)], True
            if n.startswith(suf) and len(n) > len(suf) + 1:
                n, changed = n[len(suf):], True
    return n


def _match_names(keys: list, names: list[str]) -> dict[int, int]:
    """Position in the limits list -> channel index, by name; one channel per limit at most."""
    out: dict[int, int] = {}
    used: set[int] = set()
    for how in (_norm, _core):
        table: dict[str, list[int]] = {}
        for i, nm in enumerate(names):
            table.setdefault(how(nm), []).append(i)
        for pos, k in enumerate(keys):
            if pos in out or isinstance(k, int):
                continue
            hits = [i for i in table.get(how(k), []) if i not in used]
            if len(hits) == 1:
                out[pos] = hits[0]
                used.add(hits[0])
    return out


def _per_channel(spec, names: list[str], fields=("min", "max", "max_speed")) -> dict[str, np.ndarray] | None:
    """Turn one limits spec into arrays aligned with the dataset's channels (NaN where unknown)."""
    n = len(names)
    if n == 0 or spec is None:
        return None
    out = {f: np.full(n, np.nan) for f in fields}
    if isinstance(spec, dict) and any(f in spec for f in fields) and \
            any(isinstance(spec.get(f), (list, tuple)) for f in fields):
        for f in fields:
            v = spec.get(f)
            if isinstance(v, (list, tuple)) and len(v) == n:
                out[f] = np.array([np.nan if x is None else float(x) for x in v])
        return out
    items = []
    if isinstance(spec, dict):
        items = [(k, v) for k, v in spec.items() if isinstance(v, dict)]
    elif isinstance(spec, list):
        items = [(v.get("name", i), v) for i, v in enumerate(spec) if isinstance(v, dict)]
    if not items:
        return None
    # Match joints by name first. Names are compared without case or punctuation, and with common suffixes
    # ("pos", "position", "joint", units) dropped, so "shoulder_pan" matches "shoulder_pan.pos". Order is used
    # only when no name matches at all and the counts agree; a partial match uses only the joints it found,
    # so limits are never put on the wrong joint.
    keys = [k for k, _ in items]
    assign = _match_names(keys, names)
    if not assign and len(items) == n:
        assign = {pos: pos for pos in range(n)}
    if not assign:
        return None
    for pos, (k, v) in enumerate(items):
        i = assign.get(pos)
        if i is None:
            continue
        for f in fields:
            alias = {"max_speed": ("max_speed", "max_velocity", "velocity", "speed"),
                     "min": ("min", "lower", "low"), "max": ("max", "upper", "high")}[f]
            for a in alias:
                if a in v and v[a] is not None:
                    out[f][i] = float(v[a])
                    break
    return out


def resolve(ds: Dataset) -> dict[str, dict[str, np.ndarray]]:
    """Limits per feature key, aligned with that feature's channels."""
    raw = ds.limits or {}
    res: dict[str, dict[str, np.ndarray]] = {}
    s = ds.state_key
    if s:
        names = _channel_names(ds, s)
        spec = raw.get(s) or raw.get("joints") or raw.get("observation.state")
        got = _per_channel(spec, names)
        if got:
            res[s] = got
    eff = [k for k in ds.numeric_keys if any(w in k.lower() for w in EFFORT_WORDS)]
    for k in eff:
        names = _channel_names(ds, k)
        spec = raw.get(k) or raw.get("efforts") or raw.get("forces") or raw.get("torques")
        got = _per_channel(spec, names, fields=("min", "max"))
        if got is None and isinstance(spec, (list, tuple)) and len(spec) == len(names) and \
                all(isinstance(x, (int, float)) for x in spec):
            got = {"min": -np.abs(np.array(spec, float)), "max": np.abs(np.array(spec, float))}
        if got:
            if np.all(np.isnan(got["min"])) and not np.all(np.isnan(got["max"])):
                got["min"] = -np.abs(got["max"])
            res[k] = got
    return res


def limits_fps(ds: Dataset) -> float | None:
    raw = ds.limits or {}
    v = raw.get("fps") or raw.get("frame_rate")
    return float(v) if v else ds.fps


def _is_gripper(name: str) -> bool:
    low = name.lower()
    return any(w in low for w in ("grip", "finger", "claw", "jaw"))


def _unit_hint(ratio: float) -> str | None:
    r = ratio if ratio >= 1 else 1 / ratio
    for name, f in (("degrees where the limits are in radians (or the other way round)", 180 / np.pi),
                    ("a 0-100 percent scale where the limits use 0-1 (or the other way round)", 100.0),
                    ("milli-units where the limits use base units (or the other way round)", 1000.0)):
        if abs(r / f - 1) < 0.2:
            return name
    return None


def check_limits(ds: Dataset, th: Thresholds) -> list[Finding]:
    lim = resolve(ds)
    if not lim:
        return []
    out: list[Finding] = []
    fps = limits_fps(ds)
    over, under, speed, force, parked, still, unit, robot = {}, {}, {}, {}, {}, {}, {}, {}
    for key, L in lim.items():
        names = _channel_names(ds, key)
        is_effort = key != ds.state_key
        lo, hi = L["min"], L["max"]
        rng = hi - lo
        for ep in ds.episodes.values():
            if key not in ep.features or ep.length < 2:
                continue
            x = ep.features[key].astype(float)
            n_ch = min(x.shape[1], len(lo))
            bad_ch = 0
            for c in range(n_ch):
                col = x[:, c]
                ok = np.isfinite(col)
                if not ok.any():
                    continue
                r = rng[c] if np.isfinite(rng[c]) and rng[c] > 0 else np.nan
                tol = 1e-6 * (r if np.isfinite(r) else 1.0) + 1e-9
                above = np.isfinite(hi[c]) & ok & (col > hi[c] + tol)
                below = np.isfinite(lo[c]) & ok & (col < lo[c] - tol)
                if above.any() or below.any():
                    bad_ch += 1
                    vmax, vmin = float(np.nanmax(col)), float(np.nanmin(col))
                    span = vmax - vmin
                    hint = _unit_hint(span / r) if np.isfinite(r) and span > 0 and not is_effort else None
                    info = {"channel": names[c], "frames": int(above.sum() + below.sum()),
                            "limits": [None if not np.isfinite(lo[c]) else round(float(lo[c]), 5),
                                       None if not np.isfinite(hi[c]) else round(float(hi[c]), 5)],
                            "range_seen": [round(vmin, 5), round(vmax, 5)]}
                    if hint:
                        info["looks_like"] = hint
                        unit.setdefault(ep.index, []).append(info)
                    elif is_effort:
                        force.setdefault(ep.index, []).append(info)
                    else:
                        if above.any():
                            info_a = dict(info, by=round(float(np.nanmax(col) - hi[c]), 5))
                            if np.isfinite(r):
                                info_a["by_share_of_range"] = round(float((np.nanmax(col) - hi[c]) / r), 4)
                            over.setdefault(ep.index, []).append(info_a)
                        if below.any():
                            info_b = dict(info, by=round(float(lo[c] - np.nanmin(col)), 5))
                            if np.isfinite(r):
                                info_b["by_share_of_range"] = round(float((lo[c] - np.nanmin(col)) / r), 4)
                            under.setdefault(ep.index, []).append(info_b)
                if is_effort:
                    continue
                # Speed over the limit (measured both ways: frame rate and timestamps; the lower counts).
                ms = L.get("max_speed", np.full(n_ch, np.nan))[c]
                if np.isfinite(ms) and ms > 0 and fps:
                    d = np.abs(np.diff(col))
                    v = d * fps
                    if ep.timestamps is not None and len(ep.timestamps) == len(col):
                        dt = np.diff(ep.timestamps.astype(float))
                        with np.errstate(all="ignore"):
                            vt = np.where(dt > 0, d / dt, np.inf)
                        v = np.minimum(v, vt)
                    fast = np.isfinite(v) & (v > ms * 1.01)
                    if fast.any():
                        speed.setdefault(ep.index, []).append(
                            {"channel": names[c], "frames": int(fast.sum()), "max_speed": round(float(ms), 5),
                             "fastest": round(float(np.nanmax(np.where(np.isfinite(v), v, np.nan))), 5),
                             "first_frame": int(np.argmax(fast) + 1)})
                # Parked exactly at a limit while the others move.
                if np.isfinite(r) and not _is_gripper(names[c]):
                    for lim_v in (hi[c], lo[c]):
                        if not np.isfinite(lim_v):
                            continue
                        at = ok & (np.abs(col - lim_v) <= 1e-6 * r + 1e-12)
                        if at.sum() >= 3:
                            parked.setdefault(ep.index, []).append(
                                {"channel": names[c], "frames": int(at.sum()), "limit": round(float(lim_v), 5)})
                            break
                # A joint that never moves although its limits show a moving joint.
                if np.isfinite(r) and r > 0 and ok.sum() >= 10 and not _is_gripper(names[c]) and \
                        np.nanmax(col) == np.nanmin(col) and x.shape[1] > 1 and col[ok][0] != 0:
                    others_move = np.any(np.diff(np.delete(x, c, axis=1), axis=0) != 0)
                    if others_move:
                        still.setdefault(ep.index, []).append({"channel": names[c], "value": round(float(col[ok][0]), 5)})
            if not is_effort and n_ch >= 3 and bad_ch >= max(3, 0.5 * n_ch):
                robot[ep.index] = bad_ch
    if robot:
        e = sorted(robot)
        out.append(Finding(
            "episodes.different_robot", WARNING,
            f"in {_eps(len(e))} most joints are outside the limits given for this robot: a recording from a different "
            "robot or setup", episodes=e, details={"channels_outside": {str(i): robot[i] for i in e}}))
        for d in (over, under):
            for i in e:
                d.pop(i, None)
    for per, check, sev, text in (
        (unit, "units.scale_vs_limits", CRITICAL,
         "a joint's values overshoot its limits by a fixed unit factor (wrong unit: {hint})"),
        (over, "values.over_limit", WARNING, "a joint goes over its upper limit"),
        (under, "values.under_limit", WARNING, "a joint goes under its lower limit"),
        (speed, "values.speed_over_limit", WARNING, "a joint moves faster than its speed limit"),
        (force, "values.force_over_limit", WARNING, "a motor force (effort) goes beyond its limit"),
        (parked, "values.stuck_at_limit", WARNING,
         "a joint sits exactly at its limit value (stuck at the limit, or a clipped reading)"),
        (still, "values.frozen_channel", WARNING,
         "a joint never moves at all (one constant value) although its limits show a joint that moves: a dead or "
         "frozen sensor"),
    ):
        if not per:
            continue
        e = sorted(per)
        hint = ""
        if check == "units.scale_vs_limits":
            hint = "; ".join(sorted({d["looks_like"] for i in e for d in per[i]}))
        out.append(Finding(check, sev, f"in {_eps(len(e))} " + text.format(hint=hint), episodes=e,
                           details={"channels": {str(i): per[i][:8] for i in e[:100]}}))
    return out
