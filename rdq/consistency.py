"""Per-channel consistency checks: units, signs, offsets, limits, frozen sensors, jumps and copies.

Most of these compare one episode with the other episodes of the same dataset. A robot does not
change its units, its zero or its joint order between two takes, so an episode whose channel is
57 times larger than in every other episode, mirrored, shifted, frozen while the arm moves, or
jumping further in one frame than the robot ever moves, has a recording or conversion fault.
Where the action is an absolute position that the measured state follows, the two streams are
compared with each other as well, which also works when only some episodes are affected.

Every rule needs a clear margin over what the other episodes do, so ordinary variation between
takes (different tasks, a joint that is used more in one episode) stays quiet.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .checks import (
    CRITICAL,
    INFO,
    WARNING,
    Finding,
    Thresholds,
    _action_tracks_state,
    _eps,
    _lag_errors,
    _names_list,
    action_state_pairs,
)
from .dataset import Dataset

# Unit mix-ups that show up as a fixed scale factor between two streams of the same quantity.
UNIT_FACTORS = [
    ("degrees and radians are mixed", 180.0 / np.pi),
    ("revolutions and radians are mixed", 2 * np.pi),
    ("a 0-100 percent scale and a 0-1 scale are mixed", 100.0),
    ("milli-units and base units are mixed (mm and m, mNm and Nm, ms and s)", 1000.0),
    ("a factor of 10 (cm and mm, or a decimal shift)", 10.0),
]
MIN_EPISODES = 6


def _unit_reason(ratio: float, tol: float = 0.12) -> tuple[str, float] | None:
    r = ratio if ratio >= 1 else 1.0 / ratio
    for name, f in UNIT_FACTORS:
        if abs(r / f - 1) < tol:
            return name, f
    return None


def _label(ds: Dataset, key: str, d: int) -> str:
    names = _names_list(ds.features.get(key, {}))
    index = ds.channel_index.get(key)
    src = index[d] if index and d < len(index) else d
    if names and src < len(names):
        return str(names[src])
    return f"dim {src}"


def _is_gripper(label: str) -> bool:
    low = label.lower()
    return any(w in low for w in ("grip", "finger", "hand", "claw", "jaw"))


def _keys(ds: Dataset, th: Thresholds) -> list[str]:
    """State always; the action only when it is an absolute position (delta actions look like noise)."""
    keys = [k for k in (ds.state_key,) if k]
    if ds.action_key and (not ds.state_key or _action_tracks_state(ds, th)):
        keys.append(ds.action_key)
    return keys


def _episodes_with(ds: Dataset, key: str, min_len: int = 10) -> list:
    eps = [ep for ep in ds.episodes.values() if key in ep.features and ep.length >= min_len]
    if len({ep.features[key].shape[1] for ep in eps}) != 1:
        return []
    return eps


def _finite(x: np.ndarray) -> np.ndarray:
    return x[np.isfinite(x)]


def _run_lengths(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True."""
    if not len(mask):
        return []
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return [(int(s), int(e - s)) for s, e in zip(starts, ends)]


def _group(findings: dict, check: str, severity: str, message, details_key: str) -> list[Finding]:
    """One finding per check, listing every episode, with per-episode details."""
    out = []
    for (key, chk), per_ep in findings.items():
        if chk != check or not per_ep:
            continue
        eps = sorted(per_ep)
        out.append(Finding(check, severity, message(key, per_ep), episodes=eps,
                           details={"feature": key, details_key: {str(e): per_ep[e] for e in eps[:100]}}))
    return out


# --------------------------------------------------------------------------- #
# Action against state
# --------------------------------------------------------------------------- #


def _typical_lag(eps_pairs, lag_max: int) -> int:
    lags = []
    for A, S in eps_pairs[:40]:
        err, _ = _lag_errors(A, S, lag_max)
        if len(err) and np.isfinite(err).any():
            lags.append(int(np.argmin(err)) - lag_max)
    return int(round(float(np.median(lags)))) if lags else 0


def _align(A: np.ndarray, S: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """State at t against action at t-k (k > 0: the state follows the command k frames later)."""
    if k > 0:
        return A[:-k], S[k:]
    if k < 0:
        return A[-k:], S[:k]
    return A, S


def _fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float] | None:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10 or x.std() < 1e-9 or y.std() < 1e-9:
        return None
    g = float(np.cov(x, y, bias=True)[0, 1] / x.var())
    b = float(y.mean() - g * x.mean())
    r = float(np.corrcoef(x, y)[0, 1])
    return g, b, r


def check_action_state_relation(ds: Dataset, th: Thresholds) -> list[Finding]:
    """Absolute actions and the measured state are the same quantity in the same units.

    Per episode and joint, the state is fitted as gain * action + offset. Across episodes the gain
    and offset of a joint are the robot's calibration and stay put. An episode whose gain is about
    -1 (sign flipped), 57 or 100 (unit mixed), whose offset moved (zero shifted), whose joints
    follow the wrong action channel (swapped), or whose state is an exact copy of the action
    (measured movement copied from the commands) is reported.
    """
    a, s = ds.action_key, ds.state_key
    if not a or not s:
        return []
    pairs = action_state_pairs(ds)
    if pairs is None:
        return []
    ia, is_ = pairs
    eps = [ep for ep in ds.episodes.values() if a in ep.features and s in ep.features and ep.length >= 20]
    if len(eps) < MIN_EPISODES:
        return []
    out: list[Finding] = []
    data = {ep.index: (ep.features[a][:, ia].astype(float), ep.features[s][:, is_].astype(float)) for ep in eps}

    # --- the state is a copy of the action ---
    def copy_lag(A, S):
        for k in range(0, 4):
            x, y = _align(A, S, k)
            if len(x) < 10:
                continue
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.mean() < 0.9:
                continue
            span = np.ptp(np.where(ok, y, np.nan)[ok.all(1)], axis=0) if ok.all(1).any() else np.zeros(1)
            if not np.any(span > 1e-9):
                continue
            if np.max(np.abs(x[ok] - y[ok])) <= 1e-7 * max(1.0, float(np.nanmax(np.abs(y[ok])))):
                return k
        return None

    copies = {i: copy_lag(A, S) for i, (A, S) in data.items()}
    copied = [i for i, k in copies.items() if k is not None]
    if copied and len(copied) <= 0.5 * len(data):
        out.append(Finding(
            "sync.state_copies_action",
            CRITICAL,
            f"in {_eps(len(copied))} '{s}' is an exact copy of '{a}'"
            " (shifted by a frame or two at most), while in the other episodes the measured position differs from the"
            " command as a real robot's does: the movement was copied from the commands instead of being measured",
            episodes=sorted(copied),
            details={"lag_frames": {str(i): copies[i] for i in sorted(copied)[:100]}},
        ))
    elif copied and len(copied) == len(data):
        out.append(Finding(
            "sync.state_copies_action",
            WARNING,
            f"'{s}' is an exact copy of '{a}' in every episode: the state was not measured but copied from the "
            "commands (fine for some simulators, wrong for a real robot)",
            details={"lag_frames": sorted({k for k in copies.values()})},
        ))

    if not _action_tracks_state(ds, th):
        return out
    lag = _typical_lag(list(data.values()), th.lag_max)
    fits: dict[int, list] = {}
    for i, (A, S) in data.items():
        if copies.get(i) is not None:
            continue
        x, y = _align(A, S, lag)
        fits[i] = [_fit(x[:, c], y[:, c]) for c in range(x.shape[1])]
    if len(fits) < MIN_EPISODES:
        return out
    n_ch = len(ia)
    labels = [_label(ds, s, is_[c]) for c in range(n_ch)]
    spans = []
    for c in range(n_ch):
        vals = [np.nanpercentile(data[i][1][:, c], 95) - np.nanpercentile(data[i][1][:, c], 5) for i in fits
                if np.isfinite(data[i][1][:, c]).any()]
        spans.append(float(np.median(vals)) if vals else 0.0)

    found = {"sign": {}, "unit": {}, "offset": {}, "swap": {}}
    for c in range(n_ch):
        rows = {i: f[c] for i, f in fits.items() if f[c] is not None}
        if len(rows) < MIN_EPISODES:
            continue
        g = np.array([v[0] for v in rows.values()])
        b = np.array([v[1] for v in rows.values()])
        r = np.array([v[2] for v in rows.values()])
        # The joint must track its command cleanly in a typical episode.
        if np.median(r) < 0.9:
            continue
        gm = float(np.median(g))
        if abs(gm) < 1e-6 or np.median(np.abs(g / gm - 1)) > 0.1:
            continue
        b_mad = float(np.median(np.abs(b - np.median(b)))) + 1e-12
        bm = float(np.median(b))
        for i, (gi, bi, ri) in rows.items():
            ratio = gi / gm
            if ri < -0.8 and -1.5 < ratio < -0.67:
                found["sign"].setdefault(i, []).append(labels[c])
            elif ri > 0.8 and abs(np.log(abs(ratio))) > np.log(3):
                why = _unit_reason(ratio)
                found["unit"].setdefault(i, []).append(
                    {"channel": labels[c], "factor": round(float(ratio), 3), "reason": why[0] if why else "unknown scale"})
            elif ri > 0.8 and 0.8 < ratio < 1.25 and spans[c] > 0 and not _is_gripper(labels[c]):
                shift = bi - bm
                if abs(shift) > max(15 * b_mad, 0.2 * spans[c]) and b_mad < 0.05 * spans[c]:
                    found["offset"].setdefault(i, []).append({"channel": labels[c], "shift": round(float(shift), 4)})
    # A shift shared by several episodes is a recalibration between sessions, not a fault in one recording.
    by_ch: dict[str, list] = {}
    for i, lst in found["offset"].items():
        for d in lst:
            by_ch.setdefault(d["channel"], []).append((i, d["shift"]))
    for ch, items in by_ch.items():
        for i, sh in items:
            alike = [j for j, s2 in items if j != i and abs(s2 - sh) < 0.15 * abs(sh)]
            if len(alike) >= 2:
                found["offset"][i] = [d for d in found["offset"][i] if d["channel"] != ch]
    found["offset"] = {i: v for i, v in found["offset"].items() if v}
    # Swapped joints: two channels that each follow the other's command in this episode only.
    for i, f in fits.items():
        A, S = data[i]
        x, y = _align(A, S, lag)
        bad = [c for c in range(n_ch) if f[c] is not None and f[c][2] < 0.5]
        for p in range(len(bad)):
            for q in range(p + 1, len(bad)):
                c1, c2 = bad[p], bad[q]
                f12, f21 = _fit(x[:, c2], y[:, c1]), _fit(x[:, c1], y[:, c2])
                if f12 and f21 and f12[2] > 0.85 and f21[2] > 0.85:
                    found["swap"].setdefault(i, []).append(f"{labels[c1]} <-> {labels[c2]}")
    # An episode that is off on most joints at once is reported once, as a different setup.
    if found["sign"]:
        eps_ = sorted(found["sign"])
        out.append(Finding(
            "units.sign_flipped",
            CRITICAL,
            f"in {_eps(len(eps_))} a joint's measured position moves opposite to its command (sign flipped: the "
            f"state is the mirror image of the action), while in the other episodes they agree",
            episodes=eps_, details={"channels": {str(i): found["sign"][i] for i in eps_[:100]}},
        ))
    if found["unit"]:
        eps_ = sorted(found["unit"])
        reasons = sorted({d["reason"] for i in eps_ for d in found["unit"][i]})
        out.append(Finding(
            "units.action_state_scale",
            CRITICAL,
            f"in {_eps(len(eps_))} a joint's state and action differ by a fixed factor that the other episodes do "
            f"not have (wrong unit: {'; '.join(reasons)})",
            episodes=eps_, details={"channels": {str(i): found["unit"][i] for i in eps_[:100]}},
        ))
    if found["offset"]:
        eps_ = sorted(found["offset"])
        out.append(Finding(
            "units.zero_shifted",
            WARNING,
            f"in {_eps(len(eps_))} a joint's measured position is shifted by a constant against its command "
            "compared with the other episodes (zero offset moved: a calibration change or a shifted zero)",
            episodes=eps_, details={"channels": {str(i): found["offset"][i] for i in eps_[:100]}},
        ))
    if found["swap"]:
        eps_ = sorted(found["swap"])
        out.append(Finding(
            "units.channels_swapped",
            CRITICAL,
            f"in {_eps(len(eps_))} two joints are swapped: each follows the other joint's command, unlike in the "
            "other episodes (joint order changed between recordings)",
            episodes=eps_, details={"pairs": {str(i): found["swap"][i] for i in eps_[:100]}},
        ))
    return out


# --------------------------------------------------------------------------- #
# One episode against the others, channel by channel
# --------------------------------------------------------------------------- #


def _episode_stats(x: np.ndarray) -> dict:
    out = {}
    with np.errstate(all="ignore"):
        f = np.where(np.isfinite(x), x, np.nan)
        out["p1"], out["p5"], out["p50"], out["p95"], out["p99"] = np.nanpercentile(f, [1, 5, 50, 95, 99], axis=0)
        out["mag"] = np.nanpercentile(np.abs(f), 95, axis=0)
        d = np.abs(np.diff(f, axis=0))
        out["step"] = np.nanpercentile(d, 90, axis=0) if len(d) else np.full(x.shape[1], np.nan)
        out["pos_share"] = np.nanmean(f > 0, axis=0)
        out["neg_share"] = np.nanmean(f < 0, axis=0)
    return out


def check_channel_consistency(ds: Dataset, th: Thresholds) -> list[Finding]:
    """A channel whose scale, sign or range in one episode is unlike every other episode."""
    out: list[Finding] = []
    for key in _keys(ds, th):
        eps = _episodes_with(ds, key)
        if len(eps) < MIN_EPISODES:
            continue
        stats = {ep.index: _episode_stats(ep.features[key].astype(float)) for ep in eps}
        width = eps[0].features[key].shape[1]
        idx = list(stats)
        per_ep: dict[int, dict[int, dict]] = {}
        for c in range(width):
            label = _label(ds, key, c)
            col = {i: {k: float(v[c]) for k, v in stats[i].items()} for i in idx}
            if any(not np.isfinite(col[i]["p50"]) for i in idx):
                continue
            for i in idx:
                others = [col[j] for j in idx if j != i]
                me = col[i]
                o = {k: np.array([v[k] for v in others]) for k in me}
                span_o = np.median(o["p95"] - o["p5"])
                lo, hi = float(np.min(o["p1"])), float(np.max(o["p99"]))
                pooled = hi - lo
                if pooled <= 1e-9 or span_o <= 1e-9:
                    continue
                reason = None
                # Unit: magnitude and step size both scaled by the same factor, which the other episodes never show.
                med_mag, med_step = float(np.median(o["mag"])), float(np.median(o["step"]))
                if med_mag > 1e-9 and med_step > 1e-12 and np.isfinite(me["step"]) and me["step"] > 0:
                    rm, rs = me["mag"] / med_mag, me["step"] / med_step
                    stable = np.all((o["mag"] / med_mag > 1 / 2.5) & (o["mag"] / med_mag < 2.5))
                    # Only large factors: a joint can honestly move 5 or 10 times less in one take than in another.
                    why = _unit_reason(rm, tol=0.25)
                    why = why if why and why[1] >= 50 else None
                    big = abs(np.log(rm)) > np.log(30)
                    if stable and (why or big) and abs(np.log(rm)) > np.log(4) and abs(np.log(rm / rs)) < np.log(1.6):
                        reason = {"kind": "unit", "factor": round(float(rm), 3),
                                  "reason": why[0] if why else "a fixed scale factor"}
                # Sign: every other episode keeps this channel on one side of zero, far from it; this one mirrors it.
                if reason is None:
                    med_p50 = float(np.median(o["p50"]))
                    one_sided = (np.all(o["pos_share"] > 0.95) or np.all(o["neg_share"] > 0.95)) and \
                        abs(med_p50) > 0.5 * span_o
                    if one_sided and np.sign(me["p50"]) == -np.sign(med_p50) and \
                            0.5 < abs(me["p50"]) / abs(med_p50) < 2 and \
                            max(me["pos_share"], me["neg_share"]) > 0.95:
                        reason = {"kind": "sign", "median": round(me["p50"], 4), "others_median": round(med_p50, 4)}
                # Range: values well beyond everything the other episodes reach.
                if reason is None:
                    above, below = me["p99"] - hi, lo - me["p1"]
                    worst = max(above, below)
                    if worst > 0.45 * pooled:
                        span_me = me["p95"] - me["p5"]
                        shifted = 0.5 < span_me / span_o < 2 and abs(me["p50"] - np.median(o["p50"])) > 0.5 * pooled
                        reason = {"kind": "offset" if shifted else "range",
                                  "beyond": round(float(worst), 4), "others_range": [round(lo, 4), round(hi, 4)],
                                  "episode_range": [round(me["p1"], 4), round(me["p99"], 4)]}
                if reason:
                    reason["channel"] = label
                    per_ep.setdefault(i, {})[c] = reason
        if not per_ep:
            continue
        live = width
        groups: dict[str, dict] = {"robot": {}, "unit": {}, "sign": {}, "offset": {}, "range": {}}
        for i, chans in per_ep.items():
            if len(chans) >= max(3, 0.5 * live):
                groups["robot"][i] = sorted({r["channel"] for r in chans.values()})
                continue
            for r in chans.values():
                groups[r["kind"]].setdefault(i, []).append(r)
        msgs = {
            "robot": ("episodes.different_robot", WARNING,
                      lambda n: f"in {n} most of '{key}''s channels have a range, scale or sign unlike every other "
                                "episode: a recording from a different robot or setup mixed in"),
            "unit": ("units.scale_mismatch", CRITICAL,
                     lambda n: f"in {n} a channel of '{key}' is scaled by a fixed factor compared with every other "
                               "episode, values and speeds alike (wrong unit)"),
            "sign": ("units.sign_flipped", CRITICAL,
                     lambda n: f"in {n} a channel of '{key}' has the opposite sign to every other episode (mirrored "
                               "around zero: sign flipped)"),
            "offset": ("units.zero_shifted", WARNING,
                       lambda n: f"in {n} a channel of '{key}' is shifted far outside the range of every other "
                                 "episode while moving as usual (zero offset shifted)"),
            "range": ("values.out_of_range", WARNING,
                      lambda n: f"in {n} a channel of '{key}' goes far beyond the range every other episode stays "
                                "in (past the joint's or gripper's limit, or a wrong value)"),
        }
        for kind, per in groups.items():
            if not per or len(per) > max(3, 0.02 * len(eps)):
                continue
            check, sev, msg = msgs[kind]
            eps_ = sorted(per)
            out.append(Finding(check, sev, msg(_eps(len(eps_))), episodes=eps_,
                               details={"feature": key, "channels": {str(i): per[i] for i in eps_[:100]}}))
    return out


# --------------------------------------------------------------------------- #
# Jumps, angle wrap and speed
# --------------------------------------------------------------------------- #


def check_jumps(ds: Dataset, th: Thresholds) -> list[Finding]:
    """A channel that jumps in one frame much further than the robot ever moves, and stays there.

    All joints jumping at the same frame is a discontinuity: two recordings glued together, a
    stretch of rows missing, or rows out of order. A jump of 2*pi (or 360) in a channel that never
    wraps in the other episodes is an angle wrapped around. An episode whose ordinary speed is far
    above every other episode's is moving faster than the robot can.
    """
    out: list[Finding] = []
    for key in _keys(ds, th):
        eps = _episodes_with(ds, key, min_len=12)
        if len(eps) < MIN_EPISODES:
            continue
        width = eps[0].features[key].shape[1]
        X = {ep.index: ep.features[key].astype(float) for ep in eps}
        steps = {i: np.abs(np.diff(x, axis=0)) for i, x in X.items()}
        maxstep = {i: np.nanmax(np.where(np.isfinite(s), s, np.nan), axis=0) if len(s) else np.zeros(width)
                   for i, s in steps.items()}
        p99 = {i: np.nanpercentile(np.where(np.isfinite(s), s, np.nan), 99, axis=0) for i, s in steps.items()}
        p75 = {i: np.nanpercentile(np.where(np.isfinite(s), s, np.nan), 75, axis=0) for i, s in steps.items()}
        # Second differences: speeding a recording up by k multiplies steps by k but accelerations by k*k,
        # which separates a sped-up take from an honestly brisk one.
        acc = {i: np.nanpercentile(np.abs(np.diff(x, n=2, axis=0)), 95, axis=0) for i, x in X.items()}
        allx = np.concatenate(list(X.values()))
        spans = np.nanpercentile(allx, 99.5, axis=0) - np.nanpercentile(allx, 0.5, axis=0)
        jumps, glued, wraps, fast = {}, {}, {}, {}
        idx = list(X)
        for i in idx:
            others = [j for j in idx if j != i]
            ref_max = np.nanpercentile(np.stack([maxstep[j] for j in others]), 90, axis=0)
            ref_p75 = np.nanpercentile(np.stack([p75[j] for j in others]), 95, axis=0)
            ref_acc = np.nanpercentile(np.stack([acc[j] for j in others]), 95, axis=0)
            x, s = X[i], steps[i]
            hit_frames: dict[int, list[int]] = {}
            for c in range(width):
                if not np.isfinite(ref_max[c]) or spans[c] <= 1e-9:
                    continue
                col = s[:, c]
                cand = np.where(np.isfinite(col) & (col > np.maximum(2.5 * ref_max[c], 0.15 * spans[c])))[0]
                for t in cand:
                    # A real step happens in one frame: the frames around it move normally.
                    nb = [col[u] for u in (t - 1, t + 1) if 0 <= u < len(col) and np.isfinite(col[u])]
                    if any(v > 0.3 * col[t] for v in nb):
                        continue
                    before = x[max(0, t - 4): t + 1, c]
                    after = x[t + 1: t + 6, c]
                    if len(before) < 2 or len(after) < 2:
                        continue
                    if abs(np.nanmean(after) - np.nanmean(before)) < 0.5 * col[t]:
                        continue  # out and back: a glitch, reported by the spike check
                    stepv = col[t]
                    fullturn = 2 * np.pi if abs(stepv - 2 * np.pi) < 0.25 else (360.0 if abs(stepv - 360) < 15 else None)
                    if fullturn and abs(x[t, c]) > 0.42 * fullturn and abs(x[t + 1, c]) > 0.42 * fullturn and \
                            np.sign(x[t, c]) != np.sign(x[t + 1, c]):
                        continue  # an angle kept in (-pi, pi] crossing the boundary: wraps like this by design
                    is_wrap = (abs(stepv - 2 * np.pi) < 0.25 or abs(stepv - 360) < 15) and \
                        all(np.nanmax(maxstep[j][c]) < 0.5 * stepv for j in others)
                    if is_wrap:
                        wraps.setdefault(i, []).append({"channel": _label(ds, key, c), "frame": int(t + 1),
                                                        "jump": round(float(stepv), 3)})
                        continue
                    hit_frames.setdefault(int(t), []).append(c)
            moving = [c for c in range(width) if np.isfinite(ref_max[c]) and spans[c] > 1e-9]
            for t, chans in sorted(hit_frames.items()):
                if len(moving) >= 2 and len(chans) >= 2:
                    glued.setdefault(i, []).append({"frame": t + 1, "channels": len(chans)})
                else:
                    jumps.setdefault(i, []).append({"frame": t + 1, "channels": [_label(ds, key, c) for c in chans]})
            # Speed: typical fast motion (99th-percentile step) far above every other episode's.
            if len(eps) >= 8 and i not in glued and i not in jumps:
                live = (spans > 1e-9) & (ref_p75 > 1e-12) & (ref_acc > 1e-12)
                if live.sum() >= 2:
                    step_r = float(np.nanmedian(p75[i][live] / ref_p75[live]))
                    acc_r = float(np.nanmedian(acc[i][live] / ref_acc[live]))
                    if step_r > 1.4 and acc_r > 1.7:
                        fast[i] = {"step_ratio": round(step_r, 2), "acceleration_ratio": round(acc_r, 2)}
        # The same kind of jump in many episodes is how this dataset behaves (or a fault everywhere),
        # not a fault in particular recordings.
        limit_n = max(3, 0.02 * len(eps))
        for per in (glued, jumps, wraps, fast):
            if len(per) > limit_n:
                per.clear()
        if glued:
            e = sorted(glued)
            out.append(Finding(
                "episodes.discontinuity", CRITICAL,
                f"in {_eps(len(e))} several joints of '{key}' jump at the same frame, further than the robot ever moves "
                "in one frame, and stay there: two recordings glued together, a stretch of rows missing, or rows out of order",
                episodes=e, details={"feature": key, "where": {str(i): glued[i][:5] for i in e[:100]}}))
        if jumps:
            e = sorted(jumps)
            out.append(Finding(
                "episodes.jump", WARNING,
                f"in {_eps(len(e))} a channel of '{key}' jumps further in one frame than it ever moves in other "
                "episodes and stays there (a reset, a lost stretch of samples, or a wrong value)",
                episodes=e, details={"feature": key, "where": {str(i): jumps[i][:5] for i in e[:100]}}))
        if wraps:
            e = sorted(wraps)
            out.append(Finding(
                "units.angle_wrap", WARNING,
                f"in {_eps(len(e))} an angle in '{key}' wraps around (jumps by a full turn, 2*pi or 360) although it "
                "is continuous in every other episode",
                episodes=e, details={"feature": key, "where": {str(i): wraps[i][:5] for i in e[:100]}}))
        if fast:
            e = sorted(fast)
            out.append(Finding(
                "episodes.too_fast", WARNING,
                f"in {_eps(len(e))} '{key}' moves much faster than in any other episode (past the robot's usual speed "
                "limit, or frames missing so the motion looks sped up)",
                episodes=e, details={"feature": key, "speed": {str(i): fast[i] for i in e[:100]}}))
    return out


# --------------------------------------------------------------------------- #
# Frozen, zero and stuck-at-limit stretches
# --------------------------------------------------------------------------- #


def check_frozen_channels(ds: Dataset, th: Thresholds) -> list[Finding]:
    """A channel that repeats one exact value for a long stretch while the other joints move.

    Compared with the same channel in the other episodes, so a gripper that rests closed or an
    encoder that repeats when the arm is still sets its own baseline. A frozen value of exactly 0
    is a sensor reading zero or dropping out; a frozen value at the channel's extreme is a joint
    stuck at its limit.
    """
    out: list[Finding] = []
    for key in _keys(ds, th):
        eps = _episodes_with(ds, key, min_len=20)
        if len(eps) < MIN_EPISODES:
            continue
        width = eps[0].features[key].shape[1]
        X = {ep.index: ep.features[key].astype(float) for ep in eps}
        runs = {}   # episode -> per channel (longest run length, start, value)
        zeros = {}  # episode -> per channel count of exact zeros
        for i, x in X.items():
            same = np.diff(x, axis=0) == 0
            per = []
            for c in range(width):
                rl = _run_lengths(same[:, c])
                if rl:
                    s0, n0 = max(rl, key=lambda r: r[1])
                    per.append((n0 + 1, s0, float(x[s0, c])))
                else:
                    per.append((1, 0, float(x[0, c])))
            runs[i] = per
            zeros[i] = np.sum(x == 0, axis=0)
        frozen, zero, limit = {}, {}, {}
        idx = list(X)
        for i in idx:
            others = [j for j in idx if j != i]
            x = X[i]
            for c in range(width):
                n, start, value = runs[i][c]
                ref = max(runs[j][c][0] for j in others)
                zero_ref = max(int(zeros[j][c]) for j in others)
                # Exact-zero stretches in a channel that never reads exactly zero elsewhere (dropouts).
                zmask = x[:, c] == 0
                zrun = max((r[1] for r in _run_lengths(zmask)), default=0)
                vals = np.concatenate([_finite(X[j][:, c]) for j in others])
                if not len(vals):
                    continue
                far_from_zero = np.percentile(np.abs(vals), 5) > 0.05 * (np.percentile(vals, 99) - np.percentile(vals, 1) + 1e-12)
                if zrun >= 3 and zero_ref == 0 and far_from_zero:
                    zero.setdefault(i, []).append({"channel": _label(ds, key, c), "frames": int(zrun)})
                    continue
                if n < max(15, 2.5 * ref, 0.1 * len(x)):
                    continue
                # The other channels must keep moving during the stretch.
                seg = x[start: start + n]
                other = [d for d in range(width) if d != c]
                if not other:
                    continue
                moving = np.mean(np.any(np.diff(seg[:, other], axis=0) != 0, axis=1))
                if moving < 0.5:
                    continue
                hi, lo = np.percentile(vals, 99.5), np.percentile(vals, 0.5)
                rng = hi - lo
                info = {"channel": _label(ds, key, c), "frames": int(n), "from_frame": int(start), "value": round(value, 5)}
                if value == 0 and far_from_zero:
                    zero.setdefault(i, []).append(info)
                elif rng > 0 and (value >= hi - 0.02 * rng or value <= lo + 0.02 * rng) and \
                        (value >= np.nanmax(x[:, c]) or value <= np.nanmin(x[:, c])):
                    limit.setdefault(i, []).append(info)
                elif not _is_gripper(info["channel"]):  # grippers hold a value by design
                    frozen.setdefault(i, []).append(info)
        for per in (frozen, zero, limit):
            if len(per) > max(3, 0.02 * len(eps)):
                per.clear()  # common in this dataset: how the sensor behaves, not a fault in one recording
        for per, check, sev, text in (
            (frozen, "values.frozen_channel", WARNING,
             "a channel of '{key}' is stuck at one exact value for a long stretch while the other joints keep moving, "
             "unlike in the other episodes (a frozen sensor or a stale reading)"),
            (zero, "values.zero_dropout", WARNING,
             "a channel of '{key}' reads exactly 0 for a stretch although it never does in the other episodes "
             "(a dead sensor reading zero, or a dropout filled with zeros)"),
            (limit, "values.stuck_at_limit", WARNING,
             "a channel of '{key}' sits exactly at its extreme value for a long stretch while the other joints move "
             "(a joint stuck at its limit, or a clipped reading)"),
        ):
            if per:
                e = sorted(per)
                out.append(Finding(check, sev, f"in {_eps(len(e))} " + text.format(key=key), episodes=e,
                                   details={"feature": key, "channels": {str(i): per[i] for i in e[:100]}}))
    return out


# --------------------------------------------------------------------------- #
# Repeated samples and duplicated pieces
# --------------------------------------------------------------------------- #


def _row_hashes(x: np.ndarray) -> np.ndarray:
    r = np.ascontiguousarray(np.round(np.where(np.isfinite(x), x, 0.0), 7))
    return np.array([int.from_bytes(hashlib.blake2b(row.tobytes(), digest_size=8).digest(), "little") for row in r],
                    dtype=np.uint64)


def check_repeated_samples(ds: Dataset, th: Thresholds) -> list[Finding]:
    """Rows repeated inside an episode, or a stretch copied from elsewhere.

    A stretch of moving frames that appears twice (in the same episode or in another one) is a
    duplicated piece: real motion with sensor noise never repeats exactly. Single frames repeated
    in the middle of motion (every channel unchanged for one step while the arm moves) are
    duplicated samples, compared with how often that happens in the other episodes.
    """
    keys = [k for k in (ds.state_key, ds.action_key) if k]
    if not keys:
        return []
    eps = [ep for ep in ds.episodes.values() if all(k in ep.features for k in keys) and ep.length >= 20]
    if len(eps) < 2:
        return []
    if len({tuple(ep.features[k].shape[1] for k in keys) for ep in eps}) != 1:
        return []
    out: list[Finding] = []
    rows = {ep.index: np.concatenate([ep.features[k].astype(float) for k in keys], axis=1) for ep in eps}
    hashes = {i: _row_hashes(x) for i, x in rows.items()}
    whole = {}
    for i, h in hashes.items():
        whole.setdefault(hashlib.sha1(h.tobytes()).hexdigest(), []).append(i)
    whole_dupes = {i for v in whole.values() if len(v) > 1 for i in v}

    seen: dict[tuple, tuple[int, int]] = {}
    pieces: dict[int, list] = {}
    for i, h in hashes.items():
        if i in whole_dupes:
            continue  # exact copies of whole episodes are reported by episodes.duplicate
        k = int(max(8, min(20, len(h) // 20)))
        t = 0
        while t + k <= len(h):
            win = tuple(h[t: t + k].tolist())
            if len(set(win)) < 0.75 * k:
                t += 1
                continue
            prev = seen.get(win)
            if prev is not None and (prev[0] != i or t - prev[1] >= k):
                pieces.setdefault(i, []).append({"frame": t, "copy_of_episode": prev[0], "copy_of_frame": prev[1],
                                                 "frames": k})
                t += k
                continue
            seen.setdefault(win, (i, t))
            t += 1
    # Exclude deterministic sources: if most episodes share pieces, it is scripted replay, not a fault.
    if pieces and len(pieces) <= max(1, 0.3 * len(eps)):
        e = sorted(pieces)
        out.append(Finding(
            "episodes.repeated_frames", WARNING,
            f"in {_eps(len(e))} a stretch of moving frames repeats exactly another stretch (in the same or another "
            "episode): duplicated rows or a piece of a recording copied in; real motion never repeats exactly",
            episodes=e, details={"where": {str(i): pieces[i][:5] for i in e[:100]}}))

    # Duplicated single samples in the middle of motion.
    dup_rate = {}
    for i, x in rows.items():
        d = np.diff(x, axis=0)
        still = np.all(d == 0, axis=1)
        moving_before = np.r_[False, np.any(d[:-1] != 0, axis=1)]
        moving_after = np.r_[np.any(d[1:] != 0, axis=1), False]
        mid = still & moving_before & moving_after
        dup_rate[i] = (int(mid.sum()), len(x))
    flagged = {}
    for i, (n, L) in dup_rate.items():
        others = [dup_rate[j][0] / dup_rate[j][1] for j in dup_rate if j != i]
        if n >= 5 and n / L > 0.02 and n / L > 5 * max(max(others, default=0), 1e-4):
            flagged[i] = n
    if flagged and len(flagged) <= max(1, 0.3 * len(eps)):
        e = sorted(flagged)
        out.append(Finding(
            "episodes.repeated_samples", WARNING,
            f"in {_eps(len(e))} single frames are repeated in the middle of motion (every channel unchanged for one "
            "step while the robot moves): duplicated samples, unlike in the other episodes",
            episodes=e, details={"repeated_frames": {str(i): flagged[i] for i in e[:100]}}))
    return out


# --------------------------------------------------------------------------- #
# Clock rate and stored speeds
# --------------------------------------------------------------------------- #


def check_clock(ds: Dataset, th: Thresholds) -> list[Finding]:
    """An episode whose clock runs at another rate than every other episode's, and timestamps in the wrong unit."""
    out: list[Finding] = []
    dts = {}
    for ep in ds.episodes.values():
        if ep.timestamps is None or len(ep.timestamps) < 5:
            continue
        d = np.diff(ep.timestamps.astype(float))
        d = d[np.isfinite(d) & (d > 0)]
        if len(d) >= 4:
            dts[ep.index] = float(np.median(d))
    if ds.fps and dts:
        frame = 1.0 / ds.fps
        med = float(np.median(list(dts.values())))
        for unit, f in (("milliseconds", 1e3), ("microseconds", 1e6), ("nanoseconds", 1e9)):
            if abs(med / (frame * f) - 1) < 0.1:
                out.append(Finding(
                    "time.wrong_unit", CRITICAL,
                    f"timestamps are in {unit}, not seconds: frames are {med:g} apart where {ds.fps:g} fps means "
                    f"{frame:g} s (the clock unit is wrong)",
                    details={"median_interval": med, "expected_seconds": frame}))
                break
            ep_bad = [i for i, v in dts.items() if abs(v / (frame * f) - 1) < 0.1]
            if ep_bad and len(ep_bad) < len(dts):
                out.append(Finding(
                    "time.wrong_unit", CRITICAL,
                    f"in {_eps(len(ep_bad))} timestamps are in {unit}, not seconds (the clock unit is wrong), "
                    "unlike the other episodes", episodes=sorted(ep_bad)))
                break
    if len(dts) >= MIN_EPISODES:
        idx = list(dts)
        slow = {}
        for i in idx:
            others = np.array([dts[j] for j in idx if j != i])
            ref = float(np.median(others))
            mad = float(np.median(np.abs(others - ref)))
            dev = dts[i] / ref - 1
            if abs(dev) > max(0.01, 10 * mad / ref) and mad / ref < 0.003 and abs(dev) < 0.5:
                slow[i] = round(dev * 100, 2)
        if slow:
            e = sorted(slow)
            out.append(Finding(
                "time.clock_rate", WARNING,
                f"in {_eps(len(e))} the clock runs at a different rate from every other episode (frames are spaced "
                "differently by a few percent: a slow or fast clock, or a wrong frame rate)",
                episodes=e, details={"percent_off": {str(i): slow[i] for i in e[:100]}}))
    return out


def _velocity_pairs(ds: Dataset) -> list[tuple[str, list[int], str, list[int]]]:
    """(position key, columns, velocity key, columns) pairs found by feature or channel names."""
    pairs = []
    s = ds.state_key
    for key in ds.numeric_keys:
        low = key.lower()
        if "vel" in low and s and key != s:
            ws = {ep.features[s].shape[1] for ep in ds.episodes.values() if s in ep.features}
            wv = {ep.features[key].shape[1] for ep in ds.episodes.values() if key in ep.features}
            if len(ws) == 1 and ws == wv:
                w = ws.pop()
                pairs.append((s, list(range(w)), key, list(range(w))))
    if s and not pairs:
        names = _names_list(ds.features.get(s, {}))
        if names:
            names = [str(n).lower() for n in names]
            pos, vel = [], []
            for i, n in enumerate(names):
                for tag in ("vel", "velocity"):
                    if tag in n:
                        base = n.replace("velocity", "").replace("vel", "")
                        for j, m in enumerate(names):
                            if j != i and ("pos" in m or "angle" in m or "qpos" in m) and \
                                    m.replace("position", "").replace("pos", "").replace("angle", "") == base:
                                pos.append(j)
                                vel.append(i)
                        break
            if len(pos) >= 2:
                pairs.append((s, pos, s, vel))
    return pairs


def check_stored_velocity(ds: Dataset, th: Thresholds) -> list[Finding]:
    """Stored velocities should match how fast the stored positions change."""
    if not ds.fps:
        return []
    out: list[Finding] = []
    for pkey, pc, vkey, vc in _velocity_pairs(ds):
        eps = [ep for ep in ds.episodes.values() if pkey in ep.features and vkey in ep.features and ep.length >= 20]
        if len(eps) < 3:
            continue
        gains: dict[int, list] = {}
        for ep in eps:
            p = ep.features[pkey][:, pc].astype(float)
            v = ep.features[vkey][:, vc].astype(float)
            dp = np.gradient(p, axis=0) * ds.fps
            gains[ep.index] = [_fit(dp[:, c], v[:, c]) for c in range(len(pc))]
        names = [_label(ds, vkey, vc[c]) for c in range(len(vc))]
        bad_eps, dataset_bad = {}, []
        for c in range(len(pc)):
            rows = {i: g[c] for i, g in gains.items() if g[c] is not None}
            if len(rows) < 3:
                continue
            g = np.array([r[0] for r in rows.values()])
            r = np.array([r[2] for r in rows.values()])
            if np.median(r) < 0.7:
                continue  # noisy or filtered velocities: nothing to compare
            gm = float(np.median(g))
            why = _unit_reason(gm) if abs(np.log(abs(gm))) > np.log(3) else None
            if gm < 0 and abs(abs(gm) - 1) < 0.2:
                dataset_bad.append({"channel": names[c], "gain": round(gm, 3), "reason": "sign flipped"})
            elif abs(gm * ds.fps - 1) < 0.15:
                dataset_bad.append({"channel": names[c], "gain": round(gm, 4), "reason": "stored per frame, not per second"})
            elif why:
                dataset_bad.append({"channel": names[c], "gain": round(gm, 3), "reason": why[0]})
            if len(rows) >= MIN_EPISODES and abs(gm) > 1e-6:
                for i, (gi, _, ri) in rows.items():
                    ratio = gi / gm
                    if (ri < -0.6 and ratio < -0.5) or (ri > 0.6 and abs(np.log(abs(ratio))) > np.log(3)):
                        bad_eps.setdefault(i, []).append({"channel": names[c], "ratio": round(float(ratio), 3)})
        if dataset_bad:
            out.append(Finding(
                "values.velocity_mismatch", WARNING,
                f"the stored velocities in '{vkey}' do not match how fast the positions in '{pkey}' change "
                f"({'; '.join(sorted({d['reason'] for d in dataset_bad}))}): wrong stored speeds",
                details={"channels": dataset_bad}))
        if bad_eps:
            e = sorted(bad_eps)
            out.append(Finding(
                "values.velocity_mismatch", WARNING,
                f"in {_eps(len(e))} the stored velocities in '{vkey}' no longer match how fast the positions change, "
                "unlike in the other episodes (wrong stored speeds: scaled or sign flipped)",
                episodes=e, details={"channels": {str(i): bad_eps[i] for i in e[:100]}}))
    return out


CONSISTENCY_CHECKS = [
    check_action_state_relation,
    check_channel_consistency,
    check_jumps,
    check_frozen_channels,
    check_repeated_samples,
    check_clock,
    check_stored_velocity,
]
