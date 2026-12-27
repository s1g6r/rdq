"""Checks that judge one recording on its own.

Many deliveries hold only a handful of recordings, or one. These checks need no other episode:
they compare a channel with the rest of the same recording (a joint that is noisy everywhere but
repeats one exact value for a stretch while the arm moves is frozen), with the other channels of
the same frame (every joint stepping at once, further than the recording ever moves in a frame,
is a discontinuity), and with the commands recorded next to it (a joint that moves opposite to its
command while every other joint follows its own has its sign flipped).
"""

from __future__ import annotations

import numpy as np

from .checks import CRITICAL, WARNING, Finding, Thresholds, _eps, _names_list, action_state_pairs
from .dataset import Dataset

UNITS = (("degrees and radians are mixed", 180 / np.pi), ("a 0-100 percent scale and a 0-1 scale are mixed", 100.0),
         ("milli-units and base units are mixed", 1000.0))


def _unit(ratio: float, tol: float = 0.15) -> str | None:
    if not np.isfinite(ratio) or ratio <= 0:
        return None
    r = ratio if ratio >= 1 else 1 / ratio
    for name, f in UNITS:
        if abs(r / f - 1) < tol:
            return name
    return None


def _names(ds: Dataset, key: str, width: int) -> list[str]:
    names = _names_list(ds.features.get(key, {}))
    index = ds.channel_index.get(key)
    out = []
    for d in range(width):
        src = index[d] if index and d < len(index) else d
        out.append(str(names[src]) if names and src < len(names) else f"dim {src}")
    return out


def _gripper(name: str) -> bool:
    low = name.lower()
    return any(w in low for w in ("grip", "finger", "claw", "jaw"))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if not len(mask):
        return []
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(int(a), int(b - a)) for a, b in zip(s, e)]


def _systematic(per: dict, n_eps: int) -> bool:
    """In a large dataset, a finding that hits many recordings is how the data behaves, not a fault."""
    return n_eps >= 8 and len(per) > max(3, 0.02 * n_eps)


def _emit(out, per, check, sev, text, key=None, n_eps=0):
    if per and _systematic(per, n_eps):
        return
    if per:
        e = sorted(per)
        det = {"channels": {str(i): per[i][:8] for i in e[:100]}}
        if key:
            det["feature"] = key
        out.append(Finding(check, sev, f"in {_eps(len(e))} " + text, episodes=e, details=det))


# --------------------------------------------------------------------------- #
# Frozen, zero and parked stretches inside one recording
# --------------------------------------------------------------------------- #


def check_frozen_within(ds: Dataset, th: Thresholds) -> list[Finding]:
    """A channel that is noisy or moving everywhere else in the recording but repeats one exact value for a
    stretch while the other joints move. Real sensors are never perfectly still while the robot moves; a
    frozen driver, a stale buffer or a dead sensor is. Encoders that repeat values whenever the arm is
    still set their own baseline (their repeats elsewhere in the recording), so they stay quiet."""
    key = ds.state_key
    if not key:
        return []
    out: list[Finding] = []
    frozen, zero, parked, allf = {}, {}, {}, {}
    for ep in ds.episodes.values():
        if key not in ep.features or ep.length < 24:
            continue
        x = ep.features[key].astype(float)
        T, W = x.shape
        names = _names(ds, key, W)
        same = np.diff(x, axis=0) == 0
        # Every channel frozen at once.
        rows = np.all(same, axis=1)
        rr = _runs(rows)
        if rr:
            s0, n0 = max(rr, key=lambda r: r[1])
            other = [n for s, n in rr if s != s0]
            outside = np.delete(rows, np.arange(s0, s0 + n0))
            if s0 > 0 and n0 + 1 >= max(8, 4 * (max(other, default=0) + 1)) and len(outside) and outside.mean() < 0.05 \
                    and n0 + 1 < 0.9 * T:
                allf[ep.index] = [{"frames": int(n0 + 1), "from_frame": int(s0), "until_end": bool(s0 + n0 >= T - 1)}]
                continue
        for c in range(W):
            col = x[:, c]
            if not np.isfinite(col).all() or np.ptp(col) == 0:
                continue
            rng = float(np.percentile(col, 99) - np.percentile(col, 1)) or float(np.ptp(col))
            # Exact zeros in a channel that otherwise stays away from zero.
            zr = _runs(col == 0)
            if zr:
                zs, zn = max(zr, key=lambda r: r[1])
                rest = np.delete(col, np.arange(zs, zs + zn))
                near = np.concatenate([col[max(0, zs - 3): zs], col[zs + zn: zs + zn + 3]])
                if zs > 0 and zn >= 3 and len(rest) >= 10 and not np.any(rest == 0) and \
                        np.percentile(np.abs(rest), 5) > 0.05 * rng and len(near) and np.min(np.abs(near)) > 0.2 * rng \
                        and not _gripper(names[c]):
                    zero.setdefault(ep.index, []).append({"channel": names[c], "frames": int(zn), "from_frame": int(zs),
                                                          "until_end": bool(zs + zn >= T)})
                    continue
            r = _runs(same[:, c])
            if not r:
                continue
            s0, n0 = max(r, key=lambda q: q[1])
            frames = n0 + 1
            other = max((n for s, n in r if s != s0), default=0) + 1
            outside = np.delete(same[:, c], np.arange(s0, s0 + n0))
            if s0 == 0 or len(outside) < 10 or outside.mean() >= 0.1 or frames < max(10, 6 * other) or frames >= 0.95 * T:
                continue
            seg = x[s0: s0 + frames]
            others = [d for d in range(W) if d != c]
            if not others:
                continue
            moving = np.mean(np.any(np.diff(seg[:, others], axis=0) != 0, axis=1))
            if moving < 0.5:
                continue
            value = float(col[s0])
            info = {"channel": names[c], "frames": int(frames), "from_frame": int(s0),
                    "until_end": bool(s0 + frames >= T), "value": round(value, 6)}
            rest = np.delete(col, np.arange(s0, s0 + frames))
            if value == 0 and len(rest) and np.percentile(np.abs(rest), 5) > 0.05 * rng:
                zero.setdefault(ep.index, []).append(info)
            elif len(rest) and (value >= rest.max() or value <= rest.min()) and not _gripper(names[c]):
                parked.setdefault(ep.index, []).append(info)
            elif not _gripper(names[c]):
                frozen.setdefault(ep.index, []).append(info)
    _emit(out, allf, "values.frozen_all", WARNING,
          f"every channel of '{key}' repeats exactly the same values for a stretch, although the sensors are noisy "
          "everywhere else in the recording: frozen readings (a stalled driver or a stale buffer), not a robot standing "
          "still", key, len(ds.episodes))
    _emit(out, frozen, "values.frozen_channel", WARNING,
          f"a joint in '{key}' repeats one exact value for a stretch while the other joints keep moving, although it "
          "changes every frame elsewhere in the recording: a frozen sensor or a stale reading", key, len(ds.episodes))
    _emit(out, zero, "values.zero_dropout", WARNING,
          f"a joint in '{key}' reads exactly 0 for a stretch although it stays away from zero everywhere else: a dead "
          "sensor reading zero, or a dropout filled with zeros", key, len(ds.episodes))
    _emit(out, parked, "values.stuck_at_limit", WARNING,
          f"a joint in '{key}' sits at one exact value, its extreme for the whole recording, while the other joints "
          "move: a joint stuck at its limit, or a clipped reading", key, len(ds.episodes))
    return out


# --------------------------------------------------------------------------- #
# Jumps and wraps inside one recording
# --------------------------------------------------------------------------- #


def check_jumps_within(ds: Dataset, th: Thresholds) -> list[Finding]:
    """A step much bigger than anything else the recording does in one frame, isolated (the frames around it
    move normally) and lasting (the channel does not come back, unlike a glitch). Several joints stepping at
    the same frame is a discontinuity: rows missing or out of order, or two recordings glued together. A step
    of a full turn (2*pi or 360) in an angle that otherwise stays within half a turn is a wrap."""
    key = ds.state_key
    if not key:
        return []
    out: list[Finding] = []
    glued, jump, wrap = {}, {}, {}
    for ep in ds.episodes.values():
        if key not in ep.features or ep.length < 24:
            continue
        x = ep.features[key].astype(float)
        T, W = x.shape
        names = _names(ds, key, W)
        d = np.abs(np.diff(x, axis=0))
        ms = None
        if getattr(ds, "limits", None) and ds.fps:
            from .limits import resolve

            got = resolve(ds).get(key)
            if got is not None and len(got.get("max_speed", [])) == W:
                ms = got["max_speed"]
        hits: dict[int, list[int]] = {}
        for c in range(W):
            col, dc = x[:, c], d[:, c]
            if not np.isfinite(dc).all() or _gripper(names[c]):
                continue
            ref = float(np.percentile(dc, 99))
            body = float(np.percentile(col, 98) - np.percentile(col, 2))
            if body <= 0:
                continue
            for t in np.where(dc > max(10 * ref, 0.25 * body, 1e-9))[0]:
                if ms is not None and np.isfinite(ms[c]):
                    if dc[t] * ds.fps <= ms[c] * 1.01:
                        continue  # no faster than the joint is allowed to move
                else:
                    rest = np.delete(dc, np.arange(max(0, t - 1), min(len(dc), t + 2)))
                    if len(rest) and dc[t] <= 3 * rest.max():
                        continue  # without limits: must dwarf every other step in the recording
                nb = [dc[u] for u in (t - 1, t + 1) if 0 <= u < len(dc)]
                if any(v > 0.3 * dc[t] for v in nb):
                    continue
                before, after = col[max(0, t - 4): t + 1], col[t + 1: t + 6]
                if len(before) < 2 or len(after) < 2 or abs(after.mean() - before.mean()) < 0.5 * dc[t]:
                    continue
                step = float(dc[t])
                full = 2 * np.pi if abs(step - 2 * np.pi) < 0.3 else (360.0 if abs(step - 360) < 15 else None)
                if full and abs(col[t]) > 0.42 * full and abs(col[t + 1]) > 0.42 * full and \
                        np.sign(col[t]) != np.sign(col[t + 1]):
                    continue  # an angle kept in (-pi, pi] crossing the boundary: wraps like this by design
                if full and body < 0.75 * step:
                    wrap.setdefault(ep.index, []).append({"channel": names[c], "frame": int(t + 1), "jump": round(step, 4)})
                    continue
                hits.setdefault(int(t), []).append(c)
        for t, chans in sorted(hits.items()):
            if len(chans) >= 2:
                glued.setdefault(ep.index, []).append({"frame": t + 1, "channels": [names[c] for c in chans]})
            else:
                jump.setdefault(ep.index, []).append({"frame": t + 1, "channels": [names[chans[0]]]})
    _emit(out, glued, "episodes.discontinuity", CRITICAL,
          f"several joints of '{key}' jump at the same frame, further than the recording ever moves in one frame, "
          "and stay there: rows missing or out of order, or two recordings glued together", key, len(ds.episodes))
    _emit(out, jump, "episodes.jump", WARNING,
          f"a joint of '{key}' jumps further in one frame than it ever moves elsewhere in the recording and stays "
          "there (a reset, lost samples, or a wrong value)", key, len(ds.episodes))
    _emit(out, wrap, "units.angle_wrap", WARNING,
          f"an angle in '{key}' jumps by a full turn (2*pi or 360) in one frame although it otherwise stays within "
          "half a turn: the angle wrapped around", key, len(ds.episodes))
    return out


# --------------------------------------------------------------------------- #
# Each joint against its own command, inside one recording
# --------------------------------------------------------------------------- #


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _gain(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.var(a[ok]) < 1e-18:
        return np.nan
    return float(np.cov(a[ok], b[ok], bias=True)[0, 1] / np.var(a[ok]))


def check_action_state_within(ds: Dataset, th: Thresholds) -> list[Finding]:
    """Where the commands are absolute positions, each joint follows its own command. Judged per recording
    against the other joints of the same recording: one joint that moves opposite to its command, follows
    another joint's command (from the start or from halfway), is scaled by a unit factor, sits a constant
    away from its command, or is an exact copy of its command, while the other joints track theirs
    normally."""
    a, s = ds.action_key, ds.state_key
    if not a or not s:
        return []
    pairs = action_state_pairs(ds)
    if pairs is None:
        return []
    ia, is_ = pairs
    out: list[Finding] = []
    sign, swap, half, unit, shift, copy_all, copy_one = {}, {}, {}, {}, {}, {}, {}
    names = _names(ds, s, max(is_) + 1 if is_ else 0)
    for ep in ds.episodes.values():
        if a not in ep.features or s not in ep.features or ep.length < 30:
            continue
        A = ep.features[a][:, ia].astype(float)
        S = ep.features[s][:, is_].astype(float)
        n = A.shape[1]
        moving = [c for c in range(n) if np.nanstd(S[:, c]) > 1e-9 and np.nanstd(A[:, c]) > 1e-9]
        if len(moving) < 2:
            continue
        # Exact copies (shifted by up to two frames).
        copied = []
        for c in moving:
            if len(np.unique(S[:, c][np.isfinite(S[:, c])])) <= 8:
                continue  # an on/off channel (gripper command echoed back) is a copy by design
            for k in range(0, 3):
                x, y = (A[:-k, c], S[k:, c]) if k else (A[:, c], S[:, c])
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.mean() > 0.95 and np.max(np.abs(x[ok] - y[ok])) <= 1e-7 * max(1.0, float(np.nanmax(np.abs(y)))):
                    copied.append((c, k))
                    break
        if copied and len(copied) == len(moving):
            copy_all[ep.index] = [{"lag_frames": sorted({k for _, k in copied})}]
            continue
        if copied and any(k == 0 for _, k in copied):
            copy_one[ep.index] = [{"channel": names[is_[c]], "lag_frames": k} for c, k in copied if k == 0]
        # Lag that aligns state with command best.
        best = (0, -np.inf)
        for k in range(0, 6):
            x, y = (A[:-k], S[k:]) if k else (A, S)
            r = np.nanmedian([_corr(x[:, c], y[:, c]) for c in moving])
            if np.isfinite(r) and r > best[1]:
                best = (k, r)
        k = best[0]
        X, Y = (A[:-k], S[k:]) if k else (A, S)
        r = {c: _corr(X[:, c], Y[:, c]) for c in moving}
        g = {c: _gain(X[:, c], Y[:, c]) for c in moving}
        tracking = [c for c in moving if r[c] > 0.9]
        if len(tracking) < max(2, 0.5 * len(moving)) - (1 if len(moving) <= 3 else 0):
            continue
        gref = float(np.median([g[c] for c in tracking])) if tracking else 1.0
        if not np.isfinite(gref) or abs(gref) < 1e-9:
            continue
        copied_ch = {c for c, _ in copied}
        for c in moving:
            if c in copied_ch or _gripper(names[is_[c]]):
                continue
            label = names[is_[c]]
            ratio = g[c] / gref if np.isfinite(g[c]) else np.nan
            span_c = float(np.nanpercentile(Y[:, c], 98) - np.nanpercentile(Y[:, c], 2))
            if r[c] < -0.9 and -1.25 < ratio < -0.8 and len(tracking) >= 2 and span_c > 0:
                # A flipped sign mirrors the value around zero: state = -command, with no constant left over
                # (a joint wired the other way round keeps a constant: state = c - command).
                icpt = float(np.nanmedian(Y[:, c] + X[:, c]))
                if abs(icpt) < 0.15 * span_c:
                    sign.setdefault(ep.index, []).append({"channel": label, "correlation": round(r[c], 3)})
                continue
            if r[c] > 0.9 and _unit(abs(ratio)):
                unit.setdefault(ep.index, []).append({"channel": label, "factor": round(float(ratio), 3),
                                                      "reason": _unit(abs(ratio))})
                continue
            if r[c] > 0.9 and 0.8 < ratio < 1.25:
                off = float(np.nanmedian(Y[:, c] - X[:, c]))
                span = float(np.nanpercentile(Y[:, c], 98) - np.nanpercentile(Y[:, c], 2))
                rel_others = [abs(float(np.nanmedian(Y[:, d] - X[:, d]))) /
                              max(float(np.nanpercentile(Y[:, d], 98) - np.nanpercentile(Y[:, d], 2)), 1e-12)
                              for d in tracking if d != c and not _gripper(names[is_[d]])]
                spans_o = [float(np.nanpercentile(Y[:, d], 98) - np.nanpercentile(Y[:, d], 2)) for d in tracking if d != c]
                if span > 0 and abs(off) > 0.25 * span and rel_others and np.median(rel_others) < 0.05 and \
                        spans_o and span > 0.05 * np.median(spans_o):
                    shift.setdefault(ep.index, []).append({"channel": label, "offset": round(off, 5)})
        # Swapped joints, from the start or from some frame on.
        low = [c for c in moving if r[c] < 0.5 and c not in copied_ch]
        for p in range(len(low)):
            for q in range(p + 1, len(low)):
                c1, c2 = low[p], low[q]
                if _corr(X[:, c2], Y[:, c1]) > 0.95 and _corr(X[:, c1], Y[:, c2]) > 0.95 and \
                        0.75 < _gain(X[:, c2], Y[:, c1]) / gref < 1.33 and 0.75 < _gain(X[:, c1], Y[:, c2]) / gref < 1.33:
                    sp1 = float(np.nanpercentile(Y[:, c1], 98) - np.nanpercentile(Y[:, c1], 2))
                    sp2 = float(np.nanpercentile(Y[:, c2], 98) - np.nanpercentile(Y[:, c2], 2))
                    if abs(np.nanmedian(Y[:, c1] - X[:, c2])) < 0.15 * sp1 and abs(np.nanmedian(Y[:, c2] - X[:, c1])) < 0.15 * sp2:
                        swap.setdefault(ep.index, []).append(f"{names[is_[c1]]} <-> {names[is_[c2]]}")
        if ep.index not in swap:
            m = len(X) // 2
            for c1 in moving:
                for c2 in moving:
                    if c2 <= c1 or c1 in copied_ch or c2 in copied_ch:
                        continue
                    first = _corr(X[:m, c1], Y[:m, c1]), _corr(X[:m, c2], Y[:m, c2])
                    second = _corr(X[m:, c2], Y[m:, c1]), _corr(X[m:, c1], Y[m:, c2])
                    own2 = _corr(X[m:, c1], Y[m:, c1]), _corr(X[m:, c2], Y[m:, c2])
                    if min(first) > 0.9 and min(second) > 0.9 and max(own2) < 0.6:
                        half.setdefault(ep.index, []).append(f"{names[is_[c1]]} <-> {names[is_[c2]]}")
    n_eps = sum(1 for ep in ds.episodes.values() if a in ep.features and s in ep.features and ep.length >= 30)
    if n_eps >= 2:
        chans = {}
        for i, lst in copy_one.items():
            for d in lst:
                chans.setdefault(d["channel"], set()).add(i)
        always = {ch for ch, eps_ in chans.items() if len(eps_) == n_eps}
        copy_one = {i: [d for d in lst if d["channel"] not in always] for i, lst in copy_one.items()}
        copy_one = {i: v for i, v in copy_one.items() if v}
    _emit(out, copy_all, "sync.state_copies_action", CRITICAL,
          f"'{s}' is an exact copy of '{a}' (shifted by a frame or two at most): the movement was copied from the "
          "commands instead of being measured; a real robot never follows its commands exactly")
    _emit(out, copy_one, "sync.joint_copies_action", CRITICAL,
          f"a joint in '{s}' is an exact copy of its command in '{a}' while the other joints differ from theirs as a "
          "real robot's do: that joint's movement was copied from the command instead of measured", n_eps=n_eps)
    _emit(out, sign, "units.sign_flipped", CRITICAL,
          f"a joint in '{s}' moves opposite to its command while every other joint follows its own: the sign is "
          "turned around (mirrored joint)", n_eps=n_eps)
    _emit(out, swap, "units.channels_swapped", CRITICAL,
          f"two joints in '{s}' are swapped: each follows the other's command (joint order mixed up)", n_eps=n_eps)
    _emit(out, half, "units.channels_swapped", CRITICAL,
          f"two joints in '{s}' are swapped from partway through the recording on: each follows the other's command "
          "after that point (joint order changed mid-recording)", n_eps=n_eps)
    _emit(out, unit, "units.action_state_scale", CRITICAL,
          f"a joint in '{s}' is scaled against its command by a fixed unit factor while the other joints match theirs "
          "(wrong unit)", n_eps=n_eps)
    _emit(out, shift, "units.zero_shifted", WARNING,
          f"a joint in '{s}' sits a constant away from its command while the other joints match theirs: its zero is "
          "shifted (a calibration offset)", n_eps=n_eps)
    return out


# --------------------------------------------------------------------------- #
# A few recordings against each other: units
# --------------------------------------------------------------------------- #


def check_units_few(ds: Dataset, th: Thresholds) -> list[Finding]:
    """With two to five recordings, one whose channel is about 57, 100 or 1000 times the others' in values and
    speeds alike is in another unit. (Six or more recordings are judged by the consistency checks.)"""
    key = ds.state_key
    if not key:
        return []
    eps = [ep for ep in ds.episodes.values() if key in ep.features and ep.length >= 10]
    if not 2 <= len(eps) <= 5 or len({ep.features[key].shape[1] for ep in eps}) != 1:
        return []
    W = eps[0].features[key].shape[1]
    names = _names(ds, key, W)
    mag = {ep.index: np.nanpercentile(np.abs(ep.features[key].astype(float)), 95, axis=0) for ep in eps}
    stp = {ep.index: np.nanpercentile(np.abs(np.diff(ep.features[key].astype(float), axis=0)), 90, axis=0) for ep in eps}
    found = {}
    for ep in eps:
        i = ep.index
        others = [e.index for e in eps if e.index != i]
        for c in range(W):
            mo = np.median([mag[j][c] for j in others])
            so = np.median([stp[j][c] for j in others])
            if mo <= 1e-9 or so <= 1e-12 or stp[i][c] <= 0:
                continue
            rm, rs = mag[i][c] / mo, stp[i][c] / so
            if rm > 1 and _unit(rm, 0.2) and abs(np.log(rm / rs)) < np.log(1.6):
                found.setdefault(i, []).append({"channel": names[c], "factor": round(float(rm), 2), "reason": _unit(rm, 0.2)})
    out: list[Finding] = []
    _emit(out, found, "units.scale_mismatch", CRITICAL,
          f"a channel of '{key}' is about 57, 100 or 1000 times larger than in the other recordings, in values and "
          "speeds alike: this recording uses another unit (for example degrees where the others use radians)", key)
    return out


# --------------------------------------------------------------------------- #
# Declared units and the frame rate
# --------------------------------------------------------------------------- #


def _declared_unit(ds: Dataset) -> str | None:
    raw = ds.limits or {}
    cands = [raw.get("units"), raw.get("unit"), (ds.features.get(ds.state_key or "", {}) or {}).get("units"),
             (ds.features.get(ds.state_key or "", {}) or {}).get("unit")]
    cands += [ep.meta.get("state_units") for ep in list(ds.episodes.values())[:5] if getattr(ep, "meta", None)]
    for u in cands:
        if isinstance(u, (list, tuple)) and u:
            u = u[0]
        if isinstance(u, str) and u.strip():
            low = u.lower()
            if low.startswith("deg"):
                return "deg"
            if low.startswith("rad"):
                return "rad"
    return None


def check_declared_units(ds: Dataset, th: Thresholds) -> list[Finding]:
    """Positions declared in degrees that never leave +-pi, or declared in radians that run to hundreds."""
    key, unit = ds.state_key, _declared_unit(ds)
    if not key or not unit:
        return []
    allx = [ep.features[key].astype(float) for ep in ds.episodes.values() if key in ep.features]
    if not allx:
        return []
    x = np.concatenate(allx)
    W = x.shape[1]
    names = _names(ds, key, W)
    joints = [c for c in range(W) if not _gripper(names[c]) and np.isfinite(x[:, c]).any() and np.nanstd(x[:, c]) > 0]
    if len(joints) < 2:
        return []
    absmax = np.array([np.nanmax(np.abs(x[:, c])) for c in joints])
    spans = np.array([np.nanpercentile(x[:, c], 99) - np.nanpercentile(x[:, c], 1) for c in joints])
    if unit == "deg" and np.all(absmax < 3.3) and np.median(spans) > 0.05:
        return [Finding("units.declared_unit", CRITICAL,
                        f"'{key}' is declared in degrees, but no joint ever leaves +-3.3 while they move: the values are "
                        "in radians (wrong unit)", details={"largest_abs": float(absmax.max())})]
    if unit == "rad" and np.median(absmax) > 2 * np.pi * 1.5:
        return [Finding("units.declared_unit", CRITICAL,
                        f"'{key}' is declared in radians, but the joints run to {float(np.median(absmax)):.0f} (more than "
                        "a full turn many times over): the values are in degrees (wrong unit)",
                        details={"median_largest_abs": float(np.median(absmax))})]
    return []


def check_frame_rate(ds: Dataset, th: Thresholds) -> list[Finding]:
    """Frames spaced a few percent away from what the frame rate says: a slow clock, or a frame rate that is a
    little off. (Larger differences are reported by time.fps_mismatch.) Judged on the median spacing, so a
    clock that wobbles around the right rate stays quiet."""
    raw = ds.limits or {}
    fps = float(raw.get("fps") or raw.get("frame_rate") or ds.fps or 0)
    if not fps:
        return []
    off = {}
    for ep in ds.episodes.values():
        if ep.timestamps is None or len(ep.timestamps) < 10:
            continue
        dt = np.diff(ep.timestamps.astype(float))
        dt = dt[np.isfinite(dt) & (dt > 0)]
        if len(dt) < 8:
            continue
        dev = float(np.median(dt) * fps - 1)
        span_dev = float((ep.timestamps[-1] - ep.timestamps[0]) / max(len(ep.timestamps) - 1, 1) * fps - 1)
        if 0.015 < abs(dev) < th.fps_tolerance or 0.015 < abs(span_dev) < th.fps_tolerance:
            off[ep.index] = round(100 * (dev if abs(dev) > 0.015 else span_dev), 2)
    if not off:
        return []
    e = sorted(off)
    return [Finding("time.clock_rate", WARNING,
                    f"in {_eps(len(e))} frames are spaced a few percent away from what {fps:g} fps means: the clock runs "
                    "slow or fast, or the frame rate is a little off", episodes=e,
                    details={"percent_off": {str(i): off[i] for i in e[:100]}})]


SINGLE_CHECKS = [
    check_frozen_within,
    check_jumps_within,
    check_action_state_within,
    check_units_few,
    check_declared_units,
    check_frame_rate,
]
