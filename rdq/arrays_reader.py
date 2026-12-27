"""Read robot recordings stored as HDF5 or Zarr arrays, so the signal checks can run on them.

Layouts recognised:

- HDF5, one file per episode (ALOHA style): ``/observations/qpos`` (or another position array)
  and ``/action`` in each file.
- HDF5, many episodes in one file (robomimic style): ``/data/demo_0/obs/...`` and
  ``/data/demo_0/actions``; any group whose children are episode groups works the same way.
- Zarr ReplayBuffer (diffusion-policy style): ``data/<array>`` with all frames end to end and
  ``meta/episode_ends`` marking where each episode stops.

Frame rate and joint names are taken from ``fps`` / ``joint_names`` attributes where present
(file, group or array); timestamps from a ``timestamp``/``time`` array if there is one, else
from the frame rate. Only numeric arrays with one row per frame are read; images are skipped.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .dataset import Dataset, DatasetLoadError, Episode, MAX_SIGNAL_WIDTH

STATE_WORDS = ("qpos", "joint_pos", "joint_positions", "joint_states", "joint_state", "position", "positions",
               "robot_state", "proprio", "state", "joints", "qpos_obs", "eef_pos", "robot0_joint_pos")
ACTION_WORDS = ("action", "actions", "command", "commands", "cmd", "joint_command", "target")
TIME_WORDS = ("timestamp", "timestamps", "time", "times", "t")
SKIP_WORDS = ("image", "images", "rgb", "depth", "camera", "cam", "video", "pixels", "pointcloud", "pcd")


def _natural(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def is_array_store(path: str | Path) -> bool:
    p = Path(path)
    if p.is_file():
        return p.suffix.lower() in (".h5", ".hdf5", ".hdf", ".he5")
    if not p.is_dir() or (p / "meta" / "info.json").exists():
        return False
    if p.suffix.lower() == ".zarr" or (p / ".zgroup").exists() or (p / "zarr.json").exists():
        return True
    return any(f.suffix.lower() in (".h5", ".hdf5", ".hdf") for f in p.iterdir() if f.is_file()) or \
        any(f.suffix.lower() == ".zarr" for f in p.iterdir() if f.is_dir())


def _attr(objs, names) -> object | None:
    for o in objs:
        if o is None:
            continue
        attrs = getattr(o, "attrs", {})
        for n in names:
            if n in attrs:
                v = attrs[n]
                if isinstance(v, bytes):
                    v = v.decode()
                return v
    return None


def _names(v) -> list[str] | None:
    if v is None:
        return None
    if isinstance(v, str):
        import json

        try:
            v = json.loads(v)
        except Exception:  # noqa: BLE001
            return [s.strip() for s in v.split(",") if s.strip()]
    try:
        return [x.decode() if isinstance(x, bytes) else str(x) for x in list(v)]
    except TypeError:
        return None


def _leaf_name(path: str) -> str:
    return path.strip("/").split("/")[-1].lower()


def _pick(arrays: dict[str, np.ndarray], words, exclude=()) -> str | None:
    """The array whose name best matches one of the words (exact leaf name first, then substring)."""
    cands = [k for k in arrays if not any(w in k.lower() for w in SKIP_WORDS) and k not in exclude]
    for w in words:
        for k in cands:
            if _leaf_name(k) == w:
                return k
    for w in words:
        for k in cands:
            if w in _leaf_name(k):
                return k
    return None


def _as_signal(a: np.ndarray) -> np.ndarray | None:
    if a.dtype.kind not in "fiub" or a.ndim == 0:
        return None
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    elif a.ndim > 2:
        if int(np.prod(a.shape[1:])) > MAX_SIGNAL_WIDTH or sum(d > 1 for d in a.shape[1:]) >= 2:
            return None
        a = a.reshape(len(a), -1)
    if a.shape[1] > MAX_SIGNAL_WIDTH:
        return None
    return a


def _episode_from_arrays(index: int, arrays: dict[str, np.ndarray], fps: float | None, meta: dict,
                         warnings: list[str]) -> tuple[Episode | None, dict]:
    sig = {k: v for k, v in ((k, _as_signal(v)) for k, v in arrays.items()) if v is not None}
    tkey = _pick({k: v for k, v in sig.items() if v.shape[1] == 1}, TIME_WORDS)
    akey = _pick(sig, ACTION_WORDS, exclude={tkey} if tkey else ())
    skey = _pick(sig, STATE_WORDS, exclude={k for k in (tkey, akey) if k})
    if skey is None:
        warnings.append(f"episode {index}: no position/state array found among {sorted(sig)[:8]}")
        return None, {}
    state = sig[skey]
    T = len(state)
    feats = {"observation.state": state}
    if akey is not None and len(sig[akey]) == T:
        feats["action"] = sig[akey]
    elif akey is not None:
        warnings.append(f"episode {index}: '{akey}' has {len(sig[akey])} rows, the state has {T}; action not used")
    extra = {}
    for k, v in sig.items():
        if k in (skey, akey, tkey) or len(v) != T:
            continue
        leaf = _leaf_name(k)
        if "vel" in leaf:
            feats["observation.velocity"] = v
        elif any(w in leaf for w in ("effort", "torque", "force", "current")):
            feats.setdefault("observation.effort", v)
    if tkey is not None and len(sig[tkey]) == T:
        ts = sig[tkey][:, 0].astype(float)
        if np.isfinite(ts).all() and len(ts) and abs(ts[0]) > 1e6:  # absolute epoch time
            ts = ts - ts[0]
    elif fps:
        ts = np.arange(T) / fps
    else:
        ts = None
    used = {"state": skey, "action": akey, "time": tkey}
    extra.update(used)
    return Episode(index=index, length=T, timestamps=ts, frame_index=np.arange(T),
                   task_index=np.zeros(T, dtype=int), features=feats, meta={**meta, **extra}), used


def _h5_arrays(group, prefix="") -> dict[str, np.ndarray]:
    import h5py

    out = {}
    for name, item in group.items():
        path = f"{prefix}/{name}"
        if isinstance(item, h5py.Dataset):
            if item.ndim >= 1 and item.dtype.kind in "fiub" and item.shape[0] > 1:
                if item.ndim >= 3 and sum(d > 1 for d in item.shape[1:]) >= 2:
                    continue  # images
                out[path] = item[()]
        elif isinstance(item, h5py.Group) and not any(w == name.lower() for w in SKIP_WORDS):
            out.update(_h5_arrays(item, path))
    return out


def _h5_episode_groups(f):
    """Groups holding one episode each, if the file holds many."""
    import h5py

    for root in (f, f.get("data"), f.get("episodes"), f.get("demos")):
        if root is None or not isinstance(root, h5py.Group):
            continue
        kids = [k for k, v in root.items() if isinstance(v, h5py.Group)]
        eps = [k for k in kids if re.fullmatch(r"(demo|episode|ep|traj|trajectory|rollout)?_?\d+", k, re.I)]
        if len(eps) >= 1 and len(eps) >= 0.8 * len(kids):
            return root, sorted(eps, key=_natural)
    return None, []


def load_hdf5(path: str | Path) -> Dataset:
    try:
        import h5py
    except ImportError as exc:
        raise DatasetLoadError("reading HDF5 needs h5py: pip install h5py (or pip install 'rdq[arrays]')") from exc
    p = Path(path)
    files = [p] if p.is_file() else sorted((f for f in p.iterdir() if f.suffix.lower() in (".h5", ".hdf5", ".hdf")),
                                           key=lambda f: _natural(f.name))
    if not files:
        raise DatasetLoadError(f"no HDF5 files in {p}")
    episodes: dict[int, Episode] = {}
    warnings: list[str] = []
    fps_seen, names = [], {}
    for fpath in files:
        try:
            f = h5py.File(fpath, "r")
        except OSError as exc:
            warnings.append(f"{fpath.name}: cannot be opened ({exc}); truncated or not HDF5")
            episodes[len(episodes)] = Episode(index=len(episodes), length=0, timestamps=None, frame_index=None,
                                              task_index=None, features={}, meta={"file": fpath.name, "unreadable": True})
            continue
        with f:
            root, groups = _h5_episode_groups(f)
            if groups:
                for g in groups:
                    grp = root[g]
                    fps = _attr([grp, root, f], ("fps", "frame_rate", "control_freq", "hz", "frequency"))
                    arrays = _h5_arrays(grp)
                    ep, used = _episode_from_arrays(len(episodes), arrays, float(fps) if fps else None,
                                                    {"file": fpath.name, "group": g}, warnings)
                    if ep is not None:
                        episodes[ep.index] = ep
                        if fps:
                            fps_seen.append(float(fps))
                        sobj = grp.get(used["state"].lstrip("/"))
                        names.setdefault("observation.state", _names(_attr([sobj, grp, root, f], ("joint_names", "names"))))
                        u = _attr([sobj], ("units", "unit"))
                        if u is not None:
                            ep.meta["state_units"] = u if isinstance(u, str) else str(u)
            else:
                fps = _attr([f], ("fps", "frame_rate", "control_freq", "hz", "frequency"))
                arrays = _h5_arrays(f)
                ep, used = _episode_from_arrays(len(episodes), arrays, float(fps) if fps else None,
                                                {"file": fpath.name}, warnings)
                if ep is not None:
                    episodes[ep.index] = ep
                    if fps:
                        fps_seen.append(float(fps))
                    sobj = f.get(used["state"].lstrip("/")) if used.get("state") else None
                    names.setdefault("observation.state", _names(_attr([sobj, f], ("joint_names", "names"))))
                    if sobj is not None:
                        u = _attr([sobj], ("units", "unit"))
                        if u is not None:
                            ep.meta["state_units"] = u if isinstance(u, str) else str(u)
    return _finish(p, "hdf5", episodes, fps_seen, names, warnings)


def load_zarr(path: str | Path) -> Dataset:
    try:
        import zarr
    except ImportError as exc:
        raise DatasetLoadError("reading Zarr needs zarr: pip install 'zarr<3' (or pip install 'rdq[arrays]')") from exc
    p = Path(path)
    if p.is_dir() and not (p / ".zgroup").exists() and not (p / "zarr.json").exists():
        stores = sorted((d for d in p.iterdir() if d.suffix.lower() == ".zarr"), key=lambda d: _natural(d.name))
    else:
        stores = [p]
    episodes: dict[int, Episode] = {}
    warnings: list[str] = []
    fps_seen, names = [], {}
    for store in stores:
        root = zarr.open(str(store), mode="r")
        data = root["data"] if "data" in root else root
        arrays = {}
        for k in data.array_keys():
            a = data[k]
            if a.ndim >= 3 and sum(d > 1 for d in a.shape[1:]) >= 2:
                continue
            if a.dtype.kind in "fiub":
                arrays[f"/{k}"] = a[:]
        ends = None
        if "meta" in root and "episode_ends" in root["meta"]:
            ends = np.asarray(root["meta"]["episode_ends"][:], dtype=int)
        fps = _attr([root, data], ("fps", "frame_rate", "control_freq", "hz"))
        if fps:
            fps_seen.append(float(fps))
        state_name = _pick({k: v for k, v in arrays.items()}, STATE_WORDS)
        if state_name is not None:
            names.setdefault("observation.state", _names(_attr([data[state_name.strip("/")], root, data],
                                                              ("joint_names", "names"))))
        state_units = None
        if state_name is not None:
            u = _attr([data[state_name.strip("/")]], ("units", "unit"))
            state_units = u if isinstance(u, str) or u is None else str(u)
        n = max((len(v) for v in arrays.values()), default=0)
        bounds = [0] + (list(ends) if ends is not None and len(ends) else [n])
        if bounds[-1] != n:
            warnings.append(f"{store.name}: episode_ends stops at {bounds[-1]} but the arrays have {n} rows")
        for s0, s1 in zip(bounds[:-1], bounds[1:]):
            part = {k: v[s0:s1] for k, v in arrays.items() if len(v) == n}
            ep, _ = _episode_from_arrays(len(episodes), part, float(fps) if fps else None,
                                         {"file": store.name, "rows": [int(s0), int(s1)]}, warnings)
            if ep is not None:
                if state_units:
                    ep.meta["state_units"] = state_units
                episodes[ep.index] = ep
    return _finish(p, "zarr", episodes, fps_seen, names, warnings)


def _finish(p: Path, fmt: str, episodes: dict, fps_seen: list, names: dict, warnings: list) -> Dataset:
    readable = {i: e for i, e in episodes.items() if e.length > 0}
    if not readable:
        raise DatasetLoadError(f"no episode with a position/state array could be read from {p}: " + "; ".join(warnings[:5]))
    if fps_seen:
        fps = float(np.median(fps_seen))
    else:
        dts = [float(np.median(np.diff(e.timestamps))) for e in readable.values()
               if e.timestamps is not None and len(e.timestamps) > 2]
        dts = [d for d in dts if d > 0]
        fps = float(round(1.0 / np.median(dts), 3)) if dts else None
        for e in readable.values():
            if e.timestamps is None and fps:
                e.timestamps = np.arange(e.length) / fps
    keys = []
    for k in ("observation.state", "action", "observation.velocity", "observation.effort"):
        widths = {e.features[k].shape[1] for e in readable.values() if k in e.features}
        if widths:
            keys.append(k)
    features = {}
    for k in keys:
        widths = sorted({e.features[k].shape[1] for e in readable.values() if k in e.features})
        nm = names.get(k)
        if k == "action" and not nm and names.get("observation.state") and \
                widths == sorted({e.features["observation.state"].shape[1] for e in readable.values()}):
            nm = names["observation.state"]
        features[k] = {"dtype": "float64", "shape": [widths[-1]], "names": nm if nm and len(nm) == widths[-1] else None}
    unreadable = [e.meta.get("file") for e in episodes.values() if e.length == 0]
    if unreadable:
        warnings.append(f"{len(unreadable)} file(s) could not be read: {', '.join(map(str, unreadable[:5]))}")
    eps = {}
    for new, (old, e) in enumerate(sorted(readable.items())):
        e.index = new
        eps[new] = e
    info = {"codebase_version": fmt, "fps": fps, "robot_type": None, "total_episodes": len(eps),
            "total_frames": int(sum(e.length for e in eps.values())), "features": features,
            "source": {"format": fmt, "path": str(p)}}
    return Dataset(root=p if p.is_dir() else p.parent, info=info, version=fmt, fps=fps, features=features,
                   numeric_keys=keys, video_keys=[], tasks={0: "unknown"}, episodes_meta=None, episodes=eps,
                   stats=None, load_warnings=warnings, data_columns=keys, has_episode_stats=True)


def load_array_store(path: str | Path) -> Dataset:
    p = Path(path)
    if p.is_file() or (p.is_dir() and any(f.suffix.lower() in (".h5", ".hdf5", ".hdf") for f in p.iterdir())):
        return load_hdf5(p)
    return load_zarr(p)
