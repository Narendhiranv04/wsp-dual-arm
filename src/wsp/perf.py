"""Computational-efficiency audit helpers (owner directive 2026-12-15).

- Opt-in profile counters and timers. They only observe and change no computation. They are on when WSP_PROFILE names
  a JSON path, or when `<WSP_WORK_ROOT>/runs/.profile_on` exists, in which case they write to `runs/profiles/`. With
  a `sync` function, timers synchronise the GPU at both ends, which measures time and changes no numbers.
- Atomic .npz writes: a temporary file, fsync, then rename. A kill mid-write never leaves a truncated cache.
- Content fingerprints for result caches: JSON inputs, exact array bytes and the source of the code that computes them.
- Adopted replay optimisations (`opt`): read at use time from a switch file, and only after `parity` showed bit-exact
  results on the production path (prefix KV cache sized to the split's working set; unique-sample output replay).
"""
import atexit
import hashlib
import inspect
import json
import os
import sys
import time
from collections import Counter

import numpy as np

STATS = Counter()
_ROOT = os.environ.get("WSP_WORK_ROOT", "")
_FLAG = os.path.join(_ROOT, "runs", ".profile_on") if _ROOT else ""
ON = bool(os.environ.get("WSP_PROFILE")) or bool(_FLAG and os.path.exists(_FLAG))
_T0 = time.time()
_OUT = os.environ.get("WSP_PROFILE") or (os.path.join(_ROOT, "runs", "profiles",
                                                      f"{time.strftime('%Y%m%dT%H%M%S')}_{os.getpid()}.json")
                                         if ON else "")


_OPT = os.path.join(_ROOT, "runs", ".replay_opt") if _ROOT else ""


def opt(key, default=None):
    """An adopted optimisation setting, read at each use from WSP_REPLAY_OPT (a JSON path, or "off") or
    `<WSP_WORK_ROOT>/runs/.replay_opt`. Without the file, the original code path runs. Recorded in the profile."""
    p = os.environ.get("WSP_REPLAY_OPT", _OPT)
    if not p or p == "off" or not os.path.exists(p):
        return default
    try:
        v = json.load(open(p)).get(key, default)
    except (OSError, ValueError):
        return default
    if ON and v is not None:
        STATS[f"opt_{key}"] = int(v) if isinstance(v, (bool, int)) else v
    return v


def add(**kw):
    if ON:
        STATS.update(kw)


def peak(key, value):
    if ON and value > STATS.get(key, 0):
        STATS[key] = value


class timer:
    """Accumulate wall time under `key` (seconds); `sync` (e.g. torch.cuda.synchronize) runs at both ends."""

    def __init__(self, key, sync=None):
        self.key, self.sync = key, sync

    def __enter__(self):
        if ON:
            if self.sync:
                self.sync()
            self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if ON:
            if self.sync:
                self.sync()
            STATS[self.key] += time.perf_counter() - self.t
        return False


def dump():
    """Write the counters so far (also called at checkpoints, since a SIGTERM skips atexit)."""
    if not (ON and _OUT and STATS):
        return
    out = {"argv": sys.argv, "pid": os.getpid(), "wall_s": round(time.time() - _T0, 1),
           **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in STATS.items()}}
    try:
        import resource
        out["host_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except (ImportError, OSError):
        pass
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            out["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            out["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    os.makedirs(os.path.dirname(os.path.abspath(_OUT)), exist_ok=True)
    with open(_OUT + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(_OUT + ".tmp", _OUT)


atexit.register(dump)


def savez_atomic(path, **arrays):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fingerprint(obj=None, arrays=(), funcs=()):
    """sha256 over canonical JSON of `obj`, the dtype, shape and bytes of each array, and the source of each function."""
    h = hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode())
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    for fn in funcs:
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()


def _clock(lines, pat):
    """(seconds since the first line, match) for lines carrying HH:MM:SS, unwrapping midnight."""
    import re
    out, day, last = [], 0, None
    for x in lines:
        m = re.search(pat, x)
        if not m:
            continue
        h, mi, s = map(int, m.group("t").split(":"))
        t = h * 3600 + mi * 60 + s
        if last is not None and t + day < last - 6 * 3600:
            day += 86400
        last = t + day
        out.append((last, m))
    return out


def infra_loss(log_text):
    """Wall time lost to watchdog events in one rt_watch log. Stall: its age plus the gap to the next server start.
    Crash: from the failed attempt's server start to the next server start (the whole failed attempt)."""
    ev = _clock(log_text.splitlines(), r"=== (?P<k>server up|watchdog: stalled (?P<a>\d+)s|watchdog: client crashed"
                                       r"|watchdog: policy-server capture failure)"
                                       r".*?(?P<t>\d\d:\d\d:\d\d)")
    lost, n_stall, n_crash, prev_up = 0.0, 0, 0, None
    for i, (t, m) in enumerate(ev):
        if m.group("k") == "server up":
            prev_up = t
            continue
        nxt = next((u for u, mm in ev[i + 1:] if mm.group("k") == "server up"), t)
        if m.group("a"):
            n_stall += 1
            lost += int(m.group("a")) + (nxt - t)
        else:
            n_crash += 1
            lost += nxt - (prev_up if prev_up is not None else t)
    return {"stalls": n_stall, "crashes": n_crash, "lost_s": round(lost, 1)}


def report(resources_csv, logs=(), profiles=()):
    """Measured summary: GPU utilisation and memory (overall and per co-running set of roles), host RAM floor, time
    lost to infrastructure events per log, and the profile counters (prefix KV hit rate etc.)."""
    import csv
    import glob
    rows = list(csv.DictReader(open(resources_csv)))
    groups = {}
    for r in rows:
        key = "+".join(sorted({a.split(":")[0] for a in r["apps"].split(";") if a})) or "idle"
        groups.setdefault(key, []).append(r)
    stat = lambda rs: {"samples": len(rs), "minutes": round(len(rs) * 0.5, 1),
                       "gpu_util_mean": round(float(np.mean([float(r["gpu_util"]) for r in rs])), 1),
                       "gpu_util_p90": round(float(np.percentile([float(r["gpu_util"]) for r in rs], 90)), 1),
                       "vram_peak_mib": max(int(r["gpu_mem_mib"]) for r in rs),
                       "host_avail_min_gb": min(float(r["mem_avail_gb"]) for r in rs)}
    out = {"window": [rows[0]["time"], rows[-1]["time"]] if rows else None, "overall": stat(rows) if rows else None,
           "by_running_roles": {k: stat(v) for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))}}
    loss = {os.path.basename(f): infra_loss(open(f, errors="replace").read()) for p in logs for f in glob.glob(p)}
    out["infrastructure_loss"] = {"total_lost_min": round(sum(v["lost_s"] for v in loss.values()) / 60, 1),
                                  "stalls": sum(v["stalls"] for v in loss.values()),
                                  "crashes": sum(v["crashes"] for v in loss.values()), "per_log": loss}
    prof = []
    for p in profiles:
        for f in sorted(glob.glob(p)):
            d = json.load(open(f))
            req = d.get("prefix_requested", 0)
            d["prefix_hit_rate"] = round(d.get("prefix_hits", 0) / req, 4) if req else None
            prof.append({"file": os.path.basename(f), **d})
    out["profiles"] = prof
    return out


def parity(task, arm, phases, work, units_from, ref_linear, picks, settings):
    """Numerical parity and speed of candidate replay optimisations on the production path: `_linear_compute` (as
    g4s2 fit / compose run it) for the unit edits at positions `picks`, with `settings` forced on, against a cached
    result of the original code. Adopt only if every compared array is bit-identical."""
    global ON
    import tempfile
    from . import admit as AD, g4s1 as G1, lab as LB
    fd, sp = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(settings, f)
    os.environ["WSP_REPLAY_OPT"], ON = sp, True
    AD.PROTO = units_from
    L = LB.Lab(work, protocol="G4S")
    for s in ("discovery", "calibration"):
        AD._pairs(L, task, s)
    AD._lock(L, task, arm, phases)
    mc, Ac = L._split("calibration")
    units = G1._units(L, task, arm, phases)
    z = np.load(ref_linear, allow_pickle=True)
    names = json.loads(str(z["names"]))
    sub = {names[j]: units[names[j]] for j in picks}
    pol = L._policy(task)[0]
    t0 = time.time()
    _, g, D, P, T, P0 = AD._linear_compute(L, pol, mc, Ac, arm, sub, 0.1)
    wall = time.time() - t0
    cmp = {"P0": (P0, z["P0"])}
    for c, j in enumerate(picks):
        cmp.update({f"g[{names[j]}]": (g[c], z["g"][j]), f"D[{names[j]}]": (D[:, c], z["D"][:, j]),
                    f"P[{names[j]}]": (P[:, c], z["P"][:, j]), f"T[{names[j]}]": (T[:, c], z["T"][:, j])})
    diff = {k: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))) for k, (a, b) in cmp.items()}
    exact = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in cmp.values())
    os.unlink(sp)
    return {"probe": "replay_opt_parity", "settings": settings, "reference": os.path.basename(ref_linear),
            "tensors": [names[j] for j in picks], "bit_identical": bool(exact), "max_abs_diff": diff,
            "wall_s": round(wall, 1), "calls": 2 + 4 * len(picks), "counters": dict(STATS)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["report", "parity"])
    ap.add_argument("--resources")
    ap.add_argument("--logs", nargs="*", default=[])
    ap.add_argument("--profiles", nargs="*", default=[])
    ap.add_argument("--task"), ap.add_argument("--arm"), ap.add_argument("--phases", type=int, nargs="+")
    ap.add_argument("--work"), ap.add_argument("--units-from", default="G4S"), ap.add_argument("--ref-linear")
    ap.add_argument("--picks", type=int, nargs="+", default=[0, 12])
    ap.add_argument("--settings", default='{"prefix_max_cached": 1600, "unique_outputs": true}')
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.what == "report":
        r = report(a.resources, a.logs, a.profiles)
    else:
        r = parity(a.task, a.arm, a.phases, a.work, a.units_from, a.ref_linear, a.picks, json.loads(a.settings))
    s = json.dumps(r, indent=1, default=str)
    if a.out:
        with open(a.out + ".tmp", "w") as f:
            f.write(s)
        os.replace(a.out + ".tmp", a.out)
    print(s)
