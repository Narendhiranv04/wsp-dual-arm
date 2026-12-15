"""Computational-efficiency audit helpers (owner directive 2026-12-15).

- Opt-in profile counters and timers. They only observe and change no computation. They are on when WSP_PROFILE names
  a JSON path, or when `<WSP_WORK_ROOT>/runs/.profile_on` exists, in which case they write to `runs/profiles/`. With
  a `sync` function, timers synchronise the GPU at both ends, which measures time and changes no numbers.
- Atomic .npz writes: a temporary file, fsync, then rename. A kill mid-write never leaves a truncated cache.
- Content fingerprints for result caches: JSON inputs, exact array bytes and the source of the code that computes them.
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
    if not (ON and _OUT):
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
