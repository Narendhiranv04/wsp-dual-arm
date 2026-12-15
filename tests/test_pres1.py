"""PRES-1 trajectory analyses on synthetic episodes (14-dim commands, grippers at 6 and 13)."""
import json

import numpy as np

from wsp import pres1


def _ep(close=60, reopen=None, shift=0.0, n=120):
    x = np.zeros((n, 14))
    x[:, 6] = x[:, 13] = 1.0
    x[close:, 6] = x[close:, 13] = 0.0
    if reopen:
        x[reopen:, 13] = 1.0
    x[:, :6] += shift * np.arange(n)[:, None] / n
    return x


def _write(path, eps, full=True):
    with open(str(path) + ".partial", "w") as f:
        for s, x in eps.items():
            f.write(json.dumps({"seed": s, "key": "nom", "res": {"success": True, "exec": x.tolist(), "steps": len(x)}}) + "\n")
    with open(path, "w") as f:
        for s in eps:
            f.write(json.dumps({"seed": s, "nominal_success": True, "replicates": [[1, 1, None]]} if full else {"seed": s}) + "\n")


def test_events_find_late_grasp_reopen_and_early_divergence(tmp_path):
    _write(tmp_path / "o.jsonl", {s: _ep() for s in range(4)})
    _write(tmp_path / "o2.jsonl", {s: _ep() for s in range(4)})
    _write(tmp_path / "e.jsonl", {s: _ep(close=90, reopen=100, shift=3.0) for s in range(4)})
    r = pres1.events(str(tmp_path / "o.jsonl"), str(tmp_path / "o2.jsonl"), str(tmp_path / "e.jsonl"))
    assert r["scenes"] == 4 and r["left"]["close_step_median"] == {"orig": 60.0, "edit": 90.0}
    assert r["right"]["reopen_after_close"] == {"orig": 0, "edit": 4}
    fd = r["first_divergence_step"]
    assert fd["orig_vs_orig_never"] == 4 and fd["orig_vs_edit_median"] is not None and fd["orig_vs_edit_median"] < 60
