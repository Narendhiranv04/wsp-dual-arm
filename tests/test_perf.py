"""Efficiency-audit mechanisms: compose resumes from per-tensor checkpoints and gives the uninterrupted result;
_linear reuses an identical sweep and recomputes on any input change; fingerprints and atomic writes."""
import json
import os

import numpy as np
import pytest

from wsp import admit as AD, perf as PF


class _L:
    kind = "pi05"

    def __init__(self, d):
        self.log_dir, self.target, self.pairs = str(d), None, {("t", "discovery"): 1, ("t", "calibration"): 1}
        meta = [{"seed": s, "phase": "approach", "lagging_arm": "left", "other_rows": [0, 1]} for s in (1, 2)]
        self.split = (meta, {"base_tok": np.arange(2), "cf_tok": np.arange(2)})

    def _split(self, sp):
        return self.split

    def _policy(self, task):
        return [None]

    def _offline(self, ed, sp):
        return {"scene_wait_original": {"mean": 0.3}, "scene_wait_gain": 0.0}


def _patch(monkeypatch, fail_at=None, calls=None):
    rng = np.random.default_rng(0)
    W = {t: rng.normal(size=(4, 6)) for t in ("a", "b", "c")}
    B = rng.normal(size=(6, 2))                      # protected and normal keys share a 2-d subspace
    keys = {t: [rng.normal(size=(6, 5)), B @ rng.normal(size=(2, 5)), B @ rng.normal(size=(2, 5))] for t in W}

    def keys_fn(L, pol, meta, A, arm, t):
        if calls is not None:
            calls.append(t)
        if t == fail_at:
            raise RuntimeError("simulated failure")
        return (*keys[t], [0, 1])
    monkeypatch.setattr(AD, "_keys", keys_fn)
    monkeypatch.setattr(AD.AL, "weight_of", lambda pol, t: (f"{t}.weight", W[t], slice(0, 4)))
    monkeypatch.setattr(AD, "_policy_id", lambda L, task: ["ckpt", []])
    monkeypatch.setattr(AD, "_linear", lambda L, pol, mc, Ac, arm, units, eps: (
        list(units), np.ones(len(units)), np.eye(4, len(units)), np.eye(4, len(units)), np.eye(4, len(units)),
        np.ones(4)))
    monkeypatch.setattr(AD, "_objective", lambda: "suppress")


def test_compose_resumes_from_per_tensor_checkpoints(tmp_path, monkeypatch):
    _patch(monkeypatch)
    ref = AD.compose(_L(tmp_path / "ref"), "t", "left", [2], tensors=["a", "b", "c"], scales=(1.0,))
    calls = []
    _patch(monkeypatch, fail_at="c", calls=calls)
    with pytest.raises(RuntimeError):
        AD.compose(_L(tmp_path / "run"), "t", "left", [2], tensors=["a", "b", "c"], scales=(1.0,))
    parts = sorted(os.listdir(next((tmp_path / "run").glob("*.parts"))))
    assert parts == ["a.npz", "b.npz"] and not list((tmp_path / "run").glob("*.npz"))   # no partial final cache
    calls.clear()
    _patch(monkeypatch, calls=calls)
    out = AD.compose(_L(tmp_path / "run"), "t", "left", [2], tensors=["a", "b", "c"], scales=(1.0,))
    assert calls == ["c", "c"]                       # only the unfinished tensor (calibration + held-out keys)
    assert out["linear_calibration"] == ref["linear_calibration"] and out["tensors"] == ref["tensors"]
    z1, z2 = (np.load(next(d.glob("*.npz")), allow_pickle=True) for d in (tmp_path / "ref", tmp_path / "run"))
    assert all(np.array_equal(z1[t], z2[t]) for t in ("a", "b", "c"))


def test_linear_cache_hits_only_on_identical_inputs(tmp_path, monkeypatch):
    n = []

    def compute(L, pol, mc, Ac, arm, units, eps=0.1):
        n.append(1)
        return list(units), np.array([0.5, -0.2]), np.ones((3, 2)), np.zeros((3, 2)), np.ones((3, 2)), np.ones(3)
    monkeypatch.setattr(AD, "_linear_compute", compute)
    monkeypatch.setattr(AD, "_policy_id", lambda L, task: ["ckpt", []])
    L = _L(tmp_path)
    L.target = {"task": "t", "phases": [2], "arm": "left"}
    mc, Ac = L.split
    units = {"a": ("a.weight", np.ones((2, 2))), "b": ("b.weight", np.zeros((2, 2)))}
    r1 = AD._linear(L, None, mc, Ac, "left", units, 0.1)
    r2 = AD._linear(L, None, mc, Ac, "left", units, 0.1)
    assert len(n) == 1 and r1[0] == r2[0] and all(np.array_equal(x, y) for x, y in zip(r1[1:], r2[1:]))
    AD._linear(L, None, mc, Ac, "left", {**units, "b": ("b.weight", np.full((2, 2), 1e-12))}, 0.1)
    AD._linear(L, None, mc, Ac, "left", units, 0.2)
    assert len(n) == 3                               # a changed unit edit or eps recomputes


def test_fingerprint_and_atomic_write(tmp_path):
    a = np.arange(6.0).reshape(2, 3)
    f = PF.fingerprint({"x": 1}, [a])
    assert f == PF.fingerprint({"x": 1}, [a.copy()]) and f != PF.fingerprint({"x": 1}, [a.T])
    assert f != PF.fingerprint({"x": 2}, [a]) and f != PF.fingerprint({"x": 1}, [a.astype(np.float32)])
    p = str(tmp_path / "c.npz")
    PF.savez_atomic(p, m=json.dumps({"k": 1}), w=a)
    assert np.array_equal(np.load(p)["w"], a) and not os.path.exists(p + ".tmp")


def test_infra_loss_counts_stalls_and_crashes():
    log = "\n".join(["=== server up 23:50:00", "step", "=== watchdog: stalled 400s, restart (attempt 1) 23:58:00",
                     "=== server up 23:59:00", "=== client exit 1 00:00:10",
                     "=== watchdog: client crashed rc=1, restart (attempt 2) 00:01:00", "=== server up 00:02:00"])
    r = PF.infra_loss(log)
    assert r["stalls"] == 1 and r["crashes"] == 1 and r["lost_s"] == 400 + 60 + 180   # crash: 23:59:00 -> 00:02:00
    cap = PF.infra_loss("\n".join(["=== server up 10:00:00", "=== client exit 1 10:00:40",
                                    "=== watchdog: policy-server capture failure at startup, restart (attempt 1) 10:00:41",
                                    "=== server up 10:02:10"]))
    assert cap["crashes"] == 1 and cap["lost_s"] == 130


def test_replay_opt_switch_file(tmp_path, monkeypatch):
    f = tmp_path / "opt.json"
    monkeypatch.setenv("WSP_REPLAY_OPT", str(f))
    assert PF.opt("unique_outputs") is None                       # no file: the original path
    f.write_text(json.dumps({"unique_outputs": True, "prefix_max_cached": 1600}))
    assert PF.opt("unique_outputs") is True and PF.opt("prefix_max_cached") == 1600
    monkeypatch.setenv("WSP_REPLAY_OPT", "off")
    assert PF.opt("prefix_max_cached", 7) == 7


def test_unique_outputs_replays_each_sample_once_and_is_identical(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from wsp import allocate as AL, contrast as C
    pol = SimpleNamespace(model=SimpleNamespace(paligemma_with_expert=1), named_parameters=lambda: [])
    seen = []

    def fake_replay(p, ids, pos):                                   # output depends only on the sample id
        ids = np.asarray(ids).ravel()
        seen.append(len(ids))
        return np.stack([np.full((3, 2), np.sin(i) * 1e-3 + i) for i in ids])
    monkeypatch.setattr(C, "replay", fake_replay)
    A = {"base_tok": np.array([5, 2, 5, 9, 2, 2, 7]), "pos": None}
    idx = [0, 1, 2, 3, 4, 5, 6]
    f = tmp_path / "opt.json"
    monkeypatch.setenv("WSP_REPLAY_OPT", str(f))
    ref = AL.outputs(pol, A, idx, "base")
    f.write_text(json.dumps({"unique_outputs": True}))
    out = AL.outputs(pol, A, idx, "base")
    assert np.array_equal(out, ref) and seen == [7, 4]
