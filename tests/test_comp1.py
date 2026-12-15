import numpy as np
import pytest

from wsp import comp1


def _ev(drop):
    # giver (right) releases at t=12 before the receiver's (left) grasp at t=20 -> a drop; else after it
    return {"right": [(5, "grasp"), (12 if drop else 25, "release")], "left": [(20, "grasp")]}


def _rows(held, drop, sham=None, nominal=None):
    n = len(held)
    sham = [1] * n if sham is None else sham
    nominal = [1] * n if nominal is None else nominal
    return {str(s): {"t0": 10, "nominal": bool(nominal[s]),
                     "held": {"success": bool(held[s]), "events": _ev(drop[s])},
                     "sham": {"success": bool(sham[s]), "events": _ev(0)}} for s in range(n)}


def _res(**c):
    return {"conditions": {k: {"rows": v} for k, v in c.items()}}


def test_score_accepts_clean_saturating_composition():
    n = 40
    o = _rows([s % 2 for s in range(n)], [1 - s % 2 for s in range(n)])
    good = _rows([1] * n, [0] * n)
    r = comp1.score(_res(original=o, E05=good, E03=good, composed=good), "left")
    c = r["criteria"]["composed"]
    assert c["pass"] == {"C1": True, "C2": True, "C3": True} and c["accept"]
    assert r["rates"]["original"]["drop"] == 0.5 and r["rates"]["composed"]["drop"] == 0.0
    # saturation: composed change (+0.5) is below the sum of the single changes (+1.0)
    assert c["interaction"]["held"]["mean"] == pytest.approx(-0.5)


def test_score_rejects_preservation_loss_and_antagonism():
    n = 40
    o = _rows([s % 2 for s in range(n)], [0] * n)
    single = _rows([1] * n, [0] * n)
    bad = _rows([s % 2 for s in range(n)], [0] * n, sham=[0] * n)
    c = comp1.score(_res(original=o, E05=single, E03=single, composed=bad), "left")["criteria"]["composed"]
    assert not c["pass"]["C1"] and not c["pass"]["C2"] and not c["pass"]["C3"] and not c["accept"]


def test_build_refuses_overlapping_sources(monkeypatch):
    monkeypatch.setattr(comp1, "diffs", lambda o, s, k="act": {"enc.l0": np.ones(2)} if s == "a" else
                        {"enc.l0": np.ones(2), "enc.l1": np.ones(2)})
    with pytest.raises(SystemExit, match="not a disjoint composition"):
        comp1.build("orig", ["a", "b"], "out")


def test_merge_requires_identical_original(tmp_path):
    import json
    n = 4
    base = {"task": "t", "held_arm": "left", "stage": 2, "hold_s": 1.0, "split": "s", "seeds": list(range(n)), "backend": "cpu"}
    o = _rows([0, 1, 0, 1], [1, 0, 1, 0])
    a = {**base, "conditions": {"original": {"rows": o}, "E05": {"rows": _rows([1] * n, [0] * n)}}}
    b = {**base, "conditions": {"original": {"rows": o}, "composed": {"rows": _rows([1] * n, [0] * n)}}}
    fa, fb = tmp_path / "a.json", tmp_path / "b.json"
    fa.write_text(json.dumps(a)), fb.write_text(json.dumps(b))
    res, arm = comp1.merge([str(fa), str(fb)])
    assert res["original_reproduced"] and set(res["conditions"]) == {"original", "E05", "composed"}
    b["conditions"]["original"]["rows"]["0"]["nominal"] = False
    fb.write_text(json.dumps(b))
    with pytest.raises(SystemExit, match="not one deterministic backend"):
        comp1.merge([str(fa), str(fb)])
