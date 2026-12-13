"""G4S.1 behavioural measures and verdict (synthetic records; no simulator)."""
import json

import numpy as np

from wsp import g4s1 as G, lab as LB


class StubL:
    _events = staticmethod(LB.Lab._events)


def _rec(partner_xyz, grasp_at=None, T=40):
    gt = []
    for t in range(T + 1):
        g = {"stage": 0, "success": False, "tcp_left": [0.0, 0.0, 0.0], "tcp_right": list(partner_xyz(t)),
             "grasp_left": False, "grasp_right": grasp_at is not None and t >= grasp_at}
        gt.append(g)
    return {"gt": gt, "exec": np.tile(np.arange(T, dtype=float)[:, None], (1, 14)) * 0 + np.arange(14),
            "layout": {"left": [0, 6, 6], "right": [7, 13, 13]}}


def test_dependence_stalled_vs_unaffected():
    ref = _rec(lambda t: (0.01 * t, 0, 0), grasp_at=25)
    stalled = _rec(lambda t: (0.0, 0, 0), grasp_at=35)
    m = G.measures(StubL(), stalled, ref, ref, "left", 0, 20)
    assert m["dependence"] == 1.0 and m["inheritance"] == 0.5 and m["t0_tcp_dev_m"] == 0.0
    assert G.measures(StubL(), ref, ref, ref, "left", 0, 20)["dependence"] == 0.0
    half = _rec(lambda t: (0.005 * t, 0, 0))
    assert abs(G.measures(StubL(), half, ref, ref, "left", 0, 20)["dependence"] - 0.5) < 1e-6
    still = _rec(lambda t: (0.0001 * t, 0, 0))
    assert G.measures(StubL(), still, still, still, "left", 0, 20)["dependence"] is None    # partner barely moves


def test_paired_and_verdict(tmp_path):
    a = [{"seed": s, "dependence": 0.6} for s in range(12)]
    b = [{"seed": s, "dependence": 0.3 + 0.01 * s} for s in range(12)]
    assert G.paired(a, b)["mean"] < -0.2 and G.paired(a, b)["ci95"][1] < 0
    dep = {"mean": 0.6, "ci95": [0.5, 0.7], "n_scenes": 12}
    row = {"dependence_change": G.paired(a, b), "normal_drift_rms": 0.03, "protected_ratio": 1.0}
    files = {"comp": {"probe": "competence", "rate": 0.9},
             "iso": {"probe": "phase_isolated_necessity", "isolated_ratio": 0.95, "shams": 19},
             "val": {"probe": "g4s1_validation", "surrogate_validated": True},
             "s1": {"probe": "g4s1_score", "heldout_seeds": [100], "baseline": {"dependence": dep},
                    "strength_sweep": {"1.0": row}},
             "s2": {"probe": "g4s1_score", "heldout_seeds": [120], "baseline": {"dependence": dep},
                    "strength_sweep": {"1.0": row}}}
    paths = []
    for k, d in files.items():
        (tmp_path / f"{k}.json").write_text(json.dumps(d))
        paths.append(str(tmp_path / f"{k}.json"))
    v = G.verdict(paths)
    assert v["admitted"] and v["selected_scale"] == "1.0"
    files["val"]["surrogate_validated"] = False
    (tmp_path / "val.json").write_text(json.dumps(files["val"]))
    assert not G.verdict(paths)["admitted"]                        # unvalidated surrogate admits nothing


def test_spearman():
    assert G._spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0 and G._spearman([1, 2, 3], [3, 2, 1]) == -1.0


def test_assess_measures_and_min_n():
    rows = lambda v: [{"seed": s, "dependence": v[0], "executed_wait": v[1]} for s in range(10)]
    cl = lambda w, n=10: {"executed_wait": {"mean": w, "ci95": [w - 0.01, w + 0.01], "n_scenes": n}}
    res = {}
    for k, (dep, ew, w, n) in {"original": (0.1, 0.6, 0.6, 10), "a": (0.2, 0.5, 0.5, 10), "b": (0.3, 0.3, 0.3, 10),
                               "c": (0.4, 0.1, 0.1, 2)}.items():
        res[k] = {"surrogate": {"dependence": {"mean": dep}, "executed_wait": {"mean": ew}}, "closed_loop": cl(w, n),
                  "per_scene_surrogate": rows((dep, ew)),
                  "per_scene_closed_loop": [{"seed": s, "executed_wait": w} for s in range(n)]}
    G.MEASURE = "dependence"
    assert G.assess(res)["spearman_surrogate_vs_closed_loop_wait"] == -1.0 and not G.assess(res)["surrogate_validated"]
    G.MEASURE = "executed_wait"
    r = G.assess(res, min_n=8, min_conditions=3)
    assert r["conditions_ranked"] == ["original", "a", "b"] and r["surrogate_validated"]
    assert not G.assess(res, min_n=8, min_conditions=4)["surrogate_validated"]   # fewer than 4 ranked conditions
    G.MEASURE = "dependence"
