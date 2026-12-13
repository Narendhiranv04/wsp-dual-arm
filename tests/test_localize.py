"""Harness v7 localisation helpers (synthetic rows; no policy needed)."""
from wsp import lab as LB, localize as LZ, orchestrate as OR


def _row(t, op, g, drift=0.03, prot=1.0, lo=0.01):
    d = {"scene_wait_gain": {"mean": g, "ci95": [lo, g + 0.1]}, "normal_drift_rms": drift, "protected_ratio": prot}
    return {"tensor": t, "operator": op, "strength": 1.0, "k": 3, "discovery": d, "screen_pass": LZ._ok(d)}


def test_decompose_location_dominates():
    t1, t2 = LB.COMPAT[0], LB.COMPAT[1]
    rows = [_row(t1, "emmet", 0.30), _row(t1, "memit", 0.28), _row(t2, "emmet", 0.02), _row(t2, "memit", 0.01),
            _row(t2, "memit", 0.50, drift=0.2)]          # over the drift limit: ignored
    d = LZ.decompose(rows)
    assert d["eta2_location"] > 0.9 and d["eta2_operator"] < 0.05
    assert d["passes_by_tensor"][t1] == 2 and d["passes_by_tensor"][t2] == 0 and d["n_screen_pass"] == 2


def test_tensor_scores_and_pick_ignore_trivial_rows():
    t1, t2 = LB.COMPAT[0], LB.COMPAT[1]
    m = {"locations": [{"site": t1, "tokens": None, "selectivity": 0.2},
                       {"site": t2, "tokens": "state", "selectivity": 0.5},
                       {"site": t1, "tokens": None, "selectivity": 0.9, "note": LZ.TRIVIAL}],
         "editability": {t1: {"contrast_outside_normal_90": 0.4}}}
    sc = LZ.tensor_scores(m)
    assert sc[0][0] == t2 and sc[1][1] == 0.2
    p = LZ.pick(m, [_row(t2, "emmet", 0.05), _row(t2, "memit", 0.2), _row(t1, "emmet", 0.9)])
    assert p["tensor"] == t2 and p["selected"]["operator"] == "memit" and p["selection"] == "screen_pass"
    p = LZ.pick(m, [_row(t2, "emmet", 0.05), _row(t2, "memit", 0.09, drift=0.2), _row(t2, "alphaedit", 0.06)])
    assert p["selection"] == "largest_constrained_gain" and p["selected"]["operator"] == "alphaedit"
    assert LZ.best_pass([_row(t1, "emmet", 0.12), _row(t2, "memit", 0.3), _row(t2, "x", 0.5, drift=0.2)])["operator"] == "memit"


def test_role_tools_arms():
    assert "localize" not in OR.role_tools("programmer") and "patch" in OR.role_tools("programmer")
    assert "localize" in OR.role_tools("investigator", "map") and "localize" in OR.role_tools("programmer", "map")
    assert "localize" not in OR.role_tools("evaluator", "map")
    assert all("patch" not in OR.role_tools(r, "nopatch") for r in OR.ROLE_TOOLS)
    assert all(n in OR.SPECS for r in OR.ROLE_TOOLS for n in OR.role_tools(r, "map"))
