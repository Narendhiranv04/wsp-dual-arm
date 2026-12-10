"""Lab target-lock feasibility (no simulator: pairs are preloaded)."""
from wsp import lab as LB


def test_lock_refused_without_target_pairs(tmp_path):
    L = LB.Lab(str(tmp_path))
    meta = [{"lagging_arm": a, "stage": s} for a in ("left", "right") for s in (0, 2) for _ in range(10)]
    for split in ("discovery", "calibration", "validation"):
        L.pairs[("carry_pot", split)] = (meta, None)
    r = L.declare_target("carry_pot", [1], "C3", "strengthen", "left")
    assert "error" in r and L.target is None and r["pair_counts"]["discovery"]["target"] == 0
    r = L.declare_target("carry_pot", [2], "C3", "strengthen", "left")
    assert r["locked"]["phases"] == [2] and L.target is not None


def test_empty_and_duplicate_edits_not_registered(tmp_path):
    import numpy as np
    L = LB.Lab(str(tmp_path))
    L._offline = lambda tensors, split: {}
    assert "error" in L._register("leace", "h", {"w": np.zeros((2, 2))}, {}, {"status": "infeasible"})
    assert L.budget["candidate_edits"] == 0
    ok = L._register("leace", "h", {"w": np.ones((2, 2))}, {}, {})
    assert ok["edit_id"] == "E01_leace" and L.budget["candidate_edits"] == 1
    dup = L._register("leace", "h", {"w": np.ones((2, 2))}, {"k": 3}, {})
    assert dup["duplicate_of"] == "E01_leace" and L.budget["candidate_edits"] == 1


def test_weighted_compose_and_slowdown_criterion(tmp_path):
    import numpy as np
    L = LB.Lab(str(tmp_path))
    L._offline = lambda tensors, split: {}
    L._register("leace", "h", {"w": np.ones((2, 2))}, {}, {})
    L._register("memit", "g", {"v": np.ones(3)}, {}, {})
    assert "error" in L.compose(["E01_leace"]) and "error" in L.compose(["E01_leace", "E02_memit"], [3.0, 1.0])
    c = L.compose(["E01_leace", "E02_memit"], [0.5, -1.0])
    e = L.edits[c["edit_id"]]
    assert np.allclose(e["tensors"]["w"], 0.5) and np.allclose(e["tensors"]["v"], -1.0) and L.budget["candidate_edits"] == 3
    T = {"objective": "strengthen", "arm": "right"}
    crit = {"effect_min_relative": 0.25, "held_success_gain_min": 0.25, "ci_level": 0.95, "nominal_success_drop_max": 0.1, "nominal_slowdown_max": 0.1}
    row = lambda te: {"original_success": 1.0, "edited_success": 1.0, "original_t_success": 100.0, "edited_t_success": te,
                      "original_right": None, "edited_right": None, "original_left": None, "edited_left": None,
                      "original_right_held_success": 0.0, "edited_right_held_success": 1.0}
    assert L._cl_score([row(105.0)] * 8, T, crit, 1)["accept"]
    slow = L._cl_score([row(130.0)] * 8, T, crit, 1)
    assert not slow["accept"] and not slow["slowdown_ok"]
