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
