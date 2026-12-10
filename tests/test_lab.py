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
