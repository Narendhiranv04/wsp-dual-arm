"""Lab target-lock feasibility (no simulator: pairs are preloaded)."""
from wsp import lab as LB


def test_lock_refused_without_target_pairs(tmp_path):
    L = LB.Lab(str(tmp_path))
    meta = [{"lagging_arm": a, "stage": s} for a in ("left", "right") for s in (0, 2) for _ in range(10)]
    for split in ("discovery", "calibration", "validation"):
        L.pairs[("carry_pot", split)] = (meta, None)
    r = L.declare_target("carry_pot", [1], "C3", "strengthen", "left")
    assert "error" in r and L.target is None and r["pair_counts"]["discovery"]["target"] == 0
    L._offline = lambda tensors, split: {"target_wait_original": -0.2}
    r = L.declare_target("carry_pot", [2], "C3", "strengthen", "left")
    assert r["locked"]["phases"] == [2] and L.target is not None
    assert r["target_wait_original_discovery"] == -0.2 and "warning" in r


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


def test_protocol_g2_overrides_and_final_test(tmp_path, monkeypatch):
    import numpy as np
    g1, g2 = LB.criteria("G1", "strengthen"), LB.criteria("G2", "strengthen")
    assert g1["target_ratio_min"] == 1.25 and g2["target_ratio_min"] == 1.10 and g2["closed_loop"]["final_test_required"]
    assert "final_test_required" not in g1["closed_loop"] and g2["closed_loop"]["ci_level"] == g1["closed_loop"]["ci_level"]
    L = LB.Lab(str(tmp_path), "G2")
    T = {"objective": "strengthen", "arm": "right", "task": "spring_door"}
    row = lambda e: {"original_success": 1.0, "edited_success": 1.0, "original_t_success": 100.0, "edited_t_success": 100.0,
                     "original_right": None, "edited_right": None, "original_left": None, "edited_left": None,
                     "original_right_held_success": 0.0, "edited_right_held_success": e}
    rows = [row(1.0)] * 6 + [row(0.0)] * 26           # resolved gain 0.19 < DuoBench floor 0.25 -> rejected
    assert not L._cl_score(rows, T, g2["closed_loop"], 1)["accept"]
    floor0 = {**g2["closed_loop"], "min_effect_by_platform": {"duobench": 0.0}}
    assert L._cl_score(rows, T, floor0, 1)["accept"]   # same data above a zero floor -> accepted
    L.target = {"criteria": g2, "objective": "strengthen"}
    L.edits["E01_x"] = {"tensors": {}}
    L._offline = lambda t, s: {}
    L._offline_pass = lambda off: {"target": True}
    L._closed_loop = lambda eid, n=16, split="validation": {"accept": split == "validation", "split": split}
    monkeypatch.setattr(L, "_ledger", lambda row: None)
    L.budget["closed_loop"] = 0
    res = L.evaluate("E01_x", closed_loop=True)
    assert res["final_test"]["accept"] is False and res["accepted"] is False   # validation pass, final test fails


def test_hold_executor_matched_sham(tmp_path):
    calls = []

    class D:
        @staticmethod
        def rollout(p, a, b, task, seed, **k):
            calls.append(k)
            return {"replanned_at": 140, "success": True} if k.get("replan_on_release") else {"success": False, **k}

    fixed = LB.Lab(str(tmp_path / "a"), protocol="G2")
    assert fixed.executor == "fixed_clock"
    held, sham = fixed._held(D, (None, None, None), "t", 1, ("right", 40, 100), None, 100, "nominal")
    assert sham == "nominal" and "replan_on_release" not in calls[-1]
    fair = LB.Lab(str(tmp_path / "b"), protocol="G2.1")
    held, sham = fair._held(D, (None, None, None), "t", 1, ("right", 40, 100), None, 100, "nominal")
    assert held["replanned_at"] == 140 and sham["replan_at"] == 140 and "hold" not in sham


def test_g3_admission_gate_and_signed_absolute_screen(tmp_path):
    L = LB.Lab(str(tmp_path), protocol="G3")
    meta = [{"lagging_arm": a, "stage": s, "seed": i} for a in ("left", "right") for s in (0, 2) for i in range(10)]
    for split in ("discovery", "calibration", "validation"):
        L.pairs[("carry_pot", split)] = (meta, None)
    LB.TASKS["carry_pot"].pop("g3_admitted", None)
    assert "admitted" in L.declare_target("carry_pot", [2], "C3", "strengthen", "left")["error"]
    LB.TASKS["carry_pot"]["g3_admitted"] = {"act": [{"arm": "left", "phases": [2]}]}
    L._offline = lambda tensors, split: {"target_wait_original": -0.2, "scene_wait_original": None}
    r = L.declare_target("carry_pot", [2], "C3", "strengthen", "left")
    assert r["locked"]["criteria"]["signed_absolute"] and "warning" not in r     # wrong sign may be redirected
    g = lambda m, lo, n=8: {"protected_ratio": 1.0, "normal_drift_rms": 0.01, "target_ratio": 0.5,
                            "scene_wait_gain": {"mean": m, "ci95": [lo, m + 0.1], "n_scenes": n}}
    assert all(L._offline_pass(g(0.15, 0.05)).values())
    assert not L._offline_pass(g(0.15, -0.01))["target"] and not L._offline_pass(g(0.08, 0.02))["target"]
    assert not L._offline_pass(g(0.15, 0.05, n=3))["target"]
    LB.TASKS["carry_pot"].pop("g3_admitted")
