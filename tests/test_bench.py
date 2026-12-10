"""Synthetic agent benchmark: planted answers hold, the deterministic solver solves P1-P5 and rejects P6 (CPU, <1 s)."""
from wsp import agent, bench as B


def test_planted_answers():
    a = {p: B.answers(p) for p in B.PROBLEMS}
    assert all(a[p]["single"] for p in ("P1", "P2", "P3", "P4"))          # ground truth passes its evaluator
    assert a["P3"]["tensors"] == ["layer2"]                               # separable only at layer2's input
    assert not a["P5"]["single"] and a["P5"]["pairs"] and a["P5"]["tensors"] == ["head", "layer2"]
    assert not a["P6"]["single"] and not a["P6"]["pairs"]                 # infeasible within the operator set
    assert all(k[1] != "rank_one" for k in a["P2"]["single"])             # protection needed in P2


def test_solver_and_scoring():
    for p in B.PROBLEMS:
        L = B.BenchLab(p)
        sel = B.solver(L)
        s = B.score(L, sel)
        assert s["infeasibility_correct"]
        assert s["selected_passes"] == (p != "P6")


def test_tool_schemas_validate():
    L = B.BenchLab("P1")
    t = B.tools(L, "programmer")
    agent._validate({"operator": "alphaedit", "tensor": "head", "strength": 1.0}, t["edit"]["schema"])
    assert "error" in t["edit"]["fn"](operator="alphaedit", tensor="head")      # no target locked yet
    L.declare_target(["A1"], ["B"], "suppress")
    r = t["edit"]["fn"](operator="protected_contrast", tensor="head")
    assert r["edit_id"] == "E01_protected_contrast" and t["evaluate"]["fn"](edit_id=r["edit_id"])["accept"]
