"""Simulator-free tests for the DuoBench layout/event helpers and the agent's tool validation and budgets."""
import json

import numpy as np
import pytest

from wsp import agent, duobench as D


def _obs(nl=7, nr=7):
    return {"left": {"joints": np.arange(nl), "gripper": [1.0]}, "right": {"joints": 10 + np.arange(nr), "gripper": [0.0]}}


def test_layout_reads_dimensions_from_observation():
    for nl, nr in ((7, 7), (6, 6), (6, 7)):
        lay, dim = D.layout(_obs(nl, nr))
        assert dim == nl + nr + 2
        s = D.flat_state(_obs(nl, nr))
        assert s[lay["left"][1]] == 1.0 and s[lay["right"][1]] == 0.0
        assert list(s[lay["right"][0]]) == list(10 + np.arange(nr))


def _rec(release_t, receiver_grasp_t, n=10):
    lay, _ = D.layout(_obs())
    gi = lay["right"][1]
    state = np.zeros((n + 1, 16))
    state[0, gi] = 1.0                       # giver hand open at reset
    ex = np.zeros((n, 16))
    ex[release_t:, gi] = 1.0                 # giver commands open from release_t
    gt = [{"grasp_right": 2 <= t < release_t + 1, "grasp_left": t >= receiver_grasp_t} for t in range(n + 1)]
    return {"layout": {a: [lay[a][0].start, lay[a][0].stop, lay[a][1]] for a in D.ARMS}, "state": state,
            "exec": ex, "gt": gt}


def test_event_timeline_premature_vs_secure_release():
    early = D.event_timeline(_rec(release_t=4, receiver_grasp_t=6))
    assert early["giver_grasp"] == 2 and early["giver_release"] == 4 and early["premature_release"]
    ok = D.event_timeline(_rec(release_t=7, receiver_grasp_t=5))
    assert ok["giver_release"] == 7 and not ok["premature_release"]


def test_agent_validation_rejects_bad_arguments():
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "k": {"type": "number"},
                                               "op": {"enum": ["a", "b"]}}, "required": ["name"]}
    agent._validate({"name": "x", "k": 2, "op": "a"}, schema)
    for bad in ({}, {"name": "x", "zzz": 1}, {"name": "x", "k": "2"}, {"name": "x", "op": "c"}):
        with pytest.raises(ValueError):
            agent._validate(bad, schema)


def test_agent_none_backend_logs_without_calls(tmp_path):
    log = tmp_path / "s.jsonl"
    s = agent.Session("none", "investigator", {}, str(log))
    text, used = s.run("summary")
    assert text is None and used["calls"] == 0
    rows = [json.loads(line) for line in open(log)]
    assert rows[0]["kind"] == "user" and "key" not in json.dumps(rows).lower()


def test_shifted_commands_only_moves_the_held_arm():
    lay, dim = D.layout(_obs())
    ex = np.arange(5 * dim, dtype=float).reshape(5, dim)
    out = D.shifted_commands(ex, lay, "left", 2, 2)
    li = list(range(lay["left"][0].start, lay["left"][0].stop)) + [lay["left"][1]]
    ri = [i for i in range(dim) if i not in li]
    assert out.shape == (7, dim)
    assert np.array_equal(out[:5, ri], ex[:, ri])                      # other arm untouched
    assert np.array_equal(out[2, li], ex[1, li]) and np.array_equal(out[3, li], ex[1, li])  # frozen
    assert np.array_equal(out[4, li], ex[2, li]) and np.array_equal(out[6, li], ex[4, li])  # shifted by 2


def test_shifted_commands_other_wait_keeps_later_phases_synchronized():
    lay, dim = D.layout(_obs())
    ex = np.arange(8 * dim, dtype=float).reshape(8, dim)
    out = D.shifted_commands(ex, lay, "left", 1, 2, other_wait=4)
    ri = list(range(lay["right"][0].start, lay["right"][0].stop)) + [lay["right"][1]]
    assert np.array_equal(out[:4, ri], ex[:4, ri])                      # other arm on time before its wait
    assert np.array_equal(out[4, ri], ex[3, ri]) and np.array_equal(out[6, ri], ex[4, ri])


def test_agent_tool_specs_are_consistent():
    import ast, pathlib
    src = pathlib.Path(__file__).parents[1] / "src" / "wsp" / "agentic.py"
    tree = ast.parse(src.read_text())
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    ns = {}
    for node in tree.body:   # evaluate only the literal tables, without importing torch/policy code
        if isinstance(node, ast.Assign) and node.targets[0].id in ("TOOL_SPECS", "ROLE_TOOLS", "REQUIRED"):
            ns[node.targets[0].id] = ast.literal_eval(node.value)
    for role, tools in ns["ROLE_TOOLS"].items():
        assert set(tools) <= set(ns["TOOL_SPECS"]) and set(tools) <= names
    for tool, req in ns["REQUIRED"].items():
        assert set(req) <= set(ns["TOOL_SPECS"][tool][1])


def test_every_agentic_role_has_a_prompt():
    import ast, pathlib
    tree = ast.parse((pathlib.Path(__file__).parents[1] / "src" / "wsp" / "agentic.py").read_text())
    roles = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "ROLE_TOOLS")
    assert set(roles) <= set(agent.ROLES)


def test_report_paired_and_figures(tmp_path):
    import numpy as np
    from wsp import plots, report
    rec = lambda gl, gr, hl, hr: {"sham": {"grasp_left": 100, "grasp_right": 100},
                                  "tests": {"hold_left_0_60": {"grasp_left": 160, "grasp_right": gr},
                                            "hold_right_0_60": {"grasp_left": gl, "grasp_right": 160}}}
    orig = {s: rec(130, 160, 0, 0) for s in range(4)}
    edit = {s: rec(130, 130, 0, 0) for s in range(4)}
    pa = report.paired(orig, edit)
    assert pa["hold_left"]["n_pairs"] == 4 and abs(pa["hold_left"]["mean_diff"] + 0.5) < 1e-12
    assert abs(pa["hold_right"]["mean_diff"]) < 1e-12
    plots.weights({"model.a.weight": (np.ones((4, 6)), 0.01 * np.eye(4, 6))}, str(tmp_path / "w"), "t")
    plots.arch_map(str(tmp_path / "a"), "t", {"encoder L0": 0.1}, {"decoder\ncross-attn": 1.0})
    assert (tmp_path / "w.png").exists() and (tmp_path / "a.png").exists()


def test_closed_loop_refused_without_offline_pass():
    import types
    from wsp import agentic
    c = agentic.Case.__new__(agentic.Case)
    c.task, c.edits, c.budget, c.val = "carry_pot", {"E1": {"tensors": {}, "lagging_arm": "left"}}, {"closed_loop": 0}, None
    c.offline = lambda t, split, arm: {"approach": {"ratio": 0.99}, "carry": {"ratio": 1.0}, "normal_drift_rms": 0.0}
    c.closed_loop = lambda eid: (_ for _ in ()).throw(AssertionError("must not run"))
    r = c.evaluate_candidate("E1", closed_loop=True)
    assert r["offline_accept"] is False and "refused" in r["closed_loop"]["error"] and c.budget["closed_loop"] == 0
