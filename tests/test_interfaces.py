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
