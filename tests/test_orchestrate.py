"""Protocol enforcement of the G1 orchestrator, with a stub lab and a scripted agent (no models, no simulator)."""
from wsp import agent, orchestrate as O


class StubLab:
    protocol = "G1"
    def __init__(self, log_dir):
        self.target, self.edits, self.records, self.round_cap = None, {}, [], None
        self.budget = {"candidate_edits": 0, "closed_loop": 0, "probes": 0}
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: {"ok": name}

    def declare_target(self, **k):
        self.target = {"task": "carry_pot", "phases": [0], "category": "C1", "objective": "suppress", "arm": "left"}

    def edit(self, **k):
        self.budget["candidate_edits"] += 1
        self.edits["E01_x"] = {"operator": "leace", "where": "h", "params": {}}

    def evaluate(self, eid, closed_loop=False):
        self.calls.append((eid, closed_loop))
        ev = {"offline_pass": {"target": True}, "offline_accept": True, "accepted": closed_loop}
        if closed_loop:
            ev["closed_loop"] = {"accept": True}
        self.edits[eid]["evaluation"] = ev
        return ev


def test_orchestrator_enforces_evaluation(monkeypatch, tmp_path):
    lab = StubLab(str(tmp_path))
    monkeypatch.setattr(O.LB, "Lab", lambda d, protocol="G1": lab)
    script = {"investigator": lambda s: s.tools["declare_target"]["fn"](), "programmer": lambda s: s.tools["edit"]["fn"]()}

    class FakeSession:
        def __init__(self, backend, role, tools, log, budget=None, port=0):
            self.role, self.tools = role, tools
            self.messages, self.used, self.budget = [], {"calls": 0, "tool_calls": 0}, {}

        def _log(self, *a):
            pass

        def run(self, msg):
            self.messages += [{"role": "user", "content": msg},
                              {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "baseline"}}]},
                              {"role": "tool", "tool_call_id": "c1", "content": "{}"}]
            script.get(self.role, lambda s: None)(self)
            return ("accept E01_x" if self.role == "evaluator" else "" if self.role == "analyst" else "{}"), {"calls": 1}

    monkeypatch.setattr(agent, "Session", FakeSession)
    v = O.run("llamacpp", str(tmp_path), rounds=1)
    assert lab.calls == [("E01_x", False), ("E01_x", True)]      # evaluator skipped the tool: harness ran both
    assert v["accepted"] == ["E01_x"] and "deterministic" in v["notes"]["evaluator"]
    assert v["notes"]["analyst"].startswith("[orchestrator digest")
    assert set(O.SPECS) == set(sum((O.role_tools(r, "map") for r in O.ROLE_TOOLS), []))
    assert v["harness"] == {"version": "v7", "localization": "patch"}
    seen = {}
    monkeypatch.setattr(O.LZ, "localization_map", lambda lab_: seen.setdefault("map", {"locations": ["X_MAP"]}))
    script["programmer"] = lambda s: seen.setdefault("ctx", s.messages[0]["content"]) and s.tools["edit"]["fn"]()
    (tmp_path / "m").mkdir()
    v = O.run("llamacpp", str(tmp_path / "m"), rounds=1, localization="map")
    assert "X_MAP" in seen["ctx"] and v["harness"]["localization"] == "map"
    assert "edit" not in O.ROLE_TOOLS["evaluator"] and "declare_target" not in O.ROLE_TOOLS["programmer"]


def test_unsuitable_locked_target_detected():
    from wsp import orchestrate as O

    class L:
        target = {"task": "t", "phases": [2]}
        records = [{"event": "unsuitable_for_editing", "task": "t", "phases": [2]}]
    assert O._unsuitable(L)
    L.records = [{"event": "unsuitable_for_editing", "task": "t", "phases": [3]}]
    assert not O._unsuitable(L)
