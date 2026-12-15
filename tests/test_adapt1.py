import json

from wsp import adapt1
from test_comp1 import _rows


def _file(tmp_path, hold, orig_drop, e_held, e_drop):
    n = 40
    res = {"task": "t", "held_arm": "left", "stage": 2, "hold_s": hold, "conditions": {
        "original": {"rows": _rows([0 if s < n * orig_drop else 1 for s in range(n)],
                                   [1 if s < n * orig_drop else 0 for s in range(n)])},
        "E05": {"rows": _rows([e_held] * n, [e_drop] * n)}}}
    p = tmp_path / f"h{hold}.json"
    p.write_text(json.dumps(res))
    return str(p)


def test_adaptive_vs_setting_specific(tmp_path):
    fs = [_file(tmp_path, 1.0, 0.5, 1, 0), _file(tmp_path, 2.0, 0.5, 1, 0), _file(tmp_path, 3.0, 0.5, 1, 0)]
    c = adapt1.score(fs, edits=("E05",))["classification"]["E05"]
    assert c["class"] == "adaptive" and c["reference_setting"] == ["left_s2_1s"] and c["preserved_everywhere"]
    fs[2] = _file(tmp_path, 3.0, 0.5, 0, 1)
    assert adapt1.score(fs, edits=("E05",))["classification"]["E05"]["class"] == "partly adaptive"


def test_low_drop_setting_is_not_a_repair_test(tmp_path):
    fs = [_file(tmp_path, 1.0, 0.5, 1, 0), _file(tmp_path, 0.5, 0.1, 1, 0)]
    r = adapt1.score(fs, edits=("E05",))
    assert not r["settings"]["left_s2_0.5s"]["tests_repair"]
    assert r["classification"]["E05"]["class"] == "untestable"
