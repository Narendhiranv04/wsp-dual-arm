import json
import os

from wsp import evidence as E


def test_pack_and_verify(tmp_path):
    s = tmp_path / "sess"
    s.mkdir()
    (s / "verdict.json").write_text("{}")
    r = tmp_path / "item5.json"
    r.write_text('{"gain": 0.45}')
    out = str(tmp_path / "pkg")
    m = E.pack("E", out, session=str(s), extra=[str(r), str(tmp_path / "absent*.json")], configs=())
    paths = {f["path"] for f in m["files"]}
    assert {"session/verdict.json", "results/item5.json"} <= paths and m["missing"] == [str(tmp_path / "absent*.json")]
    assert E.verify(out) == []
    open(os.path.join(out, "results", "item5.json"), "w").write("tampered")
    assert E.verify(out) == ["results/item5.json"]
    assert json.load(open(os.path.join(out, "MANIFEST.json")))["name"] == "E"
