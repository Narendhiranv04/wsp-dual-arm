import json

import numpy as np

from wsp import g4s2


def _write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_probes_write_both_signs(tmp_path):
    npz = tmp_path / "u.npz"
    np.savez(npz, a=np.ones(2), b=np.ones(2), meta=json.dumps({"pnames": {"a": "m.a", "b": "m.b"}}))
    assert g4s2.probes(str(npz), 0.5, str(tmp_path / "p")) == ["a", "b"]
    assert json.load(open(tmp_path / "p" / "a_m.json"))["coefficients"] == {"a": -0.5}


def test_responses_pair_scenes_and_noise_floor(tmp_path):
    _write(tmp_path / "ref.jsonl", [{"seed": s, "held_wait": [0.3 + 0.01 * s, 0.3 - 0.01 * s]} for s in range(4)])
    fd = tmp_path / "fd"
    fd.mkdir()
    _write(fd / "t_p.jsonl", [{"seed": s, "held_wait": [0.4]} for s in range(4)])
    _write(fd / "t_m.jsonl", [{"seed": s, "held_wait": [0.2]} for s in range(3)])   # seed 3 missing: unpaired
    r = g4s2.responses(str(tmp_path / "ref.jsonl"), str(fd), 0.5)
    assert r["per_tensor"]["t"]["mean"] == 0.2 and r["per_tensor"]["t"]["n_scenes"] == 3   # (0.4-0.2)/(2*0.5)
    assert r["noise_floor_se"] > 0 and r["above_noise"] is True


def test_select_smallest_passing_scale_with_offline_gates(tmp_path):
    _write(tmp_path / "o.jsonl", [{"seed": s, "held_wait": [0.4]} for s in range(6)])
    _write(tmp_path / "a.jsonl", [{"seed": s, "held_wait": [0.38]} for s in range(6)])     # -0.02: too small
    _write(tmp_path / "b.jsonl", [{"seed": s, "held_wait": [0.2 + 0.01 * s]} for s in range(6)])
    _write(tmp_path / "c.jsonl", [{"seed": s, "held_wait": [0.1]} for s in range(6)])
    off = {"0.5": {"normal_drift_rms": 0.01, "protected_ratio": 1.0}, "1.0": {"normal_drift_rms": 0.02, "protected_ratio": 1.0},
           "1.5": {"normal_drift_rms": 0.09, "protected_ratio": 1.0}}
    r = g4s2.select(str(tmp_path / "o.jsonl"), {"0.5": str(tmp_path / "a.jsonl"), "1.0": str(tmp_path / "b.jsonl"),
                                                 "1.5": str(tmp_path / "c.jsonl")}, off)
    assert r["required_change"] == -0.1                       # max(0.05, 0.25 x 0.4)
    assert r["selected_scale"] == "1.0" and not r["by_scale"]["1.5"]["pass"]   # 1.5 fails the drift gate



def test_g4s3_competence_gate_and_stop_rule(tmp_path):
    """G4S.3: a scale passes only with waiting AND early competence; a competence failure ends the ascent."""
    _write(tmp_path / "o.jsonl", [{"seed": s, "held_wait": [0.4]} for s in range(10)])
    _write(tmp_path / "a.jsonl", [{"seed": s, "held_wait": [0.38]} for s in range(10)])          # waiting too small
    _write(tmp_path / "b.jsonl", [{"seed": s, "held_wait": [0.2 + 0.01 * s]} for s in range(10)])
    _write(tmp_path / "c.jsonl", [{"seed": s, "held_wait": [0.05]} for s in range(10)])
    good = [{"seed": s, "nominal_only": [True, True], "steps": [105, 100], "ref_steps": 100} for s in range(9)]
    _write(tmp_path / "cb_bad.jsonl", good[:8] + [{"seed": 9, "nominal_only": [False, False], "steps": [400, 400],
                                                    "ref_steps": 100}, {"seed": 8, "nominal_only": [False, True],
                                                                        "steps": [400, 100], "ref_steps": 100}])
    _write(tmp_path / "cb_ok.jsonl", good + [{"seed": 9, "nominal_only": [True, False], "steps": [104, 400],
                                              "ref_steps": 100}])
    off = {k: {"normal_drift_rms": 0.01, "protected_ratio": 1.0} for k in ("0.25", "0.5", "1.0")}
    runs = {"0.25": str(tmp_path / "a.jsonl"), "0.5": str(tmp_path / "b.jsonl"), "1.0": str(tmp_path / "c.jsonl")}
    c = g4s2.competence(str(tmp_path / "cb_ok.jsonl"))
    assert c["episodes"] == 20 and c["successes"] == 19 and c["pass"] and abs(c["time_ratio"] - 1.0) < 0.06
    assert not g4s2.competence(str(tmp_path / "cb_bad.jsonl"))["pass"]                   # 17/20 < 0.90
    r = g4s2.select(str(tmp_path / "o.jsonl"), runs, off, comp={"0.5": str(tmp_path / "cb_ok.jsonl")})
    assert r["selected_scale"] == "0.5" and r["by_scale"]["0.25"]["competence"] is None
    r = g4s2.select(str(tmp_path / "o.jsonl"), runs, off, comp={"0.5": str(tmp_path / "cb_bad.jsonl"),
                                                                 "1.0": str(tmp_path / "cb_ok.jsonl")})
    assert r["competence_stop_at"] == "0.5" and r["selected_scale"] is None    # no ascent past a competence failure
    slow = [{"seed": s, "nominal_only": [True, True], "steps": [130, 125], "ref_steps": 100} for s in range(10)]
    _write(tmp_path / "slow.jsonl", slow)
    assert not g4s2.competence(str(tmp_path / "slow.jsonl"))["pass"]                    # 25-30% slower
    assert g4s2.select(str(tmp_path / "o.jsonl"), runs, off)["probe"] == "g4s2_select"  # G4S.2 path unchanged

def _fullrow(s, nom=True, steps=100, sham=1, held=1, ws=0.0, wh=0.5):
    r = {"seed": s, "nominal_success": nom, "t0": 10, "steps": steps}
    if nom:
        r["replicates"] = [[sham, held, None]] * 3
        r["partner_wait"] = [[ws, wh, None]] * 3
    return r


def test_confirm_accepts_reduction_and_flags_costs(tmp_path):
    S = range(10)
    _write(tmp_path / "ot.jsonl", [_fullrow(s) for s in S])
    _write(tmp_path / "et.jsonl", [_fullrow(s, steps=104) for s in S])
    _write(tmp_path / "er.jsonl", [{"seed": s, "held_wait": [0.2 + 0.01 * s] * 3} for s in S])
    _write(tmp_path / "ou.jsonl", [_fullrow(s, wh=0.3) for s in S])
    _write(tmp_path / "eu.jsonl", [_fullrow(s, wh=0.35) for s in S])
    p = [str(tmp_path / f) for f in ("ot.jsonl", "et.jsonl", "er.jsonl", "ou.jsonl", "eu.jsonl")]
    r = g4s2.confirm(*p)
    assert r["scenes"] == 10 and r["accept"] and r["target_wait_change"]["median"] < -0.125
    assert abs(r["nominal_time_ratio"] - 1.04) < 1e-9
    _write(tmp_path / "et.jsonl", [_fullrow(s, nom=s > 1) for s in S])   # 2 edited nominal failures: success 0
    r = g4s2.confirm(*p)
    assert not r["checks"]["nominal_success"] and not r["checks"]["held_success"] and not r["accept"]
    _write(tmp_path / "eu.jsonl", [_fullrow(s, wh=0.5) for s in S])     # untargeted waiting +0.2 > 0.10
    assert not g4s2.confirm(*p)["checks"]["untargeted"]


def test_confirm_missing_scenes_and_non_inferiority(tmp_path):
    S = range(20)
    _write(tmp_path / "ot.jsonl", [_fullrow(s) for s in S])
    _write(tmp_path / "et.jsonl", [_fullrow(s) for s in S if s != 3])          # scene 3 missing from the edited run
    _write(tmp_path / "er.jsonl", [{"seed": s, "held_wait": [0.2] * 3} for s in S if s not in (5, 6, 7)])
    _write(tmp_path / "ou.jsonl", [_fullrow(s, wh=0.3) for s in S])
    _write(tmp_path / "eu.jsonl", [_fullrow(s, wh=0.3) for s in S])
    p = [str(tmp_path / f) for f in ("ot.jsonl", "et.jsonl", "er.jsonl", "ou.jsonl", "eu.jsonl")]
    r = g4s2.confirm(*p)
    assert r["missing_scenes"] == {"target": [5, 6, 7], "full_run": [3], "untargeted": []}
    assert r["missing_fraction"]["target"] == 0.15 and not r["checks"]["complete"] and not r["accept"]
    assert r["held_success_change"]["n_scenes"] == 20 and r["held_success_change"]["mean"] == -0.05   # missing = 0
    ni = r["non_inferiority_reported"]
    assert set(ni) == {"held", "sham", "nominal"} and ni["held"]["margin"] == -0.10
    assert ni["held"]["non_inferior"] == (ni["held"]["ci95"][0] > -0.10)
