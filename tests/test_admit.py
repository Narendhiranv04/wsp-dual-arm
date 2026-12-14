"""G3 admission statistics and the analytical feasibility probe on synthetic keys with known answers."""
import json

import numpy as np

from wsp import admit as AD, lab as LB


def test_boot_is_per_scene_and_wilson_brackets():
    b = LB.boot([0.2, 0.3, 0.25, None])
    assert b["n_scenes"] == 3 and b["ci95"][0] <= b["mean"] <= b["ci95"][1]
    lo, hi = AD.wilson(20, 50)
    assert lo < 0.4 < hi and AD.wilson(0, 0) == [None, None]


def test_scene_wait_pools_pairs_within_a_scene_and_ignores_generic_slowdown():
    rows = [0, 1, 2]                                    # other arm: 2 joints + gripper
    path = lambda adv: np.array([[0.0, 0.0, 0.0], [adv, 0.0, 0.0]])
    meta = [{"seed": 1, "other_rows": rows}, {"seed": 1, "other_rows": rows}, {"seed": 2, "other_rows": rows}]
    b = [path(1.0), path(1.0), path(2.0)]
    c = [path(0.5), path(0.9), path(2.0)]               # scene 1 withholds (0.5 + 0.1) / 2 = 0.3; scene 2 nothing
    w = LB.scene_wait(meta, b, c, [0, 1, 2], b)
    assert abs(w[1] - 0.3) < 1e-9 and abs(w[2]) < 1e-9
    slow = [0.5 * x for x in b]                         # both runs slowed equally: zero waiting vs the original base
    w2 = LB.scene_wait(meta, slow, [0.5 * x for x in b], [0, 1, 2], b)
    assert all(abs(v) < 1e-9 for v in w2.values())


def _keys(rng, d, target_dir, n=60):
    P = np.linalg.qr(rng.standard_normal((d, d)))[0]
    prot = P[:, 1:4] @ rng.standard_normal((3, n))
    norm = P[:, 1:6] @ rng.standard_normal((5, n))
    tgt = (P[:, :1] if target_dir == "free" else P[:, 1:2]) @ rng.standard_normal((1, n))
    return tgt, prot, norm


def test_feasibility_separable_vs_entangled():
    rng, d = np.random.default_rng(0), 12
    W, rows = rng.standard_normal((5, d)), np.arange(5)
    for kind, reach in (("free", 0.95), ("shared", 0.05)):
        r = np.random.default_rng(1)
        cal, dis = _keys(r, d, kind), _keys(np.random.default_rng(1), d, kind)
        cal = tuple(x + 0 for x in cal)
        _, f = AD.tensor_feasibility(W, rows, cal, dis)
        if kind == "free":                              # target direction outside protected/normal span: reachable
            assert f["heldout_share_reached"] > reach and f["heldout_leakage_protected"] < 1e-6
        else:                                           # target direction inside the protected span: infeasible
            assert f["heldout_share_reached"] < reach and f["target_energy_outside_protected_normal"] < 0.05


def test_verdict_requires_every_check(tmp_path):
    ci = lambda m, lo: {"mean": m, "ci95": [lo, m + 0.1], "n_scenes": 20}
    files = {"competence": {"probe": "competence", "rate": 0.8},
             "coordination": {"probe": "coordination", "scenes": 20, "failure_gap": ci(0.5, 0.3), "oracle_recovery": ci(0.4, 0.2)},
             "feasibility": {"probe": "feasibility", "tensors": {"t": {"heldout_share_reached": 0.7, "heldout_leakage_protected": 0.01,
                                                                       "heldout_leakage_normal": 0.02}}}}
    paths = []
    for k, v in files.items():
        p = tmp_path / f"{k}.json"
        p.write_text(json.dumps(v))
        paths.append(str(p))
    assert AD.verdict(paths)["admitted"]
    files["coordination"]["oracle_recovery"] = ci(0.3, -0.05)   # oracle CI includes 0: not admitted
    (tmp_path / "coordination.json").write_text(json.dumps(files["coordination"]))
    v = AD.verdict(paths)
    assert not v["admitted"] and not v["checks"]["physical_oracle"]


def test_feasibility_direction_free_and_reversal():
    rng, d = np.random.default_rng(0), 12
    W, rows = rng.standard_normal((5, d)), np.arange(5)
    cal, dis = _keys(np.random.default_rng(1), d, "free"), _keys(np.random.default_rng(1), d, "free")
    dWp, fp = AD.tensor_feasibility(W, rows, cal, dis, s=0.25)
    dWm, fm = AD.tensor_feasibility(W, rows, cal, dis, s=-0.25)
    assert np.allclose(dWp, -dWm) and "principal_cosines_target_vs_protected" in fp
    for k in ("heldout_share_reached", "heldout_leakage_protected", "heldout_target_share_editable"):
        assert abs(fp[k] - fm[k]) < 1e-9
    assert fp["heldout_target_share_editable"] > 0.9 and fp["heldout_protected_normal_share_editable"] < 1e-6


def test_drop_scenes_keeps_only_later_scenes():
    meta = [{"seed": s} for s in (5, 5, 7, 9, 9, 11)]
    A = {"base_tok": np.arange(6), "pos": np.zeros(3)}
    m, a = AD._drop_scenes(meta, A, 2)
    assert [x["seed"] for x in m] == [9, 9, 11] and list(a["base_tok"]) == [3, 4, 5] and a["pos"].shape == (3,)


def test_query_steps_onset_adds_stage_starts():
    from wsp.contrast import query_steps
    gt = [{"stage": 0}] * 40 + [{"stage": 1}] * 100 + [{"stage": 3}] * 15     # stage 2 skipped, short final stage
    T = len(gt)
    assert query_steps(gt, T, 30) == [30, 60, 90, 120]                          # grid stops before the last chunk
    on = query_steps(gt, T, 30, onset=True)
    assert on == [30, 40, 60, 90, 120, 140]                                     # + stage 1 at 40, stage >= 2 / 3 at 140
    assert query_steps(gt, T, 30, stages=[3], onset=True) == [140]
    assert query_steps(gt, T, 30, stages=[3]) == []


def test_g31_protocol_inherits_g3():
    from wsp import lab as LB
    g3, g31 = LB.PROTOCOLS["G3"], LB.PROTOCOLS["G3.1"]
    assert g31["pair_query"] == "onset" and "pair_query" not in g3
    assert {k: v for k, v in g31.items() if k != "pair_query"} == g3


def test_partial_wait_hold_scales_partner_increments():
    import numpy as np
    from wsp import duobench as DB
    lay = {"left": (slice(0, 2), 2), "right": (slice(3, 5), 5)}
    last, prev, raw = np.zeros(6), np.zeros(6), np.full(6, 1.0)
    for alpha, want in ((0.0, 1.0), (0.5, 0.5), (1.0, 0.0)):
        ex = raw.copy()
        js, gi = lay[DB.ARMS[1 - DB.ARMS.index("left")]]
        r = list(range(js.start, js.stop)) + [gi]
        ex[r] = last[r] + (1.0 - alpha) * (raw[r] - prev[r])
        assert np.allclose(ex[r], want) and np.allclose(ex[:3], 1.0)


def test_g4_action_level_editability_needs_selection_and_fresh_pass():
    from wsp import admit as AD
    c = {"drift_max": 0.06, "protected_ratio_range": [0.8, 1.25]}
    r = lambda g, lo, d, p=1.0: {"scene_wait_gain": {"mean": g, "ci95": [lo, g + 0.05]}, "normal_drift_rms": d,
                                 "protected_ratio": p}
    sel = {"heldout_scenes": [100], "strength_sweep": {"e": {"1.0": r(0.12, 0.05, 0.04), "2.0": r(0.2, 0.1, 0.07)}}}
    fresh = {"heldout_scenes": [111], "strength_sweep": {"e": {"1.0": r(0.11, 0.02, 0.05), "2.0": r(0.2, 0.1, 0.05)}}}
    out = AD.action_level([sel, fresh], 0.10, c)
    assert [(p["edit"], p["strength"]) for p in out["passing"]] == [("e", "1.0")]      # 2.0 drifts on selection
    assert AD.action_level([sel, fresh], 0.15, c)["passing"] == []                     # physically required gain
    fresh["strength_sweep"]["e"]["1.0"] = r(0.11, -0.01, 0.05)                          # CI must exclude 0 on fresh
    assert AD.action_level([sel, fresh], 0.10, c)["passing"] == []
    assert AD.action_level([sel], 0.10, c)["passing"] == []


def test_g4_inherits_g31_and_keeps_closed_loop():
    from wsp import lab as LB
    g4, g31 = LB.PROTOCOLS["G4"], LB.PROTOCOLS["G3.1"]
    assert g4["pair_query"] == "onset" and g4["admission"]["editability"] == "action_level"
    assert g4["closed_loop"] == g31["closed_loop"] and g4["strengthen"] == g31["strengthen"]
    assert {k: v for k, v in g4["admission"].items() if k in g31["admission"]} == g31["admission"]


def test_allocate_meets_drift_bound_and_prefers_complementary_tensor():
    import numpy as np
    from wsp.admit import _allocate
    rng = np.random.default_rng(0)
    N = 400
    d1 = rng.normal(size=N)
    D = np.stack([d1, d1 + 0.1 * rng.normal(size=N), rng.normal(size=N)], 1)   # tensors 0/1 share drift; 2 is independent
    P = np.zeros((10, 3))
    g = np.array([1.0, 1.0, 1.0])
    c, pred, _ = _allocate(g, D, P, 1.0, drift_max=0.06)
    drift = np.sqrt(np.mean((D @ c) ** 2))
    assert abs(drift - 0.06) < 1e-3 and abs(g @ c - pred) < 1e-6
    single = max(g[i] * 0.06 / np.sqrt(np.mean(D[:, i] ** 2)) for i in range(3))
    assert pred > single                                                          # composition beats any single tensor
    assert c[2] > 0                                                               # the complementary tensor is used


def test_executed_wait():
    import numpy as np
    from wsp.admit import executed_wait
    ref = {"exec": np.zeros((50, 6))}
    ref["exec"][:, 3:6] = np.linspace(0, 1, 50)[:, None]               # right arm moves steadily in the nominal run
    held = {"layout": {"left": [0, 2, 2], "right": [3, 5, 5]}, "exec": ref["exec"].copy()}
    assert abs(executed_wait(held, ref, "left", 10, 20)) < 1e-9          # partner unchanged -> no waiting
    held["exec"][10:, 3:6] = held["exec"][10, 3:6]                      # partner frozen from t0 -> full waiting
    assert abs(executed_wait(held, ref, "left", 10, 20) - 1.0) < 1e-9


def test_robotwin_hold_layout_and_grasp_trigger():
    import numpy as np
    from wsp.robotwin_hold import grasp_step, layout
    lay = layout(6, 6)
    assert (lay["left"].start, lay["left"].stop, lay["right"].start, lay["right"].stop) == (0, 7, 7, 14)
    exe = np.zeros((100, 14))
    exe[:, 6] = np.r_[np.ones(40), np.linspace(1, 0, 10), np.zeros(50)]       # left closes by step 49
    exe[:, 13] = np.r_[np.ones(55), np.linspace(1, 0, 10), np.zeros(35)]      # right closes by step 64
    assert grasp_step(exe, lay) == 63                                         # both within 20% of their minimum
    exe[:, 13] = 1.0
    assert grasp_step(exe, lay) is None                                       # a gripper that never closes


def test_expert_check_retries_only_when_asked():
    from types import SimpleNamespace
    from wsp.robotwin_hold import expert_check

    class Env:                                       # planner fails on the first call, raises on the second, then succeeds
        def __init__(self):
            self.calls, self.plan_success = 0, False
        def setup_demo(self, **kw):
            self.calls += 1
        def play_once(self):
            if self.calls == 2:
                raise RuntimeError("planner")
            self.plan_success = self.calls >= 3
            return {"{A}": "bottle"}
        def check_success(self):
            return True
        def close_env(self):
            pass
    E = SimpleNamespace(safe_close_env=lambda env: None)
    assert expert_check(E, Env(), {}, 1)[:1] == (False,) and expert_check(E, Env(), {}, 1)[2] == 1
    ok, info, k = expert_check(E, Env(), {}, 1, tries=3)
    assert ok and info == {"{A}": "bottle"} and k == 3


def test_capture_failure_does_not_count_as_a_seed_start(tmp_path):
    from wsp.robotwin_hold import uncount_capture_failure
    att = tmp_path / "x.jsonl.attempts"
    att.write_text("5\n6\n6\n")
    st = {"att": str(att), "seed": 6}
    assert not uncount_capture_failure(RuntimeError("render hung"), st) and att.read_text() == "5\n6\n6\n"
    err = RuntimeError("Policy get_action failed: WsError: CUDA error: operation failed due to a previous error during capture")
    assert uncount_capture_failure(err, st) and att.read_text() == "5\n6\n"
    assert not uncount_capture_failure(err, {})


def test_robotwin_pairs_seed_map_and_counterfactual_restores_state():
    import numpy as np
    from wsp import robotwin_pairs as RP
    assert RP.rt_base(RP.SPLITS["discovery"][0]) == 200000               # discovery = the coordination-probe scenes
    spans = sorted((RP.rt_base(lo), RP.rt_base(lo) + RP.RT_SPAN) for lo, _ in RP.SPLITS.values())
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))            # RoboTwin seed ranges are disjoint
    m = RP.lab_to_robotwin("discovery", {200000: False, 200001: True, 200002: False, 200003: True})
    assert m == {100: 200001, 101: 200003}                                # lab seed i = i-th eligible seed

    class Ent:
        def __init__(self):
            self.q, self.v, self.j = np.arange(6.0), np.ones(6), [f"j{i}" for i in range(6)]
        get_active_joints = lambda self: self.j
        get_qpos = lambda self: self.q.copy()
        get_qvel = lambda self: self.v.copy()
        def set_qpos(self, q): self.q = np.asarray(q, float).copy()
        def set_qvel(self, v): self.v = np.asarray(v, float).copy()

    class Rob:
        def __init__(self):
            e = Ent()
            self.left_entity = self.right_entity = e
            self.left_arm_joints, self.right_arm_joints = ["j0", "j1"], ["j3", "j4"]
            self.left_gripper, self.right_gripper = [("j2", 1.0, 0.0)], [("j5", 1.0, 0.0)]
            self.left_gripper_val = self.right_gripper_val = 1.0

    class Env:
        def __init__(self):
            self.robot = Rob()
        def get_obs(self):
            return {"q": self.robot.left_entity.get_qpos(), "gl": self.robot.left_gripper_val}
        _update_render = lambda self: None

    env = Env()
    donor = (np.array([10.0, 11.0, 12.0]), 0.2)
    assert np.allclose(RP.arm_state(env.robot, "left")[0], [0, 1, 2])
    o = RP.counterfactual_obs(env, "left", donor)
    assert np.allclose(o["q"], [10, 11, 12, 3, 4, 5]) and o["gl"] == 0.2              # only the left arm moved
    assert np.allclose(env.robot.left_entity.q, np.arange(6.0)) and env.robot.left_gripper_val == 1.0   # restored


def test_drop_release_ignores_chatter_and_post_contact_release():
    from wsp import admit as AD
    ev = {"right": [(100, "grasp"), (152, "release")], "left": []}
    assert AD.drop_release(ev, 100, "right", "left") == 52                     # dropped without receiver contact
    ev = {"right": [(100, "grasp"), (130, "release"), (132, "grasp")], "left": []}
    assert AD.drop_release(ev, 100, "right", "left") is None                   # contact chatter, re-grasped
    ev = {"right": [(100, "grasp"), (260, "release")], "left": [(240, "grasp")]}
    assert AD.drop_release(ev, 100, "right", "left") is None                   # released after the receiver grasped
    ev = {"right": [(90, "release"), (95, "grasp")], "left": []}
    assert AD.drop_release(ev, 100, "right", "left") is None                   # before the hold onset


def test_executed_wait_is_nan_when_the_run_ends_before_the_hold():
    import numpy as np
    from wsp import admit as AD
    lay = {"left": [0, 2, 2], "right": [3, 5, 5]}
    ref = {"exec": np.cumsum(np.ones((50, 6)), 0), "layout": lay}
    short = {"exec": np.ones((10, 6)), "layout": lay}
    assert np.isnan(AD.executed_wait(short, ref, "left", 20, 10))
    held = {"exec": ref["exec"].copy(), "layout": lay}
    held["exec"][20:31, 3:6] = held["exec"][20, 3:6]                   # partner frozen over the window
    assert abs(AD.executed_wait(held, ref, "left", 20, 10) - 1.0) < 1e-9


def test_ablate_random_keeps_spectrum_and_negate():
    import numpy as np
    from wsp.admit import ablate
    rng = np.random.default_rng(1)
    d = rng.standard_normal((20, 3)) @ rng.standard_normal((3, 30))
    r = ablate({"w": d}, "random", 0)["w"]
    s0, s1 = np.linalg.svd(d, compute_uv=False), np.linalg.svd(r, compute_uv=False)
    assert np.allclose(s0, s1) and abs(np.sum(r * d)) < 0.5 * np.linalg.norm(d) ** 2
    assert np.allclose(ablate({"w": d}, "negate")["w"], -d)
    assert np.allclose(ablate({"w": d}, "scale", 1.5)["w"], 1.5 * d)


def test_robotwin_executed_wait():
    import numpy as np
    from wsp.robotwin_hold import executed_wait
    ref = np.cumsum(np.ones((20, 4)), 0)
    held = ref.copy()
    held[5:, 2:] = held[5, 2:]                                   # partner (cols 2-3) frozen from step 5
    assert abs(executed_wait(held, ref, slice(2, 4), 5, 10) - 1.0) < 1e-9
    assert abs(executed_wait(ref, ref, slice(2, 4), 5, 10)) < 1e-9
    assert np.isnan(executed_wait(held[:3], ref, slice(2, 4), 5, 10))
    long = np.cumsum(np.ones((80, 4)), 0)                          # nominal ends at step 19; held run is longer
    assert abs(executed_wait(long, ref, slice(2, 4), 5, 60)) < 1e-9    # same 14-step window in both: no false motion


def test_grasp_step_any_vs_both():
    import numpy as np
    from wsp.robotwin_hold import grasp_step, layout
    lay = layout(6, 6)
    exe = np.ones((100, 14))
    exe[30:, 6] = 0.0      # left gripper closes at 30 (giver)
    exe[60:, 13] = 0.0     # right gripper closes at 60 (receiver)
    assert grasp_step(exe, lay) == 60 and grasp_step(exe, lay, which="any") == 30
    exe[:, 13] = 1.0       # right never closes
    assert grasp_step(exe, lay) is None and grasp_step(exe, lay, which="any") == 30


def test_g4s_suppress_verdict(tmp_path):
    import json
    from wsp import admit as AD, lab as LB
    AD.PROTO = "G4S"
    c = LB.PROTOCOLS["G4S"]["admission"]
    sw = lambda m, lo, hi: {"composed": {"1.0": {"scene_wait_gain": {"mean": m, "ci95": [lo, hi], "n_scenes": 8},
                                                 "normal_drift_rms": 0.03, "protected_ratio": 0.95}}}
    docs = {"competence": {"probe": "competence", "rate": 0.66},
            "response": {"probe": "response", "scene_wait": {"mean": 0.40, "ci95": [0.30, 0.50], "n_scenes": 16}},
            "independence": {"probe": "independence", "independence_ratio": 0.95, "successful_shams_replayed": 19},
            "c1": {"probe": "compose", "heldout_scenes": [1, 2], "strength_sweep": sw(-0.15, -0.2, -0.1)},
            "c2": {"probe": "compose", "heldout_scenes": [9, 10], "strength_sweep": sw(-0.12, -0.18, -0.05)}}
    files = []
    for k, d in docs.items():
        f = tmp_path / f"{k}.json"
        f.write_text(json.dumps(d))
        files.append(str(f))
    v = AD.verdict(files)
    assert v["objective"] == "suppress" and v["admitted"] and v["required_gain"] == -0.10   # max(0.05, 0.25 x 0.40)
    docs["c2"]["strength_sweep"] = sw(-0.08, -0.15, -0.01)       # below the required reduction on fresh scenes
    (tmp_path / "c2.json").write_text(json.dumps(docs["c2"]))
    v = AD.verdict(files)
    assert not v["admitted"] and not v["checks"]["action_level_editability"]
    assert c["independence_min"] == 0.80
    AD.PROTO = "G3"


def test_robotwin_on_schedule_hold_tracks_nominal_partner_increments():
    import numpy as np
    from types import SimpleNamespace
    from wsp.robotwin_hold import episode, layout
    lay, T = layout(1, 1), 12                      # left = [0, 1], right = [2, 3]

    class Env:
        eval_success, steps = False, 0
        def setup_demo(self, **k): self.steps = 0
        def set_instruction(self, **k): pass
        def get_instruction(self): return ""
        def get_obs(self): return {}
        def take_action(self, a, action_type=None): self.steps += 1
    env = Env()
    policy = lambda: [np.full(4, float(env.steps + i)) for i in range(4)]   # every command component = its step
    E = SimpleNamespace(prepare_policy_case=lambda *a: None, reset_policy=lambda c: None,
                        robotwin_obs_to_xpolicylab=lambda o, **k: o, call_policy_update_obs=lambda c, o: None,
                        query_policy_action_chunk=lambda c: policy(), convert_policy_action=lambda a, **k: (a, "joint"),
                        is_episode_end=lambda e: e.steps >= T, notify_trial_end=lambda *a: None,
                        safe_close_env=lambda e: None)
    track = np.stack([np.full(4, 10.0 * t) for t in range(T)])              # nominal partner moves 10 per step
    r = episode(E, env, {}, None, "t", 0, "", lay, hold=(("left",), 4, 3), track=track)
    x = r["exec"]
    assert np.allclose(x[4:7, :2], x[3, :2])                                 # held arm frozen over the window
    assert np.allclose(np.diff(x[3:7, 2:], axis=0), 10.0)                    # partner on the nominal schedule
    assert r["released"] == 7 and np.allclose(x[7], 7.0)                     # replan on release
    s = episode(E, env, {}, None, "t", 0, "", lay, hold=(("left",), 4, 3), stop_at_release=True)
    assert s["released"] == 7 and len(s["exec"]) == 7 and s["success"] is None   # hold window only, then stop


def test_robotwin_ground_truth_pick_dual_bottles_stages():
    from types import SimpleNamespace as NS
    from wsp import robotwin_pairs as RP
    pose = lambda z: NS(p=[0.0, 0.0, z])

    def env(tl, tr, gl, gr, z1, z2):
        b1 = NS(get_pose=lambda: pose(z1), get_functional_point=lambda i: [0.0, 0.0, z1])
        b2 = NS(get_pose=lambda: pose(z2), get_functional_point=lambda i: [1.0, 0.0, z2])
        rob = NS(get_left_tcp_pose=lambda: tl, get_right_tcp_pose=lambda: tr, left_gripper_val=gl, right_gripper_val=gr)
        return NS(robot=rob, bottle1=b1, bottle2=b2)

    e = env([0, 0, 0.5], [1, 0, 0.9], 0.2, 1.0, 0.5, 0.5)
    z0 = RP.object_heights(e, "pick_dual_bottles")
    assert z0 == {"left": 0.5, "right": 0.5}
    assert RP.ground_truth(e, "pick_dual_bottles", z0)["stage"] == 1          # left grasped, right far away
    assert RP.ground_truth(env([0, 0, .5], [1, 0, .5], .2, .2, .5, .5), "pick_dual_bottles", z0)["stage"] == 2
    lifted = env([0, 0, .55], [1, 0, .55], .2, .2, .55, .55)
    assert RP.ground_truth(lifted, "pick_dual_bottles", z0)["stage"] == 3
    open_grip = env([0, 0, .5], [1, 0, .5], .9, .9, .5, .5)
    assert RP.ground_truth(open_grip, "pick_dual_bottles", z0)["stage"] == 0  # at the bottles but not closed


def test_ablate_only_and_drop_attribute_tensors():
    import numpy as np
    from wsp.admit import ablate
    ed = {"b": np.ones(2), "a": np.full(2, 2.0), "c": np.zeros(2)}
    assert list(ablate(ed, "only", 0)) == ["a"]                     # sorted: a, b, c
    assert sorted(ablate(ed, "drop", 1)) == ["a", "c"]
