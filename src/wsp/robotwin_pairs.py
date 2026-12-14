"""RoboTwin 2.0 counterfactual observation pairs for the WSP lab (frozen inference only; nothing trains).

Client side (RoboTwin env, from the RoboTwin checkout, against the unchanged XPolicyLab policy server): lab seed
lo + i of a split is the i-th RoboTwin seed of the split's own range [rt_base(lo), +RT_SPAN) that passes the upstream
expert check (RoboTwin's evaluation convention; only ~1/4 of lift_pot seeds pass, so 50 consecutive seeds would give
~13 scenes per split). Discovery starts at 200000, the coordination-probe scenes. Eligibility is cached per RoboTwin
seed (`<task>_eligible.jsonl`), so the mapping is fixed and reproducible; a seed that hangs twice is recorded. Then
one nominal closed-loop episode. Every `every` steps and at
every ground-truth stage onset, the observation the client would send (`robotwin_obs_to_xpolicylab`) is captured
for the true state (base) and for counterfactuals in which only one arm's joints and gripper are set to its own
state `lag` steps earlier (rendered, then the exact state is restored before the next physics step). Unsuccessful
or ineligible seeds get a `.nosuccess` marker, as in the lab. Writes `<task>_<split>_s<seed>.pkl.gz` per seed.

Server side (`robotwin_pi05 inputs`, openpi env) turns these dicts into the lab's pi0.5 pair files with the
server's own observation encoding and openpi's own input transforms.

    python -m wsp.robotwin_pairs --task lift_pot --port 6131 --split discovery --n 20 --out DIR
"""
import argparse
import faulthandler
import gzip
import json
import os
import pickle

import numpy as np

from .robotwin_hold import _upstream, layout

ARMS = ("left", "right")
SPLITS = {"discovery": (100, 150), "calibration": (200, 250), "validation": (300, 350), "final_test": (1000, 1100)}
RT_SPAN = 1000          # RoboTwin seeds reserved per split: [rt_base(lo), rt_base(lo) + RT_SPAN), disjoint for lo >= 100 apart


def rt_base(lo):
    """First RoboTwin seed of the split starting at lab seed `lo` (discovery 100 -> 200000, the probe scenes)."""
    return 199000 + 10 * lo


def load_eligible(path):
    return {x["robotwin_seed"]: x["eligible"] for x in map(json.loads, open(path))} if os.path.exists(path) else {}


def lab_to_robotwin(split, elig):
    """Lab seed -> RoboTwin seed: lab seed lo + i is the i-th expert-eligible RoboTwin seed of the split's range."""
    lo, hi = SPLITS[split]
    ok = [r for r in range(rt_base(lo), rt_base(lo) + RT_SPAN) if elig.get(r)]
    return dict(zip(range(lo, hi), ok))


def arm_index(robot, arm):
    """(entity, active-joint indices of the arm's joints and gripper joints)."""
    ent = getattr(robot, f"{arm}_entity")
    act = ent.get_active_joints()
    js = list(getattr(robot, f"{arm}_arm_joints")) + [g[0] for g in getattr(robot, f"{arm}_gripper")]
    return ent, [act.index(j) for j in js]


def arm_state(robot, arm):
    ent, idx = arm_index(robot, arm)
    return np.asarray(ent.get_qpos())[idx].copy(), float(getattr(robot, f"{arm}_gripper_val"))


def counterfactual_obs(env, arm, donor):
    """Observation with only `arm` at `donor` = arm_state(...) (joints, gripper joints, gripper value); restores."""
    robot = env.robot
    ent, idx = arm_index(robot, arm)
    q0, v0, g0 = np.asarray(ent.get_qpos()).copy(), np.asarray(ent.get_qvel()).copy(), getattr(robot, f"{arm}_gripper_val")
    q = q0.copy()
    q[idx] = donor[0]
    try:
        ent.set_qpos(q)
        setattr(robot, f"{arm}_gripper_val", donor[1])
        return env.get_obs()
    finally:
        ent.set_qpos(q0)
        ent.set_qvel(v0)
        setattr(robot, f"{arm}_gripper_val", g0)
        env._update_render()


def _objects(env, task):
    """Per-arm object and the point its gripper must reach: lift_pot, the pot's two handle contacts; pick_dual_bottles,
    bottle1 (left arm, placed at left_target_pose) and bottle2 (right arm) with their functional points."""
    if task == "lift_pot":
        return {a: (env.pot, lambda i=i: env.pot.get_contact_point(i)) for i, a in enumerate(ARMS)}
    if task == "pick_dual_bottles":
        return {"left": (env.bottle1, lambda: env.bottle1.get_functional_point(0)),
                "right": (env.bottle2, lambda: env.bottle2.get_functional_point(0))}
    raise NotImplementedError(task)


def object_heights(env, task):
    """Initial height of each arm's object (the lift reference)."""
    return {a: float(o.get_pose().p[2]) for a, (o, _) in _objects(env, task).items()}


def ground_truth(env, task, z0):
    """grasp_a = the arm's TCP within 3 cm of its object point (lift_pot: the success criterion's distance) with the
    gripper closed past the pre-grasp half-open position; lifted = the object(s) raised 3 cm (z0: object_heights).
    Stage: 0 approach, 1 one arm grasping, 2 both grasping, 3 both grasping and lifted (lift_pot: the pot;
    pick_dual_bottles: both bottles)."""
    r, obj = env.robot, _objects(env, task)
    tcp = {"left": np.array(r.get_left_tcp_pose()[:3]), "right": np.array(r.get_right_tcp_pose()[:3])}
    g = {a: bool(np.linalg.norm(tcp[a] - np.array(pt()[:3])) < 0.03 and getattr(r, f"{a}_gripper_val") < 0.45)
         for a, (_, pt) in obj.items()}
    z = {a: float(o.get_pose().p[2]) for a, (o, _) in obj.items()}
    lifted = all(z[a] > z0[a] + 0.03 for a in z)
    stage = 3 if g["left"] and g["right"] and lifted else 2 if g["left"] and g["right"] else int(g["left"] or g["right"])
    out = {"stage": stage, "grasp_left": g["left"], "grasp_right": g["right"], "lifted": lifted}
    out.update({"pot_z": z["left"]} if task == "lift_pot" else {f"z_{a}": z[a] for a in z})
    return out


def record(E, env, args, client, task, seed, instruction, lags=(30, 60), every=10, action_type="joint"):
    """One nominal episode with captures (see module doc). Returns success, executed commands, per-step ground
    truth (stage is the running maximum) and captures [{t, stage, base, cf: {(arm, lag): obs}}]."""
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
    env.set_instruction(instruction=instruction)
    E.prepare_policy_case(client, task, seed, instruction, action_type)
    E.reset_policy(client)
    xpl = lambda o: E.robotwin_obs_to_xpolicylab(o, instruction=env.get_instruction(), env_idx=0, frequency=30,
                                                 task_env=env)
    z0 = object_heights(env, task)
    exe, gts, hist, caps, t, succ, top = [], [], [], [], 0, False, 0
    while not E.is_episode_end(env):
        obs = env.get_obs()
        E.call_policy_update_obs(client, xpl(obs))
        chunk = E.query_policy_action_chunk(client)
        for k, a in enumerate(chunk):
            g = ground_truth(env, task, z0)
            onset = g["stage"] > top
            top = g["stage"] = max(top, g["stage"])
            gts.append(g)
            hist.append({arm: arm_state(env.robot, arm) for arm in ARMS})
            if t > 0 and (t % every == 0 or onset):
                cap = {"t": t, "stage": g["stage"], "base": xpl(env.get_obs()), "cf": {}}
                for arm in ARMS:
                    for lag in lags:
                        if t - lag >= 0:
                            cap["cf"][(arm, lag)] = xpl(counterfactual_obs(env, arm, hist[t - lag][arm]))
                caps.append(cap)
            flat, at = E.convert_policy_action(a, action_type=action_type, current_observation=obs)
            flat = np.asarray(flat, np.float64).copy()
            env.take_action(flat, action_type=at)
            exe.append(flat)
            t += 1
            if env.eval_success:
                succ = True
                break
            if E.is_episode_end(env) or k + 1 == len(chunk):
                break
            obs = env.get_obs()
            E.call_policy_update_obs(client, xpl(obs))
        if succ:
            break
    E.notify_trial_end(client, task, seed, succ)
    E.safe_close_env(env)
    return {"success": bool(succ), "exec": np.array(exe), "gt": gts, "captures": caps, "steps": t}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--split", required=True, choices=list(SPLITS))
    ap.add_argument("--n", type=int, default=20, help="successful seeds to record")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--lags", type=int, nargs="+", default=[30, 60])
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    faulthandler.register(__import__("signal").SIGUSR1, all_threads=True)   # stall diagnosis: kill -USR1 dumps stacks
    E = _upstream(a.root)
    usr = {"task_name": a.task, "task_config": a.task_config, "policy_name": "Pi_05", "ckpt_setting": "default",
           "protocol": "ws", "host": "localhost", "port": a.port, "action_type": "joint", "seed": 0,
           "evaluation_id": f"wsp-pairs-{a.task}-{a.split}", "trial_id": f"{a.task}-pairs",
           "action_case_id": f"{a.task}-case"}
    args, _ = E.load_task_args(usr)
    args["eval_instruction"] = usr["instruction_type"] = E.resolve_eval_instruction(usr, args)
    args["eval_mode"], args["render_freq"], args["eval_video_log"] = True, 0, False
    env = E.class_decorator(args["task_name"])
    ld = len(args["left_embodiment_config"]["arm_joints_name"][0])
    rd = len(args["right_embodiment_config"]["arm_joints_name"][1])
    lay, client = layout(ld, rd), E.build_policy_client(usr)
    os.makedirs(a.out, exist_ok=True)
    lo, hi = SPLITS[a.split]
    cache = os.path.join(a.out, f"{a.task}_eligible.jsonl")       # expert eligibility per RoboTwin seed (fixed)
    elig = load_eligible(cache)

    def tries(rs, bump=False):              # attempts per RoboTwin seed; a hang is infrastructural: retried once
        f = os.path.join(a.out, f"{a.task}_rt{rs}.attempt")
        n = int(open(f).read() or 0) if os.path.exists(f) else 0
        if bump:
            open(f, "w").write(str(n + 1))
        return n

    def settle(rs):
        f = os.path.join(a.out, f"{a.task}_rt{rs}.attempt")
        if os.path.exists(f):
            os.remove(f)

    done, i = 0, 0
    for rs in range(rt_base(lo), rt_base(lo) + RT_SPAN):
        if done >= a.n or lo + i >= hi:
            break
        if elig.get(rs) is False:
            continue
        s, hung = lo + i, tries(rs) >= 2          # lab seed = index of this eligible RoboTwin seed in the split
        g = os.path.join(a.out, f"{a.task}_{a.split}_s{s}")
        if elig.get(rs) and (os.path.exists(g + ".pkl.gz") or os.path.exists(g + ".nosuccess")):
            i, done = i + 1, done + os.path.exists(g + ".pkl.gz")
            continue
        if hung:
            if rs in elig:
                open(g + ".nosuccess", "w").write("client hung on this seed twice\n")
                i += 1
            else:
                elig[rs] = False
                open(cache, "a").write(json.dumps({"robotwin_seed": rs, "eligible": False,
                                                   "note": "hung twice during the expert check"}) + "\n")
            continue
        tries(rs, bump=True)
        try:                                                       # upstream expert check (seed eligibility)
            env.setup_demo(now_ep_num=0, seed=rs, is_test=True, **args)
            info = env.play_once()
            ok = bool(env.plan_success and env.check_success())
            env.close_env()
        except Exception:
            E.safe_close_env(env)
            ok, info = False, None
        if rs not in elig:
            elig[rs] = ok
            open(cache, "a").write(json.dumps({"robotwin_seed": rs, "eligible": ok}) + "\n")
        if not ok:
            settle(rs)
            continue
        i += 1
        instr = E.build_instruction(args, info, usr["instruction_type"], a.n, rs)
        rec = record(E, env, args, client, a.task, rs, instr, tuple(a.lags), a.every)
        settle(rs)
        if not rec["success"] or not rec["captures"]:
            open(g + ".nosuccess", "w").close()
            print(json.dumps({"seed": s, "robotwin_seed": rs, "success": bool(rec["success"])}), flush=True)
            continue
        rec.update(seed=s, robotwin_seed=rs, task=a.task, instruction=instr, layout={k: [v.start, v.stop]
                                                                                       for k, v in lay.items()})
        with gzip.open(g + ".pkl.gz.tmp", "wb") as f:
            pickle.dump(rec, f, protocol=4)
        os.replace(g + ".pkl.gz.tmp", g + ".pkl.gz")
        done += 1
        print(json.dumps({"seed": s, "robotwin_seed": rs, "steps": rec["steps"], "captures": len(rec["captures"]),
                          "stages": sorted({c["stage"] for c in rec["captures"]})}), flush=True)
    E.close_policy_client(client)


if __name__ == "__main__":
    main()
