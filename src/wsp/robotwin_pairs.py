"""RoboTwin 2.0 counterfactual observation pairs for the WSP lab (frozen inference only; nothing trains).

Client side (RoboTwin env, from the RoboTwin checkout, against the unchanged XPolicyLab policy server): for each lab
seed of a split (RoboTwin seed = SEED_OFFSET + lab seed, so discovery 100-149 are the coordination-probe scenes
200000-200049), run the upstream expert check, then one nominal closed-loop episode. Every `every` steps and at
every ground-truth stage onset, the observation the client would send (`robotwin_obs_to_xpolicylab`) is captured
for the true state (base) and for counterfactuals in which only one arm's joints and gripper are set to its own
state `lag` steps earlier (rendered, then the exact state is restored before the next physics step). Unsuccessful
or ineligible seeds get a `.nosuccess` marker, as in the lab. Writes `<task>_<split>_s<seed>.pkl.gz` per seed.

Server side (`robotwin_pi05 inputs`, openpi env) turns these dicts into the lab's pi0.5 pair files with the
server's own observation encoding and openpi's own input transforms.

    python -m wsp.robotwin_pairs --task lift_pot --port 6131 --split discovery --n 20 --out DIR
"""
import argparse
import gzip
import json
import os
import pickle

import numpy as np

from .robotwin_hold import _upstream, fresh_client, layout

SEED_OFFSET = 199900
ARMS = ("left", "right")
SPLITS = {"discovery": (100, 150), "calibration": (200, 250), "validation": (300, 350)}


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


def ground_truth(env, task, z0):
    """lift_pot: grasp_a = the arm's TCP within 3 cm of its pot contact point (the success criterion's distance) with
    the gripper closed past the pre-grasp half-open position; lifted = pot raised 3 cm. Stage: 0 approach, 1 one arm
    grasping, 2 both grasping, 3 both grasping and lifted."""
    if task != "lift_pot":
        raise NotImplementedError(task)
    r = env.robot
    tcp = {"left": np.array(r.get_left_tcp_pose()[:3]), "right": np.array(r.get_right_tcp_pose()[:3])}
    g = {a: bool(np.linalg.norm(tcp[a] - np.array(env.pot.get_contact_point(i)[:3])) < 0.03
                 and getattr(r, f"{a}_gripper_val") < 0.45) for i, a in enumerate(ARMS)}
    lifted = bool(env.pot.get_pose().p[2] > z0 + 0.03)
    stage = 3 if g["left"] and g["right"] and lifted else 2 if g["left"] and g["right"] else int(g["left"] or g["right"])
    return {"stage": stage, "grasp_left": g["left"], "grasp_right": g["right"], "lifted": lifted,
            "pot_z": float(env.pot.get_pose().p[2])}


def record(E, env, args, client, task, seed, instruction, lags=(30, 60), every=10, action_type="joint"):
    """One nominal episode with captures (see module doc). Returns success, executed commands, per-step ground
    truth (stage is the running maximum) and captures [{t, stage, base, cf: {(arm, lag): obs}}]."""
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
    env.set_instruction(instruction=instruction)
    E.prepare_policy_case(client, task, seed, instruction, action_type)
    E.reset_policy(client)
    xpl = lambda o: E.robotwin_obs_to_xpolicylab(o, instruction=env.get_instruction(), env_idx=0, frequency=30,
                                                 task_env=env)
    z0 = float(env.pot.get_pose().p[2])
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
    done = 0
    for s in range(*SPLITS[a.split]):
        if done >= a.n:
            break
        g = os.path.join(a.out, f"{a.task}_{a.split}_s{s}")
        if os.path.exists(g + ".pkl.gz"):
            done += 1
            continue
        if os.path.exists(g + ".nosuccess"):
            continue
        if os.path.exists(g + ".attempt"):                       # a previous run hung on this seed (watchdog restart)
            open(g + ".nosuccess", "w").write("client hung on this seed\n")
            continue
        open(g + ".attempt", "w").close()
        rs = SEED_OFFSET + s
        try:                                                       # upstream expert check (seed eligibility)
            env.setup_demo(now_ep_num=0, seed=rs, is_test=True, **args)
            info = env.play_once()
            ok = env.plan_success and env.check_success()
            env.close_env()
        except Exception:
            E.safe_close_env(env)
            ok, info = False, None
        rec = None
        if ok:
            instr = E.build_instruction(args, info, usr["instruction_type"], a.n, rs)
            client = fresh_client(E, client, usr)    # the server drops idle websockets during long expert checks
            rec = record(E, env, args, client, a.task, rs, instr, tuple(a.lags), a.every)
        os.remove(g + ".attempt")
        if rec is None or not rec["success"] or not rec["captures"]:
            open(g + ".nosuccess", "w").close()
            print(json.dumps({"seed": s, "robotwin_seed": rs, "eligible": ok, "success": bool(rec and rec["success"])}),
                  flush=True)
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
