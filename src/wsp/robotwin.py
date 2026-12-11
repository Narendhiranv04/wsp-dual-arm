"""RoboTwin 2.0 adapter for P1a: expert-phase logging, exact command replay with one-arm delays,
policy-executor timing check and an observability audit. Diagnostics only (no policy, no WSP).

Run from the RoboTwin checkout (cwd) inside the RoboTwin environment:
    python -m wsp.cli robotwin --task lift_pot --config p1a_aloha --seeds 0 1 2 --out DIR
The expert run records every robot drive command per physics step. A replay re-issues those exact
calls; a delay holds one arm's joint target for D steps at an onset and then time-shifts only that
arm's commands. The other arm's commands are unchanged, so any change in its motion is physical.
"""
import importlib
import json
import os
import sys

import numpy as np
import yaml

OBJECTS = {"pick_dual_bottles": ["bottle1", "bottle2"], "handover_block": ["box"], "lift_pot": ["pot"]}
PHYSICS_HZ = 250
HZ = 30         # policy control rate of the XPolicyLab RoboTwin client (one joint command per step)
HORIZON = 50    # pi0.5 aloha_agilex chunk: the client executes the whole 50-step chunk before re-querying


def load_args(task, task_config):
    """Mirror scripts/collect_data.py config assembly (embodiment list of 1 or 3 entries)."""
    from envs._GLOBAL_CONFIGS import CONFIGS_PATH
    with open(os.path.join(CONFIGS_PATH, f"{task_config}.yml")) as f:
        args = yaml.safe_load(f)
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml")) as f:
        types = yaml.safe_load(f)
    e = args["embodiment"]
    files = [types[e[0]]["file_path"]] * 2 if len(e) == 1 else [types[e[0]]["file_path"], types[e[1]]["file_path"]]
    args.update(task_name=task, task_config=task_config, left_robot_file=files[0], right_robot_file=files[1],
                embodiment_name=str(e[0]) if len(e) == 1 else f"{e[0]}+{e[1]}", save_data=False, render_freq=0)
    args["dual_arm_embodied"] = len(e) == 1          # one articulation with two arms vs two robots
    if len(e) == 3:
        args["embodiment_dis"] = e[2]
    for side, path in zip(("left", "right"), files):
        with open(os.path.join(path, "config.yml")) as f:
            args[f"{side}_embodiment_config"] = yaml.safe_load(f)
    return args


def make_env(task):
    mod = importlib.import_module(f"envs.{task}")
    return getattr(mod, task)()


class StepProxy:
    """Delegates to the SAPIEN scene; counts physics steps and closes the per-step command buffer."""

    def __init__(self, scene, on_step=None):
        self._scene, self._on_step, self.n = scene, on_step, 0

    def __getattr__(self, name):
        return getattr(self._scene, name)

    def step(self):
        self.n += 1
        if self._on_step:
            self._on_step()
        self._scene.step()


def last_change(steps, s0, arm):
    """Last step >= s0 whose command for `arm` differs from its previous command (padded holds do not count)."""
    prev, last = {}, None
    for i, st in enumerate(steps[:s0]):
        prev.update({(k, a): v[0] for k, a, v in st if a == arm})
    for i in range(s0, len(steps)):
        for k, a, v in steps[i]:
            if a == arm:
                if (k, a) not in prev or not np.allclose(prev[(k, a)], v[0], atol=1e-9, rtol=0):
                    last = i
                prev[(k, a)] = v[0]
    return last


class Recorder:
    """Records robot drive calls between physics steps: steps[i] = [(method, arm, args), ...]."""

    def __init__(self, env):
        self.env, self.steps, self.buf, self.phases = env, [], [], []
        r = env.robot
        self._arm, self._grip = r.set_arm_joints, r.set_gripper
        r.set_arm_joints = lambda p, v, arm: self._log("arm", arm, (np.array(p, float), np.array(v, float)))
        r.set_gripper = lambda val, arm, eps=0.1: self._log("grip", arm, (float(val), float(eps)))
        env.scene = StepProxy(env.scene, self.end_step)
        for name in ("take_dense_action", "together_move_to_pose"):
            self._wrap_phase(name)

    def _log(self, kind, arm, args):
        self.buf.append((kind, arm, args))
        (self._arm(*args, arm) if kind == "arm" else self._grip(args[0], arm, args[1]))

    def end_step(self):
        self.steps.append(self.buf)
        self.buf = []

    def _wrap_phase(self, name):
        orig = getattr(self.env, name)

        def wrapped(*a, **k):
            s0 = len(self.steps)
            out = orig(*a, **k)
            arms = sorted({(kind, arm) for st in self.steps[s0:] for kind, arm, _ in st})
            self.phases.append({"call": name, "start": s0, "end": len(self.steps), "active": arms,
                                "last_change_step": {arm: last_change(self.steps, s0, arm) for arm in ("left", "right")}})
            return out
        setattr(self.env, name, wrapped)

    def restore(self):
        self.env.robot.set_arm_joints, self.env.robot.set_gripper = self._arm, self._grip
        self.env.scene = self.env.scene._scene


def pose7(p):
    return [*map(float, p.p), *map(float, p.q)]


def arm_links(robot, arm):
    grip = robot.left_gripper if arm == "left" else robot.right_gripper
    fixed = robot.left_fix_gripper_name if arm == "left" else robot.right_fix_gripper_name
    return {g[0].child_link.get_name() for g in grip if g[0] is not None} | set(fixed)


def object_names(actor):
    names = {actor.get_name()}
    if hasattr(actor, "get_link_dict"):
        names |= set(actor.get_link_dict())
    return names


def snapshot(env, task):
    """Simulator ground truth (not policy observations): joints, TCPs, objects, gripper-object contacts."""
    r = env.robot
    s = {"qL": r.get_left_arm_real_jointState(), "qR": r.get_right_arm_real_jointState(),
         "cmdL": r.get_left_arm_jointState(), "cmdR": r.get_right_arm_jointState(),
         "tcpL": list(map(float, r.get_left_tcp_pose())), "tcpR": list(map(float, r.get_right_tcp_pose())),
         "obj": {n: pose7(getattr(env, n).get_pose()) for n in OBJECTS[task]}, "contact": {}}
    links = {"L": arm_links(r, "left"), "R": arm_links(r, "right")}
    objs = {n: object_names(getattr(env, n)) for n in OBJECTS[task]}
    for c in env.scene.get_contacts():
        a, b = c.bodies[0].entity.name, c.bodies[1].entity.name
        imp = float(sum(np.linalg.norm(pt.impulse) for pt in c.points))
        for side, ls in links.items():
            for n, os_ in objs.items():
                if (a in ls and b in os_) or (b in ls and a in os_):
                    s["contact"][f"{side}-{n}"] = s["contact"].get(f"{side}-{n}", 0.0) + imp
    s["qL"], s["qR"] = [list(map(float, x)) for x in (s["qL"], s["qR"])]
    s["cmdL"], s["cmdR"] = [list(map(float, x)) for x in (s["cmdL"], s["cmdR"])]
    return s


def zaxis(q):
    w, x, y, z = q
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def tilt_deg(q, q0):
    """Rotation of the body z-axis relative to its initial direction (asset frames differ)."""
    return float(np.degrees(np.arccos(np.clip(zaxis(q) @ zaxis(q0), -1, 1))))


def run_expert(task, args, seed):
    env = make_env(task)
    env.setup_demo(now_ep_num=0, seed=seed, **args)
    rec = Recorder(env)
    env.play_once()
    plan_ok, check_ok = bool(env.plan_success), bool(env.check_success())
    rec.restore()
    out = {"seed": seed, "success": plan_ok and check_ok, "plan_success": plan_ok, "check_success": check_ok,
           "n_steps": len(rec.steps), "phases": rec.phases, "final": snapshot(env, task)}
    env.close_env()
    return out, rec.steps


def onset_step(task, phases, arm):
    """First step at which `arm` receives a command in the phase that defines the tested dependency."""
    first = lambda ph: next(p["start"] for p in ph if any(a == arm for _, a in p["active"]))
    if task == "lift_pot":                          # lift: the final phase with both arms moving
        return phases[-1]["start"]
    if task == "handover_block" and arm == "right":  # receiver approach/grasp
        return first(phases)
    return first(phases)                            # independent reaching / giver pickup


def replay(task, args, seed, steps, delay_arm=None, onset=0, delay=0, frame_every=15, video=None):
    env = make_env(task)
    env.setup_demo(now_ep_num=0, seed=seed, **args)
    r = env.robot
    arm_of = lambda c: c[1]
    held, frames, rgb = None, [], []
    n = len(steps) + delay
    for i in range(n):
        own = steps[i] if i < len(steps) else []
        cmds = [c for c in own if arm_of(c) != delay_arm]
        if delay_arm is not None:
            if onset <= i < onset + delay:
                if held is None:
                    held = (r.get_left_arm_jointState() if delay_arm == "left" else r.get_right_arm_jointState())[:-1]
                cmds.append(("arm", delay_arm, (np.array(held, float), np.zeros(len(held)))))
            else:
                j = i if i < onset else i - delay
                cmds += [c for c in (steps[j] if 0 <= j < len(steps) else []) if arm_of(c) == delay_arm]
        if delay_arm is not None:   # stable merge: left before right, recorded order within an arm
            cmds = sorted(cmds, key=lambda c: c[1] != "left")
        for kind, arm, a in cmds:
            (r.set_arm_joints(a[0], a[1], arm) if kind == "arm" else r.set_gripper(a[0], arm, a[1]))
        env.scene.step()
        if i % frame_every == 0 or i == n - 1:
            frames.append({"step": i, **snapshot(env, task)})
            if video is not None:
                env._update_render()
                env.cameras.update_picture()
                rgb.append(env.cameras.get_rgb()["head_camera"]["rgb"])
    ok = bool(env.check_success())
    env.close_env()
    if video is not None and rgb:
        from envs.utils.images_to_video import images_to_video
        images_to_video(np.array(rgb), out_path=video, fps=PHYSICS_HZ / frame_every)
    return {"success": ok, "frames": frames}


def max_tilt(run, o):
    return max(tilt_deg(f["obj"][o][3:], run["frames"][0]["obj"][o][3:]) for f in run["frames"])


def compare(task, base, test, other):
    """Physical effect on the non-delayed arm and the objects, aligned by physics step."""
    b = {f["step"]: f for f in base["frames"]}
    k = "tcpR" if other == "right" else "tcpL"
    dev = [np.linalg.norm(np.array(f[k][:3]) - np.array(b[f["step"]][k][:3])) for f in test["frames"] if f["step"] in b]
    objs = OBJECTS[task]
    return {"success": test["success"], "other_arm_tcp_dev_m_max": float(max(dev or [0.0])),
            "obj_min_z": {o: min(f["obj"][o][2] for f in test["frames"]) for o in objs},
            "obj_max_tilt_deg": {o: max_tilt(test, o) for o in objs},
            "obj_max_tilt_deg_sham": {o: max_tilt(base, o) for o in objs},
            "obj_final_shift_m": {o: float(np.linalg.norm(np.array(test["frames"][-1]["obj"][o][:3])
                                                          - np.array(base["frames"][-1]["obj"][o][:3]))) for o in objs}}


def executor_timing(task, args, seed, steps, frame_every=15, n_actions=12, hold_from=2):
    """Upstream policy executor (take_action, qpos): physics steps per action with and without a left hold."""
    targets, cur = [], {}
    for i, st in enumerate(steps):
        for kind, arm, a in st:
            cur[(kind, arm)] = a[0]
        if i % frame_every == 0 and ("arm", "left") in cur and ("arm", "right") in cur:
            targets.append(np.concatenate([cur[("arm", "left")], [cur.get(("grip", "left"), 1.0)],
                                           cur[("arm", "right")], [cur.get(("grip", "right"), 1.0)]]))
    res = {}
    for cond in ("normal", "left_hold"):
        env = make_env(task)
        env.setup_demo(now_ep_num=0, seed=seed, **args)
        proxy = StepProxy(env.scene)
        env.scene, per, dl = proxy, [], len(env.robot.get_left_arm_jointState()) - 1
        for k, a in enumerate(targets[:n_actions]):
            a = a.copy()
            if cond == "left_hold" and k >= hold_from:
                a[:dl + 1] = targets[hold_from - 1][:dl + 1]
            c0 = proxy.n
            env.take_action(a, action_type="qpos")
            per.append({"physics_steps": proxy.n - c0, "tcpR": list(map(float, env.robot.get_right_tcp_pose()[:3]))})
        env.scene = proxy._scene
        env.close_env()
        res[cond] = per
    return res


def audit(task, args, seed):
    """Static facts: dims, joint order, gripper channels, cameras, observation keys and shapes."""
    env = make_env(task)
    env.setup_demo(now_ep_num=0, seed=seed, **{**args, "data_type": {**args["data_type"], "rgb": True}})
    r, obs = env.robot, env.get_obs()
    shape = lambda v: list(np.shape(v)) if not isinstance(v, dict) else {k: shape(x) for k, x in v.items()}
    val = lambda v: (np.round(v, 4).tolist() if np.size(v) <= 16 else list(np.shape(v))) if hasattr(v, "shape") else v
    cams = {n: {k: val(v) for k, v in c.items()} for n, c in obs["observation"].items()}
    out = {"left_arm_joints": r.left_arm_joints_name, "right_arm_joints": r.right_arm_joints_name,
           "left_gripper": r.left_gripper_name, "right_gripper": r.right_gripper_name,
           "action_dim": len(r.get_left_arm_jointState()) + len(r.get_right_arm_jointState()),
           "action_layout": "[left_arm, left_gripper, right_arm, right_gripper] (take_action slicing)",
           "joint_action_shapes": shape(obs["joint_action"]), "endpose_shapes": shape(obs["endpose"]),
           "cameras": cams, "physics_hz": PHYSICS_HZ, "save_freq": args.get("save_freq"),
           "frame_hz": PHYSICS_HZ / float(args.get("save_freq") or 15),
           "left_gripper_links": sorted(arm_links(r, "left")), "right_gripper_links": sorted(arm_links(r, "right"))}
    env.close_env()
    return out


def main(task, task_config, seeds, out_dir, delays_s=(0.25, 0.5, 1.0, 2.0), video_seed=None, attempts_per_seed=3):
    sys.path.insert(0, os.getcwd())
    os.makedirs(out_dir, exist_ok=True)
    args = load_args(task, task_config)
    report = {"task": task, "config": task_config, "embodiment": args["embodiment"], "delays_s": list(delays_s),
              "audit": audit(task, args, seeds[0]), "episodes": []}
    path = os.path.join(out_dir, f"{task}_{task_config}.json")
    for seed in seeds:
        with open(path, "w") as f:      # written before every episode, so failures are never silent
            json.dump(report, f, indent=1, default=str)
        attempts = []    # cuRobo planning is not deterministic per seed: retry, log every attempt
        for _ in range(attempts_per_seed):
            try:
                ep, steps = run_expert(task, args, seed)
            except Exception as ex:    # unstable scene / planning error: a logged failure, not a skip
                ep, steps = {"seed": seed, "success": False, "error": repr(ex)[:300]}, None
            attempts.append({k: ep.get(k) for k in ("success", "plan_success", "check_success", "n_steps", "error")})
            if ep["success"]:
                break
        ep["attempts"] = attempts
        if not ep["success"]:
            report["episodes"].append({**ep, "replays": None})
            continue
        vid = (lambda tag: os.path.join(out_dir, f"{task}_{seed}_{tag}.mp4")) if seed == video_seed else (lambda tag: None)
        base = replay(task, args, seed, steps, video=vid("sham"))
        ep["sham_success"] = base["success"]
        ep["sham_vs_expert_obj_m"] = {o: float(np.linalg.norm(np.array(base["frames"][-1]["obj"][o][:3])
                                                              - np.array(ep["final"]["obj"][o][:3]))) for o in OBJECTS[task]}
        ep["replays"] = {}
        for arm in ("left", "right"):
            s0 = onset_step(task, ep["phases"], arm)
            for d_s in delays_s:
                D = int(round(d_s * PHYSICS_HZ))
                test = replay(task, args, seed, steps, arm, s0, D, video=vid(f"delay_{arm}_{d_s}s"))
                ep["replays"][f"delay_{arm}_{d_s}s"] = {"onset_step": s0, "delay_steps": D,
                                                       **compare(task, base, test, "right" if arm == "left" else "left")}
        ep["executor_timing"] = executor_timing(task, args, seed, steps)
        report["episodes"].append(ep)
    with open(path, "w") as f:
        json.dump(report, f, indent=1, default=str)
    return report
