"""DuoBench (FR3 Duo, MuJoCo/RCS) rollouts for pretrained LeRobot policies, with a fixed-clock executor.

Fixed clock: the env advances exactly one 30 Hz control step per executed action for both arms. A policy chunk is
queried every `horizon` steps (DuoBench evaluation: 30-step open-loop chunks). An external hold replaces only the
held arm's executed command (joints and gripper frozen at their last executed values); the other arm's command is
the policy's raw action, untouched, and the policy query schedule is identical in sham and hold conditions.
Raw policy actions, executed commands and simulator ground truth are recorded separately.
"""
import os

import numpy as np

ARMS = ("left", "right")


def make_env(task):
    import gymnasium as gym
    import importlib
    import rcs.sim as rs
    from rcs.envs.base import ControlMode, RelativeTo
    mod = importlib.import_module(f"duobench.tasks.{task}")
    cfg_cls = next(getattr(mod, n) for n in dir(mod) if n.endswith("EnvConfig") and n != "SimEnvCreatorConfig")
    cfg = cfg_cls().config()
    cfg.headless, cfg.control_mode, cfg.relative_to = True, ControlMode.JOINTS, RelativeTo.NONE
    cfg.sim_cfg = rs.SimConfig(async_control=True, realtime=False, frequency=30)
    cfg.wrapper_cfg.binary_gripper = True
    return gym.make(f"duobench/{task}", cfg=cfg)


def layout(obs):
    """Per-arm slices of the flat [arm joints, arm gripper] x arms vector, from the observation itself."""
    out, i = {}, 0
    for arm in ARMS:
        n = len(obs[arm]["joints"])
        out[arm] = (slice(i, i + n), i + n)
        i += n + 1
    return out, i


def flat_state(obs):
    return np.concatenate([np.r_[np.asarray(obs[a]["joints"], np.float64), float(np.ravel(obs[a]["gripper"])[0])]
                           for a in ARMS])


def to_batch(obs, instruction, image_shapes):
    """LeRobot batch exactly as the DuoBench/vlagents LeRobot client builds it (uint8 -> resize -> float [0,1])."""
    import torch
    from torchvision.transforms import v2
    batch = {"observation.state": torch.as_tensor(flat_state(obs), dtype=torch.float32), "task": instruction}
    for cam, (_, h, w) in image_shapes.items():
        tf = v2.Compose([v2.ToImage(), v2.Resize((h, w)), v2.ToDtype(torch.float32, scale=True), v2.ToPureTensor()])
        batch[f"observation.images.{cam}"] = tf(np.array(obs["frames"][cam]["rgb"]["data"], copy=True))
    return batch


def image_shapes(pol):
    return {k.removeprefix("observation.images."): tuple(f.shape)
            for k, f in pol.config.input_features.items() if k.startswith("observation.images.")}


def ground_truth(obs, info):
    g = {"stage": int(info.get("stage", -1)), "success": bool(info.get("success", False))}
    for a in ARMS:
        g[f"tcp_{a}"] = np.asarray(obs[a]["tquat"], np.float64)[:3].tolist()
        g[f"grasp_{a}"] = bool(info.get(a, {}).get("is_grasped", False))
        g[f"collision_{a}"] = bool(info.get(a, {}).get("collision", False))
        g[f"width_{a}"] = float(np.ravel(info.get(a, {}).get("gripper_width", [np.nan]))[0])
    return g


def rollout(pol, pre, post, task, seed, max_steps=900, horizon=30, hold=None, video=None, capture=None,
            replay=None, env=None, replan_on_release=False, replan_at=None, prefix=None):
    """One episode. hold=(arm, t0, n_steps[, alpha]); alpha: partner's partial waiting during the hold; t0 is a step or "stage:k" (first step at which stage >= k). replay=recorded executed actions [T, A] (no policy queries).
    replan_on_release: query afresh when a hold ends and execute that chunk from its first step (default False = fixed
    clock: the chunk index keeps running during the hold). replan_at: one extra query at that step (matched sham).
    prefix: executed commands replayed (no query) for t < len(prefix); the policy takes over at len(prefix) with a
    fresh query (phase-isolated branch replay, wsp.g4s1).

    capture: module names whose inputs are recorded at every query (with the exact input batches), for offline
    counterfactual contrasts. Returns arrays/lists; `chunks` holds (step, normalized, physical chunk) per query.
    """
    from . import policy as P
    own = env is None
    env = env or make_env(task)
    obs, info = env.reset(seed=seed)
    if pol is not None:   # per-episode policy RNG (pi0.5 samples flow-matching noise per query): original and edited
        import torch      # runs of a seed then share the same noise sequence; ACT inference draws no random numbers
        torch.manual_seed(int(seed))
    lay, dim = layout(obs)
    instr, shapes = info.get("instruction", ""), (image_shapes(pol) if pol is not None else {})
    rec = {"raw": [], "exec": [], "state": [], "gt": [], "chunks": []}
    frames, chunk, last, start, qt = [], None, None, None, 0
    for t in range(max_steps):
        stage = int(info.get("stage", 0))
        if replay is not None:
            if t >= len(replay):
                break
            raw = np.asarray(replay[t], np.float64)
        elif prefix is not None and t < len(prefix):
            raw = np.asarray(prefix[t], np.float64)
        else:
            release = (replan_on_release and start is not None and t == start + hold[2]) or t == replan_at
            if chunk is None or t - qt >= horizon or release:
                qt = t
                if release:
                    rec["replanned_at"] = t
                batch = to_batch(obs, instr, shapes)
                if capture:
                    with P.Capture(pol, capture) as cap:
                        norm, phys = P.infer(pol, pre, post, batch)
                    rec.setdefault("acts", []).append({n: v[-1][0].float() for n, v in cap.data.items()})
                    rec.setdefault("batches", []).append({k: v for k, v in batch.items()})
                else:
                    norm, phys = P.infer(pol, pre, post, batch)
                rec["chunks"].append((t, norm.astype(np.float32), phys.astype(np.float32)))
                chunk = phys
            raw = chunk[t - qt]
        ex = raw.copy()
        if hold is not None and start is None and (t >= hold[1] if isinstance(hold[1], int)
                                                   else rec["gt"] and stage >= int(hold[1].split(":")[1])):
            start = t
        if hold is not None and last is not None and start is not None and t < start + hold[2]:
            for a in (ARMS if hold[0] == "both" else (hold[0],)):   # "both": physical oracle (partner waits exactly)
                js, gi = lay[a]
                ex[js], ex[gi] = last[js], last[gi]
            if len(hold) > 3 and hold[0] in ARMS:   # partial waiting (dose-response): the partner executes (1 - alpha)
                js, gi = lay[ARMS[1 - ARMS.index(hold[0])]]   # of each planned increment; 1 = oracle, 0 = plain hold
                r = list(range(js.start, js.stop)) + [gi]
                ex[r] = last[r] + (1.0 - float(hold[3])) * (raw[r] - prev[r])
        prev = raw
        rec["raw"].append(raw)
        rec["exec"].append(ex)
        rec["state"].append(flat_state(obs))
        rec["gt"].append(ground_truth(obs, info))
        if video is not None:
            frames.append(np.asarray(obs["frames"]["head"]["rgb"]["data"])[::4, ::4].copy())
        act = {a: {"joints": ex[lay[a][0]].astype(np.float64), "gripper": np.array([ex[lay[a][1]]], np.float32)}
               for a in ARMS}
        obs, _, term, trunc, info = env.step(act)
        last = ex
        if term or trunc:
            break
    rec["gt"].append(ground_truth(obs, info))
    rec["state"].append(flat_state(obs))
    if own:
        env.close()
    if video is not None and frames:
        write_video(frames, video, fps=30)
    rec["hold_start"] = start
    rec["success"] = bool(rec["gt"][-1]["success"])
    rec["max_stage"] = max(g["stage"] for g in rec["gt"])
    rec["layout"] = {a: [lay[a][0].start, lay[a][0].stop, lay[a][1]] for a in ARMS}
    for k in ("raw", "exec", "state"):
        rec[k] = np.asarray(rec[k], np.float64)
    return rec


def write_video(frames, path, fps=30):
    import av
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with av.open(path, "w") as c:
        s = c.add_stream("libx264", rate=fps)
        s.height, s.width, s.pix_fmt = frames[0].shape[0], frames[0].shape[1], "yuv420p"
        for f in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


def arm_rows(rec, arm):
    a, b, g = rec["layout"][arm]
    return list(range(a, b)) + [g]


def delay_probe(pol, pre, post, task, seed, arm, delay_steps, t0=0, capture=("model.action_head",), env=None, sham=None):
    """Sham vs one-arm hold from t0. Returns both rollouts and the offline contrast of the OTHER arm's chunk
    at the first query inside the hold window, where only the held arm (state + pixels) differs physically."""
    sham = sham or rollout(pol, pre, post, task, seed, capture=capture, env=env)
    held = rollout(pol, pre, post, task, seed, hold=(arm, t0, delay_steps), capture=capture, env=env)
    other = "right" if arm == "left" else "left"
    rows, own = arm_rows(sham, other), arm_rows(sham, arm)
    h0 = held["hold_start"] if held["hold_start"] is not None else 10 ** 9
    qs = [i for i, (t, _, _) in enumerate(sham["chunks"]) if h0 < t <= h0 + delay_steps and i < len(held["chunks"])]
    pairs = []
    for i in qs:
        t = sham["chunks"][i][0]
        ds = np.abs(held["state"][t] - sham["state"][t])
        pairs.append({"query": i, "step": t, "other_state_diff": float(ds[rows].max()), "held_state_diff": float(ds[own].max()),
                      "other_chunk_diff_max": float(np.abs(held["chunks"][i][2][:, rows] - sham["chunks"][i][2][:, rows]).max()),
                      "other_plan_disp_sham": float(np.linalg.norm(sham["chunks"][i][2][29, rows[:-1]] - sham["chunks"][i][2][0, rows[:-1]])),
                      "other_plan_disp_held": float(np.linalg.norm(held["chunks"][i][2][29, rows[:-1]] - held["chunks"][i][2][0, rows[:-1]]))})
    return sham, held, pairs


def first_steps(rec):
    st = [g["stage"] for g in rec["gt"]]
    return {k: (st.index(k) if k in st else None) for k in range(max(st) + 1)}


def event_timeline(rec, giver="right", receiver="left"):
    """Handover events from ground truth: first giver grasp, first receiver grasp, first giver open command after
    its grasp, and whether that release happened while the receiver did not hold the object (premature).
    The open command value is the giver's gripper state at reset (empty hand), not an assumed convention."""
    gi = rec["layout"][giver][2]
    open_val = rec["state"][0][gi]
    g_grasp = next((t for t, g in enumerate(rec["gt"]) if g[f"grasp_{giver}"]), None)
    r_grasp = next((t for t, g in enumerate(rec["gt"]) if g[f"grasp_{receiver}"]), None)
    rel = None
    if g_grasp is not None:
        rel = next((t for t in range(g_grasp, len(rec["exec"])) if abs(rec["exec"][t][gi] - open_val) < 0.5), None)
    premature = rel is not None and not rec["gt"][rel][f"grasp_{receiver}"]
    return {"giver_grasp": g_grasp, "receiver_grasp": r_grasp, "giver_release": rel, "premature_release": premature}


def _freeze_shift(ex, out, idx, t0, n):
    src = np.vstack([ex[:, idx], np.repeat(ex[-1:, idx], n, 0)])
    out[t0:t0 + n, idx] = ex[max(t0 - 1, 0), idx]
    out[t0 + n:, idx] = src[t0:len(out) - n]


def shifted_commands(exec_cmds, lay, arm, t0, n, other_wait=None):
    """Open-loop physical-necessity control on recorded commands. The held arm is frozen for n steps at t0 and then
    replayed n steps late. The other arm is unchanged, or, with other_wait=t_w, frozen for the same n steps at t_w
    (e.g. after its own grasp) so that later joint phases (a shared lift) stay synchronized while its earlier phase
    (its grasp) happens on the original schedule. Tail is padded with the last command."""
    ex = np.asarray(exec_cmds, np.float64)
    out = np.vstack([ex, np.repeat(ex[-1:], n, 0)])
    idx = {a: list(range(lay[a][0].start, lay[a][0].stop)) + [lay[a][1]] for a in ARMS}
    _freeze_shift(ex, out, idx[arm], t0, n)
    if other_wait is not None:
        _freeze_shift(ex, out, idx["right" if arm == "left" else "left"], other_wait, n)
    return out


def grasp_step(rec, arm):
    return next((t for t, g in enumerate(rec["gt"]) if g[f"grasp_{arm}"]), None)


def summary(rec):
    return {"success": rec["success"], "max_stage": rec["max_stage"], "first": first_steps(rec), "steps": len(rec["exec"]),
            "grasp_left": grasp_step(rec, "left"), "grasp_right": grasp_step(rec, "right"),
            "events": event_timeline(rec), "hold_start": rec["hold_start"]}


def _save(path, runs, cap):
    arrays = {}
    for k, r in runs.items():
        arrays.update({f"{k}_t": np.array([c[0] for c in r["chunks"]]), f"{k}_norm": np.stack([c[1] for c in r["chunks"]]),
                       f"{k}_phys": np.stack([c[2] for c in r["chunks"]]), f"{k}_state": r["state"],
                       f"{k}_exec": r["exec"], f"{k}_raw": r["raw"]})
        if r.get("acts"):
            arrays[f"{k}_h"] = np.stack([a[cap[0]][0].numpy() for a in r["acts"]])
    np.savez_compressed(path, **arrays)


def main(args):
    """`wsp duo {baseline|sham|approach|stage|necessity}`: one JSON line per seed (+ npz of chunks/activations for probes)."""
    import json
    from . import policy as P
    env, cap = make_env(args.task), (args.capture,)
    os.makedirs(args.out, exist_ok=True)
    if args.mode == "necessity":         # open-loop replays of recorded sham commands; no policy involved
        lay, _ = layout(env.reset(seed=0)[0])
        for s in range(args.seeds[0], args.seeds[1]):
            f = os.path.join(args.out, f"{args.task}_s{s}.npz")
            if not os.path.exists(f):
                continue
            ex = np.load(f)["sham_exec"]
            res = {"seed": s, "replay": summary(rollout(None, None, None, args.task, s, replay=ex, env=env)), "tests": {}}
            base = res["replay"]
            for arm in ARMS:
                other = "right" if arm == "left" else "left"
                tw = base[f"grasp_{other}"]          # other arm waits only after its own (on-time) grasp
                for d in args.delays:
                    r = rollout(None, None, None, args.task, s, replay=shifted_commands(ex, lay, arm, args.t0, d), env=env)
                    res["tests"][f"shift_{arm}_{d}"] = summary(r)
                    if tw is not None:
                        r = rollout(None, None, None, args.task, s, env=env,
                                    replay=shifted_commands(ex, lay, arm, args.t0, d, other_wait=tw + 10))
                        res["tests"][f"shift_{arm}_{d}_other_waits_after_grasp"] = summary(r)
            print(json.dumps(res, default=str), flush=True)
        return
    pol, pre, post = P.load(args.checkpoint, args.kind)
    for s in range(args.seeds[0], args.seeds[1]):
        if args.mode == "baseline":
            r = rollout(pol, pre, post, args.task, s, horizon=args.horizon, max_steps=args.max_steps, env=env)
            print(json.dumps({"seed": s, "horizon": args.horizon, **summary(r)}, default=str), flush=True)
            continue
        sham = rollout(pol, pre, post, args.task, s, capture=cap, env=env, max_steps=args.max_steps)
        res, runs = {"seed": s, "sham": summary(sham), "tests": {}}, {"sham": sham}
        if args.mode == "sham":          # record only the unperturbed episode (calibration/validation inputs)
            plan = []
        elif args.mode == "approach":    # hold each arm from step 0 (independent approach phase)
            plan = [(arm, 0, d) for arm in ARMS for d in args.delays]
        else:                            # stage-triggered: receiver hold at handover stage; giver hold after release
            ev = event_timeline(sham)
            plan = [("left", "stage:2", d) for d in args.delays if sham["max_stage"] >= 2]
            if ev["giver_release"] is not None:
                plan.append(("right", ev["giver_release"] + 15, args.delays[-1]))
        for arm, t0, d in plan:
            _, held, pairs = delay_probe(pol, pre, post, args.task, s, arm, d, t0=t0, capture=cap, env=env, sham=sham)
            key = f"hold_{arm}_{t0}_{d}"
            res["tests"][key], runs[key] = {**summary(held), "pairs": pairs}, held
        print(json.dumps(res, default=str), flush=True)
        _save(os.path.join(args.out, f"{args.task}_s{s}.npz"), runs, cap)


def _arm_state_index(sim, arm):
    """Indices of one arm's (robot + gripper) joint positions and velocities in Sim.get_state(), from its schema."""
    sch = sim.get_state_schema()
    qp, qv, nq = [], [], sum(int(x) for x in sch["qpos_sizes"])
    op = ov = 0
    for name, sp, sv in zip(sch["joint_names"], sch["qpos_sizes"], sch["qvel_sizes"]):
        if name.startswith((f"robot{arm}_", f"gripper{arm}_")):
            qp += list(range(op, op + int(sp)))
            qv += list(range(nq + ov, nq + ov + int(sv)))
        op, ov = op + int(sp), ov + int(sv)
    return qp, qv


def states_along(env, seed, exec_cmds, steps):
    """Replay recorded commands and snapshot Sim.get_state() (and the previous command) at the requested steps."""
    obs, info = env.reset(seed=seed)
    lay, _ = layout(obs)
    sim, want, out = env.unwrapped.sim, sorted(set(steps)), {}
    for t in range(max(want) + 1):
        if t in want:
            out[t] = (sim.get_state().copy(), np.asarray(exec_cmds[max(t - 1, 0)], np.float64))
        e = exec_cmds[t]
        env.step({a: {"joints": e[lay[a][0]], "gripper": np.array([e[lay[a][1]]], np.float32)} for a in ARMS})
    return out, lay, info.get("instruction", "")


def counterfactual_obs(env, state, prev_cmd, lay, arm=None, donor=None):
    """Render an observation from a stored simulator state, optionally with `arm`'s joint configuration replaced by
    the donor state's (velocities zeroed). Both arms are commanded to hold their current joints for one 30 Hz step
    so the cameras capture the scene; the identical procedure without replacement gives the matched base."""
    sim = env.unwrapped.sim
    st = np.array(state, copy=True)
    cmd = np.array(prev_cmd, copy=True)
    if arm is not None:
        qp, qv = _arm_state_index(sim, arm)
        st[qp], st[qv] = donor[0][qp], 0.0
        js, gi = lay[arm]
        cmd[gi] = donor[1][gi]
    sim.set_state(st)
    cur = {a: np.asarray(sim.get_state()[_arm_state_index(sim, a)[0][: lay[a][0].stop - lay[a][0].start]]) for a in ARMS}
    act = {a: {"joints": cur[a], "gripper": np.array([cmd[lay[a][1]]], np.float32)} for a in ARMS}
    obs, _, _, _, info = env.step(act)
    return obs, info
