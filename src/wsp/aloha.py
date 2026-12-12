"""Gym-ALOHA (dual 6-DoF ViperX, MuJoCo) rollouts for pretrained LeRobot ACT: fixed-clock executor, one-arm holds.

Action/state layout (14-D): [left_joint_0..5, left_gripper, right_joint_0..5, right_gripper], 50 Hz, 400 steps.
Stage = the environment's dense reward level (transfer_cube: 1 right touches cube, 2 right lifts, 3 left touches
while right holds, 4 transferred; insertion: 1 both touch, 2 both grasp, 3 peg touches socket, 4 inserted).
A hold freezes one arm's executed command; the policy query schedule is identical in sham and held runs.
This module also implements the platform interface the generic lab and contrast builder use (same names as
duobench.py: make_env, rollout, shifted_commands, states_along, counterfactual_obs, to_batch, image_shapes).
"""
import json
import os

import numpy as np

from . import duobench as _duo

HZ, STEPS, HORIZON = 50, 400, 100
ARMS = ("left", "right")
LAYOUT = {"left": (slice(0, 6), 6), "right": (slice(7, 13), 13)}
QPOS = {"left": list(range(0, 8)), "right": list(range(8, 16))}   # 6 joints + 2 fingers per arm (qvel identical)
ENVS = {"transfer_cube": "gym_aloha/AlohaTransferCube-v0", "insertion": "gym_aloha/AlohaInsertion-v0"}
# ACT encoder sequence for one 480x640 camera: latent, state, 15x20 ResNet-18 tokens
TOKEN_GROUPS = {"latent": slice(0, 1), "state": slice(1, 2), "top": slice(2, 302)}


def make_env(task):
    import gymnasium as gym
    import gym_aloha  # noqa: F401  (registers the environments)
    return gym.make(ENVS[task.removeprefix("aloha_")], obs_type="pixels_agent_pos", max_episode_steps=STEPS)


def flat_state(obs):
    return np.asarray(obs["agent_pos"], np.float64)


def image_shapes(pol):
    return {k.removeprefix("observation.images."): tuple(f.shape)
            for k, f in pol.config.input_features.items() if k.startswith("observation.images.")}


def to_batch(obs, instruction=None, image_shapes=None):
    import torch
    img = torch.from_numpy(np.ascontiguousarray(obs["pixels"]["top"])).permute(2, 0, 1).float() / 255.0
    return {"observation.images.top": img, "observation.state": torch.from_numpy(flat_state(obs)).float()}


def _physics(env):
    return env.unwrapped._env.physics


def ground_truth(env, reward):
    """Stage = reward level; grasp_<arm> = a finger of that arm touches a non-robot, non-table body;
    collision_<arm> = that arm touches the other arm."""
    ph = _physics(env)
    m, g = ph.model, {"stage": int(reward), "success": int(reward) >= 4}
    touch, coll = {a: False for a in ARMS}, {a: False for a in ARMS}
    for i in range(ph.data.ncon):
        c = ph.data.contact[i]
        n1, n2 = m.id2name(c.geom1, "geom") or "", m.id2name(c.geom2, "geom") or ""
        for a in ARMS:
            for x, y in ((n1, n2), (n2, n1)):
                if x.startswith(f"vx300s_{a}/") and "finger" in x and "vx300s" not in y and "table" not in y:
                    touch[a] = True
                if x.startswith(f"vx300s_{a}/") and y.startswith("vx300s_") and not y.startswith(f"vx300s_{a}/"):
                    coll[a] = True
    g.update({f"grasp_{a}": touch[a] for a in ARMS}, **{f"collision_{a}": coll[a] for a in ARMS})
    return g


def rollout(pol, pre, post, task, seed, horizon=HORIZON, hold=None, env=None, replay=None, max_steps=STEPS, video=None,
            replan_on_release=False, replan_at=None, trace=None, prefix=None, **_):
    """hold = (arm, t0, n_steps[, alpha]); t0 is a step or "stage:k"; alpha: the partner's partial waiting during the
    hold (it executes (1 - alpha) of each planned increment, as in duobench.rollout). replay = executed commands [T, 14] (no policy).
    replan_on_release: query the policy afresh when a hold ends and execute that chunk from its first step (default
    False = fixed clock: the chunk index keeps running during the hold, so the held arm's command jumps at release).
    replan_at: one extra query at that step (the matched sham for a replanned held run: same query schedule).
    trace: optional callable(env) recorded before every step and at the end (task-space metrics, wsp.taskspace).
    prefix: executed commands replayed (no policy query) for t < len(prefix); the policy takes over at len(prefix) with
    a fresh query (phase-isolated branch replay, wsp.g4s1)."""
    from . import policy as P
    own = env is None
    env = env or make_env(task)
    obs, _ = env.reset(seed=seed)
    if pol is not None:   # per-episode policy RNG (pi0.5 samples flow-matching noise per query): original and edited
        import torch      # runs of a seed then share the same noise sequence; ACT inference draws no random numbers
        torch.manual_seed(int(seed))
    rec, chunk, last, start, stage, reward, qt = {"exec": [], "gt": []}, None, None, None, 0, 0.0, 0
    prev = None
    for t in range(max_steps):
        if replay is not None:
            if t >= len(replay):
                break
            ex = np.asarray(replay[t], np.float64).copy()
        elif prefix is not None and t < len(prefix):
            ex = np.asarray(prefix[t], np.float64).copy()
        else:
            release = (replan_on_release and start is not None and t == start + hold[2]) or t == replan_at
            if chunk is None or t - qt >= horizon or release:
                chunk, qt = P.infer(pol, pre, post, to_batch(obs))[1], t
                rec.setdefault("queries", []).append(t)
                if release:
                    rec["replanned_at"] = t
            ex = np.asarray(chunk[t - qt], np.float64).copy()
        raw = ex.copy()
        if hold is not None and start is None and (t >= hold[1] if isinstance(hold[1], int)
                                                   else stage >= int(hold[1].split(":")[1])):
            start = t
        if hold is not None and start is not None and last is not None and t < start + hold[2]:
            for a in (ARMS if hold[0] == "both" else (hold[0],)):   # "both": physical oracle (partner waits exactly)
                js, gi = LAYOUT[a]
                ex[js], ex[gi] = last[js], last[gi]
            if len(hold) > 3 and hold[0] in ARMS and prev is not None:   # partial waiting (dose-response)
                js, gi = LAYOUT[ARMS[1 - ARMS.index(hold[0])]]
                r = list(range(js.start, js.stop)) + [gi]
                ex[r] = last[r] + (1.0 - float(hold[3])) * (raw[r] - prev[r])
        prev = raw
        rec["gt"].append(ground_truth(env, reward))
        if trace is not None:
            rec.setdefault("trace", []).append(trace(env))
        if video is not None:
            rec.setdefault("frames", []).append(np.asarray(obs["pixels"]["top"])[::2, ::2].copy())
        obs, reward, term, trunc, _ = env.step(ex.astype(np.float32))
        stage = max(stage, int(reward))
        rec["exec"].append(ex)
        last = ex
        if term or trunc:
            break
    rec["gt"].append(ground_truth(env, reward))
    if trace is not None:
        rec.setdefault("trace", []).append(trace(env))
    if own:
        env.close()
    if video is not None and rec.get("frames"):
        _duo.write_video(rec.pop("frames"), video, fps=HZ)
    st = [g["stage"] for g in rec["gt"]]
    rec.update(exec=np.asarray(rec["exec"]), hold_start=start, success=max(st) >= 4, max_stage=max(st),
               first={k: next((t for t, s in enumerate(st) if s >= k), None) for k in range(1, 5)},
               layout={a: [LAYOUT[a][0].start, LAYOUT[a][0].stop, LAYOUT[a][1]] for a in ARMS})
    return rec


shifted_commands = _duo.shifted_commands   # same open-loop necessity control (frozen, then replayed late)


def states_along(env, seed, exec_cmds, steps):
    """Replay recorded commands; snapshot (qpos, qvel) and the previous command at the requested steps."""
    env.reset(seed=seed)
    ph, want, out = _physics(env), sorted(set(steps)), {}
    for t in range(max(want) + 1):
        if t in want:
            out[t] = ((ph.data.qpos.copy(), ph.data.qvel.copy()), np.asarray(exec_cmds[max(t - 1, 0)], np.float64))
        env.step(np.asarray(exec_cmds[t], np.float32))
    return out, LAYOUT, ""


def counterfactual_obs(env, state, prev_cmd, lay, arm=None, donor=None):
    """Render an observation from a stored state, optionally with `arm`'s joints and fingers replaced by the
    donor state's (velocities zeroed); both arms then hold their current joints for one 50 Hz step."""
    ph = _physics(env)
    qp, qv = state[0].copy(), state[1].copy()
    cmd = np.array(prev_cmd, copy=True)
    if arm is not None:
        qp[QPOS[arm]], qv[QPOS[arm]] = donor[0][0][QPOS[arm]], 0.0
        cmd[lay[arm][1]] = donor[1][lay[arm][1]]
    with ph.reset_context():
        ph.data.qpos[:], ph.data.qvel[:] = qp, qv
    act = cmd.copy()
    for a in ARMS:
        act[lay[a][0]] = qp[QPOS[a][:6]]
    obs, _, _, _, info = env.step(act.astype(np.float32))
    return obs, info


def main(task, checkpoint, seeds, out, horizon=HORIZON, holds=()):
    """Baseline (holds empty) or paired sham/hold probes: holds = [(arm, trigger, seconds), ...]."""
    from . import policy as P
    pol, pre, post = P.load(checkpoint, "act")
    env = make_env(task)
    keep = ("seed", "success", "max_stage", "first", "hold_start")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "a") as f:
        for s in range(*seeds):
            r = rollout(pol, pre, post, task, s, horizon, env=env)
            row = {"sham": {"seed": s, **{k: r[k] for k in keep[1:]}, "steps": len(r["exec"])}}
            for arm, trig, sec in holds:
                t0 = 0 if trig == "start" else int(trig) if str(trig).isdigit() else trig
                h = rollout(pol, pre, post, task, s, horizon, (arm, t0, int(sec * HZ)), env)
                row[f"hold_{arm}_{trig}_{sec}"] = {"seed": s, **{k: h[k] for k in keep[1:]}, "steps": len(h["exec"])}
            f.write(json.dumps(row) + "\n")
            f.flush()
    env.close()
