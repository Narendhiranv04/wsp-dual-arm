"""Gym-ALOHA (dual 6-DoF ViperX, MuJoCo) rollouts for pretrained LeRobot ACT: fixed-clock executor, one-arm holds.

Action/state layout (14-D): [left_joint_0..5, left_gripper, right_joint_0..5, right_gripper], 50 Hz, 400 steps.
Stage = the environment's dense reward level (transfer_cube: 1 right touches cube, 2 right lifts, 3 left touches
while right holds, 4 transferred; insertion: 1 both touch, 2 both grasp, 3 peg touches socket, 4 inserted).
A hold freezes one arm's executed command; the policy query schedule is identical in sham and held runs.
"""
import json
import os

import numpy as np

HZ, STEPS = 50, 400
LAYOUT = {"left": (slice(0, 6), 6), "right": (slice(7, 13), 13)}
ENVS = {"transfer_cube": "gym_aloha/AlohaTransferCube-v0", "insertion": "gym_aloha/AlohaInsertion-v0"}


def make_env(task):
    import gymnasium as gym
    import gym_aloha  # noqa: F401  (registers the environments)
    return gym.make(ENVS[task], obs_type="pixels_agent_pos", max_episode_steps=STEPS)


def to_batch(obs):
    import torch
    img = torch.from_numpy(np.ascontiguousarray(obs["pixels"]["top"])).permute(2, 0, 1).float()[None] / 255.0
    return {"observation.images.top": img, "observation.state": torch.from_numpy(obs["agent_pos"]).float()[None]}


def rollout(pol, pre, post, task, seed, horizon=100, hold=None, env=None):
    """hold = (arm, t0, n_steps); t0 is a step or "stage:k" (first step whose reward level is >= k)."""
    from . import policy as P
    own = env is None
    env = env or make_env(task)
    obs, _ = env.reset(seed=seed)
    rec, chunk, last, start, stage = {"exec": [], "stage": []}, None, None, None, 0
    for t in range(STEPS):
        if t % horizon == 0:
            chunk = P.infer(pol, pre, post, to_batch(obs))[1]
        ex = np.asarray(chunk[t % horizon], np.float64).copy()
        if hold is not None and start is None and (t >= hold[1] if isinstance(hold[1], int)
                                                   else stage >= int(hold[1].split(":")[1])):
            start = t
        if hold is not None and start is not None and last is not None and t < start + hold[2]:
            js, gi = LAYOUT[hold[0]]
            ex[js], ex[gi] = last[js], last[gi]
        obs, reward, term, trunc, _ = env.step(ex.astype(np.float32))
        stage = max(stage, int(reward))
        rec["exec"].append(ex)
        rec["stage"].append(int(reward))
        last = ex
        if term or trunc:
            break
    if own:
        env.close()
    first = {k: next((t for t, s in enumerate(rec["stage"]) if s >= k), None) for k in range(1, 5)}
    return {"seed": seed, "success": max(rec["stage"]) >= 4, "max_stage": max(rec["stage"]), "first": first,
            "hold_start": start, "steps": len(rec["stage"])}


def main(task, checkpoint, seeds, out, horizon=100, holds=()):
    """Baseline (holds empty) or paired sham/hold probes: holds = [(arm, trigger, seconds), ...]."""
    from . import policy as P
    pol, pre, post = P.load(checkpoint, "act")
    env = make_env(task)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "a") as f:
        for s in range(*seeds):
            row = {"sham": rollout(pol, pre, post, task, s, horizon, env=env)}
            for arm, trig, sec in holds:
                t0 = 0 if trig == "start" else int(trig) if str(trig).isdigit() else trig
                row[f"hold_{arm}_{trig}_{sec}"] = rollout(pol, pre, post, task, s, horizon, (arm, t0, int(sec * HZ)), env)
            f.write(json.dumps(row) + "\n")
            f.flush()
    env.close()
