"""RoboTwin 2.0 pi0.5 (aloha_agilex, joint) native inference via OpenPI (JAX). Inference only; nothing trains.

Checkpoint: TianxingChen/RoboTwin2.0 cotrain_ckpt/Pi_05/RoboTwin-lerobot_v30-aloha_agilex-joint-0 (step 29999,
Orbax params + assets/RoboTwin_lerobot_v30/norm_stats.json). The name follows the XPolicyLab Pi_05 convention
<bench>-<ckpt>-<env_cfg>-<action>-<seed>, so the matching model/transform config is XPolicyLab Pi_05's
`pi05_base_aloha_full_sim_*` TrainConfig: Pi0Config(pi05=True) (action_dim 32, action_horizon 50,
max_token_len 200), LeRobotAlohaDataConfig (AlohaInputs/Outputs, adapt_to_pi False, delta joint actions with
absolute grippers, mask (6, -1, 6, -1)), with norm stats taken from the checkpoint's own assets (as XPolicyLab
Pi_05 model.py does). Observation: state 14-D [left 6 joints, left gripper, right 6 joints, right gripper];
images cam_high / cam_left_wrist / cam_right_wrist (uint8, CHW or HWC); prompt = task instruction.

Run inside the OpenPI env (vendored openpi on PYTHONPATH):
    python -m wsp.robotwin_pi05 forward --ckpt <dir>/29999 [--n 5]
"""
import argparse
import json
import os
import time

import numpy as np

TRAIN_CONFIG = "pi05_base_aloha_full_sim_arx-x5_seed_0"
ASSET_ID = "RoboTwin_lerobot_v30"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def load(ckpt_dir, train_config=TRAIN_CONFIG, asset_id=ASSET_ID, num_steps=10, norm_dir=None, device=None):
    """Trained policy with the checkpoint's own norm stats (or those of `norm_dir`, e.g. the JAX checkpoint for its
    PyTorch conversion, which openpi detects by model.safetensors)."""
    from openpi.policies import policy_config as _pc
    from openpi.shared import normalize as _norm
    from openpi.training import config as _config
    cfg = _config.get_config(train_config)
    norm = _norm.load(os.path.join(norm_dir or ckpt_dir, "assets", asset_id))
    kw = {"pytorch_device": device} if device else {}
    return _pc.create_trained_policy(cfg, ckpt_dir, norm_stats=norm, sample_kwargs={"num_steps": num_steps}, **kw), cfg


def describe(cfg):
    m = cfg.model
    return {"train_config": cfg.name, "model": type(m).__name__, "pi05": bool(getattr(m, "pi05", False)),
            "action_dim": m.action_dim, "action_horizon": m.action_horizon, "max_token_len": m.max_token_len,
            "paligemma_variant": getattr(m, "paligemma_variant", None),
            "action_expert_variant": getattr(m, "action_expert_variant", None), "dtype": getattr(m, "dtype", None)}


def synthetic_obs(rng, hw=(240, 320), prompt="lift the pot with both arms"):
    return {"state": rng.uniform(-0.5, 0.5, 14).astype(np.float32),
            "images": {c: rng.integers(0, 256, (3, *hw), dtype=np.uint8) for c in CAMERAS}, "prompt": prompt}


def gpu_peak_bytes():
    import jax
    st = jax.devices()[0].memory_stats() or {}
    return st.get("peak_bytes_in_use")


def forward(ckpt_dir, n=5, seed=0):
    t0 = time.time()
    policy, cfg = load(ckpt_dir)
    load_s = time.time() - t0
    rng, times, out = np.random.default_rng(seed), [], None
    for _ in range(n):
        obs = synthetic_obs(rng)
        t = time.time()
        out = policy.infer(obs)
        times.append(time.time() - t)
    a = np.asarray(out["actions"])
    return {**describe(cfg), "load_s": round(load_s, 1), "chunk_shape": list(a.shape),
            "first_call_s": round(times[0], 2), "steady_call_s": round(float(np.median(times[1:] or times)), 3),
            "finite": bool(np.isfinite(a).all()), "action_abs_max": float(np.abs(a).max()),
            "gpu_peak_bytes": gpu_peak_bytes()}


def parity(jax_dir, pt_dir, n=4, seed=0):
    """JAX checkpoint vs its PyTorch conversion on the same observations and the same flow-matching noise (CPU):
    the PyTorch copy is the one an edit would be fitted on and served from, so it must reproduce the served model."""
    pj, cfg = load(jax_dir)
    pp, _ = load(pt_dir, norm_dir=jax_dir, device="cpu")
    rng, rows = np.random.default_rng(seed), []
    for _ in range(n):
        obs = synthetic_obs(rng)
        noise = rng.standard_normal((cfg.model.action_horizon, cfg.model.action_dim)).astype(np.float32)
        aj, ap = np.asarray(pj.infer(obs, noise=noise)["actions"]), np.asarray(pp.infer(obs, noise=noise)["actions"])
        d = np.abs(aj - ap)
        rows.append({"max_abs_diff": float(d.max()), "rms_diff": float(np.sqrt((d ** 2).mean())),
                     "rms_action": float(np.sqrt((aj ** 2).mean())), "rel_rms": float(np.sqrt((d ** 2).mean()) /
                                                                             max(np.sqrt((aj ** 2).mean()), 1e-12))})
    return {"jax": jax_dir, "pytorch": pt_dir, "observations": "synthetic (uniform state, random images)",
            "same_noise": True, "per_obs": rows, "max_rel_rms": max(r["rel_rms"] for r in rows)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["forward", "parity"])
    p.add_argument("--ckpt", required=True)
    p.add_argument("--pt", help="parity: PyTorch conversion dir (model.safetensors)")
    p.add_argument("--n", type=int, default=5)
    a = p.parse_args(argv)
    print(json.dumps(forward(a.ckpt, a.n) if a.mode == "forward" else parity(a.ckpt, a.pt, a.n), default=str))


if __name__ == "__main__":
    main()
