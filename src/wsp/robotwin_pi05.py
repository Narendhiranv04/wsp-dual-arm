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


def lab_noise(horizon=50, dim=32):
    """The lab's fixed flow-matching noise (pi05.noise: torch generator seed 0), as a numpy array [horizon, dim]."""
    import torch
    return torch.randn((1, horizon, dim), generator=torch.Generator().manual_seed(0), dtype=torch.float32)[0].numpy()


def inputs(ckpt_dir, src_dir, out_dir, task, split, horizon=50, env_cfg="aloha_agilex", xpl_root=None):
    """Client captures (robotwin_pairs) -> the lab's pi0.5 pair files (pi05.save_pairs format, G3.1 onset naming).
    Each captured dict goes through the server's own encoding (XPolicyLab Pi_05 `encode_obs`) and openpi's own input
    transforms; images (uint8, CHW, 224) and prompt tokens with the discretized state are stored exactly. With the
    fixed lab noise, the served (JAX) model's physical chunk gives `resp` and its model-space chunk is stored for the
    replay parity check (`ref_<split>.npz`). Nothing trains."""
    import glob
    import gzip
    import pickle
    import sys
    sys.path.insert(0, xpl_root or os.getcwd())
    from XPolicyLab.policy.Pi_05.model import encode_obs
    from XPolicyLab.utils.process_data import get_robot_action_dim_info
    from . import pi05 as PI
    pol, cfg = load(ckpt_dir)
    info, noise, model_out = get_robot_action_dim_info(env_cfg), lab_noise(cfg.model.action_horizon,
                                                                            cfg.model.action_dim), []
    orig = pol._sample_actions
    pol._sample_actions = lambda *a, **k: (lambda o: (model_out.append(np.asarray(o)[0]), o)[1])(orig(*a, **k))
    cams = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")

    def sample(x):
        enc = encode_obs(x, "joint", info)
        t = pol._input_transform(dict(enc, images=dict(enc["images"])))
        img = np.stack([np.asarray(t["image"][c]) for c in cams])
        img = img if img.shape[1] == 3 else img.transpose(0, 3, 1, 2)
        if img.dtype != np.uint8:
            raise ValueError(f"transformed image dtype {img.dtype}: expected uint8")
        phys = np.asarray(pol.infer(enc, noise=noise)["actions"], np.float64)
        return {"img": img, "tok": np.asarray(t["tokenized_prompt"], np.int64),
                "mask": np.asarray(t["tokenized_prompt_mask"], bool)}, phys, model_out[-1]
    os.makedirs(out_dir, exist_ok=True)
    ref, done = {"id": [], "model": [], "phys": []}, []
    for f in sorted(glob.glob(os.path.join(src_dir, f"{task}_{split}_s*.pkl.gz"))):
        rec = pickle.load(gzip.open(f))
        lay = {k: slice(*v) for k, v in rec["layout"].items()}
        rows = {a: list(range(lay[a].start, lay[a].stop)) for a in lay}
        samples, meta = [], []
        name = f"robotwin_{task}_pi05_{split}_s{rec['seed']}_onset.npz"     # the lab's pair-cache name
        for cap in rec["captures"]:
            b, bphys, bmod = sample(cap["base"])
            samples.append(b)
            bid = len(samples) - 1
            ref["id"].append(f"{name}:{bid}:{cap['t']}"), ref["model"].append(bmod), ref["phys"].append(bphys)
            for (arm, lag), x in cap["cf"].items():
                c, cphys, _ = sample(x)
                samples.append(c)
                ro = rows["right" if arm == "left" else "left"]
                meta.append({"seed": int(rec["seed"]), "t": int(cap["t"]), "lagging_arm": arm, "lag": int(lag),
                             "stage": int(cap["stage"]), "other_rows": ro, "base_id": bid, "cf_id": len(samples) - 1,
                             "resp": float(np.abs(cphys[:horizon, ro[:-1]] - bphys[:horizon, ro[:-1]]).max())})
        if meta:
            PI.save_pairs(os.path.join(out_dir, name), meta, samples,
                          ("seed", "t", "lagging_arm", "lag", "stage", "resp", "other_rows"))
            done.append(name)
        print(json.dumps({"file": name, "pairs": len(meta), "samples": len(samples)}), flush=True)
    for g in glob.glob(os.path.join(src_dir, f"{task}_{split}_s*.nosuccess")):
        open(os.path.join(out_dir, os.path.basename(g).replace(f"{task}_", f"robotwin_{task}_pi05_")), "w").close()
    np.savez_compressed(os.path.join(out_dir, f"ref_{task}_{split}.npz"), id=np.array(ref["id"]),
                        model=np.stack(ref["model"]), phys=np.stack(ref["phys"]), noise=noise)
    return {"files": done, "reference_samples": len(ref["id"])}


def replay_parity(lerobot_dir, pairs_dir, task, split="discovery"):
    """The lab's replay (format-converted checkpoint, LeRobot env, wsp.pi05.replay with the fixed lab noise) on the
    stored openpi-transformed inputs vs the served JAX model's model-space chunk on the same inputs and noise
    (`ref_<task>_<split>.npz` from `inputs`). Gate for using the lab on RoboTwin: relative rms per sample."""
    from . import pi05 as PI
    z = np.load(os.path.join(pairs_dir, f"ref_{task}_{split}.npz"))
    pol = PI.load(lerobot_dir)[0]
    by_file, rows = {}, []
    for k, ident in enumerate(z["id"]):
        f, bid, t = str(ident).rsplit(":", 2)
        by_file.setdefault(f, []).append((k, int(bid), int(t)))
    for f, items in sorted(by_file.items()):
        if not os.path.exists(os.path.join(pairs_dir, f)):
            continue
        _, A = PI.load_pairs([os.path.join(pairs_dir, f)])
        out = PI.replay(pol, [b for _, b, _ in items], A["pos"])
        for (k, _, t), o in zip(items, out):
            ref = np.asarray(z["model"][k], np.float64)[:o.shape[0], :o.shape[1]]
            d = o - ref
            rows.append({"file": f, "t": t, "max_abs_diff": float(np.abs(d).max()),
                         "rel_rms": float(np.sqrt((d ** 2).mean()) / max(np.sqrt((ref ** 2).mean()), 1e-12))})
    rel = np.array([r["rel_rms"] for r in rows])
    return {"samples": len(rows), "rel_rms_median": float(np.median(rel)), "rel_rms_p95": float(np.quantile(rel, 0.95)),
            "rel_rms_max": float(rel.max()), "per_sample": rows}


def invariance(src, out, delta):
    """Reload check of an exported edit, one tensor at a time (peak host RAM ~ the largest tensor, not 2 models):
    which tensors differ from the source, the largest |out - src - delta| over edited tensors (fp64), their relative
    norms, key-set equality, and the output file's sha256 (chunked)."""
    import hashlib
    import torch
    from safetensors import safe_open
    changed, err, rel = [], 0.0, {}
    with safe_open(src, "pt") as fa, safe_open(out, "pt") as fb:
        same = set(fa.keys()) == set(fb.keys())
        for k in sorted(set(fa.keys()) & set(fb.keys())):
            ta, tb = fa.get_tensor(k), fb.get_tensor(k)
            if not torch.equal(ta, tb):
                changed.append(k)
            if k in delta:
                d = torch.from_numpy(np.asarray(delta[k], np.float64))
                err = max(err, float((tb.double() - ta.double() - d).abs().max()))
                rel[k] = float(np.linalg.norm(delta[k]) / max(float(ta.double().norm()), 1e-12))
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return {"changed": changed, "same_keys": same, "max_delta_error": err, "rel_norm": rel, "sha256": h.hexdigest()}


def export_edit(compose_json, units_npz, scale, src_pt, out_root, assets, step="29999", coef_json=None):
    """Write a composed edit (compose result coefficients x cached unit edits x `scale`) into a copy of the served
    PyTorch conversion (tensor names = the lab's names without the leading 'model.'), as <out_root>/<step>/ with the
    served model's norm-stat assets, so openpi/XPolicyLab serve it unchanged. coef_json (a {"coefficients": {tensor:
    c}} file, e.g. one G4S.2 finite-difference probe or fit) replaces the compose coefficients. Then reload and check invariance: only
    the edited tensors differ, each by exactly its delta (fp32). Writes manifest.json. Nothing trains."""
    import torch
    from safetensors.torch import load_file, save_file
    c = json.load(open(coef_json))["coefficients"] if coef_json else json.load(open(compose_json))["linear_calibration"]["coefficients"]
    z = np.load(units_npz, allow_pickle=True)
    pn = json.loads(str(z["meta"]))["pnames"]
    delta, tm = {}, [time.perf_counter()]
    for t, ci in c.items():
        k = pn[t][len("model."):] if pn[t].startswith("model.") else pn[t]
        delta[k] = delta.get(k, 0) + float(scale) * float(ci) * z[t]
    sd = load_file(os.path.join(src_pt, "model.safetensors"))
    tm.append(time.perf_counter())
    for k, d in delta.items():
        if k not in sd or tuple(sd[k].shape) != d.shape:
            raise SystemExit(f"tensor {k} missing or shape mismatch")
        sd[k] = (sd[k].double() + torch.from_numpy(np.asarray(d, np.float64))).to(sd[k].dtype)
    out = os.path.join(out_root, step)
    os.makedirs(out, exist_ok=True)
    tm.append(time.perf_counter())
    save_file(sd, os.path.join(out, "model.safetensors"))
    tm.append(time.perf_counter())
    del sd                                   # host RAM: the check below streams one tensor at a time
    if not os.path.exists(os.path.join(out, "assets")):
        os.symlink(os.path.abspath(assets), os.path.join(out, "assets"))
    inv = invariance(os.path.join(src_pt, "model.safetensors"), os.path.join(out, "model.safetensors"), delta)
    tm.append(time.perf_counter())
    man = {"source": os.path.abspath(src_pt), "compose": compose_json and os.path.abspath(compose_json),
           "coefficients": coef_json and os.path.abspath(coef_json), "scale": float(scale),
           "edited": sorted(delta), "changed": inv["changed"],
           "invariance_ok": inv["changed"] == sorted(delta) and inv["same_keys"] and inv["max_delta_error"] < 1e-5,
           "max_delta_error": inv["max_delta_error"], "sha256": inv["sha256"], "rel_norm": inv["rel_norm"],
           "timing_s": dict(zip(("load", "edit", "save", "invariance"), np.round(np.diff(tm), 2).tolist()))}
    json.dump(man, open(os.path.join(out_root, "manifest.json"), "w"), indent=1)
    return {k: man[k] for k in ("scale", "invariance_ok", "max_delta_error", "sha256")} | {"tensors": len(delta)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["forward", "parity", "inputs", "replay-parity", "export"])
    p.add_argument("--compose", help="export: compose result json")
    p.add_argument("--units", help="export: cached unit-edit npz of that compose run")
    p.add_argument("--coef", help="export: {\"coefficients\": {tensor: c}} json used instead of --compose's")
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--assets", help="export: the served checkpoint's assets dir (norm stats)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--pt", help="parity: PyTorch conversion dir (model.safetensors)")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--src", help="inputs: robotwin_pairs output dir")
    p.add_argument("--out", help="inputs: the lab's pairs dir")
    p.add_argument("--task", default="lift_pot")
    p.add_argument("--split", default="discovery")
    p.add_argument("--xpl-root", help="inputs: RoboTwin checkout containing XPolicyLab")
    a = p.parse_args(argv)
    if a.mode == "export":                # --ckpt = served PyTorch conversion dir, --out = edited checkpoint root
        res = export_edit(a.compose, a.units, a.scale, a.ckpt, a.out, a.assets, coef_json=a.coef)
    elif a.mode == "inputs":
        res = inputs(a.ckpt, a.src, a.out, a.task, a.split, xpl_root=a.xpl_root)
    elif a.mode == "replay-parity":       # --ckpt = the format-converted LeRobot checkpoint, --out = the pairs dir
        res = replay_parity(a.ckpt, a.out, a.task, a.split)
    else:
        res = forward(a.ckpt, a.n) if a.mode == "forward" else parity(a.ckpt, a.pt, a.n)
    print(json.dumps(res, default=str))


if __name__ == "__main__":
    main()
