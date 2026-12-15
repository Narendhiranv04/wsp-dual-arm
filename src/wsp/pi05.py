"""pi0.5 (LeRobot PyTorch: PaliGemma prefix + Gemma action expert, flow matching) adapter for the G1 lab.

Editable tensors are the action expert's projections and action_out_proj: they lie downstream of the prefix
(images + prompt with the discretized state), so the prefix KV cache of a sample is independent of every edit.
Counterfactual pairs therefore store the exact preprocessed inputs (uint8 images as the DuoBench client makes them,
prompt tokens and masks); replay = native prefix forward once per sample (KV kept on CPU) + the native 10-step
denoising loop (upstream `denoise_step`) from a FIXED noise tensor (seed 0), identical for base and counterfactual
and for original and edited weights. Lab pair arrays: base_tok / cf_tok = sample ids, pos = the Store, so the
shared replay-based code (allocate.outputs / layer_inputs / patch_layer, operators) runs unchanged.
Inference only; nothing trains.
"""
import os

import numpy as np
import torch

from . import contrast as C
from . import perf as PF
from . import policy as P

EXPERT = "model.paligemma_with_expert.gemma_expert.model.layers"
LAYERS = (0, 3, 6, 9, 12, 15, 17)
COMPAT = [f"{EXPERT}.{i}.{x}" for i in LAYERS for x in ("self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj")] + [
    "model.action_out_proj"]
SITES = [f"{EXPERT}.{i}" for i in LAYERS] + [f"{EXPERT}.{i}.mlp" for i in LAYERS] + ["model.action_out_proj"]
NEURON_OK = ("mlp.down_proj",)       # tensors whose inputs are hidden units
HEAD = "model.action_out_proj"       # output rows = action dimensions (padded to max_action_dim)
SITE_TOKENS = slice(None, None, 5)   # localization columns: every 5th chunk token, all denoising steps


def is_pi05(pol):
    return hasattr(getattr(pol, "model", None), "paligemma_with_expert")


def load(path, device="cuda"):
    """Pretrained pi0.5 without torch.compile (exact, reproducible eager kernels; same weights and dtypes)."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    P.deterministic()
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.compile_model, cfg.gradient_checkpointing, cfg.device = False, False, device
    pol = get_policy_class("pi05").from_pretrained(path, config=cfg)
    pol.to(device).eval()
    if not any(f.startswith("policy_preprocessor") for f in os.listdir(path)):
        return pol, None, None     # format-converted openpi checkpoint: inputs come pre-transformed (robotwin_pi05)
    pre, post = make_pre_post_processors(policy_cfg=pol.config, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return pol, pre, post


def load_shared(path, base, device="cuda"):
    """Fresh reload of a saved (edited) checkpoint without a second GPU copy: every reloaded tensor that is bitwise
    identical to `base`'s shares base's GPU storage, every other (edited) tensor gets its own. Returns (policy, pre,
    post, names of the tensors that differ from base)."""
    from lerobot.policies.factory import make_pre_post_processors
    pol = load(path, device="cpu")[0]
    bp, changed = dict(base.named_parameters()), []
    with torch.no_grad():
        for n, p in pol.named_parameters():
            q = bp[n]
            if p.dtype == q.dtype and p.shape == q.shape and torch.equal(p, q.detach().cpu()):
                p.data = q.data
            else:
                p.data, _ = p.data.to(q.device), changed.append(n)
        for m in pol.modules():
            for k, b in m._buffers.items():
                if b is not None:
                    m._buffers[k] = b.to(device)
    pol.config.device = device
    pre, post = make_pre_post_processors(policy_cfg=pol.config, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return pol.eval(), pre, post, changed


def noise(pol, n, seed=0):
    c = pol.config
    g = torch.Generator().manual_seed(seed)
    z = torch.randn((1, c.chunk_size, c.max_action_dim), generator=g, dtype=torch.float32)
    return z.expand(n, -1, -1).contiguous().to(next(pol.parameters()).device)


def _keys():
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    return OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK


def infer(pol, pre, post, batch):
    """Native chunk with the fixed noise: (normalized [T, A], physical [T, A], preprocessed batch)."""
    with torch.inference_mode():
        x = pre(batch)
        norm = pol.predict_action_chunk(x, noise=noise(pol, 1))
        phys = post(norm.clone())
    return norm[0].double().cpu().numpy(), phys[0].double().cpu().numpy(), x


def record(pol, x):
    """Exact compact copy of one preprocessed sample: images as uint8 (verified to reproduce the float input)."""
    from torchvision.transforms.v2.functional import to_dtype
    tk, mk = _keys()
    imgs = []
    for k in pol.config.image_features:
        f = x[k][0].float().cpu()
        u = (f * 255).round().clamp(0, 255).to(torch.uint8)
        if not torch.equal(to_dtype(u, torch.float32, scale=True), f):
            raise ValueError(f"{k}: preprocessed image is not an exact uint8 rendering")
        imgs.append(u.numpy())
    return {"img": np.stack(imgs), "tok": x[tk][0].cpu().numpy().astype(np.int64), "mask": x[mk][0].cpu().numpy().astype(bool)}


class Store:
    """Unique preprocessed inputs of a pair split ([N, cams, 3, H, W] uint8, tokens, masks) + lazy prefix KV (CPU)."""

    def __init__(self, img, tok, mask, horizon=50, max_cached=1200):
        self.img, self.tok, self.mask, self.horizon, self.max_cached = img, tok, mask, horizon, max_cached
        self.kv = {}

    def __len__(self):
        return len(self.tok)

    def batch(self, pol, ids):
        from torchvision.transforms.v2.functional import to_dtype
        dev, tk, mk = next(pol.parameters()).device, *_keys()
        b = {k: to_dtype(torch.as_tensor(self.img[ids, c]), torch.float32, scale=True).to(dev)
             for c, k in enumerate(pol.config.image_features)}
        b[tk], b[mk] = torch.as_tensor(self.tok[ids]).to(dev), torch.as_tensor(self.mask[ids]).to(dev)
        return b


def _prefix(pol, store, ids, batch=1):
    """Prefix KV cache per sample, computed exactly as sample_actions does for one observation (batch 1, eager
    attention), kept on CPU: identical to native inference and independent of which samples are replayed together."""
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks
    m, tk, mk = pol.model, *_keys()
    req = list(dict.fromkeys(int(i) for i in ids))
    todo = [i for i in req if i not in store.kv]
    PF.add(prefix_calls=1, prefix_requested=len(req), prefix_hits=len(req) - len(todo))
    cap = int(PF.opt("prefix_max_cached") or store.max_cached)       # adopted: >= the split's working set
    if len(store.kv) + len(todo) > cap:
        PF.add(prefix_full_evictions=int(bool(store.kv)), prefix_evicted=len(store.kv),
               prefix_overflow_calls=int(len(req) > cap))
        store.kv.clear()
        todo = req
    PF.add(prefix_computed=len(todo))
    sync = torch.cuda.synchronize if torch.cuda.is_available() else None
    with torch.inference_mode(), PF.timer("prefix_s", sync):
        for j in range(0, len(todo), batch):
            b = todo[j:j + batch]
            x = store.batch(pol, b)
            images, img_masks = pol._preprocess_images(x)
            embs, pad, att = m.embed_prefix(images, img_masks, x[tk], x[mk])
            att2 = m._prepare_attention_masks_4d(make_att_2d_masks(pad, att))
            m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
            _, kv = m.paligemma_with_expert.forward(attention_mask=att2, position_ids=torch.cumsum(pad, dim=1) - 1,
                                                    past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
            layers = [(lay.keys, lay.values) for lay in kv.layers]
            for r, i in enumerate(b):
                store.kv[i] = ([(k[r:r + 1].cpu(), v[r:r + 1].cpu()) for k, v in layers], pad[r:r + 1].cpu())
    if PF.ON and store.kv:
        kv0 = next(iter(store.kv.values()))[0]
        PF.peak("kv_bytes_per_sample", sum(k.nbytes + v.nbytes for k, v in kv0))
        PF.peak("kv_cached_samples_peak", len(store.kv))


def replay(pol, ids, store, horizon=None, batch=1):
    """Normalized action chunks [n, horizon, action_dim] from stored samples, fixed noise, native denoising.
    Default batch 1 = native inference exactly (measured max |diff| 0) and no padded rows reach forward hooks.
    batch > 1 pads every batch to `batch` rows (composition-invariant, within 0.0046 of native); hooks then also
    see the padded rows, so it is only for hook-free output replays."""
    from transformers import DynamicCache
    m, c = pol.model, pol.config
    dev, ids = next(pol.parameters()).device, [int(i) for i in np.asarray(ids).ravel()]
    horizon, adim, out = horizon or store.horizon, c.output_features["action"].shape[0], []
    if not ids:
        return np.zeros((0, horizon, adim))
    _prefix(pol, store, ids)
    dt = -1.0 / c.num_inference_steps
    sync = torch.cuda.synchronize if torch.cuda.is_available() and PF.ON else None
    PF.add(replay_calls=1, replay_samples=len(ids), replay_batches=-(-len(ids) // batch))
    with torch.inference_mode():
        for j in range(0, len(ids), batch):
            n_real = len(ids[j:j + batch])
            b = ids[j:j + batch] + [ids[j:j + batch][-1]] * (batch - n_real)
            cache = DynamicCache()
            with PF.timer("kv_h2d_s", sync):
                for li in range(len(store.kv[b[0]][0])):
                    cache.update(torch.cat([store.kv[i][0][li][0] for i in b]).to(dev),
                                 torch.cat([store.kv[i][0][li][1] for i in b]).to(dev), li)
                pad, x = torch.cat([store.kv[i][1] for i in b]).to(dev), noise(pol, len(b))
            if PF.ON:
                PF.add(kv_h2d_bytes=sum(store.kv[i][0][li][0].nbytes + store.kv[i][0][li][1].nbytes
                                        for i in b for li in range(len(store.kv[i][0]))))
            with PF.timer("denoise_s", sync):
                for s in range(c.num_inference_steps):
                    t = torch.tensor(1.0 + s * dt, dtype=torch.float32, device=dev).expand(len(b))
                    x = x + dt * m.denoise_step(prefix_pad_masks=pad, past_key_values=cache, x_t=x, timestep=t)
            with PF.timer("d2h_s", sync):
                out.append(x[:n_real, :horizon, :adim].double().cpu().numpy())
    return np.concatenate(out)


def site_columns(keep, n_steps):
    """Hooked module outputs (one [B, T, d] per denoising step and batch, batch-major) -> d x (pairs*steps*tokens),
    pair-major columns."""
    blocks = [np.stack(keep[j:j + n_steps], 1)[:, :, SITE_TOKENS] for j in range(0, len(keep), n_steps)]
    X = np.concatenate(blocks)                               # [pairs, steps, tokens, d]
    return X.reshape(-1, X.shape[-1]).T


def build_pairs(pol, pre, post, env, task, seed, exec_cmds, gt_sham, D, lags=(30, 60), horizon=50,
                attribution=False, stages=None, arms=None, onset=False):
    """Rendered counterfactual pairs (as contrast.build) for pi0.5: (pair meta list, unique sample records)."""
    T = len(exec_cmds)
    stage_at = lambda t: gt_sham[min(t, len(gt_sham) - 1)]["stage"]
    qs = C.query_steps(gt_sham, T, horizon, stages, onset)
    if not qs:
        return [], []
    states, lay, instr = D.states_along(env, seed, exec_cmds, sorted(set(qs) | {t - l for t in qs for l in lags if t - l >= 0}))
    shapes, samples, meta = D.image_shapes(pol), [], []
    for t in qs:
        xb, _ = D.counterfactual_obs(env, *states[t], lay)
        bb = D.to_batch(xb, instr, shapes)
        b_norm, b_phys, bx = infer(pol, pre, post, bb)
        samples.append(record(pol, bx))
        bid = len(samples) - 1
        for arm in (arms or D.ARMS):
            other = "right" if arm == "left" else "left"
            ro = C.rows_of(lay, other)
            for lag in lags:
                if t - lag < 0:
                    continue
                xc, _ = D.counterfactual_obs(env, *states[t], lay, arm=arm, donor=states[t - lag])
                cb = D.to_batch(xc, instr, shapes)
                c_norm, c_phys, cx = infer(pol, pre, post, cb)
                samples.append(record(pol, cx))
                rec = {"seed": seed, "t": t, "lagging_arm": arm, "lag": lag, "phase": C.phase_of(gt_sham, t, other),
                       "stage": int(stage_at(t)), "other_rows": ro, "base_id": bid, "cf_id": len(samples) - 1,
                       "resp": float(np.abs(c_phys[:horizon, ro[:-1]] - b_phys[:horizon, ro[:-1]]).max())}
                if attribution:
                    cams = [k for k in cb if k.startswith("observation.images.")]
                    for name, keys in (("state", ["observation.state"]), ("images", cams), *[(k.split(".")[-1], [k]) for k in cams]):
                        b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in bb.items()}
                        for k in keys:
                            if k == "observation.state":
                                b[k][C.rows_of(lay, arm)] = cb[k][C.rows_of(lay, arm)]
                            else:
                                b[k] = cb[k]
                        p_phys = infer(pol, pre, post, b)[1]
                        rec[f"attr_{name}"] = float(np.abs(p_phys[:horizon, ro[:-1]] - b_phys[:horizon, ro[:-1]]).max())
                meta.append(rec)
    return meta, samples


def save_pairs(f, meta, samples, keep):
    import json
    np.savez_compressed(f, meta=np.array([json.dumps({k: p[k] for k in keep + ("base_id", "cf_id")}) for p in meta]),
                        img=np.stack([s["img"] for s in samples]), tok=np.stack([s["tok"] for s in samples]),
                        mask=np.stack([s["mask"] for s in samples]))


def load_pairs(files, horizon=50):
    """(meta, arrays) with base_tok / cf_tok = global sample ids and pos = Store (see module doc)."""
    import json
    meta, img, tok, mask, off = [], [], [], [], 0
    for f in files:
        z = np.load(f)
        for s in z["meta"]:
            m = json.loads(s)
            m["base_id"], m["cf_id"] = m["base_id"] + off, m["cf_id"] + off
            meta.append(m)
        img.append(z["img"]), tok.append(z["tok"]), mask.append(z["mask"])
        off += len(z["tok"])
    if not meta:
        return [], {"base_tok": np.zeros(0, int), "cf_tok": np.zeros(0, int), "pos": None}
    store = Store(np.concatenate(img), np.concatenate(tok), np.concatenate(mask), horizon)
    return meta, {"base_tok": np.array([m["base_id"] for m in meta]), "cf_tok": np.array([m["cf_id"] for m in meta]),
                  "pos": store}


def describe(pol, platform, hz, groups=None):
    c, P_ = pol.config, dict(pol.named_parameters())
    return {"type": "pi0.5 (LeRobot PyTorch, PaliGemma gemma_2b prefix + gemma_300m action expert, flow matching)",
            "platform": platform, "control_hz": hz, "executed_chunk_steps": c.chunk_size,
            "params_total": int(sum(p.numel() for p in pol.parameters())),
            "inputs": {k: list(v.shape) for k, v in c.input_features.items()},
            "prefix": f"{len(c.image_features)} cameras x 256 SigLIP tokens + prompt (task text and the 0-255 "
                      f"discretized normalized state), padded to {c.tokenizer_max_length} tokens",
            "action_expert": "18 Gemma layers; each attends to the prefix KV cache and its own 50 action tokens; "
                             f"{c.num_inference_steps} denoising steps from fixed noise (seed 0) in replay",
            "localization_sites": SITES, "site_columns": "every 5th chunk token at every denoising step",
            "editable_tensors": {t: list(P_[f"{t}.weight"].shape) for t in COMPAT},
            "editability": "action-expert projections and action_out_proj only (downstream of the prefix, exact "
                           "replay from the cached prefix); vision tower and PaliGemma layers are not editable",
            "token_groups": None, "dtype": str(next(pol.parameters()).dtype)}


def convert_openpi(src, out_dir, like, cameras, state_dim, action_dim):
    """openpi PyTorch pi0.5 weights (converted from JAX by openpi's own examples/convert_jax_model_to_pytorch.py) ->
    LeRobot c8ce413d checkpoint. LeRobot (with transformers 5.5) scales the whole prefix by sqrt(width) relative to
    openpi (image tokens x sqrt(d); token embeddings scaled by the Gemma embedding and again by LeRobot), so the
    image projector and the tied token embedding are divided by sqrt(width) in fp32: a fixed format conversion,
    verified against openpi JAX on identical inputs. Nothing trains. `like`: a LeRobot pi0.5 config.json."""
    import json
    import math
    import os
    from safetensors.torch import load_file, save_file
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(like))
    img = {"type": "VISUAL", "shape": [3, *cfg["image_resolution"]]}
    cfg["input_features"] = {**{f"observation.images.{c}": img for c in cameras},
                             "observation.state": {"type": "STATE", "shape": [int(state_dim)]}}
    cfg["output_features"] = {"action": {"type": "ACTION", "shape": [int(action_dim)]}}
    cfg.pop("action_feature_names", None)
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    sd, done = load_file(src), []
    s = math.sqrt(cfg.get("paligemma_width", 2048))
    for k in list(sd):
        if k.startswith("paligemma_with_expert.paligemma.") and ("multi_modal_projector.linear" in k
                                                                 or k.endswith("paligemma.lm_head.weight")):
            sd[k], _ = (sd[k].float() / s).contiguous(), done.append(k)
    save_file(sd, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    json.dump({"source": os.path.basename(os.path.dirname(src)), "divided_by_sqrt_width": done},
              open(os.path.join(out_dir, "format_conversion.json"), "w"), indent=1)
    return done


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="openpi-converted pi0.5 -> LeRobot checkpoint (format conversion only)")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--like", required=True, help="a LeRobot pi0.5 config.json to copy settings from")
    ap.add_argument("--cameras", nargs="+", default=["cam_high", "cam_left_wrist", "cam_right_wrist"])
    ap.add_argument("--state-dim", type=int, default=14)
    ap.add_argument("--action-dim", type=int, default=14)
    a = ap.parse_args()
    print(convert_openpi(a.src, a.out, a.like, a.cameras, a.state_dim, a.action_dim))
