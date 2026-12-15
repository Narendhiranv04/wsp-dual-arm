"""Pretrained LeRobot policies (ACT, pi0.5): load, infer, capture activations, write existing tensors, save, reload.

Nothing here trains: all weight changes are explicit tensor assignments, and every edited checkpoint is a copy.
"""
import hashlib
import json
import os
import shutil

import numpy as np
import torch


def deterministic():
    """Reproducible GPU kernels (same nominal precision as native inference; applied to original and edited alike)."""
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def load(path, kind, device="cuda"):
    device = os.environ.get("WSP_DEVICE", device)        # "cpu": class-C runs beside RoboTwin (CPU backend admission)
    if kind == "pi05":                                   # eager (no torch.compile): exact, reproducible replay
        from .pi05 import load as load_pi05
        return load_pi05(path, device)
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    deterministic()
    pol = get_policy_class(kind).from_pretrained(path)
    pol.to(device).eval()
    pre, post = make_pre_post_processors(policy_cfg=pol.config, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return pol, pre, post


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def tensor_table(pol):
    """Architecture map: every parameter tensor with shape, dtype and size."""
    return [{"name": n, "shape": list(p.shape), "dtype": str(p.dtype).replace("torch.", ""), "numel": p.numel()}
            for n, p in pol.named_parameters()]


def action_stats(post):
    """Per-channel (mean, std) used to unnormalize actions: physical = mean + std * normalized."""
    for step in post.steps:
        stats = getattr(step, "stats", None) or {}
        if "action" in stats:
            s = stats["action"]
            return np.asarray(s["mean"], np.float64).ravel(), np.asarray(s["std"], np.float64).ravel()
    raise KeyError("no action statistics in postprocessor")


class Capture:
    """Forward hooks that record the input and output of named modules (cloned, on CPU, float64)."""

    def __init__(self, pol, names):
        self.mods = dict(pol.named_modules())
        self.names, self.data, self.handles = list(names), {}, []

    def __enter__(self):
        for n in self.names:
            def hook(m, inp, out, n=n):
                x = inp[0] if isinstance(inp, tuple) else inp
                o = out[0] if isinstance(out, tuple) else out
                self.data.setdefault(n, []).append((x.detach().double().cpu(), o.detach().double().cpu()))
            self.handles.append(self.mods[n].register_forward_hook(hook))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()


def infer(pol, pre, post, batch):
    """One chunk query. Returns (normalized chunk, physical chunk) as float64 numpy arrays [T, A]."""
    with torch.inference_mode():
        norm = pol.predict_action_chunk(pre(batch))
        phys = post(norm.clone())
    return norm[0].double().cpu().numpy(), phys[0].double().cpu().numpy()


def write_tensor(pol, name, delta):
    """Add a float64 delta to an existing parameter in its native dtype; returns the realized (cast) delta."""
    p = dict(pol.named_parameters())[name]
    with torch.no_grad():
        before = p.detach().double().clone()
        p.copy_((before + torch.as_tensor(delta, dtype=torch.float64, device=p.device)).to(p.dtype))
        return (p.detach().double() - before).cpu().numpy()


def save_edited(pol, src_dir, out_dir, record):
    """Copy the original checkpoint, overwrite only model.safetensors, write the edit record, return hashes."""
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(src_dir):
        if f != "model.safetensors" and os.path.isfile(os.path.join(src_dir, f)):
            shutil.copy2(os.path.join(src_dir, f), out_dir)
    sd = {k: v.detach().cpu().contiguous() for k, v in pol.state_dict().items()}
    save_file(sd, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
    record = {**record, "source_sha256": sha256(os.path.join(src_dir, "model.safetensors")),
              "edited_sha256": sha256(os.path.join(out_dir, "model.safetensors"))}
    with open(os.path.join(out_dir, "edit_record.json"), "w") as f:
        json.dump(record, f, indent=1, default=str)
    return record


def changed_params(pol_a, pol_b):
    """Exact count of differing scalars per tensor between two loaded policies."""
    b = dict(pol_b.named_parameters())
    out = {}
    for n, p in pol_a.named_parameters():
        k = int((p.detach() != b[n].detach()).sum())
        if k:
            out[n] = k
    return out
