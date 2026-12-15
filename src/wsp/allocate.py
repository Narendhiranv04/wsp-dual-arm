"""Response-based multi-layer weight allocation for ACT, evaluated by exact token replay (docs/03_METHOD.md, D).

Groups are existing affine layers (encoder/decoder FFN projections, action head). For each group g we build a few
interpretable rank-one directions B_gk = -(W_g v_k) v_k^T / ||W_g v_k|| that reduce the layer's sensitivity to
input direction v_k, where v_k are the leading singular vectors of the layer-input contrast (partner lagging vs not,
approach phase) after projecting out the dominant normal-activation subspace. End-to-end responses are measured by
forward central differences through the exact replay, giving
    S: d(approach contrast of the responding arm)/d alpha,
    R: d(carry contrast)/d alpha and d(normal outputs, all rows)/d alpha,
and the coefficients solve  min ||S a - d||^2 + lam ||R a||^2 + rho ||a||^2  (directions are unit-Frobenius and
orthogonal within a group; different groups are different tensors, so G = I). The composed edit is then re-checked
by exact (nonlinear) replay. Nothing is trained: only forward passes and a small linear least-squares solve.
"""
import contextlib

import numpy as np
import torch

from . import contrast as C

GROUPS = ["model.encoder.layers.0.linear2", "model.encoder.layers.1.linear2", "model.encoder.layers.2.linear2",
          "model.encoder.layers.3.linear2", "model.decoder.layers.0.linear1", "model.decoder.layers.0.linear2",
          "model.action_head"]
# Attention value projections: rows [2d:3d] of the existing in_proj_weight (no new parameters).
VALUE_GROUPS = [f"model.encoder.layers.{i}.self_attn.value" for i in range(4)] + ["model.decoder.layers.0.multihead_attn.value"]
ALL_GROUPS = GROUPS + VALUE_GROUPS


def weight_of(pol, group):
    """(parameter name, full weight array, row slice) of an editable group."""
    P = dict(pol.named_parameters())
    if group.endswith(".value"):
        name = group[: -len(".value")] + ".in_proj_weight"
        W = P[name].detach().double().cpu().numpy()
        d = W.shape[1]
        return name, W, slice(2 * d, 3 * d)
    name = f"{group}.weight"
    W = P[name].detach().double().cpu().numpy()
    return name, W, slice(0, W.shape[0])


@contextlib.contextmanager
def applied(pol, edits):
    """Temporarily add {param_name: delta (float64 array)} to the policy's parameters, rounded once to the native
    dtype exactly as policy.write_tensor writes the persistent edit (so offline scores are the saved checkpoint's)."""
    P = dict(pol.named_parameters())
    saved = {n: P[n].detach().clone() for n in edits}
    with torch.no_grad():
        for n, d in edits.items():
            P[n].copy_((P[n].double() + torch.as_tensor(d, dtype=torch.float64, device=P[n].device)).to(P[n].dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for n, v in saved.items():
                P[n].copy_(v)


def outputs(pol, A, idx, which, edits=None):
    """Hook-free replay of the pair rows `idx`. pi0.5 rows are stored sample ids and a sample's output depends only
    on its id (batch 1, the same fixed noise for every row), so with the adopted `unique_outputs` each distinct sample
    is replayed once and the rows are gathered (bit-identical; perf.parity)."""
    from . import perf as PF, pi05 as PI
    ids = A[f"{which}_tok"][idx]
    with applied(pol, edits or {}):
        if PI.is_pi05(pol) and PF.opt("unique_outputs"):
            u, inv = np.unique(np.asarray(ids).ravel(), return_inverse=True)
            PF.add(outputs_rows=len(inv), outputs_unique=len(u))
            return C.replay(pol, u, A["pos"])[inv]
        return C.replay(pol, ids, A["pos"])


def _value_input(a, k):
    return (k["value"] if "value" in k else a[2]).detach().double().cpu().numpy()


def layer_inputs(pol, A, idx, which, layer, horizon=30, max_cols=20000, seed=0):
    """Inputs of `layer` during replay, as a d x n column matrix (decoder layers: first `horizon` chunk tokens).
    For a value group the input is the attention module's `value` argument (all key positions)."""
    cols = []
    if layer.endswith(".value"):
        mod = dict(pol.named_modules())[layer[: -len(".value")]]
        h = mod.register_forward_hook(lambda m, a, k, o: cols.append(_value_input(a, k)), with_kwargs=True)
        layer = "value"
    else:
        mod = dict(pol.named_modules())[layer]
        h = mod.register_forward_hook(lambda m, a, o: cols.append(a[0].detach().double().cpu().numpy()))
    C.replay(pol, A[f"{which}_tok"][idx], A["pos"])
    h.remove()
    X = []
    for c in cols:                                       # (S, B, d) for encoder/decoder layers, (B, T, d) for head
        if layer.startswith("model.decoder") and layer != "value":
            c = c[:horizon]
        elif layer == "model.action_head":
            c = c[:, :horizon].transpose(1, 0, 2)
        X.append(c.reshape(-1, c.shape[-1]))
    X = np.concatenate(X).T
    if X.shape[1] > max_cols:
        X = X[:, np.random.default_rng(seed).choice(X.shape[1], max_cols, replace=False)]
    return X


def metrics(out_b, out_c, meta, lagging_arm, ref_b=None):
    """Vectors: approach and carry contrasts of the responding arm's rows, and normal outputs (all rows)."""
    rows = next(m for m in meta if m["lagging_arm"] == lagging_arm)["other_rows"]
    sel = lambda ph: [i for i, m in enumerate(meta) if m["lagging_arm"] == lagging_arm and m["phase"] == ph]
    con = out_c - out_b
    return {"approach": con[sel("approach")][..., rows].ravel(), "carry": con[sel("carry")][..., rows].ravel(),
            "normal": (out_b if ref_b is None else out_b - ref_b).ravel()}


TOKEN_GROUPS = {"latent": slice(0, 1), "state": slice(1, 2), "head": slice(2, 51), "left_wrist": slice(51, 100),
                "right_wrist": slice(100, 149)}   # ACT encoder sequence: latent, state, 3 x 7x7 camera tokens (config order)


def patch_layer(pol, A, meta, lagging_arm, layer, tokens=None, groups=None):
    """Activation patching: run base tokens but replace `layer`'s output with its counterfactual output. Returns the
    fraction of the responding arm's contrast reproduced, per phase (1 = the layer mediates all of it).
    tokens: optional TOKEN_GROUPS name; only those sequence positions of an encoder-side output are patched."""
    mod = dict(pol.named_modules())[layer.removesuffix(".value")]
    idx = [i for i, m in enumerate(meta) if m["lagging_arm"] == lagging_arm]
    keep = []
    first = lambda o: o[0] if isinstance(o, tuple) else o
    h = mod.register_forward_hook(lambda m, a, o: keep.append(first(o).detach().clone()))
    C.replay(pol, A["cf_tok"][idx], A["pos"], batch=len(idx))
    h.remove()
    it = iter(keep)
    sl = (groups or TOKEN_GROUPS)[tokens] if tokens else slice(None)

    def swap(m, a, o):
        cf, base = next(it), first(o)
        out = base.clone()
        out[sl] = cf[sl]
        return (out, *o[1:]) if isinstance(o, tuple) else out
    h = mod.register_forward_hook(swap)
    patched = C.replay(pol, A["base_tok"][idx], A["pos"], batch=len(idx))
    h.remove()
    base, cf = C.replay(pol, A["base_tok"][idx], A["pos"]), C.replay(pol, A["cf_tok"][idx], A["pos"])
    sub = [meta[i] for i in idx]
    full, part = metrics(base, cf, sub, lagging_arm), metrics(base, patched, sub, lagging_arm)
    return {ph: round(float(part[ph] @ full[ph] / max(full[ph] @ full[ph], 1e-12)), 3) for ph in ("approach", "carry")}


def directions(pol, A, meta, lagging_arm, layer, k=4, protect_energy=0.99):
    pname, Wfull, rs = weight_of(pol, layer)
    W = Wfull[rs]
    ia = [i for i, m in enumerate(meta) if m["lagging_arm"] == lagging_arm and m["phase"] == "approach"]
    Xb = layer_inputs(pol, A, list(range(len(meta))), "base", layer)
    dX = layer_inputs(pol, A, ia, "cf", layer) - layer_inputs(pol, A, ia, "base", layer)
    U, s, _ = np.linalg.svd(Xb - Xb.mean(1, keepdims=True), full_matrices=False)
    p = int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), protect_energy) + 1)
    R = dX - U[:, :p] @ (U[:, :p].T @ dX)
    frac_outside = float(np.linalg.norm(R) ** 2 / max(np.linalg.norm(dX) ** 2, 1e-300))
    V = np.linalg.svd(R if frac_outside > 1e-6 else dX, full_matrices=False)[0][:, :k]
    B = []
    for v in V.T:
        u = W @ v
        b = np.zeros_like(Wfull)
        b[rs] = -np.outer(u, v) / max(np.linalg.norm(u), 1e-300)
        B.append(b)
    return B, {"protected_dims": p, "contrast_energy_outside_protected": round(frac_outside, 4), "param": pname}


def allocate(pol, cal, lagging_arm, groups, k=4, strength=1.0, lam=10.0, rho=1e-3, eps=1e-2, max_rel_norm=0.05,
             sign=-1.0):
    """sign = -1 suppresses the target ('approach'-labelled) contrast, +1 strengthens it."""
    meta, A = cal
    idx = list(range(len(meta)))
    out_b0, out_c0 = outputs(pol, A, idx, "base"), outputs(pol, A, idx, "cf")
    m0 = metrics(out_b0, out_c0, meta, lagging_arm)
    cols, info, Wn = [], {}, {}
    for g in groups:
        B, inf = directions(pol, A, meta, lagging_arm, g, k)
        pname, Wfull, rs = weight_of(pol, g)
        info[g], Wn[g] = inf, float(np.linalg.norm(Wfull[rs]))
        for b in B:
            resp = []
            for sgn in (1, -1):
                e = {pname: sgn * eps * Wn[g] * b}
                resp.append(metrics(outputs(pol, A, idx, "base", e), outputs(pol, A, idx, "cf", e), meta,
                                    lagging_arm, ref_b=out_b0))
            cols.append((g, b, {key: (resp[0][key] - resp[1][key]) / (2 * eps) for key in resp[0]}))
    S = np.stack([c[2]["approach"] for c in cols], 1)
    Rm = np.vstack([np.stack([c[2]["carry"] for c in cols], 1), np.stack([c[2]["normal"] for c in cols], 1)])
    d = sign * strength * m0["approach"]
    G = S.T @ S + lam * Rm.T @ Rm + rho * np.eye(len(cols)) * np.trace(S.T @ S) / len(cols)
    grp = np.array([groups.index(c[0]) for c in cols])
    # Per-tensor norm caps as constraints (basis edits are orthonormal, so ||dW_g|| / ||W_g|| = ||alpha_g||):
    # group-ridge multipliers raised until every tensor is within its cap (closed-form solves, no search on reward).
    mu, free = np.zeros(len(groups)), np.linalg.solve(G, S.T @ d)
    for _ in range(60):
        alpha = np.linalg.solve(G + np.diag(mu[grp]), S.T @ d)
        norms = np.array([np.linalg.norm(alpha[grp == j]) for j in range(len(groups))])
        over = norms > max_rel_norm * 1.001
        if not over.any():
            break
        mu[over] = np.maximum(mu[over] * 2.0, 1e-3 * np.trace(G) / len(cols))
    edits, alloc = {}, {}
    for j, g in enumerate(groups):
        a = alpha[grp == j]
        rel = float(np.linalg.norm(a))
        if rel > max_rel_norm:                            # safety only; the solve above already respects the cap
            a, rel = a * max_rel_norm / rel, max_rel_norm
            alpha[grp == j] = a
        dW = sum(ai * Wn[g] * cols[i][1] for ai, i in zip(a, np.flatnonzero(grp == j)))
        pname = info[g]["param"]
        edits[pname] = edits.get(pname, 0) + dW
        alloc[g] = {"rel_fro_norm": round(rel, 4), "uncapped_rel_norm": round(float(np.linalg.norm(free[grp == j])), 4),
                    "alpha": [round(float(x), 4) for x in a], **info[g]}
    lin = lambda al, key: float(np.linalg.norm(m0[key] + np.stack([c[2][key] for c in cols], 1) @ al)
                                / max(np.linalg.norm(m0[key]), 1e-12))
    pred = {"approach_ratio_linear": lin(alpha, "approach"), "carry_ratio_linear": lin(alpha, "carry"),
            "uncapped_approach_ratio_linear": lin(free, "approach"), "cap_binding": bool(mu.any())}
    return edits, alloc, pred
