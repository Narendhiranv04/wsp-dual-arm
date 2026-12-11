"""Counterfactual coordination contrasts on recorded DuoBench episodes (exact, physically rendered pairs).

For a stored sham episode, at each policy query step t we render a base observation x and counterfactuals x~ in
which only one arm's joint configuration is replaced by its own configuration `lag` steps earlier (the arm is
"behind"). Everything else (other arm, objects, time) is identical. The other arm's response
    c_other(x, x~) = pi_other(x~) - pi_other(x)     (physical units, first `horizon` executed tokens)
is the cross-arm contrast. Phase labels come from simulator ground truth of the sham episode:
    approach: before the other arm's grasp (its approach is physically independent of the lagging arm)
    carry:    both arms grasped (shared object: dependence is physically required)
Input attribution patches the counterfactual's state entries or camera images into the base batch.
"""
import numpy as np
import torch

from . import duobench as D
from . import policy as P


def rows_of(lay, arm):
    js, gi = lay[arm]
    return list(range(js.start, js.stop)) + [gi]


def phase_of(gt_sham, t, other):
    g = gt_sham[min(t, len(gt_sham) - 1)]
    if g["grasp_left"] and g["grasp_right"]:
        return "carry"
    if not g[f"grasp_{other}"]:
        return "approach"
    return "other"


def query_steps(gt_sham, T, horizon, stages=None, onset=False):
    """Query steps of a successful sham: every `horizon` steps before the last chunk (grid) and, with `onset`
    (protocol G3.1), the first step at which the stage reaches k for every k >= 1, i.e. the instant a stage-triggered
    hold starts (the grid misses short final stages). Restricted to `stages` (stage at the query step)."""
    stage_at = lambda t: gt_sham[min(t, len(gt_sham) - 1)]["stage"]
    qs = set(range(horizon, T - horizon, horizon))
    if onset:
        top = max(g["stage"] for g in gt_sham)
        qs |= {t for t in (next(i for i, g in enumerate(gt_sham) if g["stage"] >= k) for k in range(1, top + 1))
               if 1 <= t < T}
    return sorted(t for t in qs if stages is None or stage_at(t) in stages)


def build(pol, pre, post, env, task, seed, exec_cmds, gt_sham, lags=(30, 60), horizon=30,
          capture=("model.action_head",), attribution=True, stages=None, arms=None, D=D, onset=False):
    """Returns a list of pair records with activations (tokens 0..horizon-1) and responses. Each record carries the
    simulator stage at the query step; `stages` / `arms` restrict the query steps / intervened arms.
    D: platform module (duobench default; aloha) providing states_along / counterfactual_obs / to_batch."""
    T = len(exec_cmds)
    stage_at = lambda t: gt_sham[min(t, len(gt_sham) - 1)]["stage"]
    qs = query_steps(gt_sham, T, horizon, stages, onset)
    need = sorted(set(qs) | {t - l for t in qs for l in lags if t - l >= 0})
    states, lay, instr = D.states_along(env, seed, exec_cmds, need)
    shapes = D.image_shapes(pol)

    tok = {}
    h = pol.model.encoder.register_forward_pre_hook(
        lambda m, a, k: tok.update(x=a[0][:, 0].detach().float().cpu().numpy(),
                                   pos=k["pos_embed"][:, 0].detach().float().cpu().numpy()), with_kwargs=True)

    def run(batch):
        with P.Capture(pol, capture) as cap:
            norm, phys = P.infer(pol, pre, post, batch)
        acts = {n: v[-1][0][0, :horizon].numpy() for n, v in cap.data.items()}
        acts["tokens"], acts["pos"] = tok["x"], tok["pos"]
        return norm[:horizon], phys[:horizon], acts

    out = []
    for t in qs:
        xb, _ = D.counterfactual_obs(env, *states[t], lay)
        base_batch = D.to_batch(xb, instr, shapes)
        b_norm, b_phys, b_act = run(base_batch)
        for arm in (arms or D.ARMS):
            other = "right" if arm == "left" else "left"
            ro = rows_of(lay, other)
            for lag in lags:
                if t - lag < 0:
                    continue
                xc, _ = D.counterfactual_obs(env, *states[t], lay, arm=arm, donor=states[t - lag])
                cf_batch = D.to_batch(xc, instr, shapes)
                c_norm, c_phys, c_act = run(cf_batch)
                rec = {"seed": seed, "t": t, "lagging_arm": arm, "lag": lag, "phase": phase_of(gt_sham, t, other), "stage": int(stage_at(t)),
                       "other_rows": ro, "base_norm": b_norm, "cf_norm": c_norm, "base_phys": b_phys,
                       "cf_phys": c_phys, "base_act": b_act, "cf_act": c_act,
                       "other_state_diff": float(np.abs(D.flat_state(xc) - D.flat_state(xb))[ro].max()),
                       "resp": float(np.abs(c_phys[:, ro[:-1]] - b_phys[:, ro[:-1]]).max())}
                if attribution:
                    for name, keys in (("state", ["observation.state"]),
                                       ("images", [k for k in cf_batch if k.startswith("observation.images.")]),
                                       *[(k.split(".")[-1], [k]) for k in cf_batch if k.startswith("observation.images.")]):
                        b = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base_batch.items()}
                        for k in keys:
                            if k == "observation.state":
                                lr = rows_of(lay, arm)
                                b[k][lr] = cf_batch[k][lr]
                            else:
                                b[k] = cf_batch[k]
                        _, p_phys, _ = run(b)
                        rec[f"attr_{name}"] = float(np.abs(p_phys[:, ro[:-1]] - b_phys[:, ro[:-1]]).max())
                out.append(rec)
    h.remove()
    return out


def replay(pol, tokens, pos, horizon=30, batch=64):
    """Exact ACT forward from stored encoder input tokens [n, S, D] (+ pos [S, D]): normalized actions [n, T, A].
    The decoder input is all zeros, so observations reach the actions only through these tokens.
    pi0.5: tokens = stored sample ids, pos = pi05.Store (fixed-noise replay of the action expert)."""
    from . import pi05 as PI
    if PI.is_pi05(pol):
        return PI.replay(pol, tokens, pos)
    m, out = pol.model, []
    dev = next(pol.parameters()).device
    pe = torch.as_tensor(pos, dtype=torch.float32, device=dev)[:, None]
    with torch.inference_mode():
        for i in range(0, len(tokens), batch):
            x = torch.as_tensor(np.asarray(tokens[i:i + batch], np.float32), device=dev).transpose(0, 1)
            enc = m.encoder(x, pos_embed=pe)
            dec = m.decoder(torch.zeros((m.config.chunk_size, x.shape[1], m.config.dim_model), device=dev), enc,
                            encoder_pos_embed=pe, decoder_pos_embed=m.decoder_pos_embed.weight.unsqueeze(1))
            out.append(m.action_head(dec.transpose(0, 1))[:, :horizon].double().cpu().numpy())
    return np.concatenate(out)


def progress(phys, rows, goal):
    """Joint-space progress of one arm's executed plan toward a goal configuration (rad, positive = closer)."""
    q = phys[:, rows[:-1]]
    return float(np.linalg.norm(q[0] - goal) - np.linalg.norm(q[-1] - goal))


def load_pairs(files):
    """Concatenate pair files: meta list and arrays [n_pairs, tokens, ...]."""
    import json
    meta, arrs = [], {}
    for f in files:
        z = np.load(f)
        meta += [json.loads(m) for m in z["meta"]]
        for k in ("base_h", "cf_h", "base_norm", "cf_norm", "base_phys", "cf_phys", "base_tok", "cf_tok"):
            if k in z:
                arrs.setdefault(k, []).append(z[k])
        if "pos" in z:
            arrs["pos"] = [z["pos"][None]]
    out = {k: np.concatenate(v) for k, v in arrs.items()}
    if "pos" in out:
        out["pos"] = out["pos"][0]
    return meta, out


def columns(arr, idx):
    """[n_pairs, tokens, d] -> d x (len(idx) * tokens) column stack."""
    return arr[idx].reshape(-1, arr.shape[-1]).T if len(idx) else np.zeros((arr.shape[-1], 0))


def head_edit(W, meta, A, lagging_arm, protect_rtol=1e-3, ridge=0.0):
    """Protected contrast edit of the action head for one direction (other arm's rows only).

    Target: zero response of the other arm to `lagging_arm` lagging during approach (C_desired = 0).
    Protected: base activations of every pair (normal behaviour, all phases) and carry-phase contrast columns
    (the necessary shared-object coupling keeps its original response). Returns the EditReport and the index sets.
    """
    from .edit import contrast_edit
    sel = [i for i, m in enumerate(meta) if m["lagging_arm"] == lagging_arm]
    rows = np.array(meta[sel[0]]["other_rows"])
    tgt = [i for i in sel if meta[i]["phase"] == "approach"]
    keep = [i for i in sel if meta[i]["phase"] == "carry"]
    Hc = columns(A["cf_h"] - A["base_h"], tgt)
    Hp = np.hstack([columns(A["base_h"], list(range(len(meta)))), columns(A["cf_h"] - A["base_h"], keep)])
    C = np.zeros((W.shape[0], Hc.shape[1]))
    C[np.setdiff1d(np.arange(W.shape[0]), rows)] = (W @ Hc)[np.setdiff1d(np.arange(W.shape[0]), rows)]
    rep = contrast_edit(W, Hc, C, Hp, rows=rows, ridge=ridge, rtol=protect_rtol)
    return rep, {"target_pairs": tgt, "carry_pairs": keep, "rows": rows.tolist()}


def evaluate_head_edit(W, dW, meta, A, lagging_arm):
    """Offline (exact for the affine head) effect of dW on held-out pairs: normalized-unit contrast norms on the
    other arm's rows, before/after, per phase, plus drift of normal outputs on all rows."""
    sel = [i for i, m in enumerate(meta) if m["lagging_arm"] == lagging_arm]
    rows = np.array(meta[sel[0]]["other_rows"])
    out = {}
    for ph in ("approach", "carry"):
        idx = [i for i in sel if meta[i]["phase"] == ph]
        if not idx:
            continue
        Hc = columns(A["cf_h"] - A["base_h"], idx)
        before, after = W[rows] @ Hc, (W[rows] + dW[rows]) @ Hc
        out[ph] = {"n_pairs": len(idx), "contrast_before": float(np.linalg.norm(before)),
                   "contrast_after": float(np.linalg.norm(after)),
                   "ratio": float(np.linalg.norm(after) / max(np.linalg.norm(before), 1e-12))}
    Hb = columns(A["base_h"], list(range(len(meta))))
    drift = dW @ Hb
    out["normal_drift_max"] = float(np.abs(drift).max())
    out["normal_drift_rms"] = float(np.sqrt((drift ** 2).mean()))
    return out
