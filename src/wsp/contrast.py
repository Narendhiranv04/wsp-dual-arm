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


def build(pol, pre, post, env, task, seed, exec_cmds, gt_sham, lags=(30, 60), horizon=30,
          capture=("model.action_head",), attribution=True):
    """Returns a list of pair records with activations (tokens 0..horizon-1) and responses."""
    T = len(exec_cmds)
    qs = [t for t in range(horizon, T - horizon, horizon)]
    need = sorted(set(qs) | {t - l for t in qs for l in lags if t - l >= 0})
    states, lay, instr = D.states_along(env, seed, exec_cmds, need)
    shapes = D.image_shapes(pol)

    def run(batch):
        with P.Capture(pol, capture) as cap:
            norm, phys = P.infer(pol, pre, post, batch)
        return norm[:horizon], phys[:horizon], {n: v[-1][0][0, :horizon].numpy() for n, v in cap.data.items()}

    out = []
    for t in qs:
        xb, _ = D.counterfactual_obs(env, *states[t], lay)
        base_batch = D.to_batch(xb, instr, shapes)
        b_norm, b_phys, b_act = run(base_batch)
        for arm in D.ARMS:
            other = "right" if arm == "left" else "left"
            ro = rows_of(lay, other)
            for lag in lags:
                if t - lag < 0:
                    continue
                xc, _ = D.counterfactual_obs(env, *states[t], lay, arm=arm, donor=states[t - lag])
                cf_batch = D.to_batch(xc, instr, shapes)
                c_norm, c_phys, c_act = run(cf_batch)
                rec = {"seed": seed, "t": t, "lagging_arm": arm, "lag": lag, "phase": phase_of(gt_sham, t, other),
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
    return out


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
        for k in ("base_h", "cf_h", "base_norm", "cf_norm", "base_phys", "cf_phys"):
            arrs.setdefault(k, []).append(z[k])
    return meta, {k: np.concatenate(v) for k, v in arrs.items()}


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
