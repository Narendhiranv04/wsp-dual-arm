"""PRES-1 (owner-requested, 2026-12-16): why offline preservation metrics missed a total closed-loop competence loss.
Diagnostic only; nothing here selects or accepts an edit (docs/03_METHOD.md, PRES-1).

  events   (CPU)  executed-command trajectories of original and edited nominal episodes: grasp / reopen events,
                  first divergence step vs the original's own run-to-run divergence, per-window command differences
  coverage (CPU)  time steps and stages of the pair samples behind the offline metrics
  offline  (GPU)  the composed edit's output change on the pair samples, by chunk step, action dimension, query time
                  and stage (max and RMS, normalized units and relative to the original's across-sample spread), and
                  its departure from the linear prediction of the unit-edit columns (nonlinear composition)
"""
import argparse
import collections
import glob
import json
import os

import numpy as np


def _noms(path):
    out = {}
    for x in open(path):
        try:
            e = json.loads(x)
        except ValueError:
            continue
        if e["key"] == "nom":
            out[e["seed"]] = (np.asarray(e["res"]["exec"], float), e["res"]["success"], e["res"]["steps"])
    return out


def _close(x, g):
    i = np.where(x[:, g] < 0.5)[0]
    return int(i[0]) if len(i) else None


def _first_diff(a, b, thr=0.1):
    n = min(len(a), len(b))
    i = np.where(np.abs(a[:n] - b[:n]).max(1) > thr)[0]
    return int(i[0]) if len(i) else None


def _med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def events(orig_full, orig_other, edit_full, grip=(6, 13)):
    """orig_full: original full run (its nominal episodes, competent scenes); orig_other: a second original run on the
    same seeds (run-to-run baseline); edit_full: the edited full run."""
    o1, o2, ed = _noms(orig_full + ".partial"), _noms(orig_other + ".partial"), _noms(edit_full + ".partial")
    rows = {r["seed"]: r for r in map(json.loads, open(orig_full))}
    S = sorted(s for s, r in rows.items() if r.get("nominal_success") and r.get("replicates") and s in ed)
    joints = {grip[0]: slice(0, grip[0]), grip[1]: slice(grip[0] + 1, grip[1])}
    res = {"scenes": len(S), "orig_steps_median": _med([o1[s][2] for s in S]), "edit_steps_median": _med([ed[s][2] for s in S])}
    for name, g in zip(("left", "right"), grip):
        co, ce = [_close(o1[s][0], g) for s in S], [_close(ed[s][0], g) for s in S]
        reo = lambda x, c: (c + int(np.where(x[c:, g] > 0.8)[0][0])) if c is not None and (x[c:, g] > 0.8).any() else None
        mv = lambda x, c: float(np.linalg.norm(x[min(c + 60, len(x) - 1), joints[g]] - x[c, joints[g]])) if c is not None else None
        res[name] = {"close_step_median": {"orig": _med(co), "edit": _med(ce)},
                     "reopen_after_close": {"orig": sum(reo(o1[s][0], c) is not None for s, c in zip(S, co)),
                                            "edit": sum(reo(ed[s][0], c) is not None for s, c in zip(S, ce))},
                     "joint_motion_60_after_close_median": {"orig": _med([mv(o1[s][0], c) for s, c in zip(S, co)]),
                                                            "edit": _med([mv(ed[s][0], c) for s, c in zip(S, ce)])}}
    pairs = [(_first_diff(o1[s][0], o2[s][0]), _first_diff(o1[s][0], ed[s][0])) for s in S if s in o2]
    res["first_divergence_step"] = {"orig_vs_orig_median": _med([a for a, _ in pairs]),
                                    "orig_vs_orig_never": sum(a is None for a, _ in pairs),
                                    "orig_vs_edit_median": _med([b for _, b in pairs]), "pairs": len(pairs)}
    win = {}
    for lo, hi in ((0, 30), (30, 60), (-60, 0), (0, 60)):
        key = f"t{lo}_{hi}" if lo >= 0 and hi <= 60 and (lo, hi) in ((0, 30), (30, 60)) else f"grasp{lo:+d}_{hi:+d}"
        for tag, other in (("orig_vs_orig", o2), ("orig_vs_edit", ed)):
            d = []
            for s in S:
                if s not in other:
                    continue
                a, b = o1[s][0], other[s][0]
                if key.startswith("grasp"):
                    c = [_close(a, g) for g in grip]
                    if None in c:
                        continue
                    a0, a1 = max(c) + lo, max(c) + hi
                else:
                    a0, a1 = lo, hi
                n = min(len(a), len(b), a1)
                if n > max(a0, 0):
                    d.append(np.abs(a[max(a0, 0):n] - b[max(a0, 0):n]).mean(0))
            if d:
                m = np.mean(d, 0)
                win.setdefault(key, {})[tag] = {"joints_L": round(float(m[joints[grip[0]]].mean()), 4),
                                                "grip_L": round(float(m[grip[0]]), 4),
                                                "joints_R": round(float(m[joints[grip[1]]].mean()), 4),
                                                "grip_R": round(float(m[grip[1]]), 4)}
    res["mean_abs_command_difference"] = win
    return res


def coverage(pairs_dir, task):
    out = {}
    for sp in ("calibration", "discovery"):
        ts, st, per = [], collections.Counter(), []
        for f in sorted(glob.glob(os.path.join(pairs_dir, f"{task}_pi05_{sp}_s*_onset.npz"))):
            meta = [json.loads(s) for s in np.load(f)["meta"]]
            per.append(sorted({m["t"] for m in meta}))
            ts += [m["t"] for m in meta]
            st.update(m["stage"] for m in meta)
        if ts:
            out[sp] = {"pairs": len(ts), "episodes": len(per), "query_steps_per_episode_median": _med([len(x) for x in per]),
                       "t_min": int(min(ts)), "t_median": _med(ts), "t_max": int(max(ts)),
                       "stages": {str(k): v for k, v in sorted(st.items())}}
    return out


def _summ(diff, spread, b0shape, meta, groups, n_exec):
    """diff: [n, H, A] edited - original outputs; spread: [A] original across-sample std per dimension."""
    a = np.abs(diff)
    rel = a / np.maximum(spread, 1e-6)
    out = {"rms": float(np.sqrt(np.mean(diff ** 2))), "max_abs": float(a.max()),
           "p99_abs": float(np.percentile(a, 99)),
           "rms_first_executed": float(np.sqrt(np.mean(diff[:, :n_exec] ** 2))),
           "by_dim_group_rms": {k: float(np.sqrt(np.mean(diff[..., v] ** 2))) for k, v in groups.items()},
           "by_dim_group_rel_spread_mean": {k: float(rel[..., v].mean()) for k, v in groups.items()},
           "by_chunk_step_rms": [float(np.sqrt(np.mean(diff[:, h] ** 2))) for h in range(0, diff.shape[1], 10)]}
    for key in ("t", "stage"):
        bins = collections.defaultdict(list)
        for i, m in enumerate(meta):
            bins[(m[key] // 20) * 20 if key == "t" else m[key]].append(i)
        out[f"by_{key}_rms"] = {str(k): float(np.sqrt(np.mean(diff[v] ** 2))) for k, v in sorted(bins.items())}
    return out


def offline(work, task, arm, phases, fit, linear, scales, n_exec=10):
    from . import admit as AD, allocate as AL, lab as LB
    AD.PROTO = "G4S"
    L = LB.Lab(work, protocol="G4S")
    r = json.load(open(fit))
    tmp = os.path.join(os.path.dirname(os.path.abspath(fit)), "pres1_coef.json")
    json.dump({"linear_calibration": r["linear_calibration"]}, open(tmp, "w"))
    eds = AD._composed(L, task, arm, phases, tmp, scales)
    pol = L._policy(task)[0]
    z = np.load(linear, allow_pickle=True)
    names, D = json.loads(str(z["names"])), z["D"]
    c = np.array([r["linear_calibration"]["coefficients"][t] for t in names])
    res = {"scales": scales}
    for sp in ("calibration", "discovery"):
        meta, A = L._split(sp)
        idx = list(range(len(meta)))
        b0 = np.asarray(AL.outputs(pol, A, idx, "base"))
        A_dim = b0.shape[-1]
        h = A_dim // 2
        groups = {"joints_L": list(range(0, h - 1)), "grip_L": [h - 1], "joints_R": list(range(h, A_dim - 1)),
                  "grip_R": [A_dim - 1]}
        spread = b0.reshape(-1, A_dim).std(0)
        for k, ed, _ in eds:
            b1 = np.asarray(AL.outputs(pol, A, idx, "base", ed))
            s = _summ(b1 - b0, spread, b0.shape, meta, groups, n_exec)
            if sp == "calibration" and D.shape[0] == b0.size:
                pred = (D @ (k * c)).reshape(b0.shape)
                act = b1 - b0
                s["linear_prediction"] = {"rel_error": float(np.linalg.norm(act - pred) / max(np.linalg.norm(act), 1e-12)),
                                          "cosine": float((act.ravel() @ pred.ravel()) /
                                                          max(np.linalg.norm(act) * np.linalg.norm(pred), 1e-12)),
                                          "pred_rms": float(np.sqrt(np.mean(pred ** 2)))}
            res.setdefault(sp, {})[str(k)] = s
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["events", "coverage", "offline"])
    ap.add_argument("--orig"), ap.add_argument("--orig-other"), ap.add_argument("--edit")
    ap.add_argument("--pairs"), ap.add_argument("--task", default="robotwin_pick_dual_bottles")
    ap.add_argument("--work"), ap.add_argument("--arm"), ap.add_argument("--phases", type=int, nargs="+")
    ap.add_argument("--fit"), ap.add_argument("--linear"), ap.add_argument("--scales", type=float, nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "events":
        r = events(a.orig, a.orig_other, a.edit)
    elif a.what == "coverage":
        r = coverage(a.pairs, a.task)
    else:
        r = offline(a.work, a.task, a.arm, a.phases, a.fit, a.linear, a.scales)
    json.dump(r, open(a.out, "w"), indent=1)
    print(json.dumps(r, indent=1)[:4000])


if __name__ == "__main__":
    main()
