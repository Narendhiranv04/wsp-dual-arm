"""Methodology items 3-5 on Gym-ALOHA ACT (diagnostics: they admit nothing, select nothing and fit nothing).

Item 4, cooperative task-space metrics, read per step from the MuJoCo state (`aloha.rollout(trace=...)`). For each
gripper they cover absolute motion: path length, mean speed and stationary fraction, inside and outside a hold window.
They also cover relative pose (gripper-gripper distance and relative rotation angle), object stability (box lift
height, peak speed, drops = a lift followed by a return to rest before success) and role progress (giver lift,
receiver contact, transfer, receiver approach after a hold's release).

Item 5 asks whether an edit's closed-loop gain is explained by speed changes, a stationary arm or degraded progress.
Original and edited runs are paired per seed under the same protocol (nominal, target arm held at the target stage
entry with replan-on-release, matched sham). The rule in `explained_by` was fixed before any run.

Item 3 is a replanning-rate probe: the held-condition failure, the oracle and the edit's effect across executed-chunk
lengths (re-query every h steps). Does the coordination failure or its repair depend on the replanning frequency or
reaction latency?
"""
import argparse
import json
import os

import numpy as np

from . import lab as LB
from . import aloha as AL

STILL, SETTLE, LIFT, REST = 0.02, 10, 0.03, 0.01   # m/s stationary; settle steps; lift / rest height above start (m)
ROLE = {"aloha_transfer_cube": {"giver": "right", "receiver": "left"}}


def trace(env):
    """Gripper positions and orientations of both arms and the box pose, from the simulator state."""
    d = AL._physics(env).named.data
    out = {a: np.asarray(d.xpos[f"vx300s_{a}/gripper_link"], float).copy() for a in AL.ARMS}
    out.update({f"R_{a}": np.asarray(d.xmat[f"vx300s_{a}/gripper_link"], float).reshape(3, 3).copy() for a in AL.ARMS})
    out["box"] = np.asarray(d.xpos["box"], float).copy()
    return out


def _first(mask, start=0):
    i = np.flatnonzero(np.asarray(mask)[start:])
    return int(i[0] + start) if len(i) else None


def metrics(tr, stages, hz, hold=None, roles=None):
    """Task-space metrics of one rollout. tr: list of trace() dicts (T+1); stages: per-step stage levels (T+1);
    hold: (start, n_steps) or None; roles: {"giver": arm, "receiver": arm}."""
    roles = roles or {"giver": "right", "receiver": "left"}
    P = {a: np.array([x[a] for x in tr]) for a in AL.ARMS}
    R = {a: np.array([x[f"R_{a}"] for x in tr]) for a in AL.ARMS}
    box, st, T = np.array([x["box"] for x in tr]), np.asarray(stages), len(tr)
    win = np.zeros(T, bool)
    if hold is not None and hold[0] is not None:
        win[hold[0]:hold[0] + hold[1]] = True
    t_succ = _first(st >= 4)
    live = np.arange(T) < (t_succ if t_succ is not None else T)       # until success (then the task is over)
    out = {"steps": T - 1, "success": t_succ is not None, "time_success_s": None if t_succ is None else t_succ / hz}
    for a in AL.ARMS:
        step = np.r_[np.linalg.norm(np.diff(P[a], axis=0), axis=1), 0.0]
        sp = step * hz
        out[f"path_{a}"] = float(step[live].sum())
        out[f"speed_{a}"] = float(sp[live & ~win].mean()) if (live & ~win).any() else None
        out[f"stationary_{a}_outside_hold"] = float((sp[live & ~win] < STILL).mean()) if (live & ~win).any() else None
        if win.any():
            out[f"stationary_{a}_hold"] = float((sp[win] < STILL).mean())
            out[f"path_{a}_hold"] = float(step[win].sum())
            post = live & (np.arange(T) >= hold[0] + hold[1])
            out[f"stationary_{a}_after_release"] = float((sp[post] < STILL).mean()) if post.any() else None
    dist = np.linalg.norm(P["left"] - P["right"], axis=1)
    cos = (np.einsum("tij,tij->t", R["left"], R["right"]) - 1) / 2       # trace(Rl' Rr) = sum_ij Rl_ij Rr_ij
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    t3 = _first(st >= 3)
    out.update(rel_dist_min=float(dist.min()), rel_dist_at_contact=None if t3 is None else float(dist[t3]),
               rel_angle_at_contact_deg=None if t3 is None else float(ang[t3]))
    z0 = box[min(SETTLE, T - 1), 2]
    h = box[:, 2] - z0
    vb = np.r_[np.linalg.norm(np.diff(box, axis=0), axis=1) * hz, 0.0]
    lifted, drops, t = False, 0, SETTLE
    for t in range(SETTLE, T if t_succ is None else t_succ):
        if not lifted and h[t] > LIFT:
            lifted = True
        elif lifted and h[t] < REST:
            lifted, drops = False, drops + 1
    out.update(box_max_height=float(h.max()), box_max_speed=float(vb[SETTLE:].max()) if T > SETTLE else None,
               box_drops=drops, box_final_xy_shift=float(np.linalg.norm(box[-1, :2] - box[min(SETTLE, T - 1), :2])))
    for k in range(1, 5):
        tk = _first(st >= k)
        out[f"t_stage{k}_s"] = None if tk is None else tk / hz
    rc = roles["receiver"]
    rb = np.linalg.norm(P[rc] - box, axis=1)
    if win.any():
        rel = hold[0] + hold[1]
        out["receiver_box_dist_at_release"] = float(rb[min(rel, T - 1)])
        tc = _first(st >= 3, rel)
        out["release_to_contact_s"] = None if tc is None else (tc - rel) / hz
        out["release_to_success_s"] = None if t_succ is None or t_succ < rel else (t_succ - rel) / hz
    return out


def _runs(D, pol, task, seed, env, hor, arm, trig, hold, oracle=False):
    """Nominal, held (replan on release) and matched sham (one extra query at the release step); optional oracle."""
    p, a, b = pol
    nom = D.rollout(p, a, b, task, seed, env=env, horizon=hor, trace=trace)
    t0 = LB.Lab._events(nom)["stage"].get(int(trig.split(":")[1]))
    out = {"nominal": (nom, None), "t0": t0}
    if t0 is None:
        return out
    held = D.rollout(p, a, b, task, seed, hold=(arm, t0, hold), env=env, horizon=hor, replan_on_release=True, trace=trace)
    ra = held.get("replanned_at")
    sham = D.rollout(p, a, b, task, seed, env=env, horizon=hor, replan_at=ra, trace=trace) if ra is not None else nom
    out.update(held=(held, (held["hold_start"], hold)), sham=(sham, (t0, hold)))
    if oracle:
        orc = D.rollout(p, a, b, task, seed, hold=("both", t0, hold), env=env, horizon=hor, replan_on_release=True)
        out["oracle"] = (orc, None)
    return out


def _with_edit(L, task, edited, fn):
    """Run fn() on the original policy, then on the edited one (the saved checkpoint's parameter differences written
    into the same loaded policy), then restore the original weights."""
    import torch
    from . import admit as AD
    from . import policy as PO
    ed, meta = AD._checkpoint_edit(L, task, edited)
    p = L._policy(task)[0]
    prm = dict(p.named_parameters())
    keep = {k: prm[k].detach().clone() for k in ed}
    res = {"original": fn()}
    for k, d in ed.items():
        PO.write_tensor(p, k, d)
    try:
        res["edited"] = fn()
    finally:
        with torch.no_grad():
            for k in ed:
                prm[k].copy_(keep[k])
    return res, meta


def item5(L, task, arm, edited, stage=2, seconds=1.0, n=50, split="validation", out_path=None):
    D, env, hz, hor = L._plat(task), L._envr(task), L._hz(task), L._horizon(task)
    hold, roles = int(round(seconds * hz)), ROLE.get(task)

    def fn():
        rows = []
        for s in L._seeds(split, n):
            r = _runs(D, L._policy(task), task, s, env, hor, arm, f"stage:{stage}", hold)
            row = {"seed": s, "t0": r["t0"]}
            for c in ("nominal", "held", "sham"):
                if c in r:
                    rec, w = r[c]
                    row[c] = metrics(rec["trace"], [g["stage"] for g in rec["gt"]], hz, w, roles)
            rows.append(row)
        return rows
    res, meta = _with_edit(L, task, edited, fn)
    out = {"probe": "taskspace_item5", "task": task, "held_arm": arm, "stage": stage, "hold_s": seconds, "split": split,
           "edit": meta, "summary": summarise(res), "explained_by": explained_by(res), "rows": res}
    if out_path:
        json.dump(out, open(out_path, "w"), indent=1, default=float)
    return out


def _pairs(res, cond, key):
    o = {r["seed"]: r[cond][key] for r in res["original"] if cond in r and r[cond].get(key) is not None}
    e = {r["seed"]: r[cond][key] for r in res["edited"] if cond in r and r[cond].get(key) is not None}
    return [(o[s], e[s]) for s in o if s in e]


def summarise(res):
    """Per condition and metric: original mean, edited mean, paired change (bootstrap CI over seeds)."""
    out = {}
    for cond in ("nominal", "sham", "held"):
        keys = sorted({k for r in res["original"] if cond in r for k, v in r[cond].items() if isinstance(v, (int, float, bool))})
        for k in keys:
            pr = _pairs(res, cond, k)
            if pr:
                o, e = np.array(pr, float).T
                out[f"{cond}.{k}"] = {"original": LB._r(o.mean()), "edited": LB._r(e.mean()), "paired_change": LB.boot(list(e - o))}
    return out


def explained_by(res):
    """Rule fixed before any run (docs/03_METHOD.md, items 3-5). A closed-loop gain is flagged as explained by
    slowdown: median nominal time-to-success ratio edited/original > 1.10;
    stationary arm: in nominal runs, either arm's stationary fraction rises by > 0.10 (paired mean) or its path length
      falls below 0.85x (median ratio); or, in held runs, either arm's stationary fraction after release rises by > 0.10;
    degraded progress: edited held runs' median release-to-success time > 1.25x the original matched shams', or the
      nominal box-drop rate rises by > 0.05."""
    med = lambda pr: float(np.median([e / o for o, e in pr if o])) if pr else None
    mean_d = lambda pr: float(np.mean([e - o for o, e in pr])) if pr else None
    f = {"slowdown": {"nominal_time_ratio": med(_pairs(res, "nominal", "time_success_s"))}}
    f["slowdown"]["flag"] = bool(f["slowdown"]["nominal_time_ratio"] is not None and f["slowdown"]["nominal_time_ratio"] > 1.10)
    sa = {}
    for a in AL.ARMS:
        sa[f"nominal_stationary_change_{a}"] = mean_d(_pairs(res, "nominal", f"stationary_{a}_outside_hold"))
        sa[f"nominal_path_ratio_{a}"] = med(_pairs(res, "nominal", f"path_{a}"))
        sa[f"held_after_release_stationary_change_{a}"] = mean_d(_pairs(res, "held", f"stationary_{a}_after_release"))
    sa["flag"] = any((v is not None and ((k.startswith("nominal_path") and v < 0.85) or (not k.startswith("nominal_path") and v > 0.10)))
                     for k, v in sa.items())
    f["stationary_arm"] = sa
    eh = [r["held"]["release_to_success_s"] for r in res["edited"] if "held" in r and r["held"].get("release_to_success_s") is not None]
    os_ = [r["sham"]["release_to_success_s"] for r in res["original"] if "sham" in r and r["sham"].get("release_to_success_s") is not None]
    drop = lambda rows: np.mean([r["nominal"]["box_drops"] > 0 for r in rows]) if rows else None
    dp = {"edited_held_release_to_success_median_s": float(np.median(eh)) if eh else None,
          "original_sham_release_to_success_median_s": float(np.median(os_)) if os_ else None,
          "nominal_drop_rate_change": None if drop(res["original"]) is None else float(drop(res["edited"]) - drop(res["original"]))}
    dp["flag"] = bool((eh and os_ and np.median(eh) > 1.25 * np.median(os_)) or
                      (dp["nominal_drop_rate_change"] is not None and dp["nominal_drop_rate_change"] > 0.05))
    f["degraded_progress"] = dp
    f["gain_explained"] = bool(f["slowdown"]["flag"] or sa["flag"] or dp["flag"])
    f["amendment_1"] = amended_stationary(res)
    f["gain_explained_amendment_1"] = bool(f["slowdown"]["flag"] or dp["flag"] or f["amendment_1"]["flag"]
                                           or any(v is not None and (v < 0.85 if k.startswith("nominal_path") else v > 0.10)
                                                  for k, v in sa.items() if k.startswith("nominal")))
    return f


def amended_stationary(res):
    """Amendment 1 (2026-12-12, after a 2-seed smoke, before the full run; the pre-registered flag is still reported).
    The held-run 'stationary after release' comparison of edited vs original held runs mixes windows: a repaired C2
    handover keeps the giver still with the cube until receiver contact and ends at success, while a failed original
    run is measured to the episode end. Compared instead: edited held vs the ORIGINAL matched sham (the unperturbed
    reference) on seeds where both succeed, so both windows run from release to success; flag if either arm's
    stationary fraction is higher by > 0.10 (paired mean)."""
    o = {r["seed"]: r["sham"] for r in res["original"] if "sham" in r and r["sham"]["success"]}
    e = {r["seed"]: r["held"] for r in res["edited"] if "held" in r and r["held"]["success"]}
    out = {"n_scenes": len(set(o) & set(e))}
    for a in AL.ARMS:
        k = f"stationary_{a}_after_release"
        d = [e[s][k] - o[s][k] for s in set(o) & set(e) if e[s].get(k) is not None and o[s].get(k) is not None]
        out[f"edited_held_minus_original_sham_{a}"] = LB.boot(d)
    out["flag"] = any((v["mean"] or 0) > 0.10 for k, v in out.items() if k.startswith("edited_held"))
    return out


def replan(L, task, arm, edited, horizons=(10, 25, 50, 100), stage=2, seconds=1.0, n=30, split="validation", out_path=None):
    """Item 3: original and edited, per executed-chunk length h: nominal, held (replan on release), matched sham and
    both-held oracle success per seed."""
    D, env, hz = L._plat(task), L._envr(task), L._hz(task)
    hold, res = int(round(seconds * hz)), {}

    def fn():
        rows = {}
        for h in horizons:
            for s in L._seeds(split, n):
                r = _runs(D, L._policy(task), task, s, env, int(h), arm, f"stage:{stage}", hold, oracle=True)
                rows.setdefault(str(h), []).append({"seed": s, "t0": r["t0"], **{c: bool(r[c][0]["success"])
                                                    for c in ("nominal", "held", "sham", "oracle") if c in r}})
        return rows
    res, meta = _with_edit(L, task, edited, fn)
    summ = {}
    for h in map(str, horizons):
        o = {r["seed"]: r for r in res["original"][h]}
        e = {r["seed"]: r for r in res["edited"][h]}
        both = [s for s in o if "held" in o[s] and s in e and "held" in e[s]]
        rate = lambda d, c: LB.boot([float(d[s][c]) for s in both])
        summ[h] = {"n_scenes": len(both),
                   **{f"{p}_{c}": rate(d, c)["mean"] for p, d in (("original", o), ("edited", e)) for c in ("nominal", "sham", "held", "oracle")},
                   "original_gap_sham_minus_held": LB.boot([float(o[s]["sham"]) - float(o[s]["held"]) for s in both]),
                   "original_oracle_minus_held": LB.boot([float(o[s]["oracle"]) - float(o[s]["held"]) for s in both]),
                   "edit_held_gain": LB.boot([float(e[s]["held"]) - float(o[s]["held"]) for s in both]),
                   "edit_sham_change": LB.boot([float(e[s]["sham"]) - float(o[s]["sham"]) for s in both])}
    out = {"probe": "replan_rate_item3", "task": task, "held_arm": arm, "stage": stage, "hold_s": seconds, "split": split,
           "horizons": list(horizons), "edit": meta, "summary": summ, "rows": res}
    if out_path:
        json.dump(out, open(out_path, "w"), indent=1, default=float)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["item5", "replan"])
    ap.add_argument("--task", default="aloha_transfer_cube")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--edited", required=True, help="saved edited checkpoint dir (edit = its parameter differences)")
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--n", type=int)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--horizons", type=int, nargs="+", default=[10, 25, 50, 100])
    ap.add_argument("--protocol", default="G4.1")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    L = LB.Lab(os.path.join(os.path.dirname(os.path.abspath(a.out)), "lab"), protocol=a.protocol)
    if a.what == "item5":
        res = item5(L, a.task, a.arm, a.edited, a.stage, a.seconds, a.n or 50, a.split, a.out)
        print(json.dumps({"explained_by": res["explained_by"]}, default=float))
    else:
        res = replan(L, a.task, a.arm, a.edited, tuple(a.horizons), a.stage, a.seconds, a.n or 30, a.split, a.out)
        print(json.dumps(res["summary"], default=float)[:3000])


if __name__ == "__main__":
    main()
