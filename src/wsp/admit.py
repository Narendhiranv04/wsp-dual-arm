"""Target admission and mathematical editability (protocol G3), run before any agent session or candidate edit.

Statistics are per independent SCENE (seed): pairs/frames of one scene are pooled first, and 95% CIs bootstrap over
scenes. Seeds: competence on screening; coordination, response and editability on discovery (analysis) and
calibration (fit) scenes. Validation and final-test seeds are never touched here. Pretrained-only: rollouts, exact
replays, closed-form linear algebra; nothing is trained and nothing here is an agent.

    python -m wsp.admit competence   --task T --out f.json [--n 50]
    python -m wsp.admit coordination --task T --arm left --trigger stage:1 --seconds 2 --out f.json
    python -m wsp.admit response     --task T --arm left --phases 1 --out f.json
    python -m wsp.admit feasibility  --task T --arm left --phases 1 --out f.json [--tensors ...] [--act 3]
    python -m wsp.admit verdict      --out f.json  competence.json coordination.json response.json feasibility.json

coordination: per scene and replicate, the one-arm hold (replan on release), its matched sham and the PHYSICAL ORACLE,
both arms held for the same window (the partner waits exactly: a directly specified intervention, not an edit),
plus open-loop necessity replays of the successful nominal run. feasibility, per editable tensor: overlap of target
and protected key contrasts, target rank and singular values after projecting out protected and normal keys, and the
minimal-norm protected-null edit (a fixed analytical WSP edit, no agent) fitted on calibration scenes: its residual
there, the share of the desired change it reaches on held-out discovery scenes, its leakage and norm; for the best
tensors the same edits in action space, their pairwise cosines and their sum (complementarity across layers).
"""
import argparse
import json
import os

import numpy as np

from . import allocate as AL, lab as LB, operators as O

PROTO = "G3"           # admission protocol (configs/acceptance.yml); G3.1 adds stage-onset pairs
STRENGTH = 0.25        # desired target change at a tensor's output for the analytical probe (+25%)


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def competence(L, task, n=50):
    runs = {s: L._sham_run(task, s) for s in L._seeds("screening", n)}
    k = sum(bool(r["success"]) for r in runs.values())
    return {"probe": "competence", "task": task, "policy": L.kind, "split": "screening", "n": len(runs), "success": k,
            "rate": round(k / len(runs), 4), "wilson95": wilson(k, len(runs)),
            "max_stage_histogram": {int(m): sum(r["max_stage"] == m for r in runs.values())
                                    for m in sorted({r["max_stage"] for r in runs.values()})}}


def coordination(L, task, arm, trigger, seconds, n=30, reps=None):
    D, hz, (p, a, b), env = L._plat(task), L._hz(task), L._policy(task), L._envr(task)
    hor, hold = L._horizon(task), int(float(seconds) * hz)
    reps = reps or LB.PROTOCOLS[PROTO]["admission"]["replicates"][LB.TASKS[task]["platform"]]
    rows = []
    for s in L._seeds("discovery", n):
        nom = L._sham_run(task, s)
        t0 = L._t0(nom, trigger)
        row = {"seed": s, "nominal_success": bool(nom["success"]), "t0": t0}
        if not nom["success"] or t0 is None:       # competent scenes only, selected on the separate nominal run
            rows.append({**row, "skipped": "nominal failed" if not nom["success"] else "trigger not reached"})
            continue
        out = []
        for _ in range(reps):
            held = D.rollout(p, a, b, task, s, hold=(arm, t0, hold), env=env, horizon=hor, replan_on_release=True)
            ra = held.get("replanned_at")
            sham = D.rollout(p, a, b, task, s, env=env, horizon=hor, replan_at=ra) if ra is not None else nom
            orc = D.rollout(p, a, b, task, s, hold=("both", t0, hold), env=env, horizon=hor, replan_on_release=True)
            out.append([bool(sham["success"]), bool(held["success"]), bool(orc["success"])])
        lay = {k: (slice(v[0], v[1]), v[2]) for k, v in nom["layout"].items()}
        nec = {k: bool(D.rollout(None, None, None, task, s, env=env, replay=D.shifted_commands(
            nom["exec"], lay, arm, t0, hold, **kw))["success"]) for k, kw in (("one_arm", {}), ("both", {"other_wait": t0}))}
        o = np.array(out, float).mean(0)
        rows.append({**row, "replicates": out, "p_sham": o[0], "p_held": o[1], "p_oracle": o[2], "necessity": nec})
        print(json.dumps(rows[-1]), flush=True)
    ok = [r for r in rows if "skipped" not in r]
    gap, rec = [r["p_sham"] - r["p_held"] for r in ok], [r["p_oracle"] - r["p_held"] for r in ok]
    return {"probe": "coordination", "task": task, "policy": L.kind, "held_arm": arm, "trigger": trigger,
            "hold_s": seconds, "replicates": reps, "executor": "replan_on_release; matched sham", "scenes": len(ok),
            "failure_gap": LB.boot(gap), "oracle_recovery": LB.boot(rec),
            "p_sham": LB.boot([r["p_sham"] for r in ok]), "p_held": LB.boot([r["p_held"] for r in ok]),
            "p_oracle": LB.boot([r["p_oracle"] for r in ok]),
            "reproducible_failure_scenes": sum(all(x[0] and not x[1] for x in r["replicates"]) for r in ok),
            "held_replicate_agreement": round(float(np.mean([len({x[1] for x in r["replicates"]}) == 1 for r in ok])), 4) if ok else None,
            "necessity_open_loop": {"scenes": len(ok), "one_arm_delayed_success": sum(r["necessity"]["one_arm"] for r in ok),
                                    "both_delayed_success": sum(r["necessity"]["both"] for r in ok)}, "per_scene": rows}


def dose(L, task, arm, trigger, seconds, alphas=(0.0, 0.25, 0.5, 0.75, 1.0), n=30, reps=None):
    """Physical dose-response (owner item 8: directly specified intervention): `arm` held as in `coordination`
    while the partner executes only (1 - alpha) of each planned command increment (alpha = waiting in the sense of
    `scene_wait`: 0 = plain hold, 1 = physical oracle). Success per alpha over the competent discovery scenes gives
    the waiting a weight edit would have to produce."""
    D, hz, (p, a, b), env = L._plat(task), L._hz(task), L._policy(task), L._envr(task)
    hor, hold = L._horizon(task), int(float(seconds) * hz)
    reps = reps or LB.PROTOCOLS[PROTO]["admission"]["replicates"][LB.TASKS[task]["platform"]]
    rows = []
    for s in L._seeds("discovery", n):
        nom = L._sham_run(task, s)
        t0 = L._t0(nom, trigger)
        if not nom["success"] or t0 is None:
            continue
        row = {"seed": s, "t0": t0}
        for al in alphas:
            row[str(al)] = float(np.mean([D.rollout(p, a, b, task, s, hold=(arm, t0, hold, float(al)), env=env,
                                                    horizon=hor, replan_on_release=True)["success"] for _ in range(reps)]))
        rows.append(row)
        print(json.dumps(row), flush=True)
    return {"probe": "dose", "task": task, "policy": L.kind, "held_arm": arm, "trigger": trigger, "hold_s": seconds,
            "replicates": reps, "scenes": len(rows), "alphas": list(alphas),
            "success_by_alpha": {str(al): LB.boot([r[str(al)] for r in rows]) for al in alphas}, "per_scene": rows}


def _pairs(L, task, split):
    if (task, split) not in L.pairs:
        L.pairs[(task, split)] = L._build(task, split, {"discovery": 8, "calibration": 12, "validation": 12,
                                                         **LB.PROTOCOLS[PROTO].get("scenes", {})}[split])
    return L.pairs[(task, split)]


def _lock(L, task, arm, phases):
    """Minimal target context for the lab's offline scorer (not a session lock; no budget, no ledger)."""
    L.target, L._ref, L._task = {"task": task, "phases": [int(x) for x in phases], "arm": arm}, {}, task


def response(L, task, arm, phases, split="discovery"):
    _pairs(L, task, split)
    _lock(L, task, arm, phases)
    meta, A = L._split(split)
    pol, idx = L._policy(task)[0], list(range(len(meta)))
    b0, c0 = AL.outputs(pol, A, idx, "base"), AL.outputs(pol, A, idx, "cf")
    it = [i for i, m in enumerate(meta) if m["lagging_arm"] == arm and m["phase"] == "approach"]
    ip = [i for i, m in enumerate(meta) if m["phase"] == "carry"]
    w = LB.scene_wait(meta, b0, c0, it, b0)
    part = {k: LB.boot(list(LB.scene_wait(meta, b0, c0, it, b0, rows=k).values())) for k in ("joints", "gripper")}
    mag = lambda sel: {s: float(np.mean([np.linalg.norm((c0[i] - b0[i])[:, meta[i]["other_rows"]]) for i in sel
                                         if meta[i]["seed"] == s])) for s in {meta[i]["seed"] for i in sel}}
    return {"probe": "response", "task": task, "policy": L.kind, "arm": arm, "phases": phases, "split": split,
            "pairs": {"target": len(it), "protected": len(ip)}, "scene_wait": LB.boot(list(w.values())),
            "scene_wait_joints_only": part["joints"], "scene_wait_gripper_only": part["gripper"],
            "scenes_waiting": sum(v > 0 for v in w.values()), "per_scene_wait": {int(k): round(v, 4) for k, v in w.items()},
            "target_response_norm": LB.boot(list(mag(it).values())), "protected_response_norm": LB.boot(list(mag(ip).values()))}


def _keys(L, pol, meta, A, arm, t):
    it = [i for i, m in enumerate(meta) if m["lagging_arm"] == arm and m["phase"] == "approach"]
    ip = [i for i, m in enumerate(meta) if m["phase"] == "carry" or m["lagging_arm"] != arm]
    d = lambda s: AL.layer_inputs(pol, A, s, "cf", t) - AL.layer_inputs(pol, A, s, "base", t)
    return d(it), d(ip), AL.layer_inputs(pol, A, list(range(len(meta))), "base", t), meta[it[0]]["other_rows"]


def _complement(K, e):
    """Orthonormal basis of the span holding fraction e of K's energy (eigh of the d x d Gram matrix)."""
    ev, U = np.linalg.eigh(K @ K.T)
    ev, U = ev[::-1].clip(0), U[:, ::-1]
    p = int(np.searchsorted(np.cumsum(ev) / max(ev.sum(), 1e-300), e) + 1)
    return U[:, :p]


def _sv(K, ref, k=8):
    """Top singular values relative to `ref` (the unprojected target's largest) and the 90%-energy rank."""
    s = np.sqrt(np.linalg.eigvalsh(K @ K.T)[::-1].clip(0))
    s = s[s > 1e-6 * ref]
    r = int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), 0.9) + 1) if len(s) else 0
    return [round(float(x), 4) for x in s[:k] / max(ref, 1e-300)], r


def tensor_feasibility(W, rows, cal, dis, e=0.99, s=STRENGTH):
    """Linear feasibility of a protected-null edit of W (rows = responding outputs). cal/dis = (Kt, Kp, Kb) keys.
    s > 0 amplifies the target response, s < 0 reverses it (wrong-sign response moved toward waiting); the shares
    and leakages are direction-free (they scale with |s|)."""
    Kt, Kp, Kb = cal
    U0 = _complement(np.hstack([Kb, Kp]), e)
    Ktp = Kt - U0 @ (U0.T @ Kt)
    V = s * (W[rows] @ Kt)
    G = Ktp @ Ktp.T
    ev, Q = np.linalg.eigh(G)
    keep = ev > 1e-8 * np.linalg.norm(Kt) ** 2                   # absolute: a target inside the span yields no edit
    Gp = (Q[:, keep] / ev[keep]) @ Q[:, keep].T                 # pseudo-inverse of the projected Gram matrix
    dW = V @ Ktp.T @ Gp                                          # minimal-norm dW with dW Kt ~ V and dW K0 ~ 0
    Kt_d, Kp_d, Kb_d = dis
    Vd = s * (W[rows] @ Kt_d)
    got = dW @ Kt_d
    top = float(np.sqrt(max(np.linalg.eigvalsh(Kt @ Kt.T).max(), 0.0)))
    sv_t, r_t = _sv(Kt, top)
    sv_p, r_p = _sv(Ktp, top)
    cos = np.linalg.svd(O.principal(Kt, 8).T @ O.principal(Kp, 8), compute_uv=False)
    rel = lambda X: float(np.linalg.norm(dW @ X) / max(np.linalg.norm(W[rows] @ X), 1e-300))
    out_share = lambda X: float(np.linalg.norm(X - U0 @ (U0.T @ X)) ** 2 / max(np.linalg.norm(X) ** 2, 1e-300))
    return dW, {"heldout_target_share_editable": round(out_share(Kt_d), 4),      # direction-free: held-out keys
                "heldout_protected_normal_share_editable": round(out_share(np.hstack([Kb_d, Kp_d])), 4),  # outside cal span
                "principal_cosines_target_vs_protected": [round(float(c), 3) for c in cos],
                "target_energy_outside_protected_normal": round(float(np.linalg.norm(Ktp) ** 2 / max(np.linalg.norm(Kt) ** 2, 1e-300)), 4),
                "protected_normal_dims": int(U0.shape[1]), "target_rank_90": r_t, "projected_target_rank_90": r_p,
                "target_singular_values_rel": sv_t, "projected_singular_values_rel": sv_p,
                "residual_calibration": round(float(np.linalg.norm(V - dW @ Kt) / max(np.linalg.norm(V), 1e-300)), 4),
                "heldout_share_reached": round(float(np.sum(got * Vd) / max(np.sum(Vd * Vd), 1e-300)), 4),
                "heldout_residual": round(float(np.linalg.norm(Vd - got) / max(np.linalg.norm(Vd), 1e-300)), 4),
                "heldout_leakage_protected": round(rel(Kp_d), 4), "heldout_leakage_normal": round(rel(Kb_d), 4),
                "rel_norm": round(float(np.linalg.norm(dW) / max(np.linalg.norm(W[rows]), 1e-300)), 4)}


def _drop_scenes(meta, A, k):
    """Pairs of all but the first k scenes (seeds in order): an independent held-out set for replication."""
    first = sorted({m["seed"] for m in meta})[:k]
    idx = [i for i, m in enumerate(meta) if m["seed"] not in first]
    return [meta[i] for i in idx], {n: (v[idx] if n != "pos" and hasattr(v, "shape") and v.shape[:1] == (len(meta),) else v)
                                    for n, v in A.items()}


def feasibility(L, task, arm, phases, tensors=None, n_act=3, cal_scenes=None, heldout_skip=0, strengths=None):
    """cal_scenes: number of calibration scenes (default: G3). heldout_skip: replicate on held-out discovery scenes
    9.. 8+skip instead of the first 8 (fresh scenes, so a re-run is not a re-read of the same data). strengths:
    diagnostic sweep of the same minimal-norm edits (linear in the requested change) scaled to these relative target
    changes, scored in action space on the held-out scenes (no refit, no selection on the swept scenes)."""
    if cal_scenes:
        L.pairs[(task, "calibration")] = L._build(task, "calibration", int(cal_scenes))
    if heldout_skip:
        L.pairs[(task, "discovery")] = _drop_scenes(*L._build(task, "discovery", 8 + int(heldout_skip)), int(heldout_skip))
    for sp in ("discovery", "calibration"):
        _pairs(L, task, sp)
    _lock(L, task, arm, phases)
    pol = L._policy(task)[0]
    (mc, Ac), (md, Ad) = L._split("calibration"), L._split("discovery")
    w0 = L._offline({}, "discovery")["scene_wait_original"]["mean"]
    s = STRENGTH if w0 is None or w0 >= 0 else -STRENGTH      # toward waiting (G3 strengthen direction)
    out, deltas = {}, {}
    for t in tensors or LB.COMPAT:
        try:
            Ktc, Kpc, Kbc, orow = _keys(L, pol, mc, Ac, arm, t)
            Ktd, Kpd, Kbd, _ = _keys(L, pol, md, Ad, arm, t)
        except (IndexError, ValueError) as err:
            out[t] = {"error": str(err)}
            continue
        pname, Wf, rs = AL.weight_of(pol, t)
        W = Wf[rs]
        rows = np.array(orow) if t in ("model.action_head", LB.PI.HEAD) else np.arange(W.shape[0])
        dW, out[t] = tensor_feasibility(W, rows, (Ktc, Kpc, Kbc), (Ktd, Kpd, Kbd), s=s)
        if not np.any(dW):                                     # no target contrast reaches this tensor
            out[t]["note"] = "no editable target contrast"
            continue
        full, sub = np.zeros_like(Wf), np.zeros_like(W)
        sub[rows] = dW
        full[rs] = sub
        deltas[t] = {pname: full}
        print(t, json.dumps(out[t]), flush=True)
    rank = sorted((t for t in deltas), key=lambda t: -(out[t]["heldout_share_reached"] - 10 * max(
        out[t]["heldout_leakage_protected"], out[t]["heldout_leakage_normal"])))[:n_act]
    act, vec = {}, {}
    meta, A = L._split("discovery")
    idx = list(range(len(meta)))
    it = [i for i, m in enumerate(meta) if m["lagging_arm"] == arm and m["phase"] == "approach"]
    for name, ed in [(t, deltas[t]) for t in rank] + ([("+".join(rank[:2]), {**deltas[rank[0]], **deltas[rank[1]]})]
                                                      if len(rank) > 1 else []):
        act[name] = {k: v for k, v in L._offline(ed, "discovery").items() if k != "scene_wait_original"}
        b0, c0 = L._ref[("discovery", "ref")]                 # unedited reference replay, cached by _offline
        if name in deltas:
            b1, c1 = AL.outputs(pol, A, idx, "base", ed), AL.outputs(pol, A, idx, "cf", ed)
            vec[name] = np.concatenate([((c1[i] - b1[i]) - (c0[i] - b0[i]))[:, meta[i]["other_rows"]].ravel() for i in it])
    sweep = {}
    for name, ed in ([(t, deltas[t]) for t in rank] + ([("+".join(rank[:2]), {**deltas[rank[0]], **deltas[rank[1]]})]
                                                       if len(rank) > 1 else [])) if strengths else []:
        sweep[name] = {}
        for st in strengths:
            r = L._offline({p: v * (float(st) / abs(s)) for p, v in ed.items()}, "discovery")
            sweep[name][str(st)] = {k: r.get(k) for k in ("scene_wait_gain", "normal_drift_rms", "protected_ratio",
                                                          "target_ratio", "target_wait_edited")}
    cosines = {f"{x}|{y}": round(float(vec[x] @ vec[y] / max(np.linalg.norm(vec[x]) * np.linalg.norm(vec[y]), 1e-300)), 4)
               for i, x in enumerate(vec) for y in list(vec)[i + 1:]}
    L.target = None
    return {"probe": "feasibility", "task": task, "policy": L.kind, "arm": arm, "phases": phases, "strength": s,
            "baseline_scene_wait": w0, "calibration_scenes": len({m["seed"] for m in mc}),
            "heldout_scenes": sorted({int(m["seed"]) for m in md}),
            "fit": "calibration scenes", "heldout": "discovery scenes", "tensors": out,
            "action_space_heldout_discovery": act, "target_response_change_cosines": cosines,
            **({"strength_sweep": sweep} if strengths else {})}


def control(L, task, arm, phases, tensor, strength, n=30, cal_scenes=None, split="screening"):
    """Diagnostic closed loop of ONE fixed analytical edit (owner item 8: is the target achievable?): the minimal-norm
    protected-null edit of `tensor` for a relative target change `strength` toward waiting, fitted on calibration
    scenes, saved as an edited checkpoint, reloaded independently (invariance: only that tensor differs) and run
    closed loop (nominal + each arm held at the target stage entry, matched shams) against the unedited policy on
    `split` seeds (default screening, so validation and final-test seeds stay untouched). Admits nothing."""
    from . import closedloop as CL
    if cal_scenes:
        L.pairs[(task, "calibration")] = L._build(task, "calibration", int(cal_scenes))
    for sp in ("discovery", "calibration"):
        _pairs(L, task, sp)
    _lock(L, task, arm, phases)
    pol = L._policy(task)[0]
    (mc, Ac), (md, Ad) = L._split("calibration"), L._split("discovery")
    w0 = L._offline({}, "discovery")["scene_wait_original"]["mean"]
    s = abs(strength) if w0 is None or w0 >= 0 else -abs(strength)
    Ktc, Kpc, Kbc, orow = _keys(L, pol, mc, Ac, arm, tensor)
    Ktd, Kpd, Kbd, _ = _keys(L, pol, md, Ad, arm, tensor)
    pname, Wf, rs = AL.weight_of(pol, tensor)
    W = Wf[rs]
    rows = np.array(orow) if tensor in ("model.action_head", LB.PI.HEAD) else np.arange(W.shape[0])
    dW, info = tensor_feasibility(W, rows, (Ktc, Kpc, Kbc), (Ktd, Kpd, Kbd), s=s)
    full, sub = np.zeros_like(Wf), np.zeros_like(W)
    sub[rows] = dW
    full[rs] = sub
    off = {k: v for k, v in L._offline({pname: full}, "discovery").items() if k != "scene_wait_original"}
    L.target = {"task": task, "phases": [int(p) for p in phases], "objective": "strengthen", "arm": arm,
                "category": "diagnostic_control", "criteria": LB.criteria(PROTO, "strengthen")}
    L.edits["control"] = {"tensors": {pname: full}, "operator": "analytic_protected_null_control", "where": tensor,
                          "params": {"strength": s, "calibration_scenes": len({m["seed"] for m in mc})}}
    cl = CL.closed_loop(L, "control", n=n, split=split)
    L.target = None
    return {"probe": "control", "task": task, "policy": L.kind, "arm": arm, "phases": phases, "tensor": tensor,
            "strength": s, "baseline_scene_wait": w0, "tensor_probe": info, "offline_heldout_discovery": off,
            "closed_loop": cl}


def action_level(sweeps, need, c):
    """G4 editability: (edit, strength) pairs passing on the selection scenes (first sweep, held-out 1-8) AND
    unchanged on the fresh scenes (second sweep, 9-16): drift, protected ratio, waiting gain CI > 0 and mean >= need."""
    lo, hi = c["protected_ratio_range"]
    ok = lambda r: (r["normal_drift_rms"] is not None and r["normal_drift_rms"] <= c["drift_max"]
                    and (r["protected_ratio"] is None or lo <= r["protected_ratio"] <= hi)
                    and r["scene_wait_gain"]["mean"] is not None and r["scene_wait_gain"]["mean"] >= need
                    and r["scene_wait_gain"]["ci95"][0] > 0)
    if len(sweeps) < 2:
        return {"passing": [], "required_gain": need, "note": "needs sweeps on held-out 1-8 and fresh 9-16 scenes"}
    sel, fresh = sweeps[0]["strength_sweep"], sweeps[1]["strength_sweep"]
    passing = [{"edit": e, "strength": st, "selection": sel[e][st], "fresh": fresh[e][st]}
               for e in sel for st in sel[e] if e in fresh and st in fresh[e] and ok(sel[e][st]) and ok(fresh[e][st])]
    return {"passing": passing, "required_gain": need,
            "selection_scenes": sweeps[0]["heldout_scenes"], "fresh_scenes": sweeps[1]["heldout_scenes"]}


def verdict(files):
    """Apply the fixed admission criteria (G3/G3.1: tensor-level linear feasibility; G4: action-level editability) to
    the probe outputs of one (task, policy, arm, phases) target."""
    c, P = LB.PROTOCOLS[PROTO]["admission"], {}
    for f in files:
        d = json.load(open(f))
        P[d["probe"]] = d
    comp, co, fe = P.get("competence"), P.get("coordination"), P.get("feasibility")
    ci_ok = lambda b, m: b["mean"] is not None and b["mean"] >= m and b["ci95"][0] > 0
    best = max(((t, v) for t, v in (fe or {}).get("tensors", {}).items() if "error" not in v and "note" not in v),
               key=lambda tv: tv[1]["heldout_share_reached"], default=(None, None))
    feas = [t for t, v in (fe or {}).get("tensors", {}).items() if "error" not in v and "note" not in v and v["heldout_share_reached"] >=
            c["feasible_share_min"] and max(v["heldout_leakage_protected"], v["heldout_leakage_normal"]) <= c["leakage_max"]]
    checks = {"competence": bool(comp and comp["rate"] >= c["nominal_success_min"]),
              "scenes": bool(co and co["scenes"] >= c["min_scenes"]),
              "reproducible_failure": bool(co and ci_ok(co["failure_gap"], c["failure_gap_min"])),
              "physical_oracle": bool(co and ci_ok(co["oracle_recovery"], c["oracle_recovery_min"]))}
    extra = {}
    if c.get("editability") == "action_level":            # G4: behaviour-level editability, leakage reported only
        sweeps = sorted((d for d in [json.load(open(f)) for f in files] if d.get("strength_sweep")),
                        key=lambda d: min(d["heldout_scenes"]))
        key = f'{(co or fe or {}).get("task")}/{(co or {}).get("held_arm") or (fe or {}).get("arm")}'
        need = max(c["wait_gain_min"], float((c.get("required_gain") or {}).get(key, 0.0)))
        extra = action_level(sweeps, need, c)
        checks["action_level_editability"] = bool(extra["passing"])
    else:
        checks["linear_feasibility"] = bool(feas)
    return {"criteria": c, "checks": checks, "admitted": all(checks.values()), "feasible_tensors": feas, **extra,
            "best_tensor": best[0], "signed_response": (P.get("response") or {}).get("scene_wait"),
            "inputs": [os.path.basename(f) for f in files]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["competence", "coordination", "dose", "response", "feasibility", "control", "verdict"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--task")
    ap.add_argument("--arm")
    ap.add_argument("--trigger", default="stage:1")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--phases", type=int, nargs="+")
    ap.add_argument("--n", type=int)
    ap.add_argument("--tensors", nargs="+")
    ap.add_argument("--act", type=int, default=3)
    ap.add_argument("--cal-scenes", type=int, help="feasibility: calibration scenes (default: G3 scenes)")
    ap.add_argument("--heldout-skip", type=int, default=0, help="feasibility replication on fresh held-out scenes")
    ap.add_argument("--strengths", type=float, nargs="+", help="feasibility: diagnostic strength sweep of the same edits")
    ap.add_argument("--strength", type=float, help="control: relative target change of the fixed edit")
    ap.add_argument("--work", default=None, help="lab dir (pair cache); default next to --out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="G3", choices=[k for k in LB.PROTOCOLS if k[:2] in ("G3", "G4")])
    a = ap.parse_args()
    global PROTO
    PROTO = a.protocol
    if a.what == "verdict":
        res = verdict(a.files)
    else:
        L = LB.Lab(a.work or os.path.join(os.path.dirname(os.path.abspath(a.out)), "lab"), protocol=PROTO)
        if a.what == "competence":
            res = competence(L, a.task, a.n or 50)
        elif a.what == "coordination":
            res = coordination(L, a.task, a.arm, a.trigger, a.seconds, n=a.n or LB.PROTOCOLS[PROTO]["admission"]["coordination_scenes"])
        elif a.what == "response":
            res = response(L, a.task, a.arm, a.phases)
        elif a.what == "dose":
            res = dose(L, a.task, a.arm, a.trigger, a.seconds, n=a.n or LB.PROTOCOLS[PROTO]["admission"]["coordination_scenes"])
        elif a.what == "control":
            res = control(L, a.task, a.arm, a.phases, a.tensors[0], a.strength, a.n or 30, a.cal_scenes)
        else:
            res = feasibility(L, a.task, a.arm, a.phases, a.tensors, a.act, a.cal_scenes, a.heldout_skip, a.strengths)
    res["protocol"] = PROTO
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_scene", "tensors")}, default=str)[:3000])


if __name__ == "__main__":
    main()
