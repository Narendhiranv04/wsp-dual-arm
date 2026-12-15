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

from . import allocate as AL, lab as LB, operators as O, perf as PF, policy as PO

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


def executed_wait(held, ref, arm, t0, n):
    """Executed waiting of the partner of `arm` over the hold window: 1 - its executed command displacement in the held
    run / the same in the reference (nominal) run over the same steps (joints and gripper; 1 = did not move)."""
    lay = held["layout"]["right" if arm == "left" else "left"]
    r = list(range(lay[0], lay[1])) + [lay[2]]
    disp = lambda x: float(np.linalg.norm(x[min(t0 + n, len(x) - 1), r] - x[t0, r]))
    if len(held["exec"]) <= t0 or len(ref["exec"]) <= t0:     # the run ended before the hold onset (no window)
        return float("nan")
    d0 = disp(ref["exec"])
    return 1.0 - disp(held["exec"]) / d0 if d0 > 1e-9 else float("nan")


def dose(L, task, arm, trigger, seconds, alphas=(0.0, 0.25, 0.5, 0.75, 1.0), n=30, reps=None, phases=None,
         tensor=None, strengths=None, composed=None):
    """Physical dose-response (owner item 8: directly specified intervention): `arm` held as in `coordination`
    while the partner executes only (1 - alpha) of each planned command increment (alpha = waiting in the sense of
    `scene_wait`: 0 = plain hold, 1 = physical oracle). Success per alpha over the competent discovery scenes gives
    the waiting a weight edit would have to produce."""
    D, hz, (p, a, b), env = L._plat(task), L._hz(task), L._policy(task), L._envr(task)
    hor, hold = L._horizon(task), int(float(seconds) * hz)
    reps = reps or LB.PROTOCOLS[PROTO]["admission"]["replicates"][LB.TASKS[task]["platform"]]
    import torch
    scenes = []
    for s in L._seeds("discovery", n):
        nom = L._sham_run(task, s)
        t0 = L._t0(nom, trigger)
        if nom["success"] and t0 is not None:
            scenes.append((s, t0, nom))

    def run(key, al, rows):
        for s, t0, nom in scenes:
            out = [D.rollout(p, a, b, task, s, hold=(arm, t0, hold, float(al)), env=env, horizon=hor,
                             replan_on_release=True) for _ in range(reps)]
            rows.setdefault(s, {"seed": s, "t0": t0})[key] = {
                "success": float(np.mean([o["success"] for o in out])),
                "executed_wait": float(np.mean([executed_wait(o, nom, arm, t0, hold) for o in out]))}
            print(key, json.dumps(rows[s][key]), flush=True)
    summ = lambda rows, key: {m: LB.boot([r[key][m] for r in rows.values() if key in r])
                              for m in ("success", "executed_wait")}
    rows = {}
    for al in alphas:
        run(str(al), al, rows)
    res = {"probe": "dose", "task": task, "policy": L.kind, "held_arm": arm, "trigger": trigger, "hold_s": seconds,
           "replicates": reps, "scenes": len(scenes), "alphas": list(alphas),
           "by_alpha": {str(al): summ(rows, str(al)) for al in alphas}, "per_scene": list(rows.values())}
    edits = []                               # edited policies (alpha = 0): offline gain vs executed waiting vs success
    for st in (strengths or []) if tensor else []:
        pname, full, sgn, w0, _, off = _fit(L, task, arm, phases, tensor, st)
        edits.append((f"edit{st}", {pname: full}, {"tensor": tensor, "strength": sgn, "offline_heldout_discovery": off}))
    if composed:                             # the composed multi-layer edit of `compose` at scales `strengths`
        edits += [(f"composed{k}", ed, meta) for k, ed, meta in _composed(L, task, arm, phases, composed, strengths)]
    if edits:
        res["edited"] = {}
    for key, ed, meta in edits:
        prm = dict(p.named_parameters())
        keep = {n: prm[n].detach().clone() for n in ed}
        for n, d in ed.items():
            PO.write_tensor(p, n, d)
        try:
            er = {}
            run(key, 0.0, er)
        finally:
            with torch.no_grad():
                for n in ed:
                    prm[n].copy_(keep[n])
        L.target = None
        res["edited"][key] = {**meta, **summ(er, key)}
    return res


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


def _fit(L, task, arm, phases, tensor, strength):
    """Minimal-norm protected-null edit of `tensor` for relative target change `strength` toward waiting (fitted on
    calibration scenes) and its offline action-space scores on held-out discovery scenes; leaves the target locked."""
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
    return pname, full, s, w0, info, off


def control(L, task, arm, phases, tensor, strength, n=30, cal_scenes=None, split="screening", composed=None,
            hold_s=None):
    """Diagnostic closed loop of ONE fixed analytical edit (owner item 8: is the target achievable?): the minimal-norm
    protected-null edit of `tensor` for a relative target change `strength` toward waiting, fitted on calibration
    scenes (or, with `composed`, the composed multi-layer edit of that compose result at scale `strength`), saved as
    an edited checkpoint, reloaded independently (invariance: only the edited tensors differ) and run closed loop
    (nominal + each arm held `hold_s` (default 2 s) at the target stage entry, matched shams) against the unedited
    policy on `split` seeds (default screening, so validation and final-test seeds stay untouched). Admits nothing."""
    from . import closedloop as CL
    if cal_scenes:
        L.pairs[(task, "calibration")] = L._build(task, "calibration", int(cal_scenes))
    if composed:
        _, ed, meta = _composed(L, task, arm, phases, composed, [strength])[0]
        s, w0, info, off, where = strength, None, {"composed": meta["composed_from"]}, meta["offline_heldout_discovery"], \
            f"composed:{meta['tensors']} tensors"
    else:
        pname, full, s, w0, info, off = _fit(L, task, arm, phases, tensor, strength)
        ed, where = {pname: full}, tensor
    (mc, Ac) = L._split("calibration")
    L.target = {"task": task, "phases": [int(p) for p in phases], "objective": "strengthen", "arm": arm,
                "category": "diagnostic_control", "criteria": LB.criteria(PROTO, "strengthen")}
    L.edits["control"] = {"tensors": ed, "operator": "analytic_protected_null_control" + ("_composed" if composed else ""),
                          "where": where, "params": {"strength": s, "calibration_scenes": len({m["seed"] for m in mc})}}
    cl = CL.closed_loop(L, "control", n=n, split=split,
                        hold=int(round(float(hold_s) * L._hz(task))) if hold_s else None)
    L.target = None
    return {"probe": "control", "task": task, "policy": L.kind, "arm": arm, "phases": phases, "tensor": where,
            "strength": s, "hold_s": hold_s or 2.0, "baseline_scene_wait": w0, "tensor_probe": info,
            "offline_heldout_discovery": off, "closed_loop": cl}


def drop_release(ev, t0, giver, receiver, flicker=5):
    """C2 event metric: steps from the hold onset `t0` to the giver's first release that happens before the
    receiver's first grasp and is not undone by a giver re-grasp within `flicker` steps (contact chatter); None if
    the giver never lets go without receiver contact. ev = lab._events(rollout) without 'stage'."""
    rg = [t for t, k in ev[receiver] if k == "grasp"]
    first, g = (rg[0] if rg else float("inf")), ev[giver]
    for i, (t, k) in enumerate(g):
        if k == "release" and t0 <= t < first and not (i + 1 < len(g) and g[i + 1][1] == "grasp"
                                                       and g[i + 1][0] - t <= flicker):
            return t - t0
    return None


def drop_summary(rows, held_arm):
    """Per condition: drops (giver release without receiver contact), success, paired held changes."""
    giver = "right" if held_arm == "left" else "left"
    out, per = {}, {}
    for x in rows:
        for pol in ("original", "edited"):
            for c in ("held", "sham"):
                if pol in x:
                    d = drop_release(x[pol][c]["events"], x["t0"], giver, held_arm)
                    per.setdefault((pol, c), {})[x["seed"]] = (d is not None, x[pol][c]["success"])
    for (pol, c), v in per.items():
        out[f"{pol}_{c}"] = {"n": len(v), "drops": sum(a for a, _ in v.values()), "success": sum(b for _, b in v.values()),
                             "failures_with_drop": sum(a and not b for a, b in v.values())}
    if ("original", "held") in per and ("edited", "held") in per:
        o, e = per[("original", "held")], per[("edited", "held")]
        d = np.array([float(e[s][0]) - float(o[s][0]) for s in o if s in e])
        out["held_paired_drop_change"] = {**LB.boot(list(d)), "drop_to_none": int((d < 0).sum()),
                                          "none_to_drop": int((d > 0).sum())}
    return out


def _checkpoint_edit(L, task, path):
    """Edit = parameter differences of a saved edited checkpoint against the task's original (no refit)."""
    import torch
    from . import policy as P
    p0 = L._policy(task)[0]
    pe = P.load(path, L.kind, device="cpu")[0]
    q = dict(p0.named_parameters())
    ed = {}
    with torch.no_grad():
        for n_, t in pe.named_parameters():
            d = t.double() - q[n_].detach().double().cpu()
            if torch.any(d != 0):
                ed[n_] = d.numpy()
    del pe
    return ed, {"composed_from": os.path.basename(path.rstrip("/")), "tensors": len(ed)}


def ablate(ed, mode, seed=0):
    """Ablation controls of a fixed edit (diagnostic): 'negate' flips its sign; 'random' keeps each tensor's singular
    values (so rank and Frobenius norm) but replaces its input and output singular vectors with random orthonormal ones;
    'scale' multiplies it by `seed` (graded dose); 'only' keeps just the tensor with index `seed` in sorted name order
    and 'drop' removes it (per-tensor attribution of a multi-tensor edit)."""
    if mode in ("only", "drop"):
        names = sorted(ed)
        if not 0 <= int(seed) < len(names):
            raise SystemExit(f"tensor index {int(seed)} out of range: {names}")
        keep = {names[int(seed)]} if mode == "only" else set(names) - {names[int(seed)]}
        return {k: d for k, d in ed.items() if k in keep}
    if mode == "negate":
        return {k: -d for k, d in ed.items()}
    if mode == "scale":
        return {k: float(seed) * d for k, d in ed.items()}
    rng, out = np.random.default_rng(int(seed)), {}
    for k, d in ed.items():
        M = d.reshape(d.shape[0], -1)
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        r = int((S > 1e-9 * S[0]).sum())
        Q1 = np.linalg.qr(rng.standard_normal((M.shape[0], r)))[0]
        Q2 = np.linalg.qr(rng.standard_normal((M.shape[1], r)))[0]
        out[k] = ((Q1 * S[:r]) @ Q2.T).reshape(d.shape)
    return out


def events(L, task, arm, phases, composed, strength, seconds, n=30, split="screening", edited=None, ablation=None):
    """Mechanism diagnostic of a fixed composed edit (no selection): per seed, nominal (sham) and `arm` held
    `seconds` at the target stage entry (replan executor, matched sham), original vs edited, with each arm's
    grasp/release event times, stage onsets and the final stage, so the behavioural change can be named."""
    D, (p, a, b), env, hor = L._plat(task), L._policy(task), L._envr(task), L._horizon(task)
    if edited:
        ed, meta = _checkpoint_edit(L, task, edited)
    else:
        _, ed, meta = _composed(L, task, arm, phases, composed, [strength])[0]
    if ablation:
        ed = ablate(ed, *ablation)
        meta = {**meta, "ablation": list(ablation), "edited_tensors": sorted(ed)}
    hold, trig, rows = int(round(float(seconds) * L._hz(task))), f"stage:{min(int(x) for x in phases)}", {}
    import torch

    def run(name):
        for s in L._seeds(split, n):
            nom = D.rollout(p, a, b, task, s, env=env, horizon=hor)
            t0 = L._t0(nom, trig)
            r = rows.setdefault(s, {"seed": s, "t0": t0})
            if t0 is None:
                continue
            held, sham = L._held(D, (p, a, b), task, s, (arm, t0, hold), env, hor, nom)
            ev = lambda x: {"events": {k: v for k, v in L._events(x).items() if k != "stage"},
                            "stage_onsets": L._events(x)["stage"], "success": bool(x["success"]),
                            "max_stage": int(x["max_stage"]), "steps": len(x["exec"])}
            r[name] = {"sham": ev(sham), "held": ev(held)}
    run("original")
    prm = dict(p.named_parameters())
    keep = {k: prm[k].detach().clone() for k in ed}
    for k, d in ed.items():
        PO.write_tensor(p, k, d)
    try:
        run("edited")
    finally:
        with torch.no_grad():
            for k in ed:
                prm[k].copy_(keep[k])
    L.target = None
    rows = [r for r in rows.values() if "original" in r and "edited" in r]
    return {"probe": "events", "task": task, "arm": arm, "hold_s": seconds, "edit": meta["composed_from"],
            "scale": strength, "split": split, "ablation": meta.get("ablation"),
            "edited_tensors": meta.get("edited_tensors"), "drops": drop_summary(rows, arm), "rows": rows}


def _allocate(g, D, P, p0, drift_max=0.06, tol=0.2):
    """max g.c s.t. c'Qc <= 1, Q = D'D/(N drift_max^2) + P'P/(tol p0)^2: c* = Q^-1 g / sqrt(g'Q^-1 g)."""
    Q = D.T @ D / len(D) / drift_max ** 2 + P.T @ P / (tol * p0) ** 2
    Q = Q + 1e-9 * np.trace(Q) * np.eye(len(g))
    Qi_g = np.linalg.solve(Q, g)
    pred = float(np.sqrt(max(g @ Qi_g, 0.0)))
    return Qi_g / max(pred, 1e-12), pred, Q


def compose(L, task, arm, phases, tensors=None, cal_scenes=None, heldout_skip=0, scales=(0.5, 0.75, 1.0, 1.25, 1.5),
            eps=0.1, drift_max=0.06, protected_tol=0.2, reuse=None):
    """Response-based multi-layer allocation and composition (G4; forward passes and closed-form solves only).
    1. Per tensor, the minimal-norm protected-null edit for a 100% requested target change toward waiting (unit edit).
    2. Its linear action-space response on CALIBRATION scenes by central differences: per-scene waiting gain g_t,
       normal-output drift column D_t and protected-contrast column P_t (and target-contrast column, for
       complementarity).
    3. Coefficients c maximising g.c subject to c'(D'D/N/drift_max^2 + P'P/(tol*|P0|)^2)c <= 1 (closed form; the sum
       bounds drift and protected change jointly): c* = Q^-1 g / sqrt(g'Q^-1 g), predicted gain sqrt(g'Q^-1 g).
    4. The ACTUAL nonlinear response of the composed edit at `scales` x c*, scored on held-out discovery scenes
       (strength_sweep, usable by the G4 verdict with a second run on fresh scenes).
    `reuse` = a first run's result file: its fixed coefficients and cached unit edits are only re-scored (fresh-scene
    replication without refitting; the calibration responses are deterministic)."""
    if cal_scenes:
        L.pairs[(task, "calibration")] = L._build(task, "calibration", int(cal_scenes))
    if heldout_skip:
        L.pairs[(task, "discovery")] = _drop_scenes(*L._build(task, "discovery", 8 + int(heldout_skip)), int(heldout_skip))
    if reuse:
        out = _composed(L, task, arm, phases, reuse, scales)
        keep = ("scene_wait_gain", "normal_drift_rms", "protected_ratio", "target_ratio", "target_wait_edited")
        return {"probe": "compose", "task": task, "policy": L.kind, "arm": arm, "phases": phases, "reused": reuse,
                "heldout_scenes": sorted({int(m["seed"]) for m in L._split("discovery")[0]}),
                "strength_sweep": {"composed": {str(k): {x: m["offline_heldout_discovery"].get(x) for x in keep}
                                                for k, _, m in out}}}
    for sp in ("discovery", "calibration"):
        _pairs(L, task, sp)
    _lock(L, task, arm, phases)
    pol = L._policy(task)[0]
    (mc, Ac), (md, Ad) = L._split("calibration"), L._split("discovery")
    w0 = L._offline({}, "discovery")["scene_wait_original"]["mean"]
    sgn = 1.0 if w0 is None or w0 >= 0 else -1.0
    units, diag = {}, {}
    cache = os.path.join(L.log_dir, f"units_{task}_{arm}_{'-'.join(map(str, phases))}_{PROTO}_cal"
                                    f"{'-'.join(str(x) for x in sorted({int(m['seed']) for m in mc}))[:60]}.npz")
    if os.path.exists(cache):          # unit edits depend only on the calibration scenes: reuse (held-out diag of 1st run)
        z = np.load(cache, allow_pickle=True)
        meta_c = json.loads(str(z["meta"]))
        units = {t: (meta_c["pnames"][t], z[t]) for t in meta_c["pnames"]}
        diag = {t: {**v, "scored_on": "first run's held-out scenes (cached unit edit)"} for t, v in meta_c["diag"].items()}
    parts = cache[:-4] + ".parts"      # per-tensor checkpoints: a later failure never loses finished unit edits
    fp = {"task": task, "arm": arm, "phases": list(phases), "proto": PROTO, "sgn": sgn, "policy": _policy_id(L, task),
          "cal": [[m["seed"], m["phase"], m["lagging_arm"]] for m in mc], "dis": [[m["seed"], m["phase"],
                                                                                 m["lagging_arm"]] for m in md],
          "code": PF.fingerprint(funcs=(_keys, tensor_feasibility, _complement, _sv, AL.layer_inputs))}
    for t in [] if units else (tensors or LB.COMPAT):
        pf = os.path.join(parts, t + ".npz")
        if os.path.exists(pf):
            z = np.load(pf, allow_pickle=True)
            if json.loads(str(z["fp"])) == {**fp, "tensor": t}:
                if str(z["pname"]):
                    units[t], diag[t] = (str(z["pname"]), z["unit"]), json.loads(str(z["diag"]))
                PF.add(unit_checkpoint_hits=1)
                continue
        with PF.timer("unit_edit_s"):
            try:
                Ktc, Kpc, Kbc, orow = _keys(L, pol, mc, Ac, arm, t)
                Ktd, Kpd, Kbd, _ = _keys(L, pol, md, Ad, arm, t)
            except (IndexError, ValueError):
                Ktc = None
            if Ktc is not None:
                pname, Wf, rs = AL.weight_of(pol, t)
                W = Wf[rs]
                rows = np.array(orow) if t in ("model.action_head", LB.PI.HEAD) else np.arange(W.shape[0])
                dW, inf = tensor_feasibility(W, rows, (Ktc, Kpc, Kbc), (Ktd, Kpd, Kbd), s=sgn)
        os.makedirs(parts, exist_ok=True)
        if Ktc is None or not np.any(dW):    # recorded too, so a resumed run does not recompute it
            PF.savez_atomic(pf, fp=json.dumps({**fp, "tensor": t}), pname="", unit=np.zeros(0), diag="{}")
            continue
        full, sub = np.zeros_like(Wf), np.zeros_like(W)
        sub[rows] = dW
        full[rs] = sub
        units[t] = (pname, full)
        diag[t] = {k: inf.get(k) for k in ("heldout_share_reached", "heldout_leakage_protected", "heldout_leakage_normal",
                                           "rel_norm")}
        PF.savez_atomic(pf, fp=json.dumps({**fp, "tensor": t}), pname=pname, unit=full, diag=json.dumps(diag[t]))
        PF.add(unit_edits_computed=1)
        PF.dump()
        print(t, json.dumps(diag[t]), flush=True)
    if not os.path.exists(cache):
        PF.savez_atomic(cache, meta=json.dumps({"pnames": {t: u[0] for t, u in units.items()}, "diag": diag}),
                        **{t: u[1] for t, u in units.items()})
    names, g, D, P, T, P0 = _linear(L, pol, mc, Ac, arm, units, eps)
    c, pred, Q = _allocate(g, D, P, np.linalg.norm(P0), drift_max, protected_tol)
    objective = _objective()
    if objective == "suppress":        # G4S: max (-g).c under the same quadratic constraint = -c* (unit edits unchanged)
        c = -c
    cos = lambda M: {f"{names[i]}|{names[j]}": round(float(M[:, i] @ M[:, j] / max(np.linalg.norm(M[:, i]) *
                     np.linalg.norm(M[:, j]), 1e-300)), 3) for i in range(len(names)) for j in range(i + 1, len(names))}
    single = {t: round(float(g[i] / np.sqrt(Q[i, i])), 4) for i, t in enumerate(names)}
    sweep = {}
    for k in scales:
        ed = {}
        for i, t in enumerate(names):
            ed[units[t][0]] = ed.get(units[t][0], 0) + k * c[i] * units[t][1]
        r = L._offline(ed, "discovery")
        sweep[str(k)] = {x: r.get(x) for x in ("scene_wait_gain", "normal_drift_rms", "protected_ratio", "target_ratio",
                                               "target_wait_edited")}
        print("scale", k, json.dumps(sweep[str(k)], default=str), flush=True)
    L.target = None
    return {"probe": "compose", "task": task, "policy": L.kind, "arm": arm, "phases": phases, "direction": sgn,
            "objective": objective,
            "baseline_scene_wait": w0, "calibration_scenes": len({m["seed"] for m in mc}),
            "heldout_scenes": sorted({int(m["seed"]) for m in md}), "tensors": diag,
            "linear_calibration": {"waiting_gain_per_unit_edit": dict(zip(names, np.round(g, 4).tolist())),
                                   "drift_rms_per_unit_edit": {t: round(float(np.sqrt(np.mean(D[:, i] ** 2))), 4)
                                                               for i, t in enumerate(names)},
                                   "max_gain_single_tensor_within_constraints": single,
                                   "max_gain_composed_within_constraints": round(pred, 4),
                                   "coefficients": dict(zip(names, np.round(c, 4).tolist())),
                                   "target_response_cosines": cos(T), "drift_cosines": cos(D)},
            "strength_sweep": {"composed": sweep}}


def _policy_id(L, task):
    """Admitted checkpoint directory and its files' names and sizes (a fingerprint input, cheap to compute)."""
    d = LB.TASKS[task]["policies"].get(L.kind) or ""
    root = os.path.join(LB.ROOT, "models", d)
    return [d, sorted((os.path.relpath(os.path.join(a, f), root), os.path.getsize(os.path.join(a, f)))
                      for a, _, fs in os.walk(root) for f in fs)]


def _linear(L, pol, mc, Ac, arm, units, eps=0.1):
    """Cached _linear_compute: the result is stored with a fingerprint of every input (task target, protocol, eps,
    checkpoint, pair metadata and arrays, unit edits, code), so an identical sweep (compose, then g4s2 fit) is not
    re-evaluated; any difference in an input recomputes."""
    tg = L.target or {}
    store = Ac.get("pos")
    arrays = [Ac[k] for k in sorted(Ac) if k != "pos" and hasattr(Ac[k], "shape")]
    arrays += [getattr(store, k) for k in ("img", "tok", "mask") if hasattr(store, k)]
    for t in units:
        arrays.append(np.asarray(units[t][1]))
    fpd = PF.fingerprint({"target": tg, "proto": PROTO, "protocol": LB.PROTOCOLS.get(PROTO), "eps": eps, "arm": arm,
                          "policy": _policy_id(L, tg.get("task", "")) if tg.get("task") else None,
                          "meta": [[m["seed"], m["phase"], m["lagging_arm"], m.get("other_rows")] for m in mc],
                          "units": [[t, units[t][0]] for t in units]}, arrays,
                         (_linear_compute, AL.outputs, AL.applied, LB.scene_wait, LB.PI.replay, LB.PI._prefix))
    path = os.path.join(L.log_dir, f"linear_{arm}_{fpd[:20]}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if str(z["fingerprint"]) == fpd:
            PF.add(linear_cache_hits=1)
            print("linear responses: cache hit", os.path.basename(path), flush=True)
            return json.loads(str(z["names"])), z["g"], z["D"], z["P"], z["T"], z["P0"]
    PF.add(linear_cache_misses=1)
    with PF.timer("linear_s"):
        names, g, D, P, T, P0 = _linear_compute(L, pol, mc, Ac, arm, units, eps)
    PF.savez_atomic(path, fingerprint=fpd, names=json.dumps(names), g=g, D=D, P=P, T=T, P0=P0)
    PF.dump()
    return names, g, D, P, T, P0


def _linear_compute(L, pol, mc, Ac, arm, units, eps=0.1):
    """Linear offline response of each unit edit on calibration pairs (central differences): per-scene waiting gain g,
    normal-output drift D, protected-contrast P and target-contrast T columns, and the protected contrast P0."""
    idx = list(range(len(mc)))
    it = [i for i, m in enumerate(mc) if m["lagging_arm"] == arm and m["phase"] == "approach"]
    ip = [i for i, m in enumerate(mc) if m["phase"] == "carry"]
    b0, c0 = AL.outputs(pol, Ac, idx, "base"), AL.outputs(pol, Ac, idx, "cf")
    s0 = LB.scene_wait(mc, b0, c0, it, b0)
    con = lambda b, c, sel: np.concatenate([(c[i] - b[i])[:, mc[i]["other_rows"]].ravel() for i in sel])
    P0 = con(b0, c0, ip)
    names, g, D, P, T = list(units), [], [], [], []
    for t in names:
        r = []
        for e in (eps, -eps):
            ed = {units[t][0]: e * units[t][1]}
            b1, c1 = AL.outputs(pol, Ac, idx, "base", ed), AL.outputs(pol, Ac, idx, "cf", ed)
            s1 = LB.scene_wait(mc, b1, c1, it, b0)
            r.append((np.mean([s1[k] - s0[k] for k in s0 if k in s1]), np.asarray(b1).ravel(), con(b1, c1, ip),
                      con(b1, c1, it)))
        g.append((r[0][0] - r[1][0]) / (2 * eps))
        D.append((r[0][1] - r[1][1]) / (2 * eps))
        P.append((r[0][2] - r[1][2]) / (2 * eps))
        T.append((r[0][3] - r[1][3]) / (2 * eps))
        print(t, "g", round(g[-1], 4), "drift/unit", round(float(np.sqrt(np.mean(D[-1] ** 2))), 4), flush=True)
    g, D, P, T = np.array(g), np.stack(D, 1), np.stack(P, 1), np.stack(T, 1)
    return names, g, D, P, T, P0


def _composed(L, task, arm, phases, path, scales):
    """Rebuild `compose`'s edit from its result file (coefficients) and cached unit edits: [(scale, edit, meta)]."""
    import glob
    r = json.load(open(path))
    c = r["linear_calibration"]["coefficients"]
    hits = glob.glob(os.path.join(L.log_dir, f"units_{task}_{arm}_{'-'.join(map(str, phases))}_{PROTO}_cal*.npz"))
    if len(hits) != 1:
        raise SystemExit(f"need exactly one unit-edit cache, found {hits}")
    z = np.load(hits[0], allow_pickle=True)
    pn = json.loads(str(z["meta"]))["pnames"]
    for sp in ("discovery", "calibration"):
        _pairs(L, task, sp)
    _lock(L, task, arm, phases)
    out = []
    for k in scales or [1.0]:
        ed = {}
        for t, ci in c.items():
            ed[pn[t]] = ed.get(pn[t], 0) + float(k) * ci * z[t]
        off = {x: v for x, v in L._offline(ed, "discovery").items() if x != "scene_wait_original"}
        out.append((k, ed, {"composed_from": os.path.basename(path), "scale": float(k), "tensors": len(c),
                            "offline_heldout_discovery": off}))
    return out

def action_level(sweeps, need, c, suppress=False):
    """G4 editability: (edit, strength) pairs passing on the selection scenes (first sweep, held-out 1-8) AND
    unchanged on the fresh scenes (second sweep, 9-16): drift, protected ratio, waiting gain CI > 0 and mean >= need.
    G4S (suppress): waiting change mean <= -need and CI upper bound < 0, same drift and protected bounds."""
    lo, hi = c["protected_ratio_range"]
    gain = lambda g: (g["mean"] is not None and g["mean"] <= -need and g["ci95"][1] < 0) if suppress else \
        (g["mean"] is not None and g["mean"] >= need and g["ci95"][0] > 0)
    ok = lambda r: (r["normal_drift_rms"] is not None and r["normal_drift_rms"] <= c["drift_max"]
                    and (r["protected_ratio"] is None or lo <= r["protected_ratio"] <= hi)
                    and gain(r["scene_wait_gain"]))
    if len(sweeps) < 2:
        return {"passing": [], "required_gain": need, "note": "needs sweeps on held-out 1-8 and fresh 9-16 scenes"}
    sel, fresh = sweeps[0]["strength_sweep"], sweeps[1]["strength_sweep"]
    passing = [{"edit": e, "strength": st, "selection": sel[e][st], "fresh": fresh[e][st]}
               for e in sel for st in sel[e] if e in fresh and st in fresh[e] and ok(sel[e][st]) and ok(fresh[e][st])]
    return {"passing": passing, "required_gain": -need if suppress else need,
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
    if c.get("objective") == "suppress":                   # G4S: unnecessary dependence (C1)
        return _verdict_suppress(c, P, files)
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


def _objective():
    return LB.PROTOCOLS[PROTO].get("admission", {}).get("objective", "strengthen")


def independence(L, task, arm, phases, seconds, n=30):
    """G4S physical-necessity check (open loop, no policy query in the replays): successful shams replayed with only
    `arm` delayed `seconds` at the target phase onset (partner on schedule) vs both delayed (control)."""
    p = min(int(x) for x in phases)
    trig = "start" if p == 0 else f"stage:{p}"
    r = L.necessity(task, arm, trig, seconds, n)
    both = r.get("success_both_delayed_control") or 0
    return {"probe": "independence", "task": task, "arm": arm, "phases": phases, "delay_s": seconds, **r,
            "independence_ratio": LB._r(r.get("success_one_arm_delayed", 0) / both) if both else None,
            "closed_loop_diagnostic": _closed_dependence(L, task, arm, trig, seconds, n)}


def isolation(L, task, arm, phases, seconds, n=30):
    """Diagnostic (not a G4S criterion): phase-isolated open-loop necessity as in the G1 physical specification.
    Successful shams replayed with `arm` delayed `seconds` at the phase onset while the partner keeps its schedule
    through its own grasp and then waits the same time (so a later coupled phase stays synchronized), vs both
    delayed at the onset. Success here means the partner need not wait DURING the target phase."""
    D, hz = L._plat(task), L._hz(task)
    p, hold = min(int(x) for x in phases), int(float(seconds) * hz)
    trig, other, res = "start" if p == 0 else f"stage:{p}", "right" if arm == "left" else "left", []
    for s in L._seeds("discovery", n):
        sham = L._sham_run(task, s)
        t0 = L._t0(sham, trig)
        tg = D.grasp_step(sham, other) if hasattr(D, "grasp_step") else None
        if not sham["success"] or t0 is None or tg is None or tg < t0:
            continue
        lay = {a: (slice(v[0], v[1]), v[2]) for a, v in sham["layout"].items()}
        run = lambda ex: bool(D.rollout(None, None, None, task, s, replay=ex, env=L._envr(task))["success"])
        res.append({"seed": s, "partner_grasp_step": tg,
                    "isolated": run(D.shifted_commands(sham["exec"], lay, arm, t0, hold, other_wait=tg)),
                    "both": run(D.shifted_commands(sham["exec"], lay, arm, t0, hold, other_wait=t0))})
    k, b = sum(r["isolated"] for r in res), sum(r["both"] for r in res)
    return {"probe": "phase_isolated_necessity", "task": task, "arm": arm, "phases": phases, "delay_s": seconds,
            "shams": len(res), "success_isolated": k, "success_both_delayed": b,
            "isolated_ratio": LB._r(k / b) if b else None, "per_scene": res}


def _closed_dependence(L, task, arm, trig, seconds, n, skip=0):
    """Diagnostic (not an admission criterion): closed-loop dependence under the target hold (replan executor, matched
    sham, protocol replicates): the partner's executed waiting over the hold window and its next-event delay
    inheritance (delay / hold), per competent discovery scene."""
    D, hz, (p, a, b), env = L._plat(task), L._hz(task), L._policy(task), L._envr(task)
    hor, hold = L._horizon(task), int(float(seconds) * hz)
    reps = LB.PROTOCOLS[PROTO]["admission"]["replicates"][LB.TASKS[task]["platform"]]
    other, rows = "right" if arm == "left" else "left", []
    for s in L._seeds("discovery", skip + n)[skip:]:
        nom = L._sham_run(task, s)
        t0 = L._t0(nom, trig)
        if not nom["success"] or t0 is None:
            continue
        ew, inh = [], []
        for _ in range(reps):
            held, sham = L._held(D, (p, a, b), task, s, (arm, t0, hold), env, hor, nom)
            ew.append(executed_wait(held, sham, arm, t0, hold))
            es, eh = L._events(sham), L._events(held)
            nx = lambda ev: next(((t, k) for t, k in ev[other] if t >= t0), (None, None))
            (ts, ks), (th, kh) = nx(es), nx(eh)
            if ts is not None and th is not None and ks == kh:
                inh.append((th - ts) / hold)
        rows.append({"seed": s, "executed_wait": float(np.nanmean(ew)) if np.isfinite(ew).any() else None,
                     "inheritance": float(np.mean(inh)) if inh else None})
    return {"scenes": len(rows), "executed_wait": LB.boot([r["executed_wait"] for r in rows]),
            "inheritance": LB.boot([r["inheritance"] for r in rows]),
            "inheritance_median": LB._r(np.median([r["inheritance"] for r in rows if r["inheritance"] is not None]))
            if any(r["inheritance"] is not None for r in rows) else None, "per_scene": rows}


def _verdict_suppress(c, P, files):
    """G4S: competence, dependence present (signed scene waiting mean >= dependence_min, CI > 0), physically
    unnecessary (one-arm-delayed open-loop replays succeed at >= independence_min of the both-delayed control),
    action-level suppression on held-out 1-8 and fresh 9-16 (reduction >= max(min, rel x baseline), CI < 0)."""
    comp, rs, ind = P.get("competence"), P.get("response"), P.get("independence")
    w = (rs or {}).get("scene_wait") or {}
    checks = {"competence": bool(comp and comp["rate"] >= c["nominal_success_min"]),
              "dependence_present": bool(w.get("mean") is not None and w["mean"] >= c["dependence_min"] and w["ci95"][0] > 0
                                         and w.get("n_scenes", 0) >= c["min_scenes"]),
              "physically_unnecessary": bool(ind and ind["independence_ratio"] is not None
                                             and ind["independence_ratio"] >= c["independence_min"]
                                             and ind["successful_shams_replayed"] >= c["min_scenes"])}
    sweeps = sorted((d for d in [json.load(open(f)) for f in files] if d.get("strength_sweep")),
                    key=lambda d: min(d["heldout_scenes"]))
    need = max(c["wait_reduction_min"], c["wait_reduction_rel"] * (w.get("mean") or 0.0))
    extra = action_level(sweeps, need, c, suppress=True)
    checks["action_level_editability"] = bool(extra["passing"])
    return {"criteria": c, "objective": "suppress", "checks": checks, "admitted": all(checks.values()), **extra,
            "signed_response": w, "inputs": [os.path.basename(f) for f in files]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["competence", "coordination", "dose", "response", "feasibility", "control", "compose", "events", "independence", "isolation",
                                       "verdict"])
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
    ap.add_argument("--reuse", help="compose: re-score a first run's fixed edit (e.g. on fresh scenes)")
    ap.add_argument("--edited", help="events: a saved edited checkpoint dir (edit = its parameter differences)")
    ap.add_argument("--ablate", choices=["negate", "random", "scale", "only", "drop"],
                    help="events: ablation control of the edit (only/drop: tensor index in sorted name order)")
    ap.add_argument("--ablate-seed", type=float, default=0, help="random: rng seed; scale: the factor; only/drop: index")
    ap.add_argument("--split", default="screening", help="control/events: seed split (validation = confirmation)")
    ap.add_argument("--alphas", type=float, nargs="*", help="dose: partner waiting grid (empty: edited points only)")
    ap.add_argument("--composed", help="dose: compose result json whose edit (at scales --strengths) is run closed loop")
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
        elif a.what == "isolation":
            res = isolation(L, a.task, a.arm, a.phases, a.seconds, a.n or 30)
        elif a.what == "independence":
            res = independence(L, a.task, a.arm, a.phases, a.seconds, a.n or 30)
        elif a.what == "response":
            res = response(L, a.task, a.arm, a.phases)
        elif a.what == "dose":
            res = dose(L, a.task, a.arm, a.trigger, a.seconds,
                       alphas=(0.0, 0.25, 0.5, 0.75, 1.0) if a.alphas is None else tuple(a.alphas),
                       n=a.n or LB.PROTOCOLS[PROTO]["admission"]["coordination_scenes"],
                       phases=a.phases, tensor=(a.tensors or [None])[0], strengths=a.strengths,
                       composed=a.composed)
        elif a.what == "compose":
            res = compose(L, a.task, a.arm, a.phases, a.tensors, a.cal_scenes, a.heldout_skip,
                          tuple(a.strengths or (0.5, 0.75, 1.0, 1.25, 1.5)), reuse=a.reuse)
        elif a.what == "events":
            res = events(L, a.task, a.arm, a.phases, a.composed, a.strength, a.seconds, a.n or 30, a.split, a.edited,
                         (a.ablate, a.ablate_seed) if a.ablate else None)
        elif a.what == "control":
            res = control(L, a.task, a.arm, a.phases, (a.tensors or [None])[0], a.strength, a.n or 30, a.cal_scenes,
                          composed=a.composed, hold_s=a.seconds if a.composed else None, split=a.split)
        else:
            res = feasibility(L, a.task, a.arm, a.phases, a.tensors, a.act, a.cal_scenes, a.heldout_skip, a.strengths)
    res["protocol"] = PROTO
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_scene", "tensors")}, default=str)[:3000])


if __name__ == "__main__":
    main()
