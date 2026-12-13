"""G4S.1 (owner-approved 2026-12-13): a closed-loop suppression objective measured by phase-isolated branch replay.

Why. Under G4S the offline counterfactual-pair waiting (scene_wait) and closed-loop behaviour disagreed on carry_pot.
The owner called this a fundamental methodological issue. G4S.1 therefore measures dependence behaviourally, in
task space, under the policy's own closed loop, and isolated to the target phase.

Phase-isolated branch (`branch`). The ORIGINAL policy's nominal executed commands are replayed open loop up to the
target-phase onset t0, which is identical for every policy under test, so an edit cannot act before the phase. The
policy under test then takes over with a fresh query. There are two branches from the same state:
- held: the target arm is held for `hold` steps, replan on release;
- reference: no hold, with one extra query at the same release step (matched schedule).
Both run for 2 x hold steps.

Behavioural measures per scene (partner = the non-held arm):
- dependence = 1 - <dP_held, dP_ref> / |dP_ref|^2, where dP is the partner's gripper (TCP) displacement over the hold
  window [t0, t0 + hold]. This is the share of its phase-specific task-space progress it gives up because the target
  arm is held (0 = unaffected, 1 = stalled). Scenes where the reference partner moves < 1 cm are skipped.
- executed_wait (joint-space, `admit.executed_wait`) and inheritance (partner's next-event delay / hold), secondary.
- t0_tcp_dev_m: TCP deviation between the branch and the nominal run at t0 (replay fidelity check).

Weight-direction responses (`responses`). The unit edits of a G4S `compose` run are cached per tensor. For each,
forward central finite differences of the surrogate dependence at +-eps, paired per scene on CALIBRATION seeds, give
b_t. Coefficients reuse compose's quadratic preservation constraint Q (offline drift and protected contrast):
c = -Q^-1 b / sqrt(b'Q^-1 b), the bounded fit of interpretable coefficients, with no gradient and no training. The
output file has compose's format, so `admit compose --reuse` and the G4S verdict score it unchanged.

Validation (`validate`) comes before any admission use. Fixed conditions (original; the G4S composed edit at scales
0.5/1/1.5; its negation; a random-direction control of equal spectrum) are scored on DISCOVERY seeds by the
surrogate, by the full closed loop (`admit._closed_dependence`: full episodes, held vs matched sham) and by the
offline scene_wait. Pre-registered criterion (docs/03_METHOD.md):
- Spearman rho(surrogate dependence, closed-loop executed waiting) >= 0.8 across the conditions;
- sign agreement of the paired changes against the original wherever the closed-loop change's 95% CI excludes 0.
"""
import argparse
import contextlib
import glob
import json
import os

import numpy as np

from . import admit as AD, lab as LB, policy as PO

OTHER = {"left": "right", "right": "left"}
MOVE_MIN = 0.01          # m: the reference partner must move this much over the window for a defined dependence
MEASURE = "dependence"   # surrogate measure: G4S.1 "dependence" (task space); G4S.1b "executed_wait" (branch, joint space)


@contextlib.contextmanager
def applied(pol, ed):
    """Temporarily write additive edits {param name: delta} into `pol` (restored on exit)."""
    import torch
    prm = dict(pol.named_parameters())
    keep = {n: prm[n].detach().clone() for n in (ed or {})}
    try:
        for n, d in (ed or {}).items():
            PO.write_tensor(pol, n, d)
        yield pol
    finally:
        with torch.no_grad():
            for n in keep:
                prm[n].copy_(keep[n])


def tcp(rec, arm):
    """Per-step gripper position of `arm`: DuoBench ground truth tcp_<arm>, else the ALOHA task-space trace."""
    if rec["gt"] and f"tcp_{arm}" in rec["gt"][0]:
        return np.array([g[f"tcp_{arm}"] for g in rec["gt"]], float)
    return np.array([x[arm] for x in rec.get("trace") or []], float)


def _trace(L, task):
    if LB.TASKS[task]["platform"] == "aloha":
        from . import taskspace as TS
        return {"trace": TS.trace}
    return {}


def branch(L, task, arm, seed, t0, hold, nominal):
    """Held and reference branches from the nominal state at t0 (policy currently loaded in L)."""
    D, (p, a, b), env, hor = L._plat(task), L._policy(task), L._envr(task), L._horizon(task)
    kw = dict(env=env, horizon=hor, prefix=nominal["exec"][:t0], max_steps=t0 + 2 * hold, **_trace(L, task))
    held = D.rollout(p, a, b, task, seed, hold=(arm, t0, hold), replan_on_release=True, **kw)
    ref = D.rollout(p, a, b, task, seed, replan_at=t0 + hold, **kw)
    return held, ref


def measures(L, held, ref, nominal, arm, t0, hold):
    o = OTHER[arm]
    Ph, Pr, Pn = tcp(held, o), tcp(ref, o), tcp(nominal, o)
    e = min(t0 + hold, len(Ph) - 1, len(Pr) - 1)
    out = {"t0_tcp_dev_m": LB._r(float(np.linalg.norm(Pr[t0] - Pn[t0]))) if len(Pn) > t0 and len(Pr) > t0 else None}
    dr, dh = Pr[e] - Pr[t0], Ph[e] - Ph[t0]
    nr = float(dr @ dr)
    out["partner_ref_move_m"] = LB._r(np.sqrt(nr))
    out["dependence"] = LB._r(1.0 - float(dh @ dr) / nr) if np.sqrt(nr) >= MOVE_MIN else None
    ew = AD.executed_wait(held, ref, arm, t0, hold)
    out["executed_wait"] = LB._r(ew) if np.isfinite(ew) else None
    eh, er = L._events(held), L._events(ref)
    nx = lambda ev: next(((t, k) for t, k in ev[o] if t >= t0), (None, None))
    (th, kh), (tr, kr) = nx(eh), nx(er)
    out["inheritance"] = LB._r((th - tr) / hold) if th is not None and tr is not None and kh == kr else None
    return out


def scenes(L, task, arm, phases, split, n, skip=0):
    """Competent scenes of the ORIGINAL policy (nominal success, phase onset reached) among seeds skip..skip+n of
    `split`: [(seed, t0, nominal)]."""
    p = min(int(x) for x in phases)
    trig, out = "start" if p == 0 else f"stage:{p}", []
    for s in L._seeds(split, skip + n)[skip:]:
        nom = L._sham_run(task, s)
        t0 = L._t0(nom, trig)
        if nom["success"] and t0 is not None:
            out.append((s, t0, nom))
    return out


def surrogate(L, task, arm, sc, seconds, ed=None):
    """Per-scene behavioural measures of the policy with additive edit `ed` (None = original) on scenes `sc`."""
    hold = int(float(seconds) * L._hz(task))
    rows = []
    with applied(L._policy(task)[0], ed):
        for s, t0, nom in sc:
            held, ref = branch(L, task, arm, s, t0, hold, nom)
            rows.append({"seed": s, "t0": t0, **measures(L, held, ref, nom, arm, t0, hold)})
    return rows


def summary(rows):
    return {k: LB.boot([r[k] for r in rows]) for k in ("dependence", "executed_wait", "inheritance")}


def paired(a, b, key=None):
    """Per-scene paired change b - a of `key` (same seeds), bootstrapped over scenes."""
    key = key or MEASURE
    A = {r["seed"]: r[key] for r in a}
    return LB.boot([r[key] - A[r["seed"]] for r in b if r.get(key) is not None and A.get(r["seed"]) is not None])


def _units(L, task, arm, phases):
    hits = glob.glob(os.path.join(L.log_dir, f"units_{task}_{arm}_{'-'.join(map(str, phases))}_{AD.PROTO}_cal*.npz"))
    if len(hits) != 1:
        raise SystemExit(f"need exactly one unit-edit cache (run admit compose first), found {hits}")
    z = np.load(hits[0], allow_pickle=True)
    pn = json.loads(str(z["meta"]))["pnames"]
    return {t: (pn[t], z[t]) for t in pn}


def responses(L, task, arm, phases, seconds, n=20, eps=0.5, drift_max=0.06, protected_tol=0.2):
    """Behavioural finite-difference response of each unit edit on calibration seeds and the coefficients that
    minimise surrogate dependence under compose's preservation constraint."""
    units = _units(L, task, arm, phases)
    sc = scenes(L, task, arm, phases, "calibration", n)
    base = surrogate(L, task, arm, sc, seconds)
    b, per = [], {}
    for t, (pname, u) in units.items():
        up = surrogate(L, task, arm, sc, seconds, {pname: eps * u})
        dn = surrogate(L, task, arm, sc, seconds, {pname: -eps * u})
        d = paired(dn, up)
        per[t] = {f"{MEASURE}_fd": {"mean": None if d["mean"] is None else LB._r(d["mean"] / (2 * eps)),
                                    "ci95": [None if x is None else LB._r(x / (2 * eps)) for x in d["ci95"]],
                                    "n_scenes": d["n_scenes"]}}
        b.append(per[t][f"{MEASURE}_fd"]["mean"] or 0.0)
        print(t, json.dumps(per[t]), flush=True)
    for sp in ("discovery", "calibration"):
        AD._pairs(L, task, sp)
    AD._lock(L, task, arm, phases)
    mc, Ac = L._split("calibration")
    names, g, D, P, T, P0 = AD._linear(L, L._policy(task)[0], mc, Ac, arm, units, 0.1)
    b = np.array([b[list(units).index(t)] for t in names])
    c, pred, Q = AD._allocate(-b, D, P, np.linalg.norm(P0), drift_max, protected_tol)   # max (-b).c: less dependence
    L.target = None
    return {"probe": "g4s1_responses", "measure": MEASURE, "task": task, "policy": L.kind, "arm": arm, "phases": phases,
            "objective": "suppress", "eps": eps, "hold_s": seconds, "calibration_scenes": len(sc),
            "baseline": summary(base), "per_tensor": per,
            "offline_waiting_gain_per_unit_edit": dict(zip(names, np.round(g, 4).tolist())),
            "linear_calibration": {"coefficients": dict(zip(names, np.round(c, 6).tolist())),
                                   "behavioural_dependence_per_unit_edit": dict(zip(names, np.round(b, 4).tolist())),
                                   "predicted_dependence_reduction_within_constraints": round(pred, 4)},
            "per_scene_baseline": base}


def score(L, task, arm, phases, seconds, fitted, scales=(0.5, 1.0, 1.5), n=20, skip=0):
    """Held-out behavioural score of the fixed G4S.1 edit (`responses` output) at `scales` on discovery seeds
    skip..skip+n: paired surrogate dependence change vs the original, plus compose's offline drift and protected ratio
    (the same edit rebuilt by `admit._composed`). Selection uses skip=0, the fresh replication skip=n."""
    eds = AD._composed(L, task, arm, phases, fitted, scales)
    L.target = None
    sc = scenes(L, task, arm, phases, "discovery", n, skip)
    base = surrogate(L, task, arm, sc, seconds)
    sweep = {}
    for k, ed, meta in eds:
        rows = surrogate(L, task, arm, sc, seconds, ed)
        off = meta["offline_heldout_discovery"]
        sweep[str(k)] = {"dependence_change": paired(base, rows), "edited": summary(rows),
                         "normal_drift_rms": off.get("normal_drift_rms"), "protected_ratio": off.get("protected_ratio")}
        print("scale", k, json.dumps(sweep[str(k)], default=str), flush=True)
    return {"probe": "g4s1_score", "measure": MEASURE, "task": task, "policy": L.kind, "arm": arm, "phases": phases, "fitted": fitted,
            "heldout_seeds": [s for s, _, _ in sc], "baseline": summary(base), "strength_sweep": sweep}


def verdict(files):
    """G4S.1 admission from result files: competence (admit competence), isolation (admit isolation), validation,
    and two score files (selection, fresh). Strength selected on the first score file, confirmed unchanged on the
    second."""
    c = LB.PROTOCOLS["G4S.1"]["admission"]
    R = {}
    for f in files:
        d = json.load(open(f))
        key = d.get("probe") or ("competence" if "rate" in d else None)
        R.setdefault(key, []).append(d)
    comp = (R.get("competence") or [None])[0]
    iso = (R.get("phase_isolated_necessity") or [None])[0]
    val = (R.get("g4s1_validation") or [None])[0]
    sc = sorted(R.get("g4s1_score") or [], key=lambda d: min(d["heldout_seeds"] or [0]))
    base = (sc[0]["baseline"][sc[0].get("measure", "dependence")] if sc else {}) or {}
    need = max(c["reduction_min"], c["reduction_rel"] * (base.get("mean") or 0.0))

    def ok(row):
        d = row["dependence_change"]
        return bool(d["mean"] is not None and d["mean"] <= -need and d["ci95"][1] < 0
                    and row["normal_drift_rms"] is not None and row["normal_drift_rms"] <= c["drift_max"]
                    and (row["protected_ratio"] is None or c["protected_ratio_range"][0] <= row["protected_ratio"]
                         <= c["protected_ratio_range"][1]))
    sel = [k for k, r in (sc[0]["strength_sweep"].items() if sc else []) if ok(r)]
    best = max(sel, key=lambda k: -sc[0]["strength_sweep"][k]["dependence_change"]["mean"], default=None)
    fresh = bool(best is not None and len(sc) > 1 and ok(sc[1]["strength_sweep"][best]))
    checks = {"competence": bool(comp and comp["rate"] >= c["nominal_success_min"]),
              "dependence_present": bool(base.get("mean") is not None and base["mean"] >= c["dependence_min"]
                                         and base["ci95"][0] > 0 and base.get("n_scenes", 0) >= c["min_scenes"]),
              "physically_unnecessary": bool(iso and iso["isolated_ratio"] is not None
                                             and iso["isolated_ratio"] >= c["independence_min"]
                                             and iso["shams"] >= c["min_scenes"]),
              "surrogate_validated": bool(val and val["surrogate_validated"]),
              "behavioural_editability": bool(best is not None and fresh)}
    return {"protocol": "G4S.1", "criteria": c, "checks": checks, "admitted": all(checks.values()),
            "required_reduction": round(need, 4), "selected_scale": best, "passing_on_selection": sel,
            "inputs": [os.path.basename(f) for f in files]}


def _spearman(x, y):
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    x, y = np.asarray(x, float), np.asarray(y, float)
    return LB._r(float(np.corrcoef(rk(x), rk(y))[0, 1])) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else None


def validate(L, task, arm, phases, seconds, composed, n=20, rho_min=0.8, skip=0, min_n=0, min_conditions=0):
    """Pre-registered surrogate validation on discovery seeds (diagnostic; selects and admits nothing)."""
    eds = {f"composed{k}": ed for k, ed, _ in AD._composed(L, task, arm, phases, composed, (0.5, 1.0, 1.5))}
    L.target = None
    conds = {"original": None, **eds, "negated1.0": AD.ablate(eds["composed1.0"], "negate"),
             "random1.0": AD.ablate(eds["composed1.0"], "random", seed=0)}
    sc = scenes(L, task, arm, phases, "discovery", n, skip)
    p = min(int(x) for x in phases)
    trig = "start" if p == 0 else f"stage:{p}"
    res = {}
    for name, ed in conds.items():
        sur = surrogate(L, task, arm, sc, seconds, ed)
        with applied(L._policy(task)[0], ed):
            L._sham.clear()                   # closed-loop shams must come from the policy under test
            cl = AD._closed_dependence(L, task, arm, trig, seconds, n, skip)
        L._sham.clear()
        res[name] = {"surrogate": summary(sur), "closed_loop": {k: cl[k] for k in ("executed_wait", "inheritance")},
                     "per_scene_surrogate": sur, "per_scene_closed_loop": cl["per_scene"]}
        print(name, json.dumps({k: res[name][k] for k in ("surrogate", "closed_loop")}, default=str), flush=True)
    return {"probe": "g4s1_validation", "task": task, "policy": L.kind, "arm": arm, "phases": phases, "hold_s": seconds,
            "seeds_skipped": skip, "scenes": len(sc), "conditions": list(conds), **assess(res, rho_min, min_n, min_conditions),
            "by_condition": res}


def assess(res, rho_min=0.8, min_n=0, min_conditions=0):
    """Validation criterion for the current MEASURE from per-condition results (also used to rescore a saved
    validation file under another measure: both measures are recorded per scene)."""
    m = lambda name, a, b: res[name][a][b]["mean"]
    names = [k for k in res if m(k, "surrogate", MEASURE) is not None and m(k, "closed_loop", "executed_wait") is not None
             and res[k]["closed_loop"]["executed_wait"]["n_scenes"] >= min_n]
    rho = _spearman([m(k, "surrogate", MEASURE) for k in names], [m(k, "closed_loop", "executed_wait") for k in names])
    signs = {}
    for k in names:
        if k == "original":
            continue
        dc = paired(res["original"]["per_scene_closed_loop"], res[k]["per_scene_closed_loop"], "executed_wait")
        ds = paired(res["original"]["per_scene_surrogate"], res[k]["per_scene_surrogate"])
        decisive = dc["mean"] is not None and (dc["ci95"][0] > 0 or dc["ci95"][1] < 0)
        signs[k] = {"closed_loop_change": dc, "surrogate_change": ds, "decisive": decisive,
                    "agree": None if not decisive or ds["mean"] is None else bool(np.sign(ds["mean"]) == np.sign(dc["mean"]))}
    ok = (rho is not None and rho >= rho_min and len(names) >= min_conditions
          and all(v["agree"] for v in signs.values() if v["decisive"]))
    return {"measure": MEASURE, "min_conditions": min_conditions, "min_closed_loop_scenes": min_n, "conditions_ranked": names,
            "spearman_surrogate_vs_closed_loop_wait": rho, "rho_min": rho_min, "paired_changes": signs,
            "surrogate_validated": bool(ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["surrogate", "responses", "validate", "rescore", "score", "verdict"])
    ap.add_argument("files", nargs="*", help="verdict: competence, isolation, validation and score result files")
    ap.add_argument("--task")
    ap.add_argument("--arm")
    ap.add_argument("--phases", type=int, nargs="+")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--skip", type=int, default=0, help="score/surrogate: start after this many split seeds (fresh)")
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--composed", help="validate: the G4S compose result; score: the G4S.1 responses result")
    ap.add_argument("--split", default="discovery")
    ap.add_argument("--units-from", default="G4S", help="protocol label of the cached unit edits (admit compose)")
    ap.add_argument("--work", help="lab dir holding the unit-edit cache (as admit --work); default next to --out")
    ap.add_argument("--measure", default="dependence", choices=["dependence", "executed_wait"],
                    help="surrogate measure: G4S.1 task-space dependence | G4S.1b branch joint-space executed waiting")
    ap.add_argument("--min-n", type=int, default=0, help="validate: closed-loop scenes a condition needs to be ranked")
    ap.add_argument("--min-conditions", type=int, default=0, help="validate/rescore: ranked conditions required (G4S.1b: 4)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global MEASURE
    MEASURE = a.measure
    if a.what == "verdict":
        r = verdict(a.files)
    elif a.what == "rescore":                     # a saved validation file, assessed under --measure / --min-n
        v = json.load(open(a.files[0]))
        r = {**{k: v[k] for k in ("probe", "task", "policy", "arm", "phases", "hold_s", "scenes", "conditions")},
             "seeds_skipped": v.get("seeds_skipped", 0), "rescored_from": os.path.basename(a.files[0]),
             **assess(v["by_condition"], min_n=a.min_n, min_conditions=a.min_conditions)}
    else:
        AD.PROTO = a.units_from
        L = LB.Lab(a.work or os.path.join(os.path.dirname(os.path.abspath(a.out)), "lab"), protocol="G4S.1")
        if a.what == "surrogate":
            rows = surrogate(L, a.task, a.arm, scenes(L, a.task, a.arm, a.phases, a.split, a.n, a.skip), a.seconds)
            r = {"probe": "g4s1_surrogate", "task": a.task, "arm": a.arm, "phases": a.phases, "split": a.split,
                 "summary": summary(rows), "per_scene": rows}
        elif a.what == "responses":
            r = responses(L, a.task, a.arm, a.phases, a.seconds, a.n, a.eps)
        elif a.what == "score":
            r = score(L, a.task, a.arm, a.phases, a.seconds, a.composed, n=a.n, skip=a.skip)
        else:
            r = validate(L, a.task, a.arm, a.phases, a.seconds, a.composed, a.n, skip=a.skip, min_n=a.min_n,
                         min_conditions=a.min_conditions)
    json.dump(r, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in r.items() if not k.startswith(("per_scene", "by_condition"))}, default=str)[:3000])


if __name__ == "__main__":
    main()
