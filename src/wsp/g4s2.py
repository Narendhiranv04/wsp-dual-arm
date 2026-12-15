"""G4S.2: closed-loop finite-difference suppression edit for a served policy (pre-registered in docs/03_METHOD.md,
"G4S.2 stage 2"). Forward evaluation of served checkpoints and closed-form solves only; nothing trains.

Pipeline (each step a CLI mode; the closed-loop runs themselves are `wsp.robotwin_hold --held-only
--stop-at-release`, served by the unchanged openpi/XPolicyLab server from `wsp.robotwin_pi05 export --coef`):
  probes     one {"coefficients": {tensor: +-eps}} file per unit edit and sign (export inputs)
  responses  b_t = scene mean of (w+ - w-) / 2 eps, w = partner executed waiting in the held run against the ORIGINAL
             model's nominal run (same scenes and onsets via --reference); noise floor from the original model's
             replicate held runs (the SE a zero response would have)
  fit        c = -Q^-1 b / sqrt(b'Q^-1 b) under compose's unchanged preservation constraint (admit._allocate on the
             lab's calibration pairs), plus the offline drift / protected ratio of s x c on held-out discovery pairs
  select     the smallest strength whose paired partner-waiting change vs the original on the scored scenes is
             <= -max(reduction_min, reduction_rel x baseline) with CI upper < 0, offline drift <= drift_max and
             protected ratio in range (the same rule replicated on fresh scenes)
"""
import argparse
import glob
import json
import os

import numpy as np

from . import lab as LB

SIGNS = {"p": 1.0, "m": -1.0}


def probes(units_npz, eps, out_dir):
    """Coefficient files <tensor>_<p|m>.json for every cached unit edit (tensor keys as in the unit-edit npz)."""
    z = np.load(units_npz, allow_pickle=True)
    pn = json.loads(str(z["meta"]))["pnames"]
    os.makedirs(out_dir, exist_ok=True)
    for t in pn:
        for s, sign in SIGNS.items():
            json.dump({"coefficients": {t: sign * eps}, "unit": t, "eps": eps},
                      open(os.path.join(out_dir, f"{t}_{s}.json"), "w"))
    return sorted(pn)


def _rows(path):
    return {r["seed"]: r for r in map(json.loads, open(path)) if r.get("held_wait")}


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def noise_floor(ref_rows, eps):
    """SE of a finite difference whose true response is zero: per scene, two replicate held runs of the original
    model differ only by sampling; SE = sd(w1 - w2) / sqrt(n) / (2 eps)."""
    d = [r["held_wait"][0] - r["held_wait"][1] for r in ref_rows.values()
         if len(r["held_wait"]) > 1 and None not in r["held_wait"][:2]]
    return None if len(d) < 2 else float(np.std(d, ddof=1) / np.sqrt(len(d)) / (2 * eps))


def responses(ref_path, fd_dir, eps):
    """Per unit edit: b = scene mean of (w+ - w-)/(2 eps) over scenes present in both probe runs, with bootstrap CI."""
    ref = _rows(ref_path)
    out, floor = {}, noise_floor(ref, eps)
    for f in sorted(glob.glob(os.path.join(fd_dir, "*_p.jsonl"))):
        t = os.path.basename(f)[:-len("_p.jsonl")]
        mf = os.path.join(fd_dir, f"{t}_m.jsonl")
        if not os.path.exists(mf):
            continue
        up, dn = _rows(f), _rows(mf)
        d = [(_mean(up[s]["held_wait"]) - _mean(dn[s]["held_wait"])) / (2 * eps) for s in up
             if s in dn and _mean(up[s]["held_wait"]) is not None and _mean(dn[s]["held_wait"]) is not None]
        out[t] = LB.boot(d)
    bmax = max((abs(v["mean"]) for v in out.values() if v["mean"] is not None), default=0.0)
    return {"probe": "g4s2_responses", "eps": eps, "per_tensor": out, "noise_floor_se": floor,
            "baseline_wait": LB.boot([_mean(r["held_wait"]) for r in ref.values()]),
            "max_abs_response": round(bmax, 4),
            "above_noise": None if floor is None else bool(bmax > 2 * floor)}


def fit(L, task, arm, phases, resp, units, drift_max=0.06, protected_tol=0.2, scales=(0.5, 1.0, 1.5, 2.0)):
    """Coefficients from the closed-loop responses under compose's preservation constraint, then the offline
    held-out drift / protected ratio of each strength (admit._composed rebuilds the same edit)."""
    from . import admit as AD
    for sp in ("discovery", "calibration"):
        AD._pairs(L, task, sp)
    AD._lock(L, task, arm, phases)
    mc, Ac = L._split("calibration")
    names, g, D, P, T, P0 = AD._linear(L, L._policy(task)[0], mc, Ac, arm, units, 0.1)
    b = np.array([(resp["per_tensor"].get(t) or {}).get("mean") or 0.0 for t in names])
    c, pred, _ = AD._allocate(-b, D, P, np.linalg.norm(P0), drift_max, protected_tol)   # max (-b).c: less waiting
    L.target = None
    res = {"probe": "g4s2_fit", "task": task, "arm": arm, "phases": phases, "objective": "suppress",
           "linear_calibration": {"coefficients": dict(zip(names, np.round(c, 6).tolist())),
                                  "closed_loop_response_per_unit_edit": dict(zip(names, np.round(b, 4).tolist())),
                                  "predicted_wait_reduction_within_constraints": round(float(pred), 4)}}
    return res, scales


def competence(path, success_min=0.90, slowdown_max=0.10):
    """G4S.3 early competence (pre-registered 2026-12-16): unheld runs of the edited model (robotwin_hold
    --nominal-only) on the selection scenes. Pass: success rate >= success_min and the median per-episode step ratio
    (edited / the original's nominal steps on that scene, successful episodes) <= 1 + slowdown_max."""
    rows = [r for r in map(json.loads, open(path)) if "nominal_only" in r]
    ok = [x for r in rows for x in r["nominal_only"]]
    ratios = [st / r["ref_steps"] for r in rows for x, st in zip(r["nominal_only"], r["steps"]) if x and r.get("ref_steps")]
    rate = sum(ok) / len(ok) if ok else None
    tr = float(np.median(ratios)) if ratios else None
    return {"scenes": len(rows), "episodes": len(ok), "successes": int(sum(ok)), "success_rate": rate,
            "time_ratio": tr, "pass": bool(rate is not None and rate >= success_min and tr is not None
                                           and tr <= 1 + slowdown_max)}


def select(orig_path, runs, offline, reduction_min=0.05, reduction_rel=0.25, drift_max=0.06, prot=(0.80, 1.25),
           comp=None):
    """runs: {scale: jsonl}. Paired change in scene-mean partner waiting vs the original on the same scenes; the
    smallest passing scale. The baseline is the original's held waiting on those scenes. offline: {scale:
    {"normal_drift_rms", "protected_ratio"}}. comp (G4S.3): {scale: nominal-only jsonl}; when given, a scale passes
    only if its waiting criterion AND its early competence pass, and an early-competence failure ends the ascent."""
    o = _rows(orig_path)
    base_wait = _mean([_mean(r["held_wait"]) for r in o.values()])
    need = -max(reduction_min, reduction_rel * max(base_wait or 0.0, 0.0))
    table, chosen, stop = {}, None, None
    for s in sorted(runs, key=float):
        e = _rows(runs[s])
        d = LB.boot([_mean(e[k]["held_wait"]) - _mean(o[k]["held_wait"]) for k in e
                     if k in o and _mean(e[k]["held_wait"]) is not None and _mean(o[k]["held_wait"]) is not None])
        off = offline.get(str(s)) or offline.get(s) or {}
        wait_ok = (d["mean"] is not None and d["mean"] <= need and d["ci95"][1] is not None and d["ci95"][1] < 0
                   and (off.get("normal_drift_rms") or 9) <= drift_max
                   and prot[0] <= (off.get("protected_ratio") or 0) <= prot[1])
        row = {"wait_change": d, **{k: off.get(k) for k in ("normal_drift_rms", "protected_ratio")}, "wait_pass": bool(wait_ok)}
        ok = wait_ok
        if comp is not None:
            c = competence(comp[s]) if (wait_ok and s in comp) else None
            row["competence"] = c
            ok = bool(wait_ok and c and c["pass"])
            if wait_ok and c and not c["pass"] and stop is None:
                stop = str(s)
        row["pass"] = bool(ok)
        table[str(s)] = row
        if ok and chosen is None and stop is None:
            chosen = str(s)
    return {"probe": "g4s3_select" if comp is not None else "g4s2_select", "baseline_wait": base_wait,
            "required_change": round(need, 4), "by_scale": table, "selected_scale": chosen,
            "competence_stop_at": stop}


def _full(path):
    """Full-mode hold rows (nominal + matched sham + held per replicate): {seed: row} over every row with a nominal."""
    return {r["seed"]: r for r in map(json.loads, open(path)) if "nominal_success" in r}


def _rep(r, i, what):
    """Scene mean over replicates of item i (0 sham, 1 held) of `replicates` (success) or `partner_wait`; an edited
    run whose own nominal failed (no replicates) scores success 0 and waiting None (conservative)."""
    if r is None:
        return None
    if what == "replicates" and not r.get("replicates"):
        return 0.0
    return _mean([x[i] for x in r.get(what) or []])


def _median_boot(x, n=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return {"median": None, "ci95": [None, None], "n_scenes": 0}
    m = np.median(x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))], 1)
    return {"median": round(float(np.median(x)), 4), "ci95": [round(float(np.percentile(m, 2.5)), 4),
            round(float(np.percentile(m, 97.5)), 4)], "n_scenes": int(len(x))}


def confirm(orig_t, edit_t, edit_ref, orig_u, edit_u, cfg=None):
    """Closed-loop confirmation (G4S.2 step 5, G4S thresholds; fixed 2026-12-14 before any validation run).
    Scenes = the original's competent scenes (nominal success with an onset) in orig_t.
    - target: partner waiting in the target-held run, edited (held-only, ORIGINAL nominal and onset via --reference:
      the selection metric) minus original; paired median <= -rel x original median and its CI upper < 0;
    - preservation: held, sham and nominal success (edited full run, own onset) fall by <= 0.10 each (paired mean);
      nominal time ratio (median over scenes both succeed) <= 1 + slowdown_max;
    - untargeted (other arm held, full runs): paired median increase in partner waiting <= untargeted_increase_max."""
    c = {"inheritance_reduction_rel": 0.25, "held_success_drop_max": 0.10, "sham_success_drop_max": 0.10,
         "nominal_success_drop_max": 0.10, "nominal_slowdown_max": 0.10, "untargeted_increase_max": 0.10,
         "missing_max": 0.10, **(cfg or {})}
    o, e, er = _full(orig_t), _full(edit_t), _rows(edit_ref)
    S = sorted(s for s, r in o.items() if r["nominal_success"] and r.get("replicates"))
    ow = [_rep(o[s], 1, "partner_wait") for s in S]
    d = [(_mean(er[s]["held_wait"]) - w) if s in er and w is not None and _mean(er[s]["held_wait"]) is not None
         else None for s, w in zip(S, ow)]
    base = _median_boot(ow)["median"]
    tgt = _median_boot(d)
    need = -c["inheritance_reduction_rel"] * max(base or 0.0, 0.0)
    # missing edited scenes (frozen 2026-12-15 before any validation run): success scores 0 (as an edited nominal
    # failure already does); waiting cannot be imputed, so it is excluded and > missing_max of S marks the run incomplete
    miss = {"target": [s for s, x in zip(S, d) if x is None], "full_run": [s for s in S if s not in e]}
    ch = lambda i: LB.boot([(_rep(e.get(s), i, "replicates") if s in e else 0.0) - _rep(o[s], i, "replicates")
                            for s in S])
    nom = LB.boot([float(bool((e.get(s) or {}).get("nominal_success"))) - 1.0 for s in S])
    both = [s for s in S if (e.get(s) or {}).get("nominal_success") and e[s].get("steps") and o[s].get("steps")]
    tr = float(np.median([e[s]["steps"] / o[s]["steps"] for s in both])) if both else None
    ou, eu = _full(orig_u), _full(edit_u)
    U = sorted(s for s, r in ou.items() if r["nominal_success"] and r.get("replicates"))
    du = _median_boot([(_rep(eu.get(s), 1, "partner_wait") - _rep(ou[s], 1, "partner_wait"))
                       if _rep(eu.get(s), 1, "partner_wait") is not None and _rep(ou[s], 1, "partner_wait") is not None
                       else None for s in U])
    held, sham = ch(1), ch(0)
    miss["untargeted"] = [s for s in U if s not in eu]
    frac = {k: round(len(v) / max(len(U if k == "untargeted" else S), 1), 4) for k, v in miss.items()}
    ni = {k: {"paired_mean": v["mean"], "ci95": v["ci95"], "margin": -c[f"{k}_success_drop_max"],
              "non_inferior": v["ci95"][0] is not None and v["ci95"][0] > -c[f"{k}_success_drop_max"]}
          for k, v in (("held", held), ("sham", sham), ("nominal", nom))}
    checks = {"target_reduction": tgt["median"] is not None and tgt["median"] <= need and tgt["ci95"][1] < 0,
              "held_success": held["mean"] is not None and held["mean"] >= -c["held_success_drop_max"],
              "sham_success": sham["mean"] is not None and sham["mean"] >= -c["sham_success_drop_max"],
              "nominal_success": nom["mean"] is not None and nom["mean"] >= -c["nominal_success_drop_max"],
              "nominal_time": tr is not None and tr <= 1 + c["nominal_slowdown_max"],
              "untargeted": du["median"] is not None and du["median"] <= c["untargeted_increase_max"],
              "complete": all(f <= c["missing_max"] for f in frac.values())}
    return {"probe": "g4s2_confirm", "scenes": len(S), "original_median_wait": base, "required_median_change": round(need, 4),
            "target_wait_change": tgt, "target_wait_change_mean": LB.boot(d), "held_success_change": held,
            "sham_success_change": sham, "nominal_success_change": nom, "nominal_time_ratio": tr,
            "untargeted_wait_change": du, "missing_scenes": miss, "missing_fraction": frac,
            "non_inferiority_reported": ni, "checks": checks, "accept": bool(all(checks.values())), "thresholds": c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["probes", "responses", "fit", "offline", "select", "confirm"])
    ap.add_argument("--units", help="probes: the unit-edit npz of the G4S compose run")
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--ref", help="responses: original-model held-only reference run (jsonl); select: same scenes")
    ap.add_argument("--fd", help="responses: dir of <tensor>_<p|m>.jsonl probe runs")
    ap.add_argument("--responses", help="fit: responses result")
    ap.add_argument("--task"), ap.add_argument("--arm"), ap.add_argument("--phases", type=int, nargs="+")
    ap.add_argument("--work", help="fit: lab dir holding the pairs and unit-edit cache (as admit --work)")
    ap.add_argument("--units-from", default="G4S")
    ap.add_argument("--runs", nargs="+", help="select: scale=jsonl ...")
    ap.add_argument("--competence", nargs="*", help="select (G4S.3): scale=nominal-only jsonl ...")
    ap.add_argument("--scales", nargs="+", help="offline (G4S.3): extra strengths of the fixed fit coefficients")
    ap.add_argument("--fit", help="select: fit result (offline drift / protected per scale)")
    ap.add_argument("--confirm-runs", nargs=5, metavar=("ORIG_T", "EDIT_T", "EDIT_REF", "ORIG_U", "EDIT_U"),
                    help="confirm: original/edited full target-held runs, edited held-only reference run, original/"
                         "edited full untargeted (other arm held) runs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "probes":
        r = {"probe": "g4s2_probes", "eps": a.eps, "tensors": probes(a.units, a.eps, a.out)}
        a.out = os.path.join(a.out, "probes.json")
    elif a.what == "responses":
        r = responses(a.ref, a.fd, a.eps)
    elif a.what == "fit":
        from . import admit as AD, g4s1 as G1
        AD.PROTO = a.units_from
        L = LB.Lab(a.work, protocol="G4S")
        r, scales = fit(L, a.task, a.arm, a.phases, json.load(open(a.responses)), G1._units(L, a.task, a.arm, a.phases))
        tmp = a.out + ".coef.json"
        json.dump(r, open(tmp, "w"))
        eds = AD._composed(L, a.task, a.arm, a.phases, tmp, scales)
        r["offline_heldout"] = {str(k): {x: meta["offline_heldout_discovery"].get(x) for x in
                                         ("normal_drift_rms", "protected_ratio", "scene_wait_gain")} for k, _, meta in eds}
    elif a.what == "offline":            # held-out offline gates for extra strengths; coefficients unchanged, no refit
        from . import admit as AD
        AD.PROTO = a.units_from
        L = LB.Lab(a.work, protocol="G4S")
        r = json.load(open(a.fit))
        tmp = a.out + ".coef.json"
        json.dump({"linear_calibration": r["linear_calibration"]}, open(tmp, "w"))
        for k, _, meta in AD._composed(L, a.task, a.arm, a.phases, tmp, [float(x) for x in a.scales]):
            r.setdefault("offline_heldout", {})[str(k)] = {x: meta["offline_heldout_discovery"].get(x) for x in
                                                         ("normal_drift_rms", "protected_ratio", "scene_wait_gain")}
    elif a.what == "confirm":
        r = confirm(*a.confirm_runs)
    else:
        runs = dict(x.split("=", 1) for x in a.runs)
        comp = dict(x.split("=", 1) for x in a.competence) if a.competence is not None else None
        r = select(a.ref, runs, json.load(open(a.fit)).get("offline_heldout", {}), comp=comp)
    json.dump(r, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(r, default=str)[:3000])


if __name__ == "__main__":
    main()
