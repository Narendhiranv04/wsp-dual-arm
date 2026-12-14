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


def select(orig_path, runs, offline, reduction_min=0.05, reduction_rel=0.25, drift_max=0.06, prot=(0.80, 1.25)):
    """runs: {scale: jsonl}. Paired change in scene-mean partner waiting vs the original on the same scenes; the
    smallest passing scale. The baseline is the original's held waiting on those scenes. offline: {scale:
    {"normal_drift_rms", "protected_ratio"}}."""
    o = _rows(orig_path)
    base_wait = _mean([_mean(r["held_wait"]) for r in o.values()])
    need = -max(reduction_min, reduction_rel * max(base_wait or 0.0, 0.0))
    table, chosen = {}, None
    for s in sorted(runs, key=float):
        e = _rows(runs[s])
        d = LB.boot([_mean(e[k]["held_wait"]) - _mean(o[k]["held_wait"]) for k in e
                     if k in o and _mean(e[k]["held_wait"]) is not None and _mean(o[k]["held_wait"]) is not None])
        off = offline.get(str(s)) or offline.get(s) or {}
        ok = (d["mean"] is not None and d["mean"] <= need and d["ci95"][1] is not None and d["ci95"][1] < 0
              and (off.get("normal_drift_rms") or 9) <= drift_max
              and prot[0] <= (off.get("protected_ratio") or 0) <= prot[1])
        table[str(s)] = {"wait_change": d, **{k: off.get(k) for k in ("normal_drift_rms", "protected_ratio")},
                         "pass": bool(ok)}
        if ok and chosen is None:
            chosen = str(s)
    return {"probe": "g4s2_select", "baseline_wait": base_wait, "required_change": round(need, 4), "by_scale": table,
            "selected_scale": chosen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["probes", "responses", "fit", "select"])
    ap.add_argument("--units", help="probes: the unit-edit npz of the G4S compose run")
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--ref", help="responses: original-model held-only reference run (jsonl); select: same scenes")
    ap.add_argument("--fd", help="responses: dir of <tensor>_<p|m>.jsonl probe runs")
    ap.add_argument("--responses", help="fit: responses result")
    ap.add_argument("--task"), ap.add_argument("--arm"), ap.add_argument("--phases", type=int, nargs="+")
    ap.add_argument("--work", help="fit: lab dir holding the pairs and unit-edit cache (as admit --work)")
    ap.add_argument("--units-from", default="G4S")
    ap.add_argument("--runs", nargs="+", help="select: scale=jsonl ...")
    ap.add_argument("--fit", help="select: fit result (offline drift / protected per scale)")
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
    else:
        runs = dict(x.split("=", 1) for x in a.runs)
        r = select(a.ref, runs, json.load(open(a.fit)).get("offline_heldout", {}))
    json.dump(r, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(r, default=str)[:3000])


if __name__ == "__main__":
    main()
