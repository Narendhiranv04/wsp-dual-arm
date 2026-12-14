"""Localisation protocol (harness v7, owner-approved 2026-12-13) and the localisation-vs-operator experiment.

The localisation map is a generic per-site activation-patching probe over every candidate location of the policy:
the encoder, decoder and action-head sites, and each encoder token group. It reports the share of the target
contrast and of the protected contrast that each location carries, plus the editability headroom of every
compatible tensor. No location is privileged or hard-coded. Under harness v7 the investigator has it as a tool
(`localize`), and the orchestrator gives the programmer the map of the locked target by default.

The grid is a deterministic arm with no agent. Every compatible tensor × operator × strength × k is fitted on
calibration pairs and scored on held-out discovery pairs (never on validation). It answers whether the location or
the operator explains editability: two-way variance shares of the best constrained gain, and pass counts per
location and per operator. The deterministic-localisation pipeline picks the map's top tensor by a rule fixed in
advance (`pick`). Its selection is then evaluated on development validation exactly once.
"""
import argparse
import hashlib
import json
import os

import numpy as np

from . import admit as AD, lab as LB

TRIVIAL = "residual-path layer output with all tokens patched carries the whole contrast by construction"


def candidates(lab):
    """All patchable locations: every site and compatible tensor (deduplicated by module), and for encoder-side
    modules each token group of the policy."""
    groups = list(lab._groups())
    out, seen = [], set()
    for s in LB.SITES + LB.COMPAT:
        mod = s.removesuffix(".value")
        if mod in seen:
            continue
        seen.add(mod)
        out.append((s, None))
        if s.startswith("model.encoder"):
            out += [(s, g) for g in groups]
    return out


def localization_map(lab, arm=None, task=None, phases=None):
    """Patch shares of the target (and protected) contrast per location, sorted by selectivity
    (target share - protected share), plus per-tensor editability headroom once a target is locked."""
    T = lab.target or {}
    arm, task = arm or T.get("arm"), task or T.get("task")
    phases = phases or T.get("phases")
    if arm is None or task is None:
        return {"error": "give arm and task (or lock a target first)"}
    rows = []
    for site, tok in candidates(lab):
        try:
            r = lab.patch(site, arm, tokens=tok, task=task, phases=phases)
        except Exception as e:          # a site this policy does not expose
            rows.append({"site": site, "tokens": tok, "error": str(e)[:120]})
            continue
        t, p = r["share_of_target_contrast"], r["share_of_protected_contrast"]
        row = {"site": site, "tokens": tok, "target_share": t, "protected_share": p,
               "selectivity": None if t is None or p is None else round(t - p, 4)}
        if tok is None and not site.endswith(("linear1", "linear2", ".value")) and site != "model.action_head":
            row["note"] = TRIVIAL
        rows.append(row)
    key = lambda r: (r.get("note") is None, r.get("selectivity") if r.get("selectivity") is not None else -9)
    out = {"arm": arm, "task": task, "phases": phases, "locations": sorted(rows, key=key, reverse=True),
           "note": "every candidate location of the policy; none privileged. Selectivity = target share - protected share."}
    if lab.target is not None:
        out["editability"] = lab.editability().get("tensors")
    return out


def tensor_scores(m):
    """Location score per compatible tensor (rule fixed 2026-12-13): the best selectivity over the tensor's own site
    rows (any token group); ties broken by editability headroom (contrast_outside_normal_90)."""
    best = {}
    for r in m["locations"]:
        t = r["site"]
        if t in LB.COMPAT and r.get("selectivity") is not None and r.get("note") is None:
            best[t] = max(best.get(t, -9), r["selectivity"])
    ed = m.get("editability") or {}
    head = lambda t: (ed.get(t) or {}).get("contrast_outside_normal_90") or 0.0
    return sorted(((t, s, head(t)) for t, s in best.items()), key=lambda x: (x[1], x[2]), reverse=True)


def _ok(d, drift_max=0.06, prot=(0.80, 1.25)):
    g = (d.get("scene_wait_gain") or {})
    return bool(d.get("normal_drift_rms") is not None and d["normal_drift_rms"] <= drift_max
                and (d.get("protected_ratio") is None or prot[0] <= d["protected_ratio"] <= prot[1])
                and g.get("mean") is not None and g["mean"] >= 0.10 and (g.get("ci95") or [0])[0] > 0)


def grid(lab, operators, strengths, ks, tensors=None, out_path=None):
    """Fit every (tensor, operator, strength, k) on calibration pairs and record its held-out DISCOVERY metrics."""
    lab.lim = {**lab.lim, "candidate_edits": 10 ** 6}
    lab.round_cap, rows = None, []
    for t in tensors or LB.COMPAT:
        for op in operators:
            for s in strengths:
                for k in ks:
                    try:
                        r = lab.edit(op, t, strength=s, k=k)
                    except Exception as e:
                        r = {"error": str(e)[:200]}
                    row = {"tensor": t, "operator": op, "strength": s, "k": k}
                    if "error" in r:
                        rows.append({**row, "error": r["error"][:200]})
                        continue
                    d = lab.edits[r["edit_id"]].get("discovery") or {}
                    lab.edits[r["edit_id"]]["tensors"] = {}          # keep memory bounded (refit if selected)
                    rows.append({**row, "edit_id": r["edit_id"], "discovery": d, "screen_pass": _ok(d)})
                    print(json.dumps({k2: rows[-1][k2] for k2 in ("tensor", "operator", "strength", "k", "screen_pass")}
                                     | {"gain": (d.get("scene_wait_gain") or {}).get("mean"),
                                        "drift": d.get("normal_drift_rms")}), flush=True)
        if out_path:
            json.dump({"rows": rows}, open(out_path, "w"), indent=1, default=str)
    return rows


def decompose(rows, drift_max=0.06):
    """Best constrained discovery gain per (tensor, operator) (max over strength and k with drift <= drift_max and
    protected ratio in range; else 0), then the two-way variance shares of tensor and operator main effects
    (eta squared, balanced table), and pass counts."""
    T = sorted({r["tensor"] for r in rows})
    O = sorted({r["operator"] for r in rows})
    best = np.zeros((len(T), len(O)))
    for r in rows:
        d = r.get("discovery") or {}
        g = (d.get("scene_wait_gain") or {}).get("mean")
        if g is None or d.get("normal_drift_rms") is None or d["normal_drift_rms"] > drift_max:
            continue
        if d.get("protected_ratio") is not None and not 0.80 <= d["protected_ratio"] <= 1.25:
            continue
        i, j = T.index(r["tensor"]), O.index(r["operator"])
        best[i, j] = max(best[i, j], g)
    m = best.mean()
    ss_t = len(O) * ((best.mean(1) - m) ** 2).sum()
    ss_o = len(T) * ((best.mean(0) - m) ** 2).sum()
    ss = ((best - m) ** 2).sum()
    passes = [r for r in rows if r.get("screen_pass")]
    return {"tensors": T, "operators": O, "best_constrained_gain": np.round(best, 4).tolist(),
            "eta2_location": round(float(ss_t / ss), 4) if ss else None,
            "eta2_operator": round(float(ss_o / ss), 4) if ss else None,
            "eta2_interaction": round(float((ss - ss_t - ss_o) / ss), 4) if ss else None,
            "passes_by_tensor": {t: sum(r["tensor"] == t for r in passes) for t in T},
            "passes_by_operator": {o: sum(r["operator"] == o for r in passes) for o in O},
            "n_fits": len(rows), "n_errors": sum("error" in r for r in rows), "n_screen_pass": len(passes)}


def pick(m, rows):
    """Deterministic localisation (rule fixed 2026-12-13): the top tensor by `tensor_scores`; among its grid fits,
    the screen-passing one with the largest discovery gain (else the largest constrained gain)."""
    sc = tensor_scores(m)
    if not sc:
        return None
    top = sc[0][0]
    sel, how = representative(rows, top)
    return {"tensor": top, "scores": sc[:5], "selected": sel, "selection": how}


def representative(rows, tensor):
    """The within-tensor rule of `pick` (fixed 2026-12-13): the screen-passing fit with the largest discovery gain,
    else the largest constrained gain, else none. Used for every tensor in the per-tensor table."""
    cand = [r for r in rows if r["tensor"] == tensor and "error" not in r]
    pas = [r for r in cand if r["screen_pass"]]
    con = [r for r in cand if _constrained(r["discovery"])]
    return (max(pas or con, key=_gain, default=None),
            "screen_pass" if pas else "largest_constrained_gain" if con else "none")


def _budget_refusal(ev):
    """An evaluation refused by an agent budget is an infrastructure error, never a rejection."""
    errs = [(ev or {}).get("error"), ((ev or {}).get("closed_loop") or {}).get("error")]
    return any(e and "budget" in e for e in errs)


def arms_from_table(table, scores):
    """Controlled localisation comparison read off the per-tensor table (pre-registered 2026-12-14). table: {tensor:
    {"accept": bool | None (no constrained fit = not accepted), "gain": discovery gain}}; scores: tensor_scores rows.
    Deterministic map = the top-scored tensor; offline gain = the tensor with the largest representative gain;
    matched random = a uniformly drawn tensor under the same within-tensor rule (exact: the table's acceptance rate),
    with the probability that random localisation does at least as well as each deterministic arm."""
    T = sorted(table)
    bad = [t for t in T if table[t].get("infra_error")]
    if bad:
        return {"error": "table incomplete (budget-refused evaluations)", "tensors": bad}
    acc = {t: bool(table[t].get("accept")) for t in T}
    rate = sum(acc.values()) / len(T) if T else None
    mp = next((t for t, *_ in scores if t in table), None)
    og = max((t for t in T if table[t].get("gain") is not None), key=lambda t: table[t]["gain"], default=None)
    arm = lambda t: {"tensor": t, "accept": acc.get(t)}
    p = lambda t: None if t is None or rate is None else (rate if acc[t] else 1.0)
    return {"n_tensors": len(T), "n_accepted": sum(acc.values()), "accepted": [t for t in T if acc[t]],
            "deterministic_map": arm(mp), "offline_gain": arm(og), "matched_random_accept_rate": rate,
            "p_random_at_least_as_good": {"deterministic_map": p(mp), "offline_gain": p(og)},
            "map_rank_of_accepted": [i + 1 for i, (t, *_) in enumerate(scores) if acc.get(t)]}


def best_pass(rows):
    """Exhaustive-search arm (added 2026-12-13 before any validation use): the screen-passing fit with the largest
    discovery gain over the whole grid."""
    return max((r for r in rows if r.get("screen_pass")), key=_gain, default=None)


def _gain(r):
    return (r["discovery"].get("scene_wait_gain") or {}).get("mean") or -9


def _constrained(d, drift_max=0.06):
    return (d.get("normal_drift_rms") is not None and d["normal_drift_rms"] <= drift_max
            and (d.get("protected_ratio") is None or 0.80 <= d["protected_ratio"] <= 1.25))


def evaluate_once(lab, row, closed_loop=True):
    """Refit one grid fit (same operator, tensor, strength, k; calibration pairs) and evaluate it ONCE under the
    protocol's evaluator on development validation (offline, then closed loop if the offline criteria pass)."""
    r = lab.edit(row["operator"], row["tensor"], strength=row["strength"], k=row["k"])
    if "error" in r:
        return r
    out = lab.evaluate(r["edit_id"], closed_loop=False)
    if closed_loop and out.get("offline_accept"):
        out = lab.evaluate(r["edit_id"], closed_loop=True)
    return {"fit": {k: row[k] for k in ("tensor", "operator", "strength", "k")}, **out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["map", "grid", "evaluate", "confirm", "pertensor"])
    ap.add_argument("--tensors", nargs="+", help="pertensor: the tensors this worker evaluates (default: all in the grid)")
    ap.add_argument("--reuse", help="pertensor: an arms result whose already-evaluated representatives are reused")
    ap.add_argument("--task", default="aloha_transfer_cube")
    ap.add_argument("--phases", type=int, nargs="+", default=[2])
    ap.add_argument("--category", default="C2")
    ap.add_argument("--objective", default="strengthen")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--protocol", default="G4.1")
    ap.add_argument("--operators", nargs="+", default=["emmet", "alphaedit", "memit", "protected_contrast", "rank_one"])
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 8])
    ap.add_argument("--grid", help="evaluate: the grid result (its rows file is read alongside)")
    ap.add_argument("--merge", help="grid: an earlier grid rows file whose rows are combined with the new ones")
    ap.add_argument("--lab", default="lab", help="lab dir name next to --out (also names edited checkpoints: a new "
                    "name keeps a later run from overwriting an earlier run's validated artifacts)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    lab = LB.Lab(os.path.join(os.path.dirname(os.path.abspath(a.out)), a.lab), protocol=a.protocol)
    lab.make_pairs(a.task, 8)
    r = lab.declare_target(a.task, a.phases, a.category, a.objective, a.arm, rationale="deterministic arm (no agent)")
    if "error" in r:
        raise SystemExit(json.dumps(r))
    if a.what == "evaluate":                      # deterministic pick and exhaustive-search arm, once each
        g = json.load(open(a.grid))
        rows = json.load(open(a.grid + ".rows.json"))["rows"]
        sel = {"deterministic_pick": (pick(g["map"], rows) or {}).get("selected"), "exhaustive_best_pass": best_pass(rows)}
        res = {k: (evaluate_once(lab, r) if r else None) for k, r in sel.items()}
        json.dump(res, open(a.out, "w"), indent=1, default=str)
        print(json.dumps(res, default=str)[:3000])
        return
    if a.what == "pertensor":                     # every tensor's representative fit, evaluated once each
        g, rows = json.load(open(a.grid)), json.load(open(a.grid + ".rows.json"))["rows"]
        res = json.load(open(a.out)) if os.path.exists(a.out) else {}
        prior = [v for v in (json.load(open(a.reuse)).values() if a.reuse else []) if v]
        lab.lim = {**lab.lim, "candidate_edits": 10 ** 6, "closed_loop_evaluations": 10 ** 6}   # agent budgets do
        lab.round_cap = None                                                                    # not apply here
        for t in a.tensors or sorted({r["tensor"] for r in rows}):
            if t in res and not res[t].get("infra_error"):
                continue
            rep, how = representative(rows, t)
            fit = rep and {k: rep[k] for k in ("tensor", "operator", "strength", "k")}
            old = next((v for v in prior if v.get("fit") == fit), None)
            ev = old if old else (evaluate_once(lab, rep) if rep else None)
            res[t] = {"selection": how, "fit": fit, "gain": rep and (rep["discovery"].get("scene_wait_gain") or {}).get("mean"),
                      "reused": bool(old), "infra_error": _budget_refusal(ev),
                      "accept": bool(((ev or {}).get("closed_loop") or {}).get("accept")), "evaluation": ev}
            json.dump(res, open(a.out, "w"), indent=1, default=str)
        print(json.dumps({t: (v["fit"], v["accept"]) for t, v in res.items()}, default=str)[:3000])
        return
    if a.what == "confirm":                       # sealed final test, once, for arms accepted on validation
        ev = json.load(open(a.grid))              # --grid: the arms.json written by `evaluate`
        res = {}
        for k, v in ev.items():
            if v and (v.get("closed_loop") or {}).get("accept"):
                f = v["fit"]                      # the EXACT validated artifact (a refit is not bit-reproducible)
                ck = os.path.join(LB.ROOT, "models", "edited", f"g1_{a.task}_{a.lab}_{v['edit_id']}")
                want = v["closed_loop"].get("edited_checkpoint_sha256")
                if want and hashlib.sha256(open(os.path.join(ck, "model.safetensors"), "rb").read()).hexdigest() != want:
                    res[k] = {"error": "checkpoint is not the validated artifact (sha256 mismatch); not tested"}
                    continue
                ed, _ = AD._checkpoint_edit(lab, a.task, ck)
                eid = f"V_{v['edit_id']}"
                lab.edits[eid] = {"tensors": ed, "operator": f["operator"], "where": f["tensor"],
                                  "params": {"strength": f["strength"], "k": f["k"], "loaded_from": os.path.basename(ck)}}
                res[k] = {"fit": f, "edit_id": eid, "validated_checkpoint": os.path.basename(ck),
                          "final_test": lab.confirm(eid)}
        json.dump(res, open(a.out, "w"), indent=1, default=str)
        print(json.dumps(res, default=str)[:3000])
        return
    m = localization_map(lab)
    res = {"target": lab.target and {k: lab.target[k] for k in ("task", "phases", "category", "objective", "arm")},
           "map": m, "tensor_scores": tensor_scores(m)}
    if a.what == "grid":
        rows = grid(lab, a.operators, a.strengths, a.ks, out_path=a.out + ".rows.json")
        if a.merge:                               # earlier fits first; the combined table is what is analysed
            rows = json.load(open(a.merge))["rows"] + rows
            json.dump({"rows": rows, "merged_from": a.merge}, open(a.out + ".rows.json", "w"), default=str)
        res.update(decomposition=decompose(rows), deterministic_pick=pick(m, rows))
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ("map", "rows")}, default=str)[:3000])


if __name__ == "__main__":
    main()
