"""COMP-1: composition of verified ACT edits (pre-registered in docs/03_METHOD.md before any composed run).

`build` writes one persistent checkpoint: the original weights plus the summed parameter differences of saved, already
accepted edited checkpoints (no refit, no new fitting, no hooks), then reloads it and checks that exactly the union of
the source tensors changed and that the realised change equals the sum. `run` executes paired episodes (left-held at
the target stage entry and its matched sham) on one seed split for the original, each single edit and each composed
checkpoint, on one backend. `score` applies the registered criteria. Nothing is selected from the outcomes."""
import argparse
import json
import os

import numpy as np

from . import admit as AD, lab as LB, policy as PO

NI_MARGIN = 0.10          # registered non-inferiority margin (success-rate units)


def diffs(orig, edited, kind="act"):
    """float64 parameter differences of a saved edited checkpoint against the original (both loaded on the CPU)."""
    import torch
    po, pe = PO.load(orig, kind, device="cpu")[0], PO.load(edited, kind, device="cpu")[0]
    q, out = dict(po.named_parameters()), {}
    with torch.no_grad():
        for n, t in pe.named_parameters():
            d = t.double() - q[n].detach().double()
            if torch.any(d != 0):
                out[n] = d.numpy()
    return out


def build(orig, sources, out_dir, weights=None, kind="act"):
    """Composed checkpoint = original + sum_i w_i * diff_i. Overlapping source tensors are refused (COMP-1 composes
    disjoint edits only). Returns the edit record with hashes and the reload check."""
    weights = [1.0] * len(sources) if weights is None else [float(w) for w in weights]
    parts = [diffs(orig, s, kind) for s in sources]
    seen = {}
    for s, d in zip(sources, parts):
        for n in d:
            if n in seen:
                raise SystemExit(f"tensor {n} is edited by both {seen[n]} and {s}: not a disjoint composition")
            seen[n] = s
    total = {n: w * d[n] for w, d in zip(weights, parts) for n in d}
    pol = PO.load(orig, kind, device="cpu")[0]
    for n, d in total.items():
        PO.write_tensor(pol, n, d)
    rec = PO.save_edited(pol, orig, out_dir, {
        "edit_id": "COMP1_" + "+".join(os.path.basename(s.rstrip("/")) for s in sources), "operator": "sum of saved edits",
        "sources": [{"dir": os.path.basename(s.rstrip("/")), "weight": w,
                     "sha256": PO.sha256(os.path.join(s, "model.safetensors")), "tensors": sorted(d)}
                    for s, w, d in zip(sources, weights, parts)], "tensors": sorted(total)})
    del pol
    back = diffs(orig, out_dir, kind)
    err = max(float(np.abs(back[n] - total[n]).max() / max(np.abs(total[n]).max(), 1e-30)) for n in total)
    chk = {"changed": sorted(back), "expected": sorted(total), "outside": sorted(set(back) - set(total)),
           "missing": sorted(set(total) - set(back)), "max_rel_error_vs_sum": err}
    chk["ok"] = not chk["outside"] and not chk["missing"] and err < 1e-5
    rec["reload_check"] = chk
    with open(os.path.join(out_dir, "edit_record.json"), "w") as f:
        json.dump(rec, f, indent=1, default=str)
    if not chk["ok"]:
        raise SystemExit(f"reload check failed: {chk}")
    return rec


def _episodes(L, task, arm, trig, hold, seeds):
    D, pol, env, hor = L._plat(task), L._policy(task), L._envr(task), L._horizon(task)
    rows = {}
    for s in seeds:
        nom = D.rollout(*pol, task, s, env=env, horizon=hor)
        t0 = L._t0(nom, trig)
        r = rows[s] = {"t0": t0, "nominal": bool(nom["success"]), "nominal_steps": len(nom["exec"])}
        if t0 is None:
            continue
        held, sham = L._held(D, pol, task, s, (arm, t0, hold), env, hor, nom)
        for c, x in (("held", held), ("sham", sham)):
            r[c] = {"success": bool(x["success"]),
                    "events": {k: v for k, v in L._events(x).items() if k != "stage"}}
    return rows


def run(task, arm, stage, seconds, conds, split, n, work, out, protocol="G3", trigger=None):
    """Paired episodes for 'original' and every condition (name -> saved checkpoint dir). The edit is written into the
    one loaded policy and removed again after each condition (same env object, executor and backend for all).
    A finished condition is kept in `out` + '.partial' so an interrupted run resumes without repeating it."""
    import torch
    L = LB.Lab(work, protocol=protocol)
    AD.PROTO = protocol
    seeds = L._seeds(split, n)
    hold, trig = int(round(float(seconds) * L._hz(task))), trigger or f"stage:{int(stage)}"
    part = out + ".partial"
    res = json.load(open(part)) if os.path.exists(part) else {"conditions": {}}
    res.update({"probe": "comp1", "task": task, "held_arm": arm, "stage": int(stage), "trigger": trig, "hold_s": float(seconds),
                "split": split, "seeds": seeds, "backend": os.environ.get("WSP_DEVICE", "cuda"), "protocol": protocol})
    p = L._policy(task)[0]
    prm = dict(p.named_parameters())
    for name, d in [("original", None)] + list(conds):
        if name in res["conditions"]:
            continue
        ed = AD._checkpoint_edit(L, task, d)[0] if d else {}
        keep = {k: prm[k].detach().clone() for k in ed}
        for k, v in ed.items():
            PO.write_tensor(p, k, v)
        try:
            rows = _episodes(L, task, arm, trig, hold, seeds)
        finally:
            with torch.no_grad():
                for k in ed:
                    prm[k].copy_(keep[k])
        res["conditions"][name] = {"checkpoint": os.path.basename(d.rstrip("/")) if d else None,
                                   "sha256": PO.sha256(os.path.join(d, "model.safetensors")) if d else None,
                                   "tensors": sorted(ed), "rows": {str(s): r for s, r in rows.items()}}
        tmp = part + ".tmp"
        json.dump(res, open(tmp, "w"), default=float)
        os.replace(tmp, part)
    res["summary"] = score(res, arm)
    json.dump(res, open(out, "w"), indent=1, default=float)
    os.remove(part)
    return res


def _per_seed(rows, arm):
    giver = "right" if arm == "left" else "left"
    out = {}
    for s, r in rows.items():
        if "held" not in r:
            continue
        out[s] = {"held": float(r["held"]["success"]), "sham": float(r["sham"]["success"]),
                  "nominal": float(r["nominal"]),
                  "drop": float(AD.drop_release(r["held"]["events"], r["t0"], giver, arm) is not None)}
    return out


def _paired(a, b, key):
    """b - a over seeds present (with a reached trigger) in both; mean and 95% bootstrap CI over seeds."""
    common = sorted(set(a) & set(b), key=int)
    return LB.boot([b[s][key] - a[s][key] for s in common])


def score(res, arm, composed=("composed",), singles=("E05", "E03")):
    """Registered COMP-1 criteria for each composed condition (see docs/03_METHOD.md):
    C1 target: held success above the original (paired CI lower bound > 0);
    C2 preservation: sham and nominal success not below the original by more than the margin (CI lower > -0.10);
    C3 non-antagonism: held success not below the better single edit by more than the margin (CI lower > -0.10).
    Interaction (descriptive): composed change minus the sum of the single changes, for drops and held success."""
    C = res["conditions"]
    per = {k: _per_seed(v["rows"], arm) for k, v in C.items()}
    o = per["original"]
    rates = {k: {m: LB._r(float(np.mean([x[m] for x in v.values()]))) if v else None
                 for m in ("held", "sham", "nominal", "drop")} | {"n": len(v)} for k, v in per.items()}
    vs_orig = {k: {m: _paired(o, v, m) for m in ("held", "sham", "nominal", "drop")} for k, v in per.items() if k != "original"}
    out = {"rates": rates, "vs_original": vs_orig, "criteria": {}}
    have = [s for s in singles if s in per]
    for c in composed:
        if c not in per:
            continue
        v = vs_orig[c]
        crit = {"C1_target": v["held"], "C2_sham": v["sham"], "C2_nominal": v["nominal"]}
        best = max(have, key=lambda s: rates[s]["held"] or 0) if have else None
        crit["C3_vs_best_single"] = {"best_single": best, **(_paired(per[best], per[c], "held") if best else {})}
        lo = lambda x: x.get("ci95", [None])[0]
        crit["pass"] = {"C1": lo(v["held"]) is not None and lo(v["held"]) > 0,
                        "C2": all(lo(v[m]) is not None and lo(v[m]) > -NI_MARGIN for m in ("sham", "nominal")),
                        "C3": best is not None and lo(crit["C3_vs_best_single"]) is not None
                        and lo(crit["C3_vs_best_single"]) > -NI_MARGIN}
        crit["accept"] = all(crit["pass"].values())
        if len(have) == 2:
            common = sorted(set(o) & set(per[c]) & set(per[have[0]]) & set(per[have[1]]), key=int)
            crit["interaction"] = {m: LB.boot([(per[c][s][m] - o[s][m]) - (per[have[0]][s][m] - o[s][m])
                                               - (per[have[1]][s][m] - o[s][m]) for s in common]) for m in ("held", "drop")}
        out["criteria"][c] = crit
    return out


def merge(files):
    """Conditions of several runs on the same split, arm and backend (one process per condition group). Each run
    repeats the original; the first copy is used and every later one must match it episode for episode."""
    runs = [json.load(open(f)) for f in files]
    key = lambda r: (r["task"], r["held_arm"], r["stage"], r["hold_s"], r["split"], tuple(r["seeds"]), r["backend"])
    if len({key(r) for r in runs}) != 1:
        raise SystemExit("runs differ in task, arm, stage, hold, split, seeds or backend")
    res = {**runs[0], "conditions": {}}
    o = [r["conditions"]["original"]["rows"] for r in runs]
    res["original_reproduced"] = all(x == o[0] for x in o[1:])
    for r in runs:
        for k, v in r["conditions"].items():
            res["conditions"].setdefault(k, v)
    if not res["original_reproduced"]:
        raise SystemExit("the original's episodes differ between runs: not one deterministic backend")
    return res, res["held_arm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "run", "score"])
    ap.add_argument("--orig")
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--weights", type=float, nargs="+")
    ap.add_argument("--cond", nargs="+", default=[], help="run: name=checkpoint_dir, in order")
    ap.add_argument("--task", default="aloha_transfer_cube")
    ap.add_argument("--arm", default="left")
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=1.0)
    ap.add_argument("--trigger", help="run: hold onset other than stage entry (start | grasp:<arm> | release:<arm>)")
    ap.add_argument("--split", default="comp_validation")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--work")
    ap.add_argument("--files", nargs="+", help="score: finished run jsons (parallel processes) to merge")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "build":
        r = build(a.orig, a.sources, a.out, a.weights)
        print(json.dumps({k: r[k] for k in ("edit_id", "edited_sha256", "reload_check")}, default=str))
        return
    if a.what == "score":
        r = score(*merge(a.files))
    else:
        conds = [tuple(c.split("=", 1)) for c in a.cond]
        r = run(a.task, a.arm, a.stage, a.seconds, conds, a.split, a.n,
                a.work or os.path.join(os.path.dirname(os.path.abspath(a.out)), "lab"), a.out, trigger=a.trigger)["summary"]
    tmp = a.out + ".tmp" if a.what == "score" else None
    if tmp:
        json.dump(r, open(tmp, "w"), indent=1, default=float)
        os.replace(tmp, a.out)
    print(json.dumps(r, default=float)[:3000])


if __name__ == "__main__":
    main()
