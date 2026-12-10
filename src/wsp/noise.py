"""Closed-loop noise floor: replicate the G1 closed-loop statistic with the UNEDITED policy.

DuoBench (rcs) rollouts are not bit-reproducible (tiny rendering/GPU differences grow chaotically through contact),
so a single rollout per seed is a stochastic sample. This runs R replicates of the lab's closed-loop protocol
(nominal rollout, then a hold of `arm` at the trigger; inheritance = the other arm's next-event delay / hold) on the
same seeds and reports how much the paired-median statistic and nominal success vary between replicates.

    python -m wsp.noise --task spring_door --arm left --trigger stage:1 --reps 3 --seeds 300 316 --out <jsonl>
    python -m wsp.noise --placebo <session> --runs 2 --diagnose E04_memit --out <json>

placebo: protocol validation. The full deterministic closed-loop evaluation (current acceptance.yml) of an all-zero
edit (original vs a saved, reloaded identical copy) on the session's locked target, `runs` times; any acceptance is
a protocol false positive, and the spread of the paired statistic is its null distribution. --diagnose re-runs named
earlier candidates under the current protocol as labelled diagnostics (never re-scores their recorded verdicts).
"""
import argparse
import json
import os

import numpy as np


def run(task, arm, trigger, reps, seeds, out, hold_s=2.0):
    from . import lab as LB, policy as P
    L = LB.Lab(os.path.dirname(out) or ".")
    D, hz = L._plat(task), L._hz(task)
    pol, pre, post = P.load(os.path.join(LB.ROOT, "models", LB.TASKS[task]["policies"]["act"]), "act")
    env, hold, other = L._envr(task), int(hold_s * hz), LB.OTHER[arm]
    with open(out, "a") as f:
        for r in range(reps):
            for s in range(*seeds):
                sham = D.rollout(pol, pre, post, task, s, env=env, horizon=L._horizon(task))
                t0, inh = L._t0(sham, trigger), None
                if t0 is not None:
                    held = D.rollout(pol, pre, post, task, s, hold=(arm, t0, hold), env=env, horizon=L._horizon(task))
                    es, eh = L._events(sham), L._events(held)
                    nx = lambda ev: next(((t, k) for t, k in ev[other] if t >= t0), (None, None))
                    (ts, ks), (th, kh) = nx(es), nx(eh)
                    inh = (th - ts) / hold if ts is not None and th is not None and ks == kh else None
                f.write(json.dumps({"rep": r, "seed": s, "success": bool(sham["success"]), "t0": t0, "inheritance": inh}) + "\n")
                f.flush()


def summary(path):
    rows = [json.loads(l) for l in open(path)]
    reps = sorted({r["rep"] for r in rows})
    med = lambda v: float(np.median(v)) if v else None
    per = {r: {"median_inheritance": med([x["inheritance"] for x in rows if x["rep"] == r and x["inheritance"] is not None]),
               "n_pairs": sum(x["rep"] == r and x["inheritance"] is not None for x in rows),
               "success": sum(x["success"] for x in rows if x["rep"] == r)} for r in reps}
    seeds = sorted({x["seed"] for x in rows})
    flips = sum(len({x["success"] for x in rows if x["seed"] == s}) > 1 for s in seeds)
    return {"replicates": per, "seeds": len(seeds), "seeds_with_success_flip": flips}


def placebo(session, runs, out, diagnose=()):
    from . import lab as LB
    L = LB.Lab(os.path.join(session, "_placebo"))
    res = L.resume(session)
    if "error" in res:
        raise RuntimeError(res)
    ref = next(iter(L.edits.values()))["tensors"]
    rows = {"target": {k: L.target[k] for k in ("task", "phases", "category", "objective", "arm")}, "placebo": [],
            "diagnostic": {}}
    for i in range(runs):
        eid = f"PLACEBO{i}"
        L.edits[eid] = {"tensors": {n: np.zeros_like(v) for n, v in ref.items()}, "operator": "none", "where": "none",
                        "params": {}}
        rows["placebo"].append(L._closed_loop(eid))
        print(json.dumps(rows["placebo"][-1], default=str), flush=True)
    for eid in diagnose:
        rows["diagnostic"][eid] = L._closed_loop(eid)
        print(eid, json.dumps(rows["diagnostic"][eid], default=str), flush=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1, default=str)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--placebo", help="session dir: validate the closed-loop protocol with zero edits")
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--diagnose", nargs="*", default=[])
    p.add_argument("--task")
    p.add_argument("--arm")
    p.add_argument("--trigger", default="start")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs=2)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.placebo:
        placebo(a.placebo, a.runs, a.out, a.diagnose)
        raise SystemExit
    run(a.task, a.arm, a.trigger, a.reps, a.seeds, a.out)
    print(json.dumps(summary(a.out), indent=1))
