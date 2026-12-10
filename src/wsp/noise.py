"""Closed-loop noise floor: replicate the G1 closed-loop statistic with the UNEDITED policy.

DuoBench (rcs) rollouts are not bit-reproducible (tiny rendering/GPU differences grow chaotically through contact),
so a single rollout per seed is a stochastic sample. This runs R replicates of the lab's closed-loop protocol
(nominal rollout, then a hold of `arm` at the trigger; inheritance = the other arm's next-event delay / hold) on the
same seeds and reports how much the paired-median statistic and nominal success vary between replicates.

    python -m wsp.noise --task spring_door --arm left --trigger stage:1 --reps 3 --seeds 300 316 --out <jsonl>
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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--trigger", default="start")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs=2, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.task, a.arm, a.trigger, a.reps, a.seeds, a.out)
    print(json.dumps(summary(a.out), indent=1))
