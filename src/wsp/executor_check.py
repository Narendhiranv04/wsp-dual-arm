"""Hold-executor validation and admission holds (diagnostic rollouts of a pretrained policy; no edits, no training).

For each seed: the nominal run, then for each hold spec (arm, trigger, seconds)
  fixed   - fixed-clock executor (G1/G2): the chunk index keeps running during the hold;
  replan  - replan-on-release (G2.1): the policy is re-queried when the hold ends, that chunk runs from its first step;
  matched - the matched sham of `replan`: same seed, no hold, one extra query at the replanned run's release step.
Recorded per run: success, max stage, stage entry steps, hold start, release step and the largest one-step change of
the held arm's executed command after the hold starts, and its change exactly at the release step (the release
discontinuity; the matched sham's change at the same step is the reference). Validation checks per seed:
  identity - rollout(replan_on_release=True) without a hold executes bit-identical commands to the default rollout;
  physics  - simulator options and actuator gains/bias are identical before and after all runs (ALOHA/MuJoCo; null
             where the simulator does not expose them, e.g. DuoBench).
"""
import argparse
import json
import os

import numpy as np


def _plat(name):
    from . import aloha, duobench
    return {"aloha": aloha, "duobench": duobench}[name]


def _physics(env):
    u = getattr(env, "unwrapped", env)
    ph = getattr(getattr(u, "_env", None), "physics", None)
    if ph is None:
        return None
    m = ph.model
    return {"timestep": float(m.opt.timestep), "impratio": float(m.opt.impratio),
            "gainprm": np.asarray(m.actuator_gainprm).round(10).tolist(),
            "biasprm": np.asarray(m.actuator_biasprm).round(10).tolist()}


def _cols(arm, lay):
    js, gi = lay[arm]
    return list(range(js.start, js.stop)) + [gi]


def _jump(rec, arm, lay):
    ex, start = np.asarray(rec["exec"]), rec.get("hold_start")
    if start is None or len(ex) < start + 2:
        return None
    return round(float(np.abs(np.diff(ex[start:, _cols(arm, lay)], axis=0)).max()), 4)


def _step_change(rec, arm, lay, t):
    """Largest change of `arm`'s executed command between steps t-1 and t (the release step)."""
    ex = np.asarray(rec["exec"])
    if t is None or not 1 <= t < len(ex):
        return None
    return round(float(np.abs(ex[t, _cols(arm, lay)] - ex[t - 1, _cols(arm, lay)]).max()), 4)


def _lay(D, rec):
    return D.LAYOUT if hasattr(D, "LAYOUT") else {a: (slice(*v[:2]), v[2]) for a, v in rec["layout"].items()}


def _summ(D, rec, arm=None, t_release=None):
    gt = rec["gt"]
    st = [g["stage"] for g in gt]
    out = {"success": bool(rec["success"]), "max_stage": int(max(st)),
           "stage_entry": {k: next((t for t, s in enumerate(st) if s >= k), None) for k in range(1, max(st) + 1)},
           "steps": len(rec["exec"]), "hold_start": rec.get("hold_start"), "replanned_at": rec.get("replanned_at")}
    if arm is not None:
        out["release_jump"] = _jump(rec, arm, _lay(D, rec))
        out["release_step_change"] = _step_change(rec, arm, _lay(D, rec), t_release)
    return out


def run(platform, task, kind, checkpoint, seeds, holds, out, horizon=None):
    from . import policy as P
    D = _plat(platform)
    pol, pre, post = P.load(checkpoint, kind)
    env = D.make_env(task)
    hor = horizon or getattr(D, "HORIZON", 30)
    hz = getattr(D, "HZ", 30)
    env.reset(seed=seeds[0])
    phys0 = _physics(env)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        for s in range(*seeds):
            kw = dict(env=env, horizon=hor)
            nom = D.rollout(pol, pre, post, task, s, **kw)
            ident = D.rollout(pol, pre, post, task, s, replan_on_release=True, **kw)
            row = {"seed": s, "nominal": _summ(D, nom),
                   "identity_ok": bool(np.array_equal(np.asarray(nom["exec"]), np.asarray(ident["exec"])))}
            for arm, trig, sec in holds:
                t0 = int(trig) if str(trig).isdigit() else trig
                h = (arm, t0, int(round(float(sec) * hz)))
                fx = D.rollout(pol, pre, post, task, s, hold=h, **kw)
                rp = D.rollout(pol, pre, post, task, s, hold=h, replan_on_release=True, **kw)
                ms = D.rollout(pol, pre, post, task, s, replan_at=rp["replanned_at"], **kw) \
                    if rp.get("replanned_at") is not None else None
                tf = fx["hold_start"] + h[2] if fx.get("hold_start") is not None else None
                tr = rp.get("replanned_at")
                row[f"{arm}_{trig}_{sec}"] = {"fixed": _summ(D, fx, arm, tf), "replan": _summ(D, rp, arm, tr),
                                              "matched": _summ(D, ms, arm, tr) if ms is not None else None,
                                              "nominal_at_release": _step_change(nom, arm, _lay(D, nom), tr)}
            f.write(json.dumps(row, default=str) + "\n")
            f.flush()
            print(json.dumps({"seed": s, "nominal": row["nominal"]["success"], "identity_ok": row["identity_ok"],
                              **{k: {c: (v[c] or {}).get("success") for c in ("fixed", "replan", "matched")}
                                 for k, v in row.items() if isinstance(v, dict) and "fixed" in v}}), flush=True)
        env.reset(seed=seeds[0])
        f.write(json.dumps({"physics_unchanged": phys0 == _physics(env), "physics": None if phys0 is None else
                            {k: phys0[k] for k in ("timestep", "impratio")}, "executed_chunk_steps": hor,
                            "control_hz": hz}) + "\n")
    env.close()


def summary(path):
    rows = [json.loads(x) for x in open(path)]
    tail = rows[-1] if "physics_unchanged" in rows[-1] else {}
    rows = [r for r in rows if "seed" in r]
    out = {"n": len(rows), "nominal_success": sum(r["nominal"]["success"] for r in rows),
           "identity_ok": all(r["identity_ok"] for r in rows), **tail}
    for k in [k for k in rows[0] if isinstance(rows[0][k], dict) and "fixed" in rows[0][k]]:
        ok = [r for r in rows if r["nominal"]["success"]]
        c = {}
        for cond in ("fixed", "replan", "matched"):
            v = [r[k][cond] for r in ok if r[k][cond] is not None]
            c[cond] = {"success": sum(x["success"] for x in v), "n": len(v)}
            for m in ("release_jump", "release_step_change"):
                j = [x.get(m) for x in v if x.get(m) is not None]
                if j:
                    c[cond][m + "_median"] = round(float(np.median(j)), 3)
        out[k + " (nominal successes)"] = c
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--platform", choices=["aloha", "duobench"], required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--kind", default="act")
    ap.add_argument("--checkpoint")
    ap.add_argument("--seeds", nargs=2, type=int, help="half-open range [start, stop)")
    ap.add_argument("--hold", nargs=3, action="append", default=[], metavar=("ARM", "TRIGGER", "SECONDS"),
                    help="e.g. right stage:2 1")
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", action="store_true", help="summarise an existing --out file")
    a = ap.parse_args()
    if a.summary:
        print(json.dumps(summary(a.out), indent=1))
    else:
        run(a.platform, a.task, a.kind, a.checkpoint, a.seeds, [tuple(h) for h in a.hold], a.out, a.horizon)
