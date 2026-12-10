"""Closed-loop evaluation of a registered edit (protocols G1-G2): save and independently reload the edited copy,
verify that only the edited tensors differ, run paired original/edited rollouts (nominal and one-arm holds at the
target phase entry), and score them against the locked criteria. Functions take the Lab as `self`."""
import json
import os

import numpy as np

from . import pi05 as PI
from .lab import OTHER, ROOT, TASKS, _r


def closed_loop(self, edit_id, n=16, hold=None, split="validation"):
    """Save the edited copy, reload it independently, run paired development-validation rollouts (nominal and a
    hold of each arm at the target phase entry) for original and edited policies. G1.2: per-seed outcomes are
    averaged over replicates on non-reproducible platforms; the paired-median effect needs a CI excluding 0."""
    from . import policy as P
    T, e = self.target, self.edits[edit_id]
    D, hz, hor = self._plat(T["task"]), self._hz(T["task"]), self._horizon(T["task"])
    hold = hold if hold is not None else 2 * hz
    c = T["criteria"]["closed_loop"]
    reps = int((c.get("replicates") or {}).get(TASKS[T["task"]]["platform"], 1))
    ck = os.path.join(ROOT, "models", TASKS[T["task"]]["policies"][self.kind])
    big = self.kind == "pi05"                       # pi0.5: edited copy built on CPU, one GPU original (memory)
    pol = P.load(ck, self.kind, device="cpu" if big else "cuda")[0]
    for nme, d in e["tensors"].items():
        P.write_tensor(pol, nme, d)
    out_dir = os.path.join(ROOT, "models", "edited", f"g1_{T['task']}_{os.path.basename(self.log_dir)}_{edit_id}")
    rec = P.save_edited(pol, ck, out_dir, {"edit_id": edit_id, "target": T, "operator": e["operator"],
                                           "where": e["where"], "params": e["params"], "tensors": list(e["tensors"])})
    del pol
    pols = {"original": self._policy(T["task"]) if big else P.load(ck, self.kind),   # pi0.5: verified fresh reload
            "edited": PI.load_shared(out_dir, self._policy(T["task"])[0])[:3] if big else P.load(out_dir, self.kind)}
    trig = "start" if min(T["phases"]) == 0 else f"stage:{min(T['phases'])}"
    env = self._envr(T["task"])
    inv = invariance(self, ck, out_dir, pols, e, env, hor, hold)
    rows = cl_rows(self, D, pols, T, self._seeds(split, n), reps, hold, hor, trig, env)
    res = score(self, rows, T, c, reps)
    ext = c.get("extend_seeds_to")
    if ext and not res["accept"] and not res["effect_resolved"] and res["relative_effect"] is not None \
            and res["relative_effect"] >= res["threshold"] and n < ext:   # G1.3: resolve, never re-roll
        rows += cl_rows(self, D, pols, T, self._seeds(split, ext)[n:], reps, hold, hor, trig, env)
        res = {**score(self, rows, T, c, reps), "extended_from_seeds": n}
    with open(os.path.join(self.log_dir, f"closed_loop_{edit_id}{'' if split == 'validation' else '_' + split}.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    res["accept"] = bool(res["accept"] and inv["ok"])
    return {"split": split, "edited_checkpoint_sha256": rec["edited_sha256"], "invariance": inv, **res}

def invariance(self, ck, out_dir, pols, e, env, hor, hold):
    """Original and edited runs differ only in the edited weights: parameters outside the edit, buffers
    (normalisation statistics), every non-weight checkpoint file, executor settings and physics options."""
    from . import policy as P
    (po, _, _), (pe, _, _) = pols["original"], pols["edited"]
    changed = P.changed_params(po, pe)
    bo, be = dict(po.named_buffers()), dict(pe.named_buffers())
    bufs = [n for n in bo if n not in be or not bool((bo[n] == be[n]).all())]
    files = [f for f in os.listdir(ck) if f != "model.safetensors" and os.path.isfile(os.path.join(ck, f))
             and P.sha256(os.path.join(ck, f)) != P.sha256(os.path.join(out_dir, f))]
    u = getattr(env, "unwrapped", env)
    phys = getattr(getattr(u, "_env", None), "physics", None)
    opt = {k: float(getattr(phys.model.opt, k)) for k in ("timestep", "impratio")} if phys is not None else None
    out = {"changed_tensors": changed, "outside_edit": sorted(set(changed) - set(e["tensors"])),
           "buffers_differing": bufs, "config_files_differing": files, "physics_opt": opt,
           "executor": {"control_hz": self._hz(self.target["task"]), "executed_chunk_steps": hor, "hold_steps": hold,
                        "hold_release": getattr(self, "executor", "fixed_clock"),
                        "temporal_aggregation": "none (stateless predict_action_chunk per query)",
                        "same_env_object_for_both": True}}
    out["ok"] = not (out["outside_edit"] or bufs or files)
    return out

def cl_rows(self, D, pols, T, seeds, reps, hold, hor, trig, env):
    rows = []
    for s in seeds:
        r = {"seed": s}
        for name, (p, a, b) in pols.items():
            succ, inh, hs, ms = [], {arm: [] for arm in OTHER}, {arm: [] for arm in OTHER}, {arm: [] for arm in OTHER}
            tsucc = []
            for _ in range(reps):
                sham = D.rollout(p, a, b, T["task"], s, env=env, horizon=hor)
                t0 = self._t0(sham, trig)
                succ.append(bool(sham["success"]))
                tsucc += [next(i for i, g in enumerate(sham["gt"]) if g["success"])] if sham["success"] else []
                for arm in OTHER:
                    if t0 is None:
                        continue
                    held, msham = self._held(D, (p, a, b), T["task"], s, (arm, t0, hold), env, hor, sham)
                    hs[arm].append(bool(held["success"]))
                    ms[arm].append(bool(msham["success"]))
                    es, eh = self._events(msham), self._events(held)
                    nx = lambda ev: next(((t, k) for t, k in ev[OTHER[arm]] if t >= t0), (None, None))
                    (ts, ks), (th, kh) = nx(es), nx(eh)
                    if ts is not None and th is not None and ks == kh:
                        inh[arm].append((th - ts) / hold)
            r[f"{name}_success"] = float(np.mean(succ))
            r[f"{name}_t_success"] = float(np.mean(tsucc)) if tsucc else None
            for arm in OTHER:
                r[f"{name}_{arm}"] = float(np.mean(inh[arm])) if inh[arm] else None
                r[f"{name}_{arm}_held_success"] = float(np.mean(hs[arm])) if hs[arm] else None
                r[f"{name}_{arm}_matched_sham_success"] = float(np.mean(ms[arm])) if ms[arm] else None
        rows.append(r)
    return rows

def score(self, rows, T, c, reps):
    pair = lambda arm: [(x[f"original_{arm}"], x[f"edited_{arm}"]) for x in rows
                        if x[f"original_{arm}"] is not None and x[f"edited_{arm}"] is not None]
    tgt, unt = pair(T["arm"]), pair(OTHER[T["arm"]])
    if T["objective"] == "suppress":                          # inheritance must fall (paired median, relative)
        mo = float(np.median([o for o, _ in tgt])) if tgt else np.nan
        d, stat = np.array([o - e2 for o, e2 in tgt]), np.median
        md = float(np.median(d)) if len(d) else np.nan
        effect, need = md / max(abs(mo), 1e-9), c["effect_min_relative"]
    else:                                                     # success with the delayed arm held must rise
        k = f"{T['arm']}_held_success"
        hp = [(x[f"original_{k}"], x[f"edited_{k}"]) for x in rows if x[f"original_{k}"] is not None and x[f"edited_{k}"] is not None]
        mo = float(np.mean([o for o, _ in hp])) if hp else np.nan
        d, stat = np.array([e2 - o for o, e2 in hp]), np.mean
        md = float(np.mean(d)) if len(d) else np.nan
        effect, need = md, c.get("held_success_gain_min", c["effect_min_relative"])
    floors = c.get("min_effect_by_platform")
    if floors:                                                # G2: improvement above the platform noise floor
        need = floors.get(TASKS[T["task"]]["platform"], need)
    rng = np.random.default_rng(0)
    boots = [stat(rng.choice(d, len(d))) for _ in range(2000)] if len(d) else [np.nan]
    lo, hi = np.quantile(boots, [(1 - c.get("ci_level", 0.95)) / 2, 1 - (1 - c.get("ci_level", 0.95)) / 2])
    unt_change = float(np.median([e2 - o for o, e2 in unt])) if unt else 0.0
    drop = (sum(x["original_success"] for x in rows) - sum(x["edited_success"] for x in rows)) / max(len(rows), 1)
    resolved = bool(lo > 0) if "ci_level" in c else True
    ts = [x["edited_t_success"] / x["original_t_success"] for x in rows
          if x.get("original_t_success") and x.get("edited_t_success") is not None]
    slow = float(np.median(ts)) if ts else None          # G1.3: event-dependent response, not generic slowing
    slow_ok = "nominal_slowdown_max" not in c or slow is None or slow <= 1 + c["nominal_slowdown_max"]
    accept = bool(effect >= need and resolved and slow_ok
                  and (T["objective"] != "suppress" or unt_change <= c["untargeted_increase_max"])
                  and drop <= c["nominal_success_drop_max"])
    return {"n_seeds": len(rows), "replicates": reps, "threshold": need, "nominal_time_ratio_median": _r(slow),
            "slowdown_ok": bool(slow_ok),
            "statistic": "inheritance paired median (relative)" if T["objective"] == "suppress" else
                         "held-condition success, paired mean gain (absolute)",
            "n_pairs_target": len(d), "original_level": _r(mo), "paired_change_desired_direction": _r(md),
            "ci95": [_r(lo), _r(hi)], "inheritance_pairs_target": len(tgt),
            "relative_effect": _r(effect), "effect_resolved": resolved, "untargeted_median_paired_change": _r(unt_change),
            "nominal_success_original": _r(sum(x["original_success"] for x in rows)),
            "nominal_success_edited": _r(sum(x["edited_success"] for x in rows)), "accept": accept}
