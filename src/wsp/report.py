"""No-agent ablations and PoC packaging for the carry_pot ACT case (forward-only; no training).

compose_sweep: weak action-head protected contrast + FFN response allocation, summed; selection on discovery only,
validation once for the best discovery configurations. closed: closed-loop evaluation of one configuration.
assemble: paired statistics, before/after videos, timelines, weight-update figures and architecture map for an
edited checkpoint that has already been closed-loop evaluated.
"""
import itertools
import json
import os

import numpy as np

from . import agentic, allocate as AL

TASK = "carry_pot"
FFN = [g for g in AL.GROUPS if g != "model.action_head"]
BLOCKS = {"model.encoder.layers.0.linear2": "encoder L0", "model.encoder.layers.1.linear2": "encoder L1",
          "model.encoder.layers.2.linear2": "encoder L2", "model.encoder.layers.3.linear2": "encoder L3",
          "model.decoder.layers.0.linear1": "decoder FFN", "model.decoder.layers.0.linear2": "decoder FFN",
          "model.action_head": "action head\n(512→16)"}


def _case(ck, log_dir):
    agentic.CRIT[f"{TASK}_act_independent_approach"]["budgets"]["candidate_edits"] = 10 ** 6   # ablation: no agent budget
    return agentic.Case(TASK, ck, log_dir)


def _passes(d):
    o = agentic.CRIT[f"{TASK}_act_independent_approach"]["offline"]
    return (d["approach"]["ratio"] <= o["approach_contrast_ratio_max"] and d["carry"]["ratio"] >= o["carry_contrast_ratio_min"]
            and d["normal_drift_rms"] <= o["normal_drift_rms_max"])


def compose(c, strength, tol, cap, arm="left"):
    h = c.construct_weight_edit("protected_contrast", arm, strength=strength, protect_tol=tol)["edit_id"]
    a = c.allocate_weight_edits(FFN, arm, max_rel_norm=cap)["edit_id"]
    return c.compose_edits([h, a])["edit_id"]


def compose_sweep(ck, out, strengths=(0.15, 0.2, 0.25, 0.3), tols=(0.05, 0.2), caps=(0.05, 0.1)):
    c, rows = _case(ck, os.path.join(agentic.ROOT, "runs", "agent", "combo_sweep")), []
    with open(out, "a") as f:
        for s, tol, cap in itertools.product(strengths, tols, caps):
            eid = compose(c, s, tol, cap)
            d = c.offline(c.edits[eid]["tensors"], c.disc, "left")
            r = {"strength": s, "protect_tol": tol, "cap": cap, "edit_id": eid, "disc": d, "disc_pass": _passes(d)}
            rows.append(r)
            f.write(json.dumps(r) + "\n")
        for r in sorted([r for r in rows if r["disc_pass"]], key=lambda r: r["disc"]["approach"]["ratio"])[:2]:
            f.write(json.dumps({"validation": c.evaluate_candidate(r["edit_id"]), "cfg": r}) + "\n")
    return rows


def closed(ck, out, strength=0.25, tol=0.05, cap=0.1):
    c = _case(ck, os.path.join(agentic.ROOT, "runs", "agent", "noagent_v1"))
    res = c.evaluate_candidate(compose(c, strength, tol, cap), closed_loop=True)
    json.dump(res, open(out, "w"), indent=1, default=str)
    return res


def _inh(x, arm, other, hold=60):
    a, b = x["tests"][f"hold_{arm}_0_{hold}"][f"grasp_{other}"], x["sham"][f"grasp_{other}"]
    return None if a is None or b is None else (a - b) / hold


def paired(orig, edit, seed=0):
    rng, res = np.random.default_rng(seed), {}
    for arm, other in (("left", "right"), ("right", "left")):
        pr = [(s, _inh(orig[s], arm, other), _inh(edit[s], arm, other)) for s in sorted(edit) if s in orig]
        pr = [(s, o, e) for s, o, e in pr if o is not None and e is not None]
        d = np.array([e - o for _, o, e in pr])
        bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
        res[f"hold_{arm}"] = {"n_pairs": len(d), "orig_mean": float(np.mean([o for _, o, _ in pr])),
                              "edited_mean": float(np.mean([e for _, _, e in pr])), "mean_diff": float(d.mean()),
                              "diff_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                              "per_seed": pr}
    return res


def assemble(ck, edit_dir, val_jsonl, out):
    import torch
    from . import duobench as D, plots, policy as P
    os.makedirs(out, exist_ok=True)
    P.deterministic()
    (pol0, pre0, post0), (pol1, pre1, post1) = P.load(ck, "act"), P.load(edit_dir, "act")
    s0, s1 = pol0.state_dict(), pol1.state_dict()
    deltas = {n: (s0[n].double().cpu().numpy(), (s1[n].double() - s0[n].double()).cpu().numpy())
              for n in s0 if s0[n].dtype.is_floating_point and not torch.equal(s0[n], s1[n])}
    plots.weights(deltas, f"{out}/weight_update", "Persistent weight update (edited − original), carry_pot ACT")
    rel = {n: float(np.linalg.norm(d) / np.linalg.norm(w)) for n, (w, d) in deltas.items()}
    rank = {n: int(np.sum(np.linalg.svd(d, compute_uv=False) > 1e-6 * np.linalg.norm(d, 2))) for n, (w, d) in deltas.items()}
    orig = {r["seed"]: r for r in agentic._jsonl(os.path.join(agentic.ROOT, "runs", "p4", "val_orig_*.jsonl"))}
    edit = {r["seed"]: r for r in map(json.loads, open(val_jsonl))}
    pa = paired(orig, edit)
    keys = ("sham", "hold_left_0_60", "hold_right_0_60")
    get = lambda x, k: x[k]["success"] if k == "sham" else x["tests"][k]["success"]
    succ = {k: {"orig": sum(get(orig[s], k) for s in edit if s in orig),
                "edited": sum(get(edit[s], k) for s in edit if s in orig)} for k in keys}
    plots.bars({f"{a} held: {w}": [x[i] for x in pa[f"hold_{a}"]["per_seed"]] for a in ("left", "right")
                for w, i in (("original", 1), ("edited", 2))}, f"{out}/closed_loop_inheritance",
               "Other-arm grasp-delay inheritance, 2 s hold, validation seeds (paired)", "inherited fraction of the hold")
    env, vids = D.make_env(TASK), [s for s, _, _ in pa["hold_left"]["per_seed"]][:2]   # fixed rule: first two pairs
    for s in vids:
        recs = {name: D.rollout(p, a, b, TASK, s, hold=("left", 0, 60), env=env,
                                video=f"{out}/s{s}_left60_{'original' if name == 'held' else 'edited'}.mp4")
                for name, (p, a, b) in {"held": (pol0, pre0, post0), "edited": (pol1, pre1, post1)}.items()}
        plots.timeline(recs, f"{out}/timeline_s{s}", f"seed {s}: left arm held 2 s; original vs edited",
                       hold=(0, 60, "left"), labels={"held": "original", "edited": "edited"})
    c = agentic.Case(TASK, ck, os.path.join(agentic.ROOT, "runs", "agent", "poc_assemble"))
    med = {}
    for layer, blk in BLOCKS.items():
        if layer.endswith("linear1"):
            continue
        f = c.patch_activation(layer, "left").get("fraction_of_contrast_mediated")
        med[blk] = f.get("approach") if isinstance(f, dict) else f
    edited = {}
    for n, v in rel.items():
        blk = next((b for l, b in BLOCKS.items() if n.startswith(l)), None)
        if blk:
            edited[blk] = max(edited.get(blk, 0.0), v)
    plots.arch_map(f"{out}/architecture_map", "ACT information flow; green = edited (max rel. norm); 'mediates' = share "
                   "of the approach contrast carried by that block (activation patching, left lagging)", edited,
                   {k: v for k, v in med.items() if v is not None})
    man = {"case": "carry_pot ACT: suppress approach-phase inter-arm delay inheritance, preserve carry coupling",
           "checkpoint": os.path.basename(ck), "edit_record": json.load(open(f"{edit_dir}/edit_record.json")),
           "rel_fro_norm": rel, "numerical_rank": rank,
           "changed_scalars": {n: int(np.count_nonzero(d)) for n, (w, d) in deltas.items()},
           "closed_loop_paired": pa, "success_counts_validation": succ,
           "video_seeds_rule": "first two validation seeds with a valid left-hold pair", "video_seeds": vids,
           "mediation_approach": med}
    json.dump(man, open(f"{out}/manifest.json", "w"), indent=1, default=str)
    return man


def test_rollouts(ck, edit_dir, seeds, out, hold=60):
    """Sealed test split, run once for an accepted edit: original and edited policy, nominal and 2 s one-arm holds
    from t = 0, same seeds. One jsonl row per (seed, policy)."""
    from . import duobench as D, policy as P
    P.deterministic()
    pols = {"original": P.load(ck, "act"), "edited": P.load(edit_dir, "act")}
    env = D.make_env(TASK)
    with open(out, "a") as f:
        for s in seeds:
            for name, (p, a, b) in pols.items():
                r = {"seed": s, "policy": name, "sham": D.summary(D.rollout(p, a, b, TASK, s, env=env)), "tests": {}}
                for arm in D.ARMS:
                    r["tests"][f"hold_{arm}_0_{hold}"] = D.summary(D.rollout(p, a, b, TASK, s, hold=(arm, 0, hold), env=env))
                f.write(json.dumps(r, default=str) + "\n")
                f.flush()


def test_summary(pattern):
    rows = agentic._jsonl(pattern)
    by = {n: {r["seed"]: r for r in rows if r["policy"] == n} for n in ("original", "edited")}
    seeds = sorted(set(by["original"]) & set(by["edited"]))
    pa = paired({s: by["original"][s] for s in seeds}, {s: by["edited"][s] for s in seeds})
    get = lambda x, k: x["sham"]["success"] if k == "sham" else x["tests"][k]["success"]
    succ = {k: {n: sum(get(by[n][s], k) for s in seeds) for n in by} for k in ("sham", "hold_left_0_60", "hold_right_0_60")}
    return {"n_seeds": len(seeds), "paired": {k: {kk: vv for kk, vv in v.items() if kk != "per_seed"} for k, v in pa.items()},
            "success": succ}


def bidir_sweep(ck, out, strengths=(0.15, 0.2, 0.25, 0.3), caps=(0.05, 0.1), tol=0.05):
    """Bidirectional composition (head + FFN for both lagging arms), so suppression in one direction cannot be
    paid for by the other. Selection on discovery with both arms passing; validation once for the best config;
    the selected config is closed-loop evaluated on validation seeds."""
    c, rows = _case(ck, os.path.join(agentic.ROOT, "runs", "agent", "bidir")), []
    with open(out, "a") as f:
        for s, cap in itertools.product(strengths, caps):
            eid = c.compose_edits([compose(c, s, tol, cap, "left"), compose(c, s, tol, cap, "right")])["edit_id"]
            d = {a: c.offline(c.edits[eid]["tensors"], c.disc, a) for a in ("left", "right")}
            r = {"strength": s, "cap": cap, "edit_id": eid, "disc": d, "disc_pass": all(_passes(v) for v in d.values())}
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
        ok = sorted([r for r in rows if r["disc_pass"]],
                    key=lambda r: max(v["approach"]["ratio"] for v in r["disc"].values()))
        if ok:
            v = c.evaluate_candidate(ok[0]["edit_id"], closed_loop=False)
            f.write(json.dumps({"validation": v, "cfg": ok[0]}, default=str) + "\n")
            f.flush()
            if v["offline_accept"]:
                f.write(json.dumps({"closed_loop": c.closed_loop(ok[0]["edit_id"])}, default=str) + "\n")
    return rows


def token_localization(ck, out_dir):
    """Which encoder positions carry the coupling into the decoder: patch one token group (state, head, left wrist,
    right wrist camera) of each encoder layer's output from the counterfactual into the base run (discovery pairs)."""
    from . import plots
    os.makedirs(out_dir, exist_ok=True)
    c = agentic.Case(TASK, ck, os.path.join(agentic.ROOT, "runs", "agent", "tokloc"))
    sites = [f"model.encoder.layers.{i}" for i in range(4)]
    groups = [g for g in AL.TOKEN_GROUPS if g != "latent"]
    res = {}
    for arm in ("left", "right"):
        res[arm] = {s: {g: AL.patch_layer(c.pol, c.disc[1], c.disc[0], arm, s, tokens=g) for g in groups} for s in sites}
        for ph in ("approach", "carry"):
            M = [[res[arm][s][g][ph] for g in groups] for s in sites]
            plots.heat(M, [s.replace("model.encoder.layers.", "encoder L") + " output" for s in sites], groups,
                       f"{out_dir}/tokens_{arm}_lagging_{ph}",
                       f"Share of the {ph} contrast carried by one token group ({arm} arm lagging; discovery pairs)")
    json.dump(res, open(f"{out_dir}/token_localization.json", "w"), indent=1)
    return res
