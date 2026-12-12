"""Single entrypoint. P0b: `python -m wsp.cli toy` prints the synthetic compiler report."""
import argparse
import json

import numpy as np

from wsp import toy
from wsp.edit import cast_check, contrast_edit


def _rep(name, r):
    print(f"[{name}] protected rank {r.protected_rank}, editable rank {r.editable_rank}, "
          f"editable sv {np.round(r.editable_sv, 6).tolist()}")
    print(f"  target residual {r.target_residual_before:.3e} -> {r.target_residual:.3e}, "
          f"protected residual {r.protected_residual:.3e}, ||dW||/||W|| {r.rel_norm:.4f}, "
          f"changed params {r.n_changed}, status {r.status}")
    for n in r.notes:
        print("  note:", n)


def _summ(name, W):
    s = toy.summarize(W)
    print(f"  {name:14s} per unit delay: indep vR<-Lhold {s['ind_vR_per_Lhold']:+.4f}, vL<-Rhold "
          f"{s['ind_vL_per_Rhold']:+.4f} | handover vR<-Lhold {s['hand_vR_per_Lhold']:+.4f}, vL<-Rhold "
          f"{s['hand_vL_per_Rhold']:+.4f} | relL change if receiver held "
          f"{s['release_change_if_receiver_held']:+.4f} | local max |resp| {s['local_max_response_to_Rhold']:.1e}")
    print(f"  {'':14s} local [vL,vR,relL] {np.round(s['local_actions'], 4).tolist()} | indep normal "
          f"{np.round(s['ind_normal_actions'], 4).tolist()}")


def run_toy():
    print("== 03_METHOD worked example (one output row) ==")
    W = np.array([[0.5, 0.5, 0.0]])
    hn, hd = np.array([1.0, 1, 0]), np.array([1.0, 0, 1])
    r = contrast_edit(W, (hd - hn)[:, None], np.zeros((1, 1)), Hp=hn[:, None])
    _rep("method-doc toy", r)
    print("  dW", np.round(r.dW, 6).tolist(), "| normal", (W + r.dW) @ hn, "delayed", (W + r.dW) @ hd)

    print("\n== Synthetic dual-arm policy (SYNTHETIC; units", toy.UNITS, ") ==")
    Hc, C, Hp = toy.build_problem()
    edits = {"protected": contrast_edit(toy.W0, Hc, C, Hp),
             "unconstrained": contrast_edit(toy.W0, Hc, C),
             "ridge 1e-2": contrast_edit(toy.W0, Hc, C, Hp, ridge=1e-2),
             "ridge 1e-1": contrast_edit(toy.W0, Hc, C, Hp, ridge=1e-1)}
    xs, tgt, cur = toy.single_state_problem()
    edits["single-state"] = contrast_edit(toy.W0, xs, tgt)
    edits["single+protect"] = contrast_edit(toy.W0, xs, tgt, Hp)
    _summ("baseline", toy.W0)
    for k, r in edits.items():
        _rep(k, r)
        print(f"  ||dW H_p|| on the shared protected set: {np.linalg.norm(r.dW @ Hp):.3e}")
        _summ(k, toy.W0 + r.dW)
    print("  protected dW (rows vL,vR,relL x units):\n", np.round(edits["protected"].dW, 6))
    print("  single-state target: vL(held) ", round(cur[0], 4), "->", round(tgt[0, 0], 4))

    print("\n== Infeasible: the contrast's own states are also protected ==")
    Hc2, C2, Hp2 = toy.build_problem(protect_target=True)
    _rep("full overlap", contrast_edit(toy.W0, Hc2, C2, Hp2))
    g = np.random.default_rng(1)
    Hc3 = g.standard_normal((12, 3))
    _rep("overlap, protected rank < d", contrast_edit(g.standard_normal((4, 12)), Hc3, g.standard_normal((4, 3)),
                                                      np.hstack([Hc3 @ g.standard_normal((3, 3)), g.standard_normal((12, 4))])))

    print("\n== Precision (weights stored in low precision; activations float64) ==")
    rng = np.random.default_rng(0)
    Wr, Hpr = rng.standard_normal((6, 32)), rng.standard_normal((32, 20))
    Hcr, Cr = rng.standard_normal((32, 4)), rng.standard_normal((6, 4))
    rr = contrast_edit(Wr, Hcr, Cr, Hpr)
    _rep("random dense 6x32", rr)
    for name, W0, r, H in (("toy policy", toy.W0, edits["protected"], Hp), ("random dense", Wr, rr, Hpr)):
        for dt in ("float32", "float16", "bfloat16"):
            d, b, n, ok = cast_check(W0, r.dW, H, dt)
            print(f"  {name:12s} {dt:8s} max protected drift {d:.3e} (bound {b:.3e}, within {ok}); "
                  f"stored params changed {n}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="wsp")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("toy", help="synthetic contrast-edit demonstration (no robot, no data)")
    rt = sub.add_parser("robotwin", help="P1a RoboTwin probe; run from the RoboTwin checkout")
    rt.add_argument("--task", required=True)
    rt.add_argument("--config", required=True)
    rt.add_argument("--seeds", type=int, nargs="+", required=True)
    rt.add_argument("--out", required=True)
    rt.add_argument("--delays-s", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    rt.add_argument("--video-seed", type=int, default=None)
    du = sub.add_parser("duo", help="DuoBench pretrained-policy baseline and one-arm hold probes")
    du.add_argument("mode", choices=["baseline", "sham", "approach", "stage", "necessity"])
    du.add_argument("--task", required=True)
    du.add_argument("--kind", default="act", choices=["act", "pi05"])
    du.add_argument("--checkpoint", help="local pretrained checkpoint directory (not needed for necessity)")
    du.add_argument("--t0", type=int, default=0, help="necessity: step at which the shifted arm is frozen")
    du.add_argument("--seeds", type=int, nargs=2, required=True, help="range [start, stop) from configs/splits.yml")
    du.add_argument("--out", required=True)
    du.add_argument("--horizon", type=int, default=30)
    du.add_argument("--max-steps", type=int, default=1200)
    du.add_argument("--delays", type=int, nargs="+", default=[30, 60], help="hold lengths in 30 Hz steps")
    du.add_argument("--capture", default="model.action_head")
    ag = sub.add_parser("agent", help="agent-driven WSP case (analyst, investigator, programmer, evaluator)")
    ag.add_argument("--backend", choices=["groq", "llamacpp", "qwen14", "gptoss"], required=True)
    ag.add_argument("--task", required=True)
    ag.add_argument("--checkpoint", required=True)
    ag.add_argument("--out", required=True)
    ag.add_argument("--port", type=int, default=8080)
    ag.add_argument("--prior", help="glob of earlier session logs for the lab notebook (protocol v5)")
    al = sub.add_parser("aloha", help="Gym-ALOHA pretrained ACT: baseline and paired one-arm hold probes")
    al.add_argument("--task", required=True, choices=["transfer_cube", "insertion"])
    al.add_argument("--checkpoint", required=True)
    al.add_argument("--seeds", type=int, nargs=2, required=True)
    al.add_argument("--out", required=True)
    al.add_argument("--horizon", type=int, default=100)
    al.add_argument("--hold", nargs=3, action="append", default=[], metavar=("ARM", "TRIGGER", "SECONDS"),
                    help="e.g. --hold left stage:2 1.0 (repeatable)")
    g1 = sub.add_parser("g1", help="generic agentic WSP session (protocol G1): agents choose task, phase, sites, operators")
    g1.add_argument("--backend", choices=["groq", "llamacpp", "qwen14", "gptoss"], required=True)
    g1.add_argument("--out", required=True)
    g1.add_argument("--port", type=int, default=8091)
    g1.add_argument("--rounds", type=int, help="refinement rounds (default: acceptance.yml budget)")
    g1.add_argument("--resume", help="previous session dir: inherit its locked target and candidates")
    g1.add_argument("--localization", default="patch", choices=["patch", "map", "nopatch"],
                    help="harness v7: patch (v6 tools) | map (+ generic localisation map, given to the programmer by "
                         "default) | nopatch (comparison arm without patch-share information)")
    g1.add_argument("--protocol", default="G1", help="acceptance protocol (configs/acceptance.yml): G1 | G2 | G2.1 (G2 + replan-on-release hold executor) | G3 (G2.1 + admitted targets only, per-scene signed absolute screen) | G3.1 (G3 + stage-onset counterfactual pairs)")
    rp = sub.add_parser("report", help="no-agent ablations and PoC packaging (carry_pot ACT)")
    rp.add_argument("what", choices=["compose-sweep", "bidir", "closed", "assemble", "test", "tokens"])
    rp.add_argument("--checkpoint", required=True)
    rp.add_argument("--out", required=True)
    rp.add_argument("--edited", help="edited checkpoint directory (assemble)")
    rp.add_argument("--val", help="closed-loop per-seed jsonl of the edited checkpoint (assemble)")
    rp.add_argument("--seeds", type=int, nargs=2, help="test seed range [a, b) (test)")
    a = p.parse_args(argv)
    if a.cmd == "toy":
        run_toy()
    elif a.cmd == "robotwin":
        from wsp import robotwin
        robotwin.main(a.task, a.config, a.seeds, a.out, a.delays_s, a.video_seed)
    elif a.cmd == "agent":
        from wsp import agentic
        notes, usage, _ = agentic.run_case(a.backend, a.task, a.checkpoint, a.out, a.port, a.prior)
        print(json.dumps({"usage": usage, "evaluator": notes.get("evaluator")}, indent=1, default=str))
    elif a.cmd == "aloha":
        from wsp import aloha
        aloha.main(a.task, a.checkpoint, a.seeds, a.out, a.horizon, [(x, t, float(d)) for x, t, d in a.hold])
    elif a.cmd == "g1":
        from wsp import orchestrate
        v = orchestrate.run(a.backend, a.out, a.port, a.rounds, a.resume, a.protocol, a.localization)
        print(json.dumps({"target": v["target"] and {k: v["target"][k] for k in ("task", "phases", "category")},
                          "accepted": v["accepted"], "candidates": len(v["edits"])}, default=str))
    elif a.cmd == "report":
        from wsp import report
        if a.what == "compose-sweep":
            report.compose_sweep(a.checkpoint, a.out)
        elif a.what == "tokens":
            report.token_localization(a.checkpoint, a.out)
        elif a.what == "bidir":
            report.bidir_sweep(a.checkpoint, a.out)
        elif a.what == "test":
            report.test_rollouts(a.checkpoint, a.edited, range(*a.seeds), a.out)
        elif a.what == "closed":
            report.closed(a.checkpoint, a.out)
        else:
            report.assemble(a.checkpoint, a.edited, a.val, a.out)
    elif a.cmd == "duo":
        from wsp import duobench
        duobench.main(a)


if __name__ == "__main__":
    main()
