"""RoboTwin 2.0 closed-loop coordination probe for a served policy (G4 admission, frozen inference only).

Runs in the RoboTwin client environment from the RoboTwin checkout (cwd) against an XPolicyLab policy server (e.g. the
pi0.5 aloha_agilex checkpoint, unchanged), reusing the upstream evaluation helpers for observations, actions, expert
checks and success. Adds the G2.1 hold executor: one arm's executed joint+gripper command is frozen for `hold_steps`
from a per-seed trigger, then the policy is re-queried and that chunk executes from its first step (replan on
release); the matched sham is the same seed without the hold but with one extra query at the release step; the
physical oracle holds both arms. Trigger (from the nominal run; closed = gripper command within 20% of its episode
minimum): "both", the first step at which both grippers have closed; "any", the first grasp of either arm. Writes one JSON line per competent seed.

    python -m wsp.robotwin_hold --task lift_pot --port 6131 --arm left --seeds 30 --reps 3 --out FILE
"""
import argparse
import faulthandler
import json
from collections import Counter
import os
import sys

import numpy as np


def _upstream(root):
    """Upstream RoboTwin evaluation helpers. Upstream hardcodes the OIDN ray-tracing denoiser; on this GPU OIDN fails
    on every frame ('unsupported device type: CUDA', then 'invalid handle') and renders are bit-identical with the
    denoiser off (4 cameras, mean |diff| 0.0), while camera readback occasionally hangs or loses the device. So the
    denoiser is set to 'none' (WSP_RT_DENOISER overrides): observations are unchanged."""
    import sapien
    den, orig = os.environ.get("WSP_RT_DENOISER", "none"), sapien.render.set_ray_tracing_denoiser
    sapien.render.set_ray_tracing_denoiser = lambda d: orig(den)
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    import eval_policy_xpolicylab as E
    return E


MAX_TRIES = 4   # starts of one seed before it is skipped (each restart resumes from its cached episodes)


def layout(ld, rd):
    """Slices of the flat joint action: left joints + gripper, right joints + gripper."""
    return {"left": slice(0, ld + 1), "right": slice(ld + 1, ld + rd + 2)}


def grasp_step(exe, lay, frac=0.2, which="both"):
    """First step at which both grippers (which="both") or either gripper ("any": the first grasp, e.g. the giver's
    in a handover) is within `frac` of its episode-minimum command (closed). Grippers that never close are ignored
    by "any" and make "both" undefined."""
    g = {a: exe[:, s.stop - 1] for a, s in lay.items()}
    moves = {a: g[a][0] - g[a].min() > 1e-3 for a in g}
    cl = [g[a] <= g[a].min() + frac * (g[a][0] - g[a].min()) for a in g if moves[a]]
    if not cl or (which == "both" and not all(moves.values())):
        return None
    idx = np.flatnonzero(np.all(cl, axis=0) if which == "both" else np.any(cl, axis=0))
    return int(idx[0]) if len(idx) else None


def episode(E, env, args, client, task, seed, instruction, lay, hold=None, replan_at=None, action_type="joint",
            track=None, stop_at_release=False):
    """One closed-loop episode. hold = (arms, t0, n) or (arms, t0, n, alpha): `arms` frozen for n steps from t0; with
    alpha, every other arm executes only (1 - alpha) of each planned command increment meanwhile (partial waiting dose:
    0 = plain hold, 1 = physical oracle). track = the nominal run's executed commands: during the hold every other arm
    executes the nominal run's command increments instead of the policy's (partner on schedule: the necessity replay).
    stop_at_release: end the episode at the release step (only the hold window is scored; success is then None).
    Returns success, executed commands, release step."""
    env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
    env.set_instruction(instruction=instruction)
    E.prepare_policy_case(client, task, seed, instruction, action_type)
    E.reset_policy(client)
    xpl = lambda o: E.robotwin_obs_to_xpolicylab(o, instruction=env.get_instruction(), env_idx=0, frequency=30,
                                                 task_env=env)
    exe, last, t, succ, released, prev = [], None, 0, False, None, None
    while not E.is_episode_end(env):
        obs = env.get_obs()
        E.call_policy_update_obs(client, xpl(obs))
        chunk = E.query_policy_action_chunk(client)
        for k, a in enumerate(chunk):
            flat, at = E.convert_policy_action(a, action_type=action_type, current_observation=obs)
            flat = np.asarray(flat, np.float64).copy()
            raw = flat.copy()
            if hold is not None and last is not None and hold[1] <= t < hold[1] + hold[2]:
                for arm in hold[0]:
                    flat[lay[arm]] = last[lay[arm]]
                if track is not None and 0 < t < len(track):
                    for arm in set(lay) - set(hold[0]):
                        flat[lay[arm]] = last[lay[arm]] + (track[t][lay[arm]] - track[t - 1][lay[arm]])
                elif len(hold) > 3 and prev is not None:
                    for arm in set(lay) - set(hold[0]):
                        flat[lay[arm]] = last[lay[arm]] + (1.0 - hold[3]) * (raw[lay[arm]] - prev[lay[arm]])
            prev = raw
            env.take_action(flat, action_type=at)
            exe.append(flat)
            last, t = flat, t + 1
            if env.eval_success:
                succ = True
                break
            if E.is_episode_end(env):
                break
            rel = (hold is not None and t == hold[1] + hold[2]) or (replan_at is not None and t == replan_at)
            if rel:
                released = t
            if rel or k + 1 == len(chunk):
                break
            obs = env.get_obs()
            E.call_policy_update_obs(client, xpl(obs))
        if succ or (stop_at_release and released is not None):
            break
    E.notify_trial_end(client, task, seed, succ)
    E.safe_close_env(env)
    stopped = stop_at_release and released is not None and not succ
    return {"success": None if stopped else bool(succ), "exec": np.array(exe), "released": released, "steps": t}


def executed_wait(held, ref, partner_slice, t0, n):
    """1 - the partner's executed command displacement over [t0, t0 + m] in the held run / in the nominal run, with
    m = min(n, steps both runs have after t0): the same window in both (a successful nominal lift_pot run ends ~20
    steps after the grasp, so a fixed n-step window would compare 20 nominal steps with 60 held ones)."""
    m = min(n, len(held) - 1 - t0, len(ref) - 1 - t0)
    if m < 1:
        return float("nan")
    d = lambda x: float(np.linalg.norm(x[t0 + m, partner_slice] - x[t0, partner_slice]))
    return 1.0 - d(held) / d(ref) if d(ref) > 1e-9 else float("nan")


def _wait(run, nom, partner_slice, t0, n):
    """The partner's executed waiting in `run` against the nominal run (None if absent or undefined)."""
    if run is None:
        return None
    v = executed_wait(run["exec"], nom["exec"], partner_slice, t0, n)
    return round(v, 4) if np.isfinite(v) else None


def expert_check(E, env, args, seed, tries=1):
    """Upstream expert check (seed eligibility): (ok, info, attempts used). With tries > 1 (seeds a reference run already
    found eligible) a failure is retried, since the GPU planner can fail under load; info feeds the instruction."""
    info = None
    for k in range(1, tries + 1):
        try:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
            info = env.play_once()
            ok = bool(env.plan_success and env.check_success())
            env.close_env()
        except Exception:
            E.safe_close_env(env)
            ok = False
        if ok:
            return True, info, k
    return False, info, tries


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--arm", required=True, choices=["left", "right"])
    ap.add_argument("--hold-steps", type=int, default=60)
    ap.add_argument("--trigger", default="both", choices=["both", "any"], help="hold onset: both grippers closed | first grasp")
    ap.add_argument("--seeds", type=int, default=30, help="competent seeds to probe")
    ap.add_argument("--seed-start", type=int, default=200000, help="discovery range (upstream eval uses 100000+)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-oracle", action="store_true", help="skip the both-held oracle (edit control runs)")
    ap.add_argument("--alphas", type=float, nargs="+", help="dose mode: held runs with partner waiting alpha (no sham/oracle)")
    ap.add_argument("--on-schedule", action="store_true", help="add the necessity replay: held arm frozen, partner on "
                    "the nominal run's command increments (4th entry of each replicate)")
    ap.add_argument("--held-only", action="store_true", help="only held runs per seed (G4S.2 responses; no sham/oracle)")
    ap.add_argument("--stop-at-release", action="store_true", help="end held runs at release (hold window only)")
    ap.add_argument("--reference", help="earlier run (jsonl + .partial) whose ORIGINAL-model nominal runs and t0 are "
                    "reused for its competent seeds: same scenes, same onset and same waiting reference across edits")
    ap.add_argument("--resume", action="store_true", help="keep existing rows and skip their seeds (restart)")
    ap.add_argument("--nominal-only", action="store_true", help="G4S.3 early competence: --reps unheld runs of the "
                    "served model per seed (with --reference: its competent seeds, its nominal steps as the time base)")
    a = ap.parse_args(argv)
    faulthandler.register(__import__("signal").SIGUSR1, all_threads=True)   # stall diagnosis: kill -USR1 dumps stacks
    E = _upstream(a.root)
    usr = {"task_name": a.task, "task_config": a.task_config, "policy_name": "Pi_05", "ckpt_setting": "default",
           "protocol": "ws", "host": "localhost", "port": a.port, "action_type": "joint", "seed": 0,
           "evaluation_id": f"wsp-hold-{a.task}-{a.arm}", "trial_id": f"{a.task}-hold", "action_case_id": f"{a.task}-case"}
    args, _ = E.load_task_args(usr)
    args["eval_instruction"] = usr["instruction_type"] = E.resolve_eval_instruction(usr, args)
    args["eval_mode"], args["render_freq"], args["eval_video_log"] = True, 0, False
    env = E.class_decorator(args["task_name"])
    ld = len(args["left_embodiment_config"]["arm_joints_name"][0])
    rd = len(args["right_embodiment_config"]["arm_joints_name"][1])
    lay, client = layout(ld, rd), E.build_policy_client(usr)
    n, done, seed = a.hold_steps, 0, a.seed_start
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    old = [json.loads(x) for x in open(a.out)] if a.resume and os.path.exists(a.out) else []
    att = a.out + ".attempts"   # seeds started; one without a row hung the client: retried, then skipped
    part = a.out + ".partial"   # finished episodes of unfinished seeds: a restart resumes inside the seed
    cache = {}
    if a.resume and os.path.exists(part):
        for x in open(part):
            try:
                e = json.loads(x)
            except ValueError:   # a line cut by the kill
                continue
            cache[(e["seed"], e["key"])] = {**e["res"], "exec": np.asarray(e["res"]["exec"], float)}
    tried = Counter(int(x) for x in open(att)) if a.resume and os.path.exists(att) else Counter()
    ref = {}
    if a.reference:                        # original-model nominal runs and onsets, per competent seed
        refrows = {r["seed"]: r for r in map(json.loads, open(a.reference))}
        for x in open(a.reference + ".partial"):
            try:
                e = json.loads(x)
            except ValueError:
                continue
            r = refrows.get(e["seed"])
            if e["key"] == "nom" and r and r.get("nominal_success") and r.get("t0") is not None:
                ref[e["seed"]] = ({**e["res"], "exec": np.asarray(e["res"]["exec"], float)}, r["t0"])
    hung = lambda r: r.get("note", "").startswith("client hung")
    if any(hung(r) and tried[r["seed"]] < MAX_TRIES for r in old):   # hangs are infrastructural (render readback)
        old = [r for r in old if not (hung(r) and tried[r["seed"]] < MAX_TRIES)]
        open(a.out, "w").writelines(json.dumps(r) + "\n" for r in old)
    seen, done = {r["seed"] for r in old}, sum("replicates" in r or "dose" in r for r in old)
    with open(a.out, "a" if a.resume else "w") as f, open(att, "a" if a.resume else "w") as fa, \
            open(part, "a" if a.resume else "w") as fp:
        def put(row):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(json.dumps(row), flush=True)
        def ep(s, key, *x, **kw):          # one episode, cached per (seed, key) so a hang loses only that episode
            if (s, key) not in cache:
                r = episode(E, env, args, client, a.task, s, *x, **kw)
                fp.write(json.dumps({"seed": s, "key": key, "res": {**r, "exec": np.round(r["exec"], 6).tolist()}}) + "\n")
                fp.flush()
                cache[(s, key)] = r
            return cache[(s, key)]
        for s in sorted(k for k, c in tried.items() if c >= MAX_TRIES and k not in seen):
            put({"seed": s, "eligible": False, "note": f"client hung on this seed {MAX_TRIES} times (watchdog restarts); skipped"})
            seen.add(s)
        while done < a.seeds and seed < a.seed_start + 50 * a.seeds:
            s, seed = seed, seed + 1
            if s in seen or (a.reference and s not in ref):
                continue
            fa.write(f"{s}\n")
            fa.flush()
            _STARTED.update(att=att, seed=s)
            ok, info, n_try = expert_check(E, env, args, s, tries=3 if a.reference else 1)
            if not ok and a.reference:   # the reference run found this seed eligible: a failure here is not the scene's
                put({"seed": s, "eligible": False, "note": f"expert check failed {n_try} times on a reference-eligible seed"})
                continue
            if not ok:
                put({"seed": s, "eligible": False})
                continue
            instr = E.build_instruction(args, info, usr["instruction_type"], a.seeds, s)
            if a.nominal_only:
                ns = [ep(s, f"nom{k}", instr, lay) for k in range(a.reps)]
                put({"seed": s, "nominal_only": [bool(x["success"]) for x in ns], "steps": [x["steps"] for x in ns],
                     "ref_steps": ref[s][0]["steps"] if a.reference else None})
                done += 1
                continue
            if a.reference:
                nom, t0 = ref[s]
            else:
                nom = ep(s, "nom", instr, lay)
                t0 = grasp_step(nom["exec"], lay, which=a.trigger) if len(nom["exec"]) else None
            row = {"seed": s, "nominal_success": nom["success"], "t0": t0, "steps": nom["steps"], "trigger": a.trigger}
            if nom["success"] and t0 is not None and a.alphas:
                ps = lay["right" if a.arm == "left" else "left"]
                row["dose"] = {str(al): [] for al in a.alphas}
                for k in range(a.reps):
                    for al in a.alphas:
                        h = ep(s, f"dose{k}_{al}", instr, lay, hold=((a.arm,), t0, n, al))
                        row["dose"][str(al)].append([h["success"], round(executed_wait(h["exec"], nom["exec"], ps, t0, n), 4)])
                done += 1
            elif nom["success"] and t0 is not None and a.held_only:
                ps = lay["right" if a.arm == "left" else "left"]
                hs = [ep(s, f"held{k}", instr, lay, hold=((a.arm,), t0, n), stop_at_release=a.stop_at_release)
                      for k in range(a.reps)]
                row["held_success"], row["held_wait"] = [h["success"] for h in hs], [_wait(h, nom, ps, t0, n) for h in hs]
                done += 1
            elif nom["success"] and t0 is not None:
                reps, waits = [], []
                ps = lay["right" if a.arm == "left" else "left"]
                for k in range(a.reps):
                    h = ep(s, f"held{k}", instr, lay, hold=((a.arm,), t0, n))
                    m = ep(s, f"sham{k}", instr, lay, replan_at=h["released"] or t0 + n)
                    o = None if a.no_oracle else ep(s, f"oracle{k}", instr, lay, hold=(("left", "right"), t0, n))
                    c = ep(s, f"sched{k}", instr, lay, hold=((a.arm,), t0, n), track=nom["exec"]) if a.on_schedule else None
                    reps.append([m["success"], h["success"], o and o["success"]] + ([c["success"]] if c else []))
                    waits.append([_wait(r, nom, ps, t0, n) for r in (m, h, o)] + ([_wait(c, nom, ps, t0, n)] if c else []))
                row["replicates"], row["partner_wait"] = reps, waits
                done += 1
            put(row)
    E.close_policy_client(client)


_STARTED = {}   # the seed this client last started, for uncount_capture_failure


def uncount_capture_failure(err, started=_STARTED):
    """A policy-server CUDA-graph capture failure (intermittent, at the server's first call) is not the seed's: drop
    that seed's last start from .attempts so it does not count toward MAX_TRIES. True if one was dropped."""
    if "during capture" not in str(err) or not started.get("att") or not os.path.exists(started["att"]):
        return False
    lines = open(started["att"]).read().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip() == str(started["seed"]):
            del lines[i]
            open(started["att"], "w").writelines(x + "\n" for x in lines)
            return True
    return False


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        uncount_capture_failure(e)
        raise
