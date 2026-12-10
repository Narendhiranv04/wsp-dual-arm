"""Rollout videos: baseline executions per task/policy, and original-vs-edited side by side for every candidate edit.

    python -m wsp.videos baseline --platform duobench --task carry_pot --kind act --seeds 300 302 --out <dir>
    python -m wsp.videos edits --session <runs/g1/session_dir> --seeds 300 302 --out <dir>

Edit tensors come from <session>/edits/<id>.npz (saved since 2026-12-10). For earlier sessions they are rebuilt by
re-running each logged operator call on the session's cached pairs (deterministic); a rebuilt edit is used only if
its held-out discovery metrics match the ledger (tolerance 2%), otherwise it is reported as not reproducible.
Each edit video: left = original policy, right = edited policy, same seed; nominal and with the target's delayed arm
held at the target phase entry. Inference only; nothing trains.
"""
import argparse
import glob
import json
import os

import numpy as np


def _frames(path):
    import av
    with av.open(path) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def side_by_side(left, right, out, labels, fps):
    import cv2
    from .duobench import write_video
    a, b = _frames(left), _frames(right)
    n = max(len(a), len(b))
    a, b = a + [a[-1]] * (n - len(a)), b + [b[-1]] * (n - len(b))
    frames = []
    for x, y in zip(a, b):
        row = np.concatenate([x, y], 1).copy()
        for i, t in enumerate(labels):
            cv2.putText(row, t, (8 + i * x.shape[1], 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        frames.append(row)
    write_video(frames, out, fps=fps)
    os.remove(left), os.remove(right)


def _platform(name):
    import importlib
    return importlib.import_module(f".{name}", __package__)


def baseline(platform, task, kind, checkpoint, seeds, out, holds=()):
    from . import policy as P
    D = _platform(platform)
    pol, pre, post = P.load(checkpoint, kind)
    env = D.make_env(task)
    hor = 50 if kind == "pi05" else getattr(D, "HORIZON", 30)
    hz = getattr(D, "HZ", 30)
    rows = []
    for s in range(*seeds):
        r = D.rollout(pol, pre, post, task, s, env=env, horizon=hor, video=os.path.join(out, f"s{s}_nominal.mp4"))
        rows.append({"seed": s, "condition": "nominal", "success": bool(r["success"]), "max_stage": int(r["max_stage"])})
        for arm, trig, sec in holds:
            t0 = 0 if trig == "start" else int(trig) if str(trig).isdigit() else trig
            r = D.rollout(pol, pre, post, task, s, env=env, horizon=hor, hold=(arm, t0, int(sec * hz)),
                          video=os.path.join(out, f"s{s}_hold_{arm}_{str(trig).replace(':', '')}_{sec}s.mp4"))
            rows.append({"seed": s, "condition": f"hold {arm} {trig} {sec}s", "success": bool(r["success"]),
                         "max_stage": int(r["max_stage"])})
    env.close()
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({"platform": platform, "task": task, "policy": kind, "checkpoint": os.path.basename(checkpoint),
                   "episodes": rows}, f, indent=1)
    return rows


def _rebuild(session, verdict):
    """Edit tensors per candidate id: saved npz, else re-run the logged operator calls (verified against the ledger)."""
    from . import lab as LB
    ledger = [json.loads(l) for l in open(os.path.join(session, "edits_ledger.jsonl"))]
    cands = [r for r in ledger if r["event"] == "candidate"]
    out, status = {}, {}
    for r in cands:
        f = os.path.join(session, "edits", f"{r['edit_id']}.npz")
        if os.path.exists(f):
            z = np.load(f)
            out[r["edit_id"]], status[r["edit_id"]] = {k.replace("__", "."): z[k].astype(np.float64) for k in z.files}, "saved"
    todo = [r for r in cands if r["edit_id"] not in out]
    if todo:
        T = verdict["target"]
        work = os.path.join(session, "_rebuild")
        os.makedirs(os.path.join(work, "pairs"), exist_ok=True)
        for p in glob.glob(os.path.join(session, "pairs", "*.npz")):
            q = os.path.join(work, "pairs", os.path.basename(p))
            if not os.path.exists(q):
                os.symlink(p, q)
        L = LB.Lab(work)
        L.lim = {**L.lim, "candidate_edits": 10 ** 6}
        L.declare_target(T["task"], T["phases"], T["category"], T["objective"], T["arm"], "video rebuild")
        for r in todo:
            pr = r.get("params") or {}
            if r["operator"] == "allocate" or "parts" in pr:
                status[r["edit_id"]] = "not rebuilt (allocation/composition)"
                continue
            res = L.edit(r["operator"], r["where"], **{k: pr.get(k) for k in ("strength", "k", "protect_tol", "ridge")})
            got, want = res.get("heldout_discovery") or {}, r.get("heldout_discovery") or {}
            ok = bool(got) and all(abs((got.get(k) or 0) - (want.get(k) or 0)) <= 0.02 * max(abs(want.get(k) or 0), 1e-3)
                                   for k in ("target_ratio", "protected_ratio", "normal_drift_rms"))
            if ok:
                out[r["edit_id"]] = L.edits[res["edit_id"]]["tensors"]
            status[r["edit_id"]] = "rebuilt, metrics match ledger" if ok else f"not reproducible ({json.dumps(got)})"
    return out, status


def edits(session, seeds, out, only=None):
    from . import lab as LB, policy as P
    verdict = json.load(open(glob.glob(os.path.join(session, "verdict_*.json"))[0]))
    T = verdict["target"]
    if T is None:
        return {"error": "session locked no target"}
    tensors, status = _rebuild(session, verdict)
    plat = LB.TASKS[T["task"]]["platform"]
    D, task = _platform(plat), T["task"]
    hz, hor = getattr(D, "HZ", 30), getattr(D, "HORIZON", 30)
    ck = os.path.join(LB.ROOT, "models", LB.TASKS[task]["policies"]["act"])
    orig = P.load(ck, "act")
    env = D.make_env(task)
    trig = "start" if min(T["phases"]) == 0 else f"stage:{min(T['phases'])}"
    rows = []
    for eid, ts in tensors.items():
        if only and eid not in only:
            continue
        ed = P.load(ck, "act")
        for n, d in ts.items():
            P.write_tensor(ed[0], n, d)
        evaluation = next((e for e in [json.loads(l) for l in open(os.path.join(session, "edits_ledger.jsonl"))]
                           if e.get("event") == "evaluation" and e.get("edit_id") == eid), {})
        d = os.path.join(out, eid)
        os.makedirs(d, exist_ok=True)
        for s in range(*seeds):
            for cond in ("nominal", f"hold_{T['arm']}"):
                res = {}
                for name, (p, a, b) in (("original", orig), ("edited", ed)):
                    hold = None
                    if cond != "nominal":
                        sham = D.rollout(p, a, b, task, s, env=env, horizon=hor)
                        st = LB.Lab._events(sham)["stage"]
                        t0 = 0 if trig == "start" else st.get(int(trig.split(":")[1]))
                        if t0 is None:
                            continue
                        hold = (T["arm"], t0, 2 * hz)
                    r = D.rollout(p, a, b, task, s, env=env, horizon=hor, hold=hold, video=os.path.join(d, f"_{name}.mp4"))
                    res[name] = bool(r["success"])
                if len(res) < 2:
                    continue
                side_by_side(os.path.join(d, "_original.mp4"), os.path.join(d, "_edited.mp4"),
                             os.path.join(d, f"s{s}_{cond}.mp4"),
                             [f"original ({'success' if res['original'] else 'fail'})",
                              f"{eid} ({'success' if res['edited'] else 'fail'})"], hz)
                rows.append({"edit_id": eid, "seed": s, "condition": cond, **{f"{k}_success": v for k, v in res.items()}})
        with open(os.path.join(d, "edit.json"), "w") as f:
            c = next(r for r in [json.loads(l) for l in open(os.path.join(session, "edits_ledger.jsonl"))]
                     if r.get("event") == "candidate" and r.get("edit_id") == eid)
            json.dump({"session": os.path.basename(session.rstrip("/")), "target": T, "candidate": c,
                       "evaluation": evaluation, "tensor_source": status[eid], "videos": [x for x in rows if x["edit_id"] == eid]},
                      f, indent=1, default=str)
    env.close()
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({"session": os.path.basename(session.rstrip("/")), "target": T, "tensor_sources": status, "videos": rows},
                  f, indent=1, default=str)
    return status


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["baseline", "edits"])
    ap.add_argument("--platform", default="duobench")
    ap.add_argument("--task")
    ap.add_argument("--kind", default="act")
    ap.add_argument("--checkpoint")
    ap.add_argument("--session")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seeds", type=int, nargs=2, required=True, help="half-open range [start, stop)")
    ap.add_argument("--hold", nargs=3, action="append", default=[], metavar=("ARM", "TRIGGER", "SECONDS"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "baseline":
        print(json.dumps(baseline(a.platform, a.task, a.kind, a.checkpoint, a.seeds, a.out,
                                  [(x, t, float(d)) for x, t, d in a.hold])))
    else:
        print(json.dumps(edits(a.session, a.seeds, a.out, a.only)))
