"""Rollout videos: baseline executions per task/policy, and original-vs-edited side by side for every candidate edit.

    python -m wsp.videos baseline --platform duobench --task carry_pot --kind act --seeds 300 302 --out <dir>
    python -m wsp.videos edits --session <runs/g1/session_dir> --seeds 300 302 --out <dir>
    python -m wsp.videos collage --root <videos/baseline> --out <mp4>   # all successful original episodes, one grid

Edit tensors come from Lab.resume: <session>/edits/<id>.npz (saved since 2026-12-10), else each logged operator call
re-run on the session's cached pairs, used only if its held-out discovery metrics match the ledger (within 2%).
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
    hor = getattr(D, "HORIZON", 30)   # platform protocol for every policy (DuoBench 30, ALOHA 100)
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


def _rebuild(session):
    """Edit tensors per candidate id via Lab.resume (saved deltas, or re-run operator calls verified on the ledger)."""
    from . import lab as LB
    L = LB.Lab(os.path.join(session, "_rebuild"))
    res = L.resume(session)
    if "error" in res:
        raise RuntimeError(res)
    return {k: v["tensors"] for k, v in L.edits.items()}, res["candidates"]


def edits(session, seeds, out, only=None):
    from . import lab as LB, policy as P
    verdict = json.load(open(glob.glob(os.path.join(session, "verdict_*.json"))[0]))
    T = verdict["target"]
    if T is None:
        return {"error": "session locked no target"}
    tensors, status = _rebuild(session)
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


def _successes(root):
    """(label, path) of every successful nominal baseline episode under root/<bench>/<policy>/<embodiment>/<task>/."""
    out = []
    for m in sorted(glob.glob(os.path.join(root, "*", "*", "*", "*", "manifest.json"))):
        d, man = os.path.dirname(m), json.load(open(m))
        bench, pol, emb, task = d.split(os.sep)[-4:]
        out += [(f"{bench} {pol} {emb} {task} s{e['seed']}", os.path.join(d, f"s{e['seed']}_nominal.mp4"))
                for e in man["episodes"] if e["condition"] == "nominal" and e["success"]]
    for r in sorted(glob.glob(os.path.join(root, "*", "*", "*", "*", "_result.txt"))):   # RoboTwin eval output
        d = os.path.dirname(r)
        if "1.0" in open(r).read().split()[-1]:                     # success rate 1.0: every episode succeeded
            bench, pol, emb, task = d.split(os.sep)[-4:]
            out += [(f"{bench} {pol} {emb} {task} ep{os.path.basename(v)[7:-4]}", v)
                    for v in sorted(glob.glob(os.path.join(d, "episode*.mp4")))]
    return [(l, v) for l, v in out if os.path.exists(v)]


def collage(root, out, tile=(320, 240), fps=30):
    """One grid video of all successful original episodes, each in real time at its own frame rate (decoded and
    encoded as a stream); a finished episode holds its last frame, labelled DONE."""
    import av
    import cv2
    items = _successes(root)
    clips = []
    for label, v in items:
        c = av.open(v)
        st = c.streams.video[0]
        n = st.frames or sum(1 for _ in av.open(v).decode(video=0))
        clips.append({"label": label, "c": c, "it": c.decode(video=0), "rate": float(st.average_rate or 30), "n": n,
                      "k": -1, "img": None})
    cols = int(np.ceil(np.sqrt(len(clips) * 4 / 3)))
    rows = int(np.ceil(len(clips) / cols))
    dur = max(x["n"] / x["rate"] for x in clips)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with av.open(out, "w") as o:
        s = o.add_stream("libx264", rate=fps)
        s.height, s.width, s.pix_fmt = rows * tile[1], cols * tile[0], "yuv420p"
        for i in range(int(dur * fps) + fps):
            t, grid = i / fps, np.zeros((rows * tile[1], cols * tile[0], 3), np.uint8)
            for j, x in enumerate(clips):
                want = min(int(t * x["rate"]), x["n"] - 1)
                while x["k"] < want:
                    try:
                        x["img"], x["k"] = cv2.resize(next(x["it"]).to_ndarray(format="rgb24"), tile,
                                                      interpolation=cv2.INTER_AREA), x["k"] + 1
                    except StopIteration:
                        x["n"] = x["k"] + 1
                        break
                img = x["img"].copy()
                cv2.rectangle(img, (0, 0), (tile[0], 19), (0, 0, 0), -1)
                cv2.putText(img, x["label"], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1, cv2.LINE_AA)
                if int(t * x["rate"]) >= x["n"]:
                    cv2.rectangle(img, (0, tile[1] - 24), (150, tile[1]), (0, 0, 0), -1)
                    cv2.putText(img, "DONE (success)", (4, tile[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                r, c = divmod(j, cols)
                grid[r * tile[1]:(r + 1) * tile[1], c * tile[0]:(c + 1) * tile[0]] = img
            for p in s.encode(av.VideoFrame.from_ndarray(grid, format="rgb24")):
                o.mux(p)
        for p in s.encode():
            o.mux(p)
    for x in clips:
        x["c"].close()
    return {"tiles": [x["label"] for x in clips], "grid": [rows, cols], "seconds": round(dur + 1, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["baseline", "edits", "collage"])
    ap.add_argument("--root", help="collage: baseline video root")
    ap.add_argument("--platform", default="duobench")
    ap.add_argument("--task")
    ap.add_argument("--kind", default="act")
    ap.add_argument("--checkpoint")
    ap.add_argument("--session")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seeds", type=int, nargs=2, help="half-open range [start, stop)")
    ap.add_argument("--hold", nargs=3, action="append", default=[], metavar=("ARM", "TRIGGER", "SECONDS"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.what == "collage":
        print(json.dumps(collage(a.root, a.out)))
    elif a.what == "baseline":
        print(json.dumps(baseline(a.platform, a.task, a.kind, a.checkpoint, a.seeds, a.out,
                                  [(x, t, float(d)) for x, t, d in a.hold])))
    else:
        print(json.dumps(edits(a.session, a.seeds, a.out, a.only)))
