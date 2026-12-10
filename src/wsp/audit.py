"""Framework audits on a finished session's locked target (discovery/calibration data only; never validation).

    python -m wsp.audit sites  --session <dir> --out <json>   # is the agents' preferred tensor causally favoured?
    python -m wsp.audit methods --session <dir> --out <json>  # does response allocation improve the trade-off?
    python -m wsp.audit agents --session <dir> ...            # which evidence preceded each agent's tensor choice
    python -m wsp.audit tokens --session <dir> ...            # token use per role, prompt growth, tool errors

sites: for every compatible tensor, the share of target-contrast input energy outside the span of normal inputs
(99% energy; the room a linear edit has to change the target without drift) and one fixed operator applied with
fixed parameters (no per-tensor tuning) -> held-out discovery target ratio, protected ratio and drift.
methods: single-tensor operators at three strengths and allocation at four norm caps; for each method the drift
interpolated at the strengthen threshold (target ratio 1.25) on held-out discovery pairs. Audits register edits in
their own scratch lab, never in an agent session, and are not used for acceptance.
"""
import argparse
import json
import os

import numpy as np


def _lab(session, name):
    from . import lab as LB
    L = LB.Lab(os.path.join(session, f"_audit_{name}"))
    res = L.resume(session)
    if "error" in res:
        raise RuntimeError(res)
    L.lim, L.round_cap = {**L.lim, "candidate_edits": 10 ** 6}, None
    L.edits = {}                                   # audit candidates only
    return L, LB


def _keys(r):
    d = r.get("heldout_discovery") or {}
    return {k: d.get(k) for k in ("target_ratio", "protected_ratio", "normal_drift_rms", "target_wait_ratio")}


def separability(pol, A, meta, arm, tensor):
    """Share of the target contrast's input energy outside the span of normal inputs (90/99% energy) at `tensor`:
    the room a linear edit of this tensor has to change the target response without moving normal outputs."""
    from . import allocate as AL
    it = [i for i, m in enumerate(meta) if m["lagging_arm"] == arm and m["phase"] == "approach"]
    Kt = AL.layer_inputs(pol, A, it, "cf", tensor) - AL.layer_inputs(pol, A, it, "base", tensor)
    Xb = AL.layer_inputs(pol, A, list(range(len(meta))), "base", tensor)
    Xc = Xb - Xb.mean(1, keepdims=True)
    U, s, _ = np.linalg.svd(Xc, full_matrices=False)
    row = {}
    for e in (0.9, 0.99):
        p = int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), e) + 1)
        R = Kt - U[:, :p] @ (U[:, :p].T @ Kt)
        row[f"contrast_outside_normal_{int(e * 100)}"] = round(float(np.linalg.norm(R) ** 2 / max(np.linalg.norm(Kt) ** 2, 1e-300)), 4)
    row["contrast_to_normal_scale"] = round(float(np.linalg.norm(Kt) / max(np.linalg.norm(Xc), 1e-300)), 4)
    return row


def sites(session, operator="emmet", strength=1.0):
    L, LB = _lab(session, "sites")
    T, pol = L.target, L._policy(L.target["task"])[0]
    meta, A = L._split("discovery")
    out = {}
    for t in LB.COMPAT:
        row = separability(pol, A, meta, T["arm"], t)
        r = L.edit(operator, t, strength=strength)
        row[f"{operator}_s{strength:g}"] = _keys(r) if "edit_id" in r else {"error": r.get("error")}
        out[t] = row
        print(t, json.dumps(row), flush=True)
    return {"target": {k: T[k] for k in ("task", "phases", "category", "objective", "arm")}, "split": "discovery",
            "operator": operator, "strength": strength, "tensors": out}


def _at_threshold(points, thr=1.25):
    """Drift (and protected ratio) linearly interpolated at the FIRST crossing of target_ratio = thr along the
    method's own parameter path (strength or norm cap ascending, from the unedited point); None if never reached."""
    pts = [(p["target_ratio"], p["normal_drift_rms"], p["protected_ratio"]) for p in points if p.get("target_ratio")]
    for (t0, d0, p0), (t1, d1, p1) in zip([(1.0, 0.0, 1.0)] + pts, pts):
        if t0 <= thr <= t1 and t1 > t0:
            w = (thr - t0) / (t1 - t0)
            return {"drift": round(d0 + w * (d1 - d0), 4), "protected_ratio": round(p0 + w * (p1 - p0), 4)}
    return None


def methods(session, tensor=None, strengths=(0.5, 1.0, 2.0), caps=(0.05, 0.1, 0.2, 0.4)):
    L, LB = _lab(session, "methods")
    T = L.target
    tensor = tensor or "model.encoder.layers.0.self_attn.value"
    curves = {}
    for op in ("protected_contrast", "memit", "alphaedit", "emmet"):
        curves[f"{op}@{tensor}"] = [{"strength": s, **_keys(L.edit(op, tensor, strength=s))} for s in strengths]
        print(op, json.dumps(curves[f"{op}@{tensor}"]), flush=True)
    for name, grp in (("allocation@values", [f"model.encoder.layers.{i}.self_attn.value" for i in range(4)]),
                      ("allocation@all_encoder", [f"model.encoder.layers.{i}.{x}" for i in range(4)
                                                  for x in ("linear1", "linear2", "self_attn.value")])):
        grp = [g for g in grp if g in LB.AL.ALL_GROUPS]
        pts = []
        for c in caps:
            r = L.allocate(grp, k=8, strength=2.0, protect_weight=10.0, max_rel_norm=c)
            if "edit_id" in r:
                pts.append({"max_rel_norm": c, **_keys(r), "linear_prediction": r["solver_info"].get("approach_ratio_linear"),
                            "cap_binding": r["solver_info"].get("cap_binding")})
        curves[name] = pts
        print(name, json.dumps(pts), flush=True)
    return {"target": {k: T[k] for k in ("task", "phases", "category", "objective", "arm")}, "split": "discovery",
            "curves": curves, "drift_at_target_1.25": {k: _at_threshold(v) for k, v in curves.items()}}


def agents(sessions):
    """Per session: order of edited tensors and the localization results the programmer saw before its first edit."""
    out = {}
    for s in sessions:
        f = sorted(f for f in os.listdir(s) if f.startswith("session_"))
        rows = [json.loads(l) for l in open(os.path.join(s, f[-1]))] if f else []
        seen, edits = [], []
        for r in rows:
            if r.get("kind") == "tool" and r.get("name") in ("patch", "subspace", "phase_probe", "ablate_subspace"):
                seen.append({"role": r["role"], "tool": r["name"], "result": str(r.get("result"))[:300]})
            if r.get("kind") == "tool" and r.get("name") in ("edit", "allocate"):
                res = r.get("result") or {}
                if isinstance(res, str):
                    try:
                        res = json.loads(res)
                    except ValueError:
                        res = {}
                edits.append({"where": res.get("where") if isinstance(res, dict) else None, "after_probes": len(seen)})
        out[os.path.basename(s.rstrip("/"))] = {"edits": edits, "localization_evidence": seen}
    return out


def tokens(sessions):
    """Token use per session and role from the agent logs: calls, prompt/completion tokens, largest prompt, tool
    calls, tool errors (invalid arguments / refused), truncated replies, and the share of prompt tokens re-sent."""
    out = {}
    for s in sessions:
        for f in sorted(x for x in os.listdir(s) if x.startswith("session_")):
            roles = {}
            for l in open(os.path.join(s, f)):
                r = json.loads(l)
                d = roles.setdefault(r.get("role"), {"calls": 0, "prompt": 0, "completion": 0, "max_prompt": 0,
                                                     "tool_calls": 0, "tool_errors": 0, "result_chars": 0})
                if r.get("kind") == "assistant":
                    u = r.get("usage") or {}
                    d["calls"] += 1
                    d["prompt"] += u.get("prompt_tokens", 0)
                    d["completion"] += u.get("completion_tokens", 0)
                    d["max_prompt"] = max(d["max_prompt"], u.get("prompt_tokens", 0))
                    d["tool_calls"] += len((r.get("message") or {}).get("tool_calls") or [])
                elif r.get("kind") == "tool":
                    res = str(r.get("result"))
                    d["result_chars"] += len(res)
                    d["tool_errors"] += '"error"' in res[:40] or "'error'" in res[:40]
            tot = {k: sum(v[k] for v in roles.values()) for k in ("calls", "prompt", "completion", "tool_calls", "tool_errors")}
            out[f"{os.path.basename(s.rstrip('/'))}/{f}"] = {"roles": roles, "total": tot}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sites", "methods", "agents", "tokens"])
    ap.add_argument("--session", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = (sites(a.session[0]) if a.what == "sites" else methods(a.session[0]) if a.what == "methods"
           else tokens(a.session) if a.what == "tokens" else agents(a.session))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
