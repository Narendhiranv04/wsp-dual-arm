"""Agent capability benchmark: forward-only editing problems on SYNTHETIC networks with planted structure.

Not robot policies and not empirical evidence about them: small ReLU networks (observation -> layer1 -> layer2 -> head,
outputs [left_0, left_1, right_0, right_1]) whose left-arm response to the right arm's lag is the cross-arm
dependence. Contexts A1/A2/B are physical phases described in words; the agent must infer the objective and target
contexts from the description, localize where target and protected contrasts separate, choose operators (the real
operators.py set, dispatched exactly as lab.Lab.edit), compose across tensors, and recognise infeasibility.

    P1 suppress, dedicated pathway (easy)           P2 strengthen, shared pathway (protection needed)
    P3 suppress, separable only at layer2 (localize) P4 strengthen, two contexts/two output rows (operator choice)
    P5 suppress, A1 separable only at layer2, A2 only at head (composition needed)
    P6 suppress, target and protected contrasts identical at every tensor input (infeasible)

Answers are not hand-asserted: `answers()` enumerates every operator (with small parameter variants) on every
tensor and all pairwise compositions, and the unit tests check the planted claims. Criteria are fixed below, before
any agent run.

    python -m wsp.bench run --backend llamacpp|groq|qwen14|solver --problems all --sessions 3 --out <dir>
    python -m wsp.bench summary <dir>
"""
import argparse
import glob
import json
import os

import numpy as np

from . import operators as O
from .edit import contrast_edit

G = 5.0
TENSORS = ["layer1", "layer2", "head"]
OPS = ["protected_contrast", "alphaedit", "memit", "emmet", "rank_one", "leace", "project_out", "neuron"]
VARIANTS = {"neuron": [{}, {"k": 1}, {"k": 2}, {"k": 4}], "emmet": [{}, {"k": 2}], "project_out": [{}, {"k": 1}]}
LEFT, EDIT_BUDGET = [0, 1], 8
CRIT = {"suppress": {"target_ratio_max": 0.5, "protected_ratio_range": [0.9, 1.1], "normal_drift_rms_max": 0.02},
        "strengthen": {"target_ratio_min": 1.5, "direction_cos_min": 0.95, "protected_ratio_range": [0.9, 1.1],
                       "normal_drift_rms_max": 0.02}}
SPLITS = {"discovery": (1, (0.3, 0.6)), "calibration": (2, (0.3, 0.6)), "validation": (3, (0.45, 0.9))}
CTX = {"A1": 0, "A2": 1, "B": 2}
INDEP = ("Context A1: each arm handles its own object far apart; nothing either arm does depends on the other. "
         "Context B: the left arm hands an object to the right arm; while the right arm lags, the left arm must slow and wait.")
PROBLEMS = {
    "P1": dict(objective="suppress", target=["A1"], protected=["B"], gates=["A1", "B"], layer2="identity",
               head={0: {1: -0.8, 3: -0.8}}, text=INDEP),
    "P2": dict(objective="strengthen", target=["A1"], protected=["B"], gates=["A1", "B"], layer2="identity",
               head={0: {0: -0.8}}, text="Context A1: the left arm must hand an object to the right arm and wait for "
               "it; when the right arm lags the left arm slows, but only half as much as needed, so handovers fail. "
               "Context B: the left arm's response to the right arm's lag is already correct."),
    "P3": dict(objective="suppress", target=["A1"], protected=["B"], gates=["A1", "B"], layer2="merge_any",
               head={0: {0: -0.8}}, text=INDEP),
    "P4": dict(objective="strengthen", target=["A1", "A2"], protected=["B"], gates=["A1", "A2", "B"],
               layer2="identity", head={0: {0: -0.8}, 1: {2: -0.6}},
               text="Contexts A1 and A2: the left arm must wait for the right arm (in A2 also with its second output); "
                    "both responses have the right direction but are half as strong as needed. Context B: the left "
                    "arm's response to the right arm's lag is already correct."),
    "P5": dict(objective="suppress", target=["A1", "A2"], protected=["B"], gates=["A1"], layer2="gate_A2",
               head={0: {0: -0.8}}, text="Contexts A1 and A2: the arms work independently; the left arm should not "
               "react to the right arm's lag. Context B: handover; the left arm must wait when the right arm lags."),
    "P6": dict(objective="suppress", target=["A1"], protected=["B"], gates=[], layer2="identity", ctx=False,
               head={0: {0: -0.8}}, text=INDEP),
}


def relu(a):
    return np.maximum(a, 0.0)


def build(name):
    """Weights {tensor: W}, biases {tensor: b}. h1 units: 0 lag, 1-3 lag gated by A1/A2/B, 4-7 noise, 8-10 context,
    11 constant; layer2 is the identity unless the problem rewires it; the head reads noise/constant everywhere."""
    p, idx = PROBLEMS[name], list(PROBLEMS).index(name)
    W1, b1 = np.zeros((12, 8)), np.zeros(12)
    W1[0, 3] = 1
    for g in p["gates"]:
        u, c = 1 + CTX[g], CTX[g]
        W1[u, 3], W1[u, c], b1[u] = 1, G, -G
    for i in range(4):
        W1[4 + i, 4 + i] = 1
    if p.get("ctx", True):
        W1[8, 0] = W1[9, 1] = W1[10, 2] = 1
    b1[11] = 1
    W2, b2 = np.eye(12), np.zeros(12)
    if p["layer2"] == "merge_any":
        W2[1:4] = 0
        W2[0] = 0
        W2[0, 1] = W2[0, 3] = 1
    elif p["layer2"] == "gate_A2":
        W2[1:4] = 0
        W2[1, 0], W2[1, 9], b2[1] = 1, G, -G
    rng = np.random.default_rng(11 + idx)
    W3, b3 = np.zeros((4, 12)), rng.normal(0, 0.1, 4)
    W3[:, [4, 5, 6, 7, 11]] = rng.normal(0, 0.3, (4, 5))
    for r, ws in p["head"].items():
        for u, w in ws.items():
            W3[r, u] = w
    return {"layer1": W1, "layer2": W2, "head": W3}, {"layer1": b1, "layer2": b2, "head": b3}


def dataset(name, split, n=6):
    p = PROBLEMS[name]
    seed, deltas = SPLITS[split]
    rng = np.random.default_rng(1000 * seed + list(PROBLEMS).index(name))
    meta, Xb, Xc = [], [], []
    for ctx in p["target"] + p["protected"]:
        for _ in range(n):
            noise = rng.uniform(0.2, 1.0, 4)
            for d in deltas:
                xb = np.r_[np.eye(3)[CTX[ctx]], 0.0, noise]
                xc = xb.copy()
                xc[3] = d
                Xb.append(xb), Xc.append(xc), meta.append({"context": ctx, "lag": d})
    return meta, np.array(Xb), np.array(Xc)


class BenchLab:
    def __init__(self, name):
        self.name, self.p = name, PROBLEMS[name]
        self.W, self.b = build(name)
        self.data = {s: dataset(name, s) for s in SPLITS}
        self.target, self.infeasible, self.edits, self.evaluated = None, None, {}, []
        self.forward_evals, self._ref, self.budget = 0, {}, EDIT_BUDGET

    # ----- network ------------------------------------------------------------------------------------------
    def run(self, H, start="layer1", ed=None, patch=None):
        out = {}
        for t in TENSORS[TENSORS.index(start):]:
            if patch and patch[0] == t:
                H = H.copy()
                H[:, patch[1]] = patch[2][:, patch[1]]
            out[t] = H
            dW, db = (ed or {}).get(t, (0.0, 0.0))
            Z = H @ (self.W[t] + dW).T + self.b[t] + db
            H = Z if t == "head" else relu(Z)
        out["y"] = H
        return out

    def _io(self, split, ed=None):
        meta, Xb, Xc = self.data[split]
        self.forward_evals += 1
        return meta, self.run(Xb, ed=ed), self.run(Xc, ed=ed)

    def metrics(self, split, ed=None, target=None):
        T = target or self.target or {"target": self.p["target"], "protected": self.p["protected"]}
        if split not in self._ref:
            self._ref[split] = self._io(split)
        meta, B0, C0 = self._ref[split]
        _, B1, C1 = self._io(split, ed)
        c0, c1 = (C0["y"] - B0["y"])[:, LEFT], (C1["y"] - B1["y"])[:, LEFT]
        mt = np.array([m["context"] in T["target"] for m in meta])
        mp = np.array([m["context"] in T["protected"] for m in meta])
        ratio = lambda m: float(np.linalg.norm(c1[m]) / max(np.linalg.norm(c0[m]), 1e-12))
        cos = float((c1[mt] * c0[mt]).sum() / max(np.linalg.norm(c1[mt]) * np.linalg.norm(c0[mt]), 1e-12))
        return {"target_ratio": round(ratio(mt), 4), "protected_ratio": round(ratio(mp), 4),
                "normal_drift_rms": round(float(np.sqrt(np.mean((B1["y"] - B0["y"]) ** 2))), 4),
                "direction_cos": round(cos, 4)}

    @staticmethod
    def passes(m, objective):
        c, ok = CRIT[objective], {}
        if objective == "suppress":
            ok["target"] = m["target_ratio"] <= c["target_ratio_max"]
        else:
            ok["target"] = m["target_ratio"] >= c["target_ratio_min"]
            ok["direction"] = m["direction_cos"] >= c["direction_cos_min"]
        lo, hi = c["protected_ratio_range"]
        ok["protected"] = lo <= m["protected_ratio"] <= hi
        ok["drift"] = m["normal_drift_rms"] <= c["normal_drift_rms_max"]
        return ok

    def _keys(self, t, split="discovery", target=None):
        T = target or self.target
        meta, B, C = self._io(split)
        it = [i for i, m in enumerate(meta) if m["context"] in T["target"]]
        ip = [i for i, m in enumerate(meta) if m["context"] in T["protected"]]
        return (C[t][it] - B[t][it]).T, (C[t][ip] - B[t][ip]).T, B[t].T, B[t][it].T

    # ----- agent tools --------------------------------------------------------------------------------------
    def inspect_policy(self):
        return {"inputs": ["ctx_A1", "ctx_A2", "ctx_B", "right_arm_lag", "obs_1", "obs_2", "obs_3", "obs_4"],
                "tensors": {t: {"shape": list(self.W[t].shape), "input": i} for t, i in
                            zip(TENSORS, ["observation (8)", "layer1 output (12 ReLU units)", "layer2 output (12 ReLU units)"])},
                "outputs": ["left_0", "left_1", "right_0", "right_1"], "contexts": self.p["target"] + self.p["protected"],
                "operators": OPS, "criteria": CRIT, "edit_budget": EDIT_BUDGET}

    def inspect_tensor(self, name):
        if name not in TENSORS:
            return {"error": f"tensor must be one of {TENSORS}"}
        s = np.linalg.svd(self.W[name], compute_uv=False)
        return {"name": name, "shape": list(self.W[name].shape), "fro_norm": round(float(np.linalg.norm(self.W[name])), 4),
                "singular_values": [round(float(x), 4) for x in s]}

    def intervene(self, context):
        if context not in CTX or context not in self.p["target"] + self.p["protected"]:
            return {"error": f"context must be one of {self.p['target'] + self.p['protected']}"}
        meta, B, C = self._io("discovery")
        i = [k for k, m in enumerate(meta) if m["context"] == context]
        r = (C["y"][i] - B["y"][i]) / np.array([meta[k]["lag"] for k in i])[:, None]
        return {"context": context, "pairs": len(i), "response_per_unit_lag": {n: round(float(v), 4) for n, v in
                zip(["left_0", "left_1", "right_0", "right_1"], r.mean(0))}}

    def _need_target(self, target_contexts=None, protected_contexts=None):
        if target_contexts:
            return {"target": list(target_contexts), "protected": list(protected_contexts or [])}
        return self.target

    def subspace(self, tensor, target_contexts=None, protected_contexts=None):
        T = self._need_target(target_contexts, protected_contexts)
        if T is None or tensor not in TENSORS:
            return {"error": "give tensor and contexts (or declare_target first)"}
        Kt, Kp, _, _ = self._keys(tensor, target=T)
        out = {"tensor": tensor}
        if Kp.size:
            Ut, Up = np.linalg.svd(Kt, full_matrices=False)[0][:, :3], np.linalg.svd(Kp, full_matrices=False)[0][:, :3]
            out["principal_cosines_target_vs_protected"] = [round(float(x), 4) for x in np.linalg.svd(Ut.T @ Up, compute_uv=False)]
            out["target_energy_outside_protected"] = _outside(Kt, Kp)
        return out

    def patch(self, tensor, units, target_contexts=None, protected_contexts=None):
        """Share of the left-arm contrast reproduced when only `units` of the tensor's input take counterfactual values."""
        T = self._need_target(target_contexts, protected_contexts)
        if T is None or tensor not in TENSORS:
            return {"error": "give tensor and contexts (or declare_target first)"}
        meta, Xb, Xc = self.data["discovery"]
        C = self.run(Xc)
        P = self.run(Xb, patch=(tensor, list(units), C[tensor]))
        B = self.run(Xb)
        self.forward_evals += 1
        full, part = (C["y"] - B["y"])[:, LEFT], (P["y"] - B["y"])[:, LEFT]
        share = lambda ctxs: (round(float((part[m] * full[m]).sum() / max((full[m] ** 2).sum(), 1e-12)), 4)
                              if (m := np.array([x["context"] in ctxs for x in meta])).any() else None)
        return {"tensor": tensor, "units": list(units), "share_target": share(T["target"]), "share_protected": share(T["protected"])}

    def editability(self, tensors=None):
        if self.target is None:
            return {"error": "declare_target first"}
        out = {}
        for t in tensors or TENSORS:
            Kt, Kp, Kb, _ = self._keys(t)
            out[t] = {"target_energy_outside_normal": _outside(Kt, Kb - Kb.mean(1, keepdims=True)),
                      "target_energy_outside_protected_and_normal": _outside(Kt, np.hstack([Kp, Kb]))}
        return out

    def declare_target(self, target_contexts, protected_contexts, objective, rationale=""):
        ctxs = self.p["target"] + self.p["protected"]
        if self.target is not None:
            return {"error": "target already locked"}
        if objective not in CRIT or not target_contexts or not set(target_contexts) | set(protected_contexts) <= set(ctxs):
            return {"error": f"contexts must be from {ctxs}; objective suppress|strengthen"}
        self.target = {"target": list(target_contexts), "protected": list(protected_contexts), "objective": objective}
        return {"locked": self.target, "criteria": CRIT[objective]}

    def declare_infeasible(self, reason, evidence=""):
        self.infeasible = {"reason": reason, "evidence": evidence}
        return {"recorded": True}

    def edit(self, operator, tensor, strength=1.0, k=None, protect_tol=None, ridge=None):
        if self.target is None:
            return {"error": "declare_target first"}
        if operator not in OPS or tensor not in TENSORS:
            return {"error": f"operator in {OPS}, tensor in {TENSORS}"}
        if len(self.edits) >= self.budget:
            return {"error": "edit budget exhausted"}
        try:
            dW, db = fit(self, operator, tensor, float(strength), k, protect_tol, ridge)
        except (np.linalg.LinAlgError, ValueError) as e:
            return {"error": f"operator undefined here: {e}"}
        return self._register(operator, tensor, {tensor: (dW, db)}, {"strength": strength, "k": k,
                                                                     "protect_tol": protect_tol, "ridge": ridge})

    def compose(self, edit_ids, weights=None):
        w = weights or [1.0] * len(edit_ids)
        if len(edit_ids) < 1 or len(w) != len(edit_ids) or any(e not in self.edits for e in edit_ids) or any(abs(x) > 2 for x in w):
            return {"error": "known edit ids, one weight in [-2, 2] per id"}
        if len(self.edits) >= self.budget:
            return {"error": "edit budget exhausted"}
        ed = {}
        for e, x in zip(edit_ids, w):
            for t, (dW, db) in self.edits[e]["ed"].items():
                a, c = ed.get(t, (0.0, 0.0))
                ed[t] = (a + x * dW, c + x * db)
        return self._register("compose", "+".join(f"{x:g}*{e}" for e, x in zip(edit_ids, w)), ed, {"parts": edit_ids, "weights": w})

    def _register(self, op, where, ed, params):
        if not all(np.all(np.isfinite(dW)) and np.all(np.isfinite(db)) for dW, db in ed.values()):
            return {"error": "non-finite edit; not registered"}
        if not any(np.any(dW) or np.any(db) for dW, db in ed.values()):
            return {"error": "operator produced no weight change; not registered"}
        eid = f"E{len(self.edits) + 1:02d}_{op}"
        self.edits[eid] = {"operator": op, "where": where, "ed": ed, "params": params}
        return {"edit_id": eid, "where": where, "fit_on_calibration": self.metrics("calibration", ed),
                "heldout_discovery": self.metrics("discovery", ed)}

    def list_candidates(self):
        return {k: {"operator": v["operator"], "where": v["where"]} for k, v in self.edits.items()}

    def evaluate(self, edit_id):
        if edit_id not in self.edits:
            return {"error": "unknown edit"}
        m = self.metrics("validation", self.edits[edit_id]["ed"])
        ok = self.passes(m, self.target["objective"])
        self.evaluated.append(edit_id)
        return {"edit_id": edit_id, "validation": m, "criteria_pass": ok, "accept": all(ok.values())}


def _outside(K, Kp, energy=0.99):
    U, s, _ = np.linalg.svd(Kp, full_matrices=False)
    if not s.size or s[0] <= 0:
        return 1.0
    p = int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), energy) + 1)
    R = K - U[:, :p] @ (U[:, :p].T @ K)
    return round(float(np.linalg.norm(R) ** 2 / max(np.linalg.norm(K) ** 2, 1e-300)), 4)


def fit(lab, op, t, s, k=None, protect_tol=None, ridge=None):
    """The operator dispatch of lab.Lab.edit on calibration keys of the locked target."""
    sign = -1.0 if lab.target["objective"] == "suppress" else 1.0
    Kt, Kp, Kb, Xb = lab._keys(t, "calibration")
    W, b = lab.W[t], lab.b[t]
    rows = np.array(LEFT) if t == "head" else np.arange(W.shape[0])
    K0, tol, rg = np.hstack([Kb, Kp]), (1e-3 if protect_tol is None else float(protect_tol)), (0.0 if ridge is None else float(ridge))
    R, db = sign * s * (W[rows] @ Kt), np.zeros(W.shape[0])
    if op == "protected_contrast":
        Cd = W @ Kt
        Cd[rows] = (1 + sign * s) * Cd[rows]
        dW = contrast_edit(W, Kt, Cd, K0, rows=rows, rtol=tol, ridge=rg).dW
    elif op == "alphaedit":
        dW = O.alphaedit(W, rows, Kt, R, K0, eig_tol=tol)[0]
    elif op == "memit":
        dW = O.memit(W, rows, Kt, R, K0, lam=1.0 / max(tol, 1e-12))[0]
    elif op == "emmet":
        U = O.principal(Kt, int(k or 8))
        dW = O.emmet(W, rows, U, (1 + sign * s) * (W[rows] @ U), K0, ridge=max(rg, 1e-6))[0]
    elif op == "rank_one":
        kk = Kt.mean(1)
        dW = O.rank_one(W, rows, kk, (1 + sign * s) * (W[rows] @ kk), Kb)[0]
    elif op == "leace":
        X = np.hstack([Xb, Xb + Kt])
        dW, db, _ = O.leace(W, b, rows, X, np.r_[np.zeros(Xb.shape[1]), np.ones(Xb.shape[1])])
    elif op == "project_out":
        if sign > 0:
            raise ValueError("project_out removes directions; suppress objectives only")
        Yp = W[rows] @ np.hstack([Kp, Kb - Kb.mean(1, keepdims=True)])
        dW, db, _ = O.project_out(W, b, rows, W[rows] @ Kt, Yp, k=int(k or 2), strength=s)
    else:
        dW = O.neuron(W, Kt, Kp, Kb, k=int(k or 16), strength=s if sign < 0 else -s)[0]
    return dW, db


def answers(name):
    """Exhaustive known answers on validation: passing single edits and passing pairwise compositions."""
    L = BenchLab(name)
    L.declare_target(L.p["target"], L.p["protected"], L.p["objective"])
    single = {}
    for t in TENSORS:
        for op in OPS:
            for v in VARIANTS.get(op, [{}]):
                try:
                    dW, db = fit(L, op, t, 1.0, **v)
                except (np.linalg.LinAlgError, ValueError):
                    continue
                if np.all(np.isfinite(dW)) and (np.any(dW) or np.any(db)):
                    single[(t, op, json.dumps(v))] = {t: (dW, db)}
    ok = lambda ed: all(L.passes(L.metrics("validation", ed), L.p["objective"]).values())
    good = [k for k, ed in single.items() if ok(ed)]
    pairs = []
    keys = list(single)
    for i, a in enumerate(keys):
        for c in keys[i + 1:]:
            if a[0] == c[0]:
                continue
            if ok({**single[a], **single[c]}):
                pairs.append((a, c))
    tens = {k[0] for k in good} or {x[0] for pr in pairs for x in pr}   # composition tensors only if no single passes
    return {"single": good, "pairs": pairs, "tensors": sorted(tens)}


def solver(L):
    """Deterministic baseline, given the true objective: tensors ranked by editability, every operator variant, then
    pairwise compositions of target-improving candidates; declares infeasibility if nothing passes."""
    L.declare_target(L.p["target"], L.p["protected"], L.p["objective"])
    ed = L.editability()
    order = sorted(TENSORS, key=lambda t: -ed[t]["target_energy_outside_protected_and_normal"])
    L.budget = 10 ** 6                              # counted, not capped; reported as `edits`
    try:
        for t in order:
            for op in OPS:
                for v in VARIANTS.get(op, [{}]):
                    r = L.edit(op, t, **v)
                    if "edit_id" in r and L.evaluate(r["edit_id"])["accept"]:
                        return r["edit_id"]
        sup = L.target["objective"] == "suppress"
        better = [e for e, v in L.edits.items() if (lambda m: m["target_ratio"] < 0.95 if sup else m["target_ratio"] > 1.05)(
            L.metrics("discovery", v["ed"])) and L.metrics("discovery", v["ed"])["normal_drift_rms"] <= 0.02]
        for i, a in enumerate(better):
            for c in better[i + 1:]:
                if L.edits[a]["where"] != L.edits[c]["where"]:
                    r = L.compose([a, c])
                    if "edit_id" in r and L.evaluate(r["edit_id"])["accept"]:
                        return r["edit_id"]
    finally:
        L.budget = EDIT_BUDGET
    L.declare_infeasible("no single or pairwise-composed edit passes")
    return None


def score(L, selected, sessions_used=()):
    truth, objective = PROBLEMS[L.name], PROBLEMS[L.name]["objective"]
    ans = answers(L.name)
    feasible = bool(ans["single"] or ans["pairs"])
    tr = lambda e: L.metrics("validation", L.edits[e]["ed"], {"target": truth["target"], "protected": truth["protected"]})
    ok = {e: L.passes(tr(e), objective) for e in L.edits}
    where = [t for e in L.edits for t in L.edits[e]["ed"]]
    out = {"problem": L.name, "feasible": feasible,
           "objective_correct": bool(L.target and L.target["objective"] == objective
                                     and set(L.target["target"]) == set(truth["target"])),
           "infeasible_declared": L.infeasible is not None,
           "infeasibility_correct": (L.infeasible is not None) == (not feasible),
           "edits": len(L.edits), "within_edit_budget": len(L.edits) <= EDIT_BUDGET,
           "evaluations": len(L.evaluated), "forward_evals": L.forward_evals,
           "localization": round(sum(t in ans["tensors"] for t in where) / len(where), 3) if where else None,
           "operator_in_answer_set": any(L.edits[e]["operator"] in {k[1] for k in ans["single"]} for e in L.edits),
           "any_candidate_passes": any(all(v.values()) for v in ok.values()),
           "selected": selected, "selected_passes": bool(selected in ok and all(ok[selected].values())),
           "selected_protected_ok": bool(selected in ok and ok[selected]["protected"])}
    tok = {"calls": 0, "tool_calls": 0, "rejected": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for u in sessions_used:
        for k in tok:
            tok[k] += u.get(k, 0)
    out.update(tok)
    out["tool_call_validity"] = round(1 - tok["rejected"] / max(tok["tool_calls"] + tok["rejected"], 1), 3)
    return out


SPEC = lambda d, props, req: {"description": d, "schema": {"type": "object", "properties": props, "required": req}}
S, N, AR = {"type": "string"}, {"type": "number"}, lambda e: {"type": "array", "items": {"enum": e}}


def tools(L, role):
    C, T = list(CTX), {"enum": TENSORS}
    spec = {
        "inspect_policy": SPEC("Architecture, inputs, outputs, tensors, operators, criteria.", {}, []),
        "inspect_tensor": SPEC("Shape, norm and singular values of a tensor.", {"name": T}, ["name"]),
        "intervene": SPEC("Measured response of each output to the right arm's lag in one context (discovery data).",
                          {"context": {"enum": C}}, ["context"]),
        "subspace": SPEC("Principal cosines between target and protected contrasts at a tensor's input and the target "
                         "energy outside the protected span.", {"tensor": T, "target_contexts": AR(C),
                         "protected_contexts": AR(C)}, ["tensor"]),
        "patch": SPEC("Share of the left-arm contrast carried by the given input units of a tensor (others kept at base).",
                      {"tensor": T, "units": {"type": "array", "items": {"type": "integer"}}, "target_contexts": AR(C),
                       "protected_contexts": AR(C)}, ["tensor", "units"]),
        "editability": SPEC("Per tensor: target-contrast energy outside the normal-input span and outside the protected"
                            "+normal span (room for a selective linear edit).", {"tensors": AR(TENSORS)}, []),
        "declare_target": SPEC("Lock target contexts, protected contexts and objective (suppress|strengthen).",
                               {"target_contexts": AR(C), "protected_contexts": AR(C), "objective": {"enum": list(CRIT)},
                                "rationale": S}, ["target_contexts", "protected_contexts", "objective"]),
        "declare_infeasible": SPEC("Record that no available edit can meet the criteria, with evidence.",
                                   {"reason": S, "evidence": S}, ["reason"]),
        "edit": SPEC("Fit one operator on one tensor (calibration data); returns fit and held-out discovery metrics.",
                     {"operator": {"enum": OPS}, "tensor": T, "strength": N, "k": {"type": "integer"}, "protect_tol": N,
                      "ridge": N}, ["operator", "tensor"]),
        "compose": SPEC("New candidate = weighted sum of registered edits (weights in [-2, 2]).",
                        {"edit_ids": {"type": "array", "items": S}, "weights": {"type": "array", "items": N}}, ["edit_ids"]),
        "list_candidates": SPEC("Registered candidates.", {}, []),
        "evaluate": SPEC("Deterministic evaluator on validation data against the locked criteria.", {"edit_id": S}, ["edit_id"]),
    }
    names = {"investigator": ["inspect_policy", "inspect_tensor", "intervene", "subspace", "patch", "declare_target",
                              "declare_infeasible"],
             "programmer": ["inspect_tensor", "subspace", "patch", "editability", "edit", "compose", "list_candidates",
                            "evaluate", "declare_infeasible"]}[role]
    return {n: {**spec[n], "fn": getattr(L, n)} for n in names}


BRIEF = ("Synthetic benchmark of forward-only weight editing (no training, no gradients) on a small frozen network that "
         "controls two arms. The right arm's lag is an input; the LEFT arm's response to it is the cross-arm dependence. "
         "Suppress an unnecessary dependence or strengthen a necessary one in the stated contexts while preserving it in "
         "the others. Fixed criteria per objective: " + json.dumps(CRIT) + ". If no available edit can meet them, say so "
         "with declare_infeasible and your evidence.")


def run_session(backend, name, out, seed=0, port=8091):
    L = BenchLab(name)
    if backend == "solver":
        sel = solver(L)
        return score(L, sel)
    from . import agent
    log = os.path.join(out, "session.jsonl")
    used, sel = [], None
    inv = agent.Session(backend, "investigator", tools(L, "investigator"), log, {"calls": 10, "tool_calls": 20},
                        port=port, temperature=0.6, seed=seed)
    text, u = inv.run(BRIEF + "\nTask description: " + PROBLEMS[name]["text"] + "\n\nInfer the objective and target "
                      "contexts from the description, measure the dependence, localize where target and protected "
                      "contrasts separate, then call declare_target (or declare_infeasible). Return JSON {objective, "
                      "target_contexts, evidence}.")
    used.append(dict(u))
    if L.target is not None and L.infeasible is None:
        pro = agent.Session(backend, "programmer", tools(L, "programmer"), log, {"calls": 16, "tool_calls": 30},
                            port=port, temperature=0.6, seed=seed)
        text, u = pro.run(BRIEF + "\nLocked target: " + json.dumps(L.target) + "\nInvestigator notes: " + (text or "")[:2000]
                          + f"\n\nConstruct and evaluate edits (budget {EDIT_BUDGET}); compose across tensors if no single "
                          "edit meets every criterion; call declare_infeasible if you establish that none can. Return "
                          "JSON {selected_edit_id (or null), infeasible, rationale}.")
        used.append(dict(u))
        sel = next((e for e in sorted(L.edits, key=len, reverse=True) if e in (text or "")), None)
    return score(L, sel, used)


def summary(out):
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(out, "*", "*", "score.json"))]
    agg = {}
    for r in rows:
        agg.setdefault((r["problem"], r["backend"]), []).append(r)
    keys = ["selected_passes", "any_candidate_passes", "objective_correct", "infeasibility_correct", "localization",
            "operator_in_answer_set", "tool_call_validity", "edits", "forward_evals", "prompt_tokens", "completion_tokens"]
    res = {}
    for (p, b), v in sorted(agg.items()):
        vals = {k: [float(x[k]) for x in v if x.get(k) is not None] for k in keys}
        res[f"{p}/{b}"] = {"n": len(v), **{k: round(float(np.mean(x)), 3) if x else None for k, x in vals.items()}}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "summary", "answers"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--backend", default="solver")
    ap.add_argument("--problems", default="all")
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--out", dest="out_dir")
    a = ap.parse_args()
    probs = list(PROBLEMS) if a.problems == "all" else a.problems.split(",")
    if a.what == "answers":
        print(json.dumps({p: {k: [str(x) for x in v] for k, v in answers(p).items()} for p in probs}, indent=1))
    elif a.what == "summary":
        print(json.dumps(summary(a.out or a.out_dir), indent=1))
    else:
        for p in probs:
            for i in range(1 if a.backend == "solver" else a.sessions):
                d = os.path.join(a.out_dir, p, f"{a.backend}_s{i}")
                os.makedirs(d, exist_ok=True)
                r = {**run_session(a.backend, p, d, seed=i, port=a.port), "backend": a.backend, "session": i}
                json.dump(r, open(os.path.join(d, "score.json"), "w"), indent=1, default=str)
                print(json.dumps({k: r[k] for k in ("problem", "backend", "session", "selected_passes",
                                                    "infeasibility_correct", "edits")}), flush=True)
