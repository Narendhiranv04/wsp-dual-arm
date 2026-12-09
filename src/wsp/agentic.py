"""Agent-driven WSP case: whitelisted tools over recorded experiments, the operator library and a fixed evaluator.

Roles (agent.ROLES): analyst -> investigator -> programmer -> evaluator. Agents see only discovery data and edit
diagnostics; calibration pairs are used by the numerical tools to compute edits; validation is used only by the
deterministic evaluator against configs/acceptance.yml; final-test seeds are never touched here.
Data locations are resolved under $WSP_WORK_ROOT (never hardcoded in Git).
"""
import glob
import json
import os
import time

import numpy as np
import yaml

from . import agent, contrast as C, operators as O
from .edit import contrast_edit

ROOT = os.environ.get("WSP_WORK_ROOT", ".")
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CRIT = yaml.safe_load(open(os.path.join(REPO, "configs", "acceptance.yml")))
HEAD = "model.action_head"


def _jsonl(pattern):
    return [json.loads(line) for f in sorted(glob.glob(pattern)) for line in open(f) if line.startswith("{")]


def _ci(x, seed=0):
    x = np.asarray([v for v in x if v is not None], float)
    if x.size == 0:
        return None
    bs = np.random.default_rng(seed).choice(x, (4000, x.size)).mean(1)
    return {"mean": round(float(x.mean()), 3), "ci95": [round(float(np.percentile(bs, 2.5)), 3),
                                                        round(float(np.percentile(bs, 97.5)), 3)], "n": int(x.size)}


class Case:
    """Holds the policy, data and candidate edits for one task/checkpoint."""

    def __init__(self, task, checkpoint, log_dir):
        from . import policy as P
        self.task, self.checkpoint, self.log_dir = task, checkpoint, log_dir
        self.pol, self.pre, self.post = P.load(checkpoint, "act")
        self.W0 = dict(self.pol.named_parameters())[f"{HEAD}.weight"].detach().double().cpu().numpy()
        self.b0 = dict(self.pol.named_parameters())[f"{HEAD}.bias"].detach().double().cpu().numpy()
        p3 = os.path.join(ROOT, "runs", "p3")
        self.disc = C.load_pairs(sorted(glob.glob(f"{p3}/cp_pairs/{task}_s*_pairs.npz")))
        self.cal = C.load_pairs(sorted(glob.glob(f"{p3}/cp_pairs_cal/{task}_s*_pairs.npz")))
        self.val = C.load_pairs(sorted(glob.glob(f"{p3}/cp_pairs_val/{task}_s*_pairs.npz")))
        self.edits, self.budget = {}, {"candidate_edits": 0, "closed_loop": 0}
        os.makedirs(log_dir, exist_ok=True)

    # ----- analyst tools -------------------------------------------------------------------------------------
    def inspect_policy(self):
        cfg = self.pol.config
        mods = {}
        for n, p in self.pol.named_parameters():
            top = ".".join(n.split(".")[:3])
            mods[top] = mods.get(top, 0) + p.numel()
        return {"type": "ACT (LeRobot)", "params_total": int(sum(mods.values())),
                "inputs": {k: list(v.shape) for k, v in cfg.input_features.items()},
                "action_dim": int(cfg.output_features["action"].shape[0]),
                "action_layout": "[left_joint_0..6, left_gripper, right_joint_0..6, right_gripper]",
                "chunk_size": cfg.chunk_size, "executed_per_query": 30, "encoder_layers": cfg.n_encoder_layers,
                "decoder_layers": cfg.n_decoder_layers, "dim_model": cfg.dim_model,
                "notes": ["both arms' joint states enter as ONE token via encoder_robot_state_input_proj (16->512)",
                          "three camera images -> ResNet-18 feature tokens, shared by both arms",
                          "action_head: Linear(512 -> 16) applied to each of the chunk tokens (affine, last layer)",
                          "actions are normalized (MEAN_STD); physical = mean + std * output"],
                "module_param_counts": {k: v for k, v in sorted(mods.items(), key=lambda kv: -kv[1])[:14]}}

    def inspect_tensor(self, name):
        p = dict(self.pol.named_parameters()).get(name)
        if p is None:
            return {"error": f"unknown tensor {name}"}
        a = p.detach().double().cpu().numpy()
        out = {"name": name, "shape": list(a.shape), "dtype": str(p.dtype), "fro_norm": float(np.linalg.norm(a))}
        if a.ndim == 2:
            out["top_singular_values"] = np.round(np.linalg.svd(a, compute_uv=False)[:8], 4).tolist()
            out["row_norms"] = np.round(np.linalg.norm(a, axis=1), 4).tolist()[:32]
        return out

    # ----- investigator tools --------------------------------------------------------------------------------
    def measure_coordination(self, probe):
        p2 = os.path.join(ROOT, "runs", "p2")
        if probe == "carry_pot_approach_hold":
            rows, out = _jsonl(f"{p2}/cp_approach_*.jsonl"), {}
            for arm, other in (("left", "right"), ("right", "left")):
                for d in (30, 60):
                    inh = [(r["tests"][f"hold_{arm}_{d}"][f"grasp_{other}"] - r["sham"][f"grasp_{other}"]) / d
                           for r in rows if r["sham"][f"grasp_{other}"] is not None
                           and r["tests"][f"hold_{arm}_{d}"][f"grasp_{other}"] is not None]
                    out[f"hold_{arm}_{d // 30}s"] = {"other_arm_grasp_delay_inheritance": _ci(inh)}
            out["sham_success"] = f"{sum(r['sham']['success'] for r in rows)}/{len(rows)}"
            out["definition"] = "inheritance = (other arm grasp step under hold - in sham) / hold steps; 0 = none"
            return out
        if probe == "carry_pot_physical_necessity":
            rows = [r for r in _jsonl(f"{p2}/cp_necessity.jsonl") if r["replay"]["success"]]
            agg = {}
            for r in rows:
                for k, v in r["tests"].items():
                    key = "other_arm_lifts_on_schedule" if not k.endswith("after_grasp") else "other_arm_grasps_on_time_waits_before_lift"
                    agg.setdefault(key, []).append(v["success"])
            return {k: f"{sum(v)}/{len(v)} succeed" for k, v in agg.items()} | {
                "method": "open-loop replay of recorded commands; one arm shifted by 1-2 s"}
        if probe == "transfer_gate_receiver_hold":
            rows, ev = _jsonl(f"{p2}/tg_stage_*.jsonl"), []
            for r in rows:
                for k, v in r["tests"].items():
                    if k.startswith("event"):
                        e = v["events"]
                        ev.append({"hold_s": int(k.split("_")[-1]) // 30, "premature": e["premature_release"],
                                   "release_after_receiver_grasp": None if None in (e["giver_release"], e["receiver_grasp"])
                                   else e["giver_release"] - e["receiver_grasp"]})
            return {"n_holds": len(ev), "premature_releases": sum(e["premature"] for e in ev),
                    "release_after_receiver_grasp_steps": _ci([e["release_after_receiver_grasp"] for e in ev])}
        return {"error": "probe must be carry_pot_approach_hold | carry_pot_physical_necessity | transfer_gate_receiver_hold"}

    def compare_counterfactuals(self, lagging_arm):
        meta, _ = self.disc
        out = {}
        for ph in ("approach", "carry"):
            for lag in (30, 60):
                sel = [m for m in meta if m["lagging_arm"] == lagging_arm and m["lag"] == lag and m["phase"] == ph]
                if sel:
                    med = lambda k: round(float(np.median([m[k] for m in sel])), 3)
                    out[f"{ph}_lag{lag // 30}s"] = {"n_pairs": len(sel), "other_arm_response_rad": med("resp"),
                                                   "max_other_state_diff_rad": float(max(m["other_state_diff"] for m in sel)),
                                                   "attribution_rad": {k[5:]: med(k) for k in sel[0] if k.startswith("attr_")}}
        out["definition"] = ("pairs differ only in the lagging arm's configuration (rendered); response = max |change| "
                             "of the other arm's executed 30-step joint plan; attribution = response when only that "
                             "input of the counterfactual is patched into the base observation")
        return out

    def subspace_analysis(self, lagging_arm):
        meta, A = self.disc
        rows = np.array(next(m for m in meta if m["lagging_arm"] == lagging_arm)["other_rows"])
        sel = lambda ph: [i for i, m in enumerate(meta) if m["lagging_arm"] == lagging_arm and m["phase"] == ph]
        Ha, Hk = C.columns(A["cf_h"] - A["base_h"], sel("approach")), C.columns(A["cf_h"] - A["base_h"], sel("carry"))
        Hb = C.columns(A["base_h"], list(range(len(meta))))
        Ya = self.W0[rows] @ Ha
        Ua, sa, _ = np.linalg.svd(Ha, full_matrices=False)
        Ub, sb, _ = np.linalg.svd(Hb, full_matrices=False)
        energy = np.cumsum(sa ** 2) / (sa ** 2).sum()
        out = {"layer_input_dim": int(Ha.shape[0]), "approach_contrast_cols": int(Ha.shape[1]),
               "approach_dims_for_90pct_energy": int(np.searchsorted(energy, 0.9) + 1),
               "normal_activation_effective_rank_99pct": int(np.searchsorted(np.cumsum(sb ** 2) / (sb ** 2).sum(), 0.99) + 1)}
        k = out["approach_dims_for_90pct_energy"]
        for kb in (16, 64, 128):
            P = Ub[:, :kb]
            out[f"approach_contrast_energy_outside_top{kb}_normal_dirs"] = round(float(
                np.linalg.norm(Ha - P @ (P.T @ Ha)) ** 2 / np.linalg.norm(Ha) ** 2), 3)
        if Hk.size:
            Uk, _, _ = np.linalg.svd(Hk, full_matrices=False)
            cos = np.linalg.svd(Ua[:, :k].T @ Uk[:, :min(k, Uk.shape[1])], compute_uv=False)
            out["principal_cosines_approach_vs_carry_contrast"] = np.round(cos[:6], 3).tolist()
        out["other_arm_output_contrast_rms"] = round(float(np.sqrt((Ya ** 2).mean())), 4)
        return out

    # ----- programmer tools ----------------------------------------------------------------------------------
    def construct_weight_edit(self, operator, lagging_arm, strength=None, protect_tol=None, ridge=None):
        strength = 1.0 if strength is None else float(strength)
        protect_tol = 1e-3 if protect_tol is None else float(protect_tol)
        ridge = 0.0 if ridge is None else float(ridge)
        if self.budget["candidate_edits"] >= CRIT[f"{self.task}_act_independent_approach"]["budgets"]["candidate_edits"]:
            return {"error": "candidate-edit budget exhausted"}
        meta, A = self.cal
        rows = np.array(next(m for m in meta if m["lagging_arm"] == lagging_arm)["other_rows"])
        sel = [i for i, m in enumerate(meta) if m["lagging_arm"] == lagging_arm]
        tgt = [i for i in sel if meta[i]["phase"] == "approach"]
        keep = [i for i in sel if meta[i]["phase"] == "carry"]
        Hc = C.columns(A["cf_h"] - A["base_h"], tgt)
        Hb = C.columns(A["base_h"], list(range(len(meta))))
        Hk = C.columns(A["cf_h"] - A["base_h"], keep)
        K0 = np.hstack([Hb, Hk])
        R = -strength * (self.W0[rows] @ Hc)
        db, info = np.zeros_like(self.b0), {}
        if operator == "protected_contrast":
            Cd = self.W0 @ Hc
            Cd[rows] = (1 - strength) * Cd[rows]
            rep = contrast_edit(self.W0, Hc, Cd, K0, rows=rows, rtol=protect_tol, ridge=ridge)
            dW, info = rep.dW, {"status": rep.status, "protected_rank": rep.protected_rank,
                                "editable_rank": rep.editable_rank, "notes": rep.notes}
        elif operator == "alphaedit":
            dW, info = O.alphaedit(self.W0, rows, Hc, R, K0, eig_tol=protect_tol)
        elif operator == "memit":
            dW, info = O.memit(self.W0, rows, Hc, R, K0, lam=1.0 / max(protect_tol, 1e-12))
        elif operator == "rank_one":
            k = Hc.mean(1)
            dW, info = O.rank_one(self.W0, rows, k, (1 - strength) * (self.W0[rows] @ k), Hb)
        elif operator == "leace":
            X = np.hstack([C.columns(A["base_h"], tgt), C.columns(A["cf_h"], tgt)])
            z = np.r_[np.zeros(Hc.shape[1]), np.ones(Hc.shape[1])]
            dW, db, info = O.leace(self.W0, self.b0, rows, X, z)
        else:
            return {"error": "operator must be protected_contrast | alphaedit | memit | rank_one | leace"}
        self.budget["candidate_edits"] += 1
        eid = f"E{len(self.edits) + 1:02d}_{operator}_{lagging_arm}"
        self.edits[eid] = {"dW": dW, "db": db, "operator": operator, "lagging_arm": lagging_arm, "rows": rows.tolist(),
                           "strength": strength, "protect_tol": protect_tol, "ridge": ridge}
        pred_cal = C.evaluate_head_edit(self.W0, dW, meta, A, lagging_arm)
        pred_disc = C.evaluate_head_edit(self.W0, dW, *self.disc, lagging_arm)
        return {"edit_id": eid, "operator": operator, "tensor": f"{HEAD}.weight" + (" and .bias" if db.any() else ""),
                "rows_changed": rows.tolist(), "changed_scalars": int(np.count_nonzero(dW) + np.count_nonzero(db)),
                "changed_fraction_of_policy": float((np.count_nonzero(dW) + np.count_nonzero(db)) /
                                                    sum(p.numel() for p in self.pol.parameters())),
                "rel_fro_norm": float(np.linalg.norm(dW) / np.linalg.norm(self.W0)),
                "effective_rank": int(np.linalg.matrix_rank(dW, tol=1e-9 * max(np.abs(dW).max(), 1e-300))),
                "solver_info": {k: (v if not isinstance(v, np.ndarray) else None) for k, v in info.items()},
                "predicted_on_calibration_fit": pred_cal, "predicted_on_discovery_heldout": pred_disc}

    def compose_edits(self, edit_ids):
        ids = [e for e in edit_ids if e in self.edits]
        rows = [set(self.edits[e]["rows"]) for e in ids]
        if len(ids) < 2 or any(rows[i] & rows[j] for i in range(len(ids)) for j in range(i + 1, len(ids))):
            return {"error": "need >= 2 known edits with disjoint rows"}
        eid = "C_" + "+".join(ids)
        self.edits[eid] = {"dW": sum(self.edits[e]["dW"] for e in ids), "db": sum(self.edits[e]["db"] for e in ids),
                           "operator": "compose", "parts": ids, "lagging_arm": "both",
                           "rows": sorted(set().union(*rows))}
        return {"edit_id": eid, "parts": ids, "rows_changed": self.edits[eid]["rows"]}

    # ----- evaluator (deterministic) -------------------------------------------------------------------------
    def evaluate_candidate(self, edit_id, closed_loop=None):
        closed_loop = bool(closed_loop)
        e = self.edits.get(edit_id)
        if e is None:
            return {"error": "unknown edit"}
        crit = CRIT[f"{self.task}_act_independent_approach"]
        arms = ["left", "right"] if e["lagging_arm"] == "both" else [e["lagging_arm"]]
        off = {a: C.evaluate_head_edit(self.W0, e["dW"], *self.val, a) for a in arms}
        ok = {a: {"approach": off[a]["approach"]["ratio"] <= crit["offline"]["approach_contrast_ratio_max"],
                  "carry": off[a].get("carry", {"ratio": 1})["ratio"] >= crit["offline"]["carry_contrast_ratio_min"],
                  "drift": off[a]["normal_drift_rms"] <= crit["offline"]["normal_drift_rms_max"]} for a in arms}
        res = {"edit_id": edit_id, "split": "validation", "offline": off, "offline_pass": ok,
               "offline_accept": all(all(v.values()) for v in ok.values())}
        if closed_loop:
            if self.budget["closed_loop"] >= crit["budgets"]["closed_loop_evaluations"]:
                res["closed_loop"] = {"error": "closed-loop budget exhausted"}
            else:
                self.budget["closed_loop"] += 1
                res["closed_loop"] = self.closed_loop(edit_id)
        e["evaluation"] = res
        return res

    def closed_loop(self, edit_id, seeds=(300, 316), hold=60):
        """Save the edited copy, reload it independently, run paired validation rollouts, compare to the original."""
        from . import duobench as D, policy as P
        e = self.edits[edit_id]
        pol, _, _ = P.load(self.checkpoint, "act")
        P.write_tensor(pol, f"{HEAD}.weight", e["dW"])
        if np.any(e["db"]):
            P.write_tensor(pol, f"{HEAD}.bias", e["db"])
        out_dir = os.path.join(ROOT, "models", "edited", f"{self.task}_{edit_id}")
        rec = P.save_edited(pol, self.checkpoint, out_dir, {"edit_id": edit_id, "operator": e["operator"],
                                                            "tensor": HEAD, "rows": e["rows"]})
        pol2, pre2, post2 = P.load(out_dir, "act")                  # independent reload
        changed = P.changed_params(P.load(self.checkpoint, "act")[0], pol2)
        env = D.make_env(self.task)
        orig = {r["seed"]: r for r in _jsonl(os.path.join(ROOT, "runs", "p4", "val_orig_*.jsonl"))}
        rows = []
        for s in range(*seeds):
            if s not in orig:
                continue
            sham = D.rollout(pol2, pre2, post2, self.task, s, env=env)
            r = {"seed": s, "sham": D.summary(sham), "tests": {}}
            for arm in D.ARMS:
                held = D.rollout(pol2, pre2, post2, self.task, s, hold=(arm, 0, hold), env=env)
                r["tests"][f"hold_{arm}_0_{hold}"] = D.summary(held)
            rows.append(r)
            with open(os.path.join(self.log_dir, f"{edit_id}_val.jsonl"), "a") as f:
                f.write(json.dumps(r, default=str) + "\n")

        def inh(src, arm, other):
            return [(x["tests"][f"hold_{arm}_0_{hold}"][f"grasp_{other}"] - x["sham"][f"grasp_{other}"]) / hold
                    for x in src if x["sham"][f"grasp_{other}"] is not None
                    and x["tests"][f"hold_{arm}_0_{hold}"][f"grasp_{other}"] is not None]
        o_rows = [orig[r["seed"]] for r in rows]
        summary = {"n_seeds": len(rows), "reloaded_sha256": rec["edited_sha256"], "changed_params": changed,
                   "nominal_success_edited": sum(r["sham"]["success"] for r in rows),
                   "nominal_success_original": sum(r["sham"]["success"] for r in o_rows)}
        for arm, other in (("left", "right"), ("right", "left")):
            summary[f"inheritance_hold_{arm}"] = {"original": _ci(inh(o_rows, arm, other)), "edited": _ci(inh(rows, arm, other))}
            summary[f"success_hold_{arm}"] = {"original": sum(x["tests"][f"hold_{arm}_0_{hold}"]["success"] for x in o_rows),
                                              "edited": sum(x["tests"][f"hold_{arm}_0_{hold}"]["success"] for x in rows)}
        return summary


TOOL_SPECS = {
    "inspect_policy": ("Architecture map of the pretrained policy (modules, inputs, action layout).", {}),
    "inspect_tensor": ("Shape, norms and singular values of one named parameter tensor.", {"name": {"type": "string"}}),
    "measure_coordination": ("Aggregated discovery-split measurements of a coordination probe.",
                             {"probe": {"enum": ["carry_pot_approach_hold", "carry_pot_physical_necessity",
                                                 "transfer_gate_receiver_hold"]}}),
    "compare_counterfactuals": ("Exact rendered counterfactual contrasts and input attribution (discovery split).",
                                {"lagging_arm": {"enum": ["left", "right"]}}),
    "subspace_analysis": ("Geometry of the contrast at the action-head input: dimensionality, overlap with normal "
                          "activations and with necessary carry-phase contrasts (discovery split).",
                          {"lagging_arm": {"enum": ["left", "right"]}}),
    "construct_weight_edit": ("Compute an edit of the action head rows of the arm that responds to `lagging_arm`, "
                              "fitted on calibration pairs; returns size, rank and predicted effects.",
                              {"operator": {"enum": ["protected_contrast", "alphaedit", "memit", "rank_one", "leace"]},
                               "lagging_arm": {"enum": ["left", "right"]},
                               "strength": {"type": ["number", "null"], "description": "fraction of the contrast to remove (0-1)"},
                               "protect_tol": {"type": ["number", "null"], "description": "protection threshold: relative "
                                               "singular-value cutoff (contrast), eigen cutoff (alphaedit), 1/lambda (memit)"},
                               "ridge": {"type": ["number", "null"], "description": "ridge for protected_contrast; larger = "
                                         "smaller weight change, less exact target"}}),
    "compose_edits": ("Sum candidate edits that change disjoint rows into one candidate.",
                      {"edit_ids": {"type": "array", "items": {"type": "string"}}}),
    "evaluate_candidate": ("Deterministic evaluator on the validation split against fixed acceptance criteria; "
                           "closed_loop=true saves, reloads and runs paired rollouts (budget 2).",
                           {"edit_id": {"type": "string"}, "closed_loop": {"type": ["boolean", "null"]}}),
}
ROLE_TOOLS = {"analyst": ["inspect_policy", "inspect_tensor"],
              "investigator": ["measure_coordination", "compare_counterfactuals", "subspace_analysis"],
              "programmer": ["subspace_analysis", "inspect_tensor", "construct_weight_edit", "compose_edits"],
              "evaluator": ["evaluate_candidate"]}
REQUIRED = {"inspect_tensor": ["name"], "measure_coordination": ["probe"], "compare_counterfactuals": ["lagging_arm"],
            "subspace_analysis": ["lagging_arm"], "construct_weight_edit": ["operator", "lagging_arm"],
            "compose_edits": ["edit_ids"], "evaluate_candidate": ["edit_id"]}


def tools_for(case, role):
    return {n: {"description": TOOL_SPECS[n][0],
                "schema": {"type": "object", "properties": TOOL_SPECS[n][1], "required": REQUIRED.get(n, [])},
                "fn": getattr(case, n)} for n in ROLE_TOOLS[role]}


BRIEF = ("Research objective: find and selectively reorganize a learned coordination relationship between the two "
         "arms of a frozen pretrained bimanual policy by direct, persistent edits of existing weights (no training). "
         "Suppress unnecessary inter-arm dependence, preserve necessary coordination. Physical specifications and "
         "acceptance criteria (fixed): " + json.dumps(CRIT))


def run_case(backend, task, checkpoint, log_dir, port=8080):
    """Sequential roles sharing a written claim log; returns the final evaluator verdict and usage per role."""
    case = Case(task, checkpoint, log_dir)
    log, usage, notes = os.path.join(log_dir, f"session_{backend}_{int(time.time())}.jsonl"), {}, {}
    prompts = {
        "analyst": "Map the architecture: where does each arm's information enter, where does it mix, and which "
                   "existing tensors could carry a persistent coordination edit with arm-specific locality? "
                   "Return JSON {map, candidate_locations:[{tensor, why, locality}]}.",
        "investigator": "Using the probes, decide which coordination relationship to target and state falsifiable "
                        "hypotheses about the mechanism, each with a numeric prediction and what would refute it. "
                        "Test them with the tools. Return JSON {target, hypotheses:[{claim, prediction, test, "
                        "status: verified|refuted|untested, evidence}]}.",
        "programmer": "Choose and justify an editing strategy among the operators (consider several), construct "
                      "candidates, compare their predicted target effect and preservation, and select one or a "
                      "composition. Return JSON {selected_edit_id, operator_rationale, tensor, parameters_changed, "
                      "predicted_behaviour_change, possible_side_effects, preservation_tests}.",
        "evaluator": "Evaluate the selected candidate with the deterministic evaluator, first offline, then with one "
                     "closed-loop evaluation if offline criteria pass. You cannot change criteria. Return JSON "
                     "{edit_id, decision: accept|reject|refine, reasons}."}
    for role in ("analyst", "investigator", "programmer", "evaluator"):
        s = agent.Session(backend, role, tools_for(case, role), log, budget={"calls": CRIT[
            f"{task}_act_independent_approach"]["budgets"]["agent_calls_per_role"]}, port=port)
        context = BRIEF + "\nFindings so far from other roles: " + json.dumps(notes)[:6000]
        text, used = s.run(context + "\n\nTask for you: " + prompts[role])
        notes[role], usage[role] = (text or "")[:3000], dict(used)
    verdict = {k: v.get("evaluation") for k, v in case.edits.items()}
    with open(os.path.join(log_dir, f"verdict_{backend}.json"), "w") as f:
        json.dump({"notes": notes, "usage": usage, "edits": {k: {kk: vv for kk, vv in v.items() if kk not in ("dW", "db")}
                                                            for k, v in case.edits.items()}, "verdict": verdict}, f,
                  indent=1, default=str)
    return notes, usage, case
