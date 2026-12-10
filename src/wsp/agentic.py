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

from . import agent, allocate as AL, contrast as C, operators as O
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
        self.disc = C.load_pairs(sorted(glob.glob(f"{p3}/cp_pairs2/{task}_s*_pairs.npz")))
        self.cal = C.load_pairs(sorted(glob.glob(f"{p3}/cp_pairs2_cal/{task}_s*_pairs.npz")))
        self.val = C.load_pairs(sorted(glob.glob(f"{p3}/cp_pairs2_val/{task}_s*_pairs.npz")))
        self._ref = {}
        self.edits, self.budget = {}, {"candidate_edits": 0, "closed_loop": 0}
        self.round_cap = None   # run_case sets a per-round ceiling (protocol v4); None = whole budget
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
                "module_param_counts": {k: v for k, v in sorted(mods.items(), key=lambda kv: -kv[1])[:14]},
                "editable_groups": {g: list(AL.weight_of(self.pol, g)[1][AL.weight_of(self.pol, g)[2]].shape)
                                    for g in AL.ALL_GROUPS},
                "group_note": "'...value' groups are the value-projection rows of an existing attention in_proj_weight",
                "decoder_note": "decoder input is all zeros: observations reach actions only via cross-attention to "
                                "the encoder memory, then the decoder FFN (linear1, linear2), norms and action_head"}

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
        if self.budget["candidate_edits"] >= self.edit_cap():
            return {"error": "candidate-edit budget for this round exhausted"}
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
        tensors = {f"{HEAD}.weight": dW, **({f"{HEAD}.bias": db} if db.any() else {})}
        self.edits[eid] = {"tensors": tensors, "operator": operator, "lagging_arm": lagging_arm, "rows": rows.tolist(),
                           "strength": strength, "protect_tol": protect_tol, "ridge": ridge}
        pred_cal = self.offline(tensors, self.cal, lagging_arm)
        pred_disc = self.offline(tensors, self.disc, lagging_arm)
        return {"edit_id": eid, "operator": operator, "tensor": f"{HEAD}.weight" + (" and .bias" if db.any() else ""),
                "rows_changed": rows.tolist(), "changed_scalars": int(np.count_nonzero(dW) + np.count_nonzero(db)),
                "changed_fraction_of_policy": float((np.count_nonzero(dW) + np.count_nonzero(db)) /
                                                    sum(p.numel() for p in self.pol.parameters())),
                "rel_fro_norm": float(np.linalg.norm(dW) / np.linalg.norm(self.W0)),
                "effective_rank": int(np.linalg.matrix_rank(dW, tol=1e-9 * max(np.abs(dW).max(), 1e-300))),
                "solver_info": {k: (v if not isinstance(v, np.ndarray) else None) for k, v in info.items()},
                "predicted_on_calibration_fit": pred_cal, "predicted_on_discovery_heldout": pred_disc}

    def compose_edits(self, edit_ids):
        """Sum edits (e.g. one per lagging direction). Overlapping tensors add; the evaluator measures the result."""
        ids = [e for e in edit_ids if e in self.edits]
        if len(ids) < 2:
            return {"error": "need >= 2 known edit ids"}
        tensors = {}
        for e in ids:
            for n, d in self.edits[e]["tensors"].items():
                tensors[n] = tensors.get(n, 0) + d
        arms = {self.edits[e]["lagging_arm"] for e in ids}
        eid = "C_" + "+".join(ids)
        self.edits[eid] = {"tensors": tensors, "operator": "compose", "parts": ids,
                           "lagging_arm": "both" if len(arms) > 1 else arms.pop()}
        return {"edit_id": eid, "parts": ids, "tensors": list(tensors)}

    def offline(self, tensors, split, lagging_arm):
        """Exact replay: contrast ratios (responding arm's rows) per phase and RMS drift of normal outputs."""
        meta, A = split
        idx = list(range(len(meta)))
        key = id(split)
        if key not in self._ref:
            self._ref[key] = (AL.outputs(self.pol, A, idx, "base"), AL.outputs(self.pol, A, idx, "cf"))
        b0, c0 = self._ref[key]
        b1, c1 = AL.outputs(self.pol, A, idx, "base", tensors), AL.outputs(self.pol, A, idx, "cf", tensors)
        m0, m1 = AL.metrics(b0, c0, meta, lagging_arm), AL.metrics(b1, c1, meta, lagging_arm)
        out = {ph: {"ratio": round(float(np.linalg.norm(m1[ph]) / max(np.linalg.norm(m0[ph]), 1e-12)), 4)}
               for ph in ("approach", "carry") if m0[ph].size}
        out["normal_drift_rms"] = round(float(np.sqrt(((b1 - b0) ** 2).mean())), 4)
        out["normal_drift_max"] = round(float(np.abs(b1 - b0).max()), 4)
        return out

    def patch_activation(self, layer, lagging_arm):
        if layer not in AL.ALL_GROUPS:
            return {"error": f"layer must be one of {AL.ALL_GROUPS}"}
        return {"layer": layer, "fraction_of_contrast_mediated": AL.patch_layer(self.pol, self.disc[1], self.disc[0],
                                                                                lagging_arm, layer),
                "definition": "replace this layer's output with its counterfactual output while everything else sees "
                              "the base input (discovery pairs); 1 = the layer's output carries all of the response"}

    def allocate_weight_edits(self, layers, lagging_arm, directions_per_layer=None, strength=None,
                              protect_weight=None, max_rel_norm=None):
        if self.budget["candidate_edits"] >= self.edit_cap():
            return {"error": "candidate-edit budget for this round exhausted"}
        bad = [g for g in layers if g not in AL.ALL_GROUPS]
        if bad or not layers:
            return {"error": f"layers must be a non-empty subset of {AL.ALL_GROUPS}"}
        tensors, alloc, pred = AL.allocate(self.pol, self.cal, lagging_arm, layers, k=int(directions_per_layer or 4),
                                           strength=float(strength or 1.0), lam=float(protect_weight or 10.0),
                                           max_rel_norm=float(max_rel_norm or 0.05))
        self.budget["candidate_edits"] += 1
        eid = f"E{len(self.edits) + 1:02d}_alloc{len(layers)}_{lagging_arm}"
        self.edits[eid] = {"tensors": tensors, "operator": "response_allocation", "lagging_arm": lagging_arm,
                           "layers": layers}
        n = sum(int(np.count_nonzero(v)) for v in tensors.values())
        return {"edit_id": eid, "allocation": alloc, "changed_scalars": n,
                "changed_fraction_of_policy": n / sum(p.numel() for p in self.pol.parameters()),
                "predicted_linear_on_calibration": pred,
                "exact_replay_on_calibration_fit": self.offline(tensors, self.cal, lagging_arm),
                "exact_replay_on_discovery_heldout": self.offline(tensors, self.disc, lagging_arm)}

    def edit_cap(self):
        total = CRIT[f"{self.task}_act_independent_approach"]["budgets"]["candidate_edits"]
        return total if self.round_cap is None else min(total, self.round_cap)

    def list_candidates(self):
        return {k: {"operator": v["operator"], "lagging_arm": v["lagging_arm"],
                    "tensors": list(v["tensors"]), "evaluated": "evaluation" in v} for k, v in self.edits.items()}

    # ----- evaluator (deterministic) -------------------------------------------------------------------------
    def evaluate_candidate(self, edit_id, closed_loop=None):
        closed_loop = bool(closed_loop)
        e = self.edits.get(edit_id)
        if e is None:
            return {"error": "unknown edit"}
        crit = CRIT[f"{self.task}_act_independent_approach"]
        arms = ["left", "right"] if e["lagging_arm"] == "both" else [e["lagging_arm"]]
        off = {a: self.offline(e["tensors"], self.val, a) for a in arms}
        ok = {a: {"approach": off[a]["approach"]["ratio"] <= crit["offline"]["approach_contrast_ratio_max"],
                  "carry": off[a].get("carry", {"ratio": 1})["ratio"] >= crit["offline"]["carry_contrast_ratio_min"],
                  "drift": off[a]["normal_drift_rms"] <= crit["offline"]["normal_drift_rms_max"]} for a in arms}
        res = {"edit_id": edit_id, "split": "validation", "offline": off, "offline_pass": ok,
               "offline_accept": all(all(v.values()) for v in ok.values())}
        if closed_loop:
            if not res["offline_accept"]:          # protocol: closed loop only after every offline criterion passes
                res["closed_loop"] = {"error": "refused: offline criteria not all met"}
            elif self.budget["closed_loop"] >= crit["budgets"]["closed_loop_evaluations"]:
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
        for n, d in e["tensors"].items():
            P.write_tensor(pol, n, d)
        out_dir = os.path.join(ROOT, "models", "edited", f"{self.task}_{edit_id}")
        rec = P.save_edited(pol, self.checkpoint, out_dir, {"edit_id": edit_id, "operator": e["operator"],
                                                            "tensors": list(e["tensors"])})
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
    "construct_weight_edit": ("Row-restricted operator edit of model.action_head (the responding arm's rows only), "
                              "fitted on calibration pairs; returns size, rank and exact-replay effects.",
                              {"operator": {"enum": ["protected_contrast", "alphaedit", "memit", "rank_one", "leace"]},
                               "lagging_arm": {"enum": ["left", "right"]},
                               "strength": {"type": ["number", "null"], "description": "fraction of the contrast to remove (0-1)"},
                               "protect_tol": {"type": ["number", "null"], "description": "protection threshold: relative "
                                               "singular-value cutoff (contrast), eigen cutoff (alphaedit), 1/lambda (memit)"},
                               "ridge": {"type": ["number", "null"], "description": "ridge for protected_contrast; larger = "
                                         "smaller weight change, less exact target"}}),
    "patch_activation": ("Causal localization: fraction of the responding arm's contrast mediated by one layer's "
                         "output (activation patching on exact replay, discovery split).",
                         {"layer": {"type": "string"}, "lagging_arm": {"enum": ["left", "right"]}}),
    "allocate_weight_edits": ("Response-based allocation over one or more layers (your choice): rank-one directions "
                              "per layer from the layer-input contrast, end-to-end responses by central differences, "
                              "least-squares coefficients penalizing carry-contrast and normal-output changes; "
                              "fitted on calibration, checked by exact replay. One layer = single-layer edit.",
                              {"layers": {"type": "array", "items": {"type": "string"}},
                               "lagging_arm": {"enum": ["left", "right"]},
                               "directions_per_layer": {"type": ["number", "null"]},
                               "strength": {"type": ["number", "null"]},
                               "protect_weight": {"type": ["number", "null"], "description": "weight on preservation "
                                                  "(carry contrast + normal outputs); default 10"},
                               "max_rel_norm": {"type": ["number", "null"], "description": "per-tensor relative "
                                                "Frobenius budget; default 0.05"}}),
    "list_candidates": ("List registered candidate edits.", {}),
    "compose_edits": ("Sum candidate edits (e.g. one per lagging direction) into one candidate.",
                      {"edit_ids": {"type": "array", "items": {"type": "string"}}}),
    "evaluate_candidate": ("Deterministic evaluator on the validation split against fixed acceptance criteria; "
                           "closed_loop=true saves, reloads and runs paired rollouts (budget 2).",
                           {"edit_id": {"type": "string"}, "closed_loop": {"type": ["boolean", "null"]}}),
}
ROLE_TOOLS = {"analyst": ["inspect_policy", "inspect_tensor"],
              "investigator": ["measure_coordination", "compare_counterfactuals", "subspace_analysis",
                               "patch_activation"],
              "programmer": ["inspect_policy", "patch_activation", "construct_weight_edit", "allocate_weight_edits",
                             "compose_edits", "list_candidates"],
              "evaluator": ["list_candidates", "evaluate_candidate"]}
REQUIRED = {"inspect_tensor": ["name"], "measure_coordination": ["probe"], "compare_counterfactuals": ["lagging_arm"],
            "subspace_analysis": ["lagging_arm"], "construct_weight_edit": ["operator", "lagging_arm"],
            "compose_edits": ["edit_ids"], "evaluate_candidate": ["edit_id"], "patch_activation": ["layer", "lagging_arm"],
            "allocate_weight_edits": ["layers", "lagging_arm"]}


def tools_for(case, role):
    return {n: {"description": TOOL_SPECS[n][0],
                "schema": {"type": "object", "properties": TOOL_SPECS[n][1], "required": REQUIRED.get(n, [])},
                "fn": getattr(case, n)} for n in ROLE_TOOLS[role]}


BRIEF = ("Research objective: find and selectively reorganize a learned coordination relationship between the two "
         "arms of a frozen pretrained bimanual policy by direct, persistent edits of existing weights (no training). "
         "Suppress unnecessary inter-arm dependence, preserve necessary coordination. Physical specifications and "
         "acceptance criteria (fixed): " + json.dumps(CRIT))


def notebook(session_globs):
    """Protocol v5 lab notebook: earlier sessions' candidate edits with their discovery-split numbers only
    (validation results never leave the evaluator). One compact line per candidate."""
    rows, seen = [], set()
    for r in _jsonl(session_globs):
        if r.get("kind") != "tool" or r.get("name") not in ("construct_weight_edit", "allocate_weight_edits"):
            continue
        try:
            res, args = json.loads(r["result"]), json.loads(r.get("arguments") or "{}")
        except (ValueError, TypeError):
            continue
        d = res.get("predicted_on_discovery_heldout") or res.get("exact_replay_on_discovery_heldout")
        if d and json.dumps(args, sort_keys=True) not in seen:
            seen.add(json.dumps(args, sort_keys=True))
            rows.append({"tool": r["name"].split("_")[0], "args": args,
                         "discovery": {"approach": d.get("approach", {}).get("ratio"),
                                       "carry": d.get("carry", {}).get("ratio"),
                                       "drift_rms": round(d.get("normal_drift_rms", float("nan")), 4)}})
    return rows


def run_case(backend, task, checkpoint, log_dir, port=8080, prior=None):
    """Sequential roles sharing a written claim log; returns the final evaluator verdict and usage per role.
    prior: glob of earlier session logs whose discovery-split candidate results form a lab notebook (v5)."""
    case = Case(task, checkpoint, log_dir)
    book = notebook(prior) if prior else []
    log, usage, notes = os.path.join(log_dir, f"session_{backend}_{int(time.time())}.jsonl"), {}, {}
    prev_eval = "evaluator"
    prompts = {
        "analyst": "Map the architecture: where does each arm's information enter, where does it mix, and which "
                   "existing tensors could carry a persistent coordination edit with arm-specific locality? "
                   "Return JSON {map, candidate_locations:[{tensor, why, locality}]}.",
        "investigator": "Using the probes, decide which coordination relationship to target and state falsifiable "
                        "hypotheses about the mechanism, each with a numeric prediction and what would refute it. "
                        "Test them with the tools. Return JSON {target, hypotheses:[{claim, prediction, test, "
                        "status: verified|refuted|untested, evidence}]}.",
        "programmer": "Choose and justify an editing strategy: which layer(s) (see editable_tensors and "
                      "patch_activation), which operator (row-restricted action-head operators or response-based "
                      "allocation over layers you choose), and whether to treat both lagging directions and compose "
                      "them. Construct candidates within the budget, compare held-out discovery effects against the "
                      "fixed criteria, and select one. Return JSON {selected_edit_id, operator_rationale, tensor, parameters_changed, "
                      "predicted_behaviour_change, possible_side_effects, preservation_tests}.",
        "evaluator": "List candidates, evaluate the programmer's selected candidate (or, if none was selected, "
                     "the best registered one) with the deterministic evaluator, first offline, then with one "
                     "closed-loop evaluation only if all offline criteria pass. Decide accept (all criteria pass), "
                     "refine (a specific, budget-feasible change could plausibly pass) or reject. You cannot change criteria. Return JSON "
                     "{edit_id, decision: accept|reject|refine, reasons}."}
    bud = CRIT[f"{task}_act_independent_approach"]["budgets"]
    order = ["analyst", "investigator", "programmer", "evaluator"]
    for r in range(int(bud.get("refine_rounds", 0))):    # evaluator -> programmer refinement, same edit budget
        order += [f"programmer#{r + 2}", f"evaluator#{r + 2}"]
    for step in order:
        role = step.split("#")[0]
        if "#" in step and "refine" not in notes.get(prev_eval, "").lower():
            break
        if role == "programmer":   # v4: first round may use first_round_edits; each refinement round edits_per_refine
            first = int(bud.get("first_round_edits", bud["candidate_edits"]))
            case.round_cap = first if "#" not in step else case.budget["candidate_edits"] + int(bud.get("edits_per_refine", 2))
        s = agent.Session(backend, role, tools_for(case, role), log, budget={"calls": bud["agent_calls_per_role"]},
                          port=port)
        context = BRIEF + ("\nLab notebook (earlier sessions' candidates; discovery split only; operators may be "
                           "composed): " + json.dumps(book)[:10000] if book else "")
        context += "\nFindings so far from other roles: " + json.dumps(notes)[-8000:]
        extra = (" This is a refinement round: act on the evaluator's latest feedback with the remaining budget "
                 f"({case.edit_cap() - case.budget['candidate_edits']} candidate edits allowed this round).") if "#" in step else (
            f" You may register at most {case.edit_cap()} candidate edits in this first round; later refinement "
            "rounds get more." if role == "programmer" else "")
        text, used = s.run(context + "\n\nTask for you: " + prompts[role] + extra)
        notes[step], usage[step] = (text or "")[:3000], dict(used)
        if role == "evaluator":
            prev_eval = step
            eid = next((e for e in sorted(case.edits, key=len, reverse=True) if e in (text or "")), None)
            if eid and "evaluation" not in case.edits[eid]:   # verdicts must come from the deterministic evaluator
                res = case.evaluate_candidate(eid, closed_loop=False)
                s._log("harness_evaluation", {"reason": "evaluator role did not call evaluate_candidate", "result": res})
                notes[step] += "\n[harness] deterministic offline evaluation: " + json.dumps(res["offline_pass"])
    verdict = {k: v.get("evaluation") for k, v in case.edits.items()}
    with open(os.path.join(log_dir, f"verdict_{backend}.json"), "w") as f:
        json.dump({"notes": notes, "usage": usage, "edits": {k: {kk: vv for kk, vv in v.items() if kk not in ("dW", "db")}
                                                            for k, v in case.edits.items()}, "verdict": verdict}, f,
                  indent=1, default=str)
    return notes, usage, case
