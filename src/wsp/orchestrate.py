"""G1 orchestrator: four reasoning roles over the generic lab (src/wsp/lab.py), with protocol enforcement in code.

The agents choose the task, phase, hypotheses, interventions, localization experiments, operators, tensors,
compositions and revisions. The orchestrator enforces: one locked target before any edit; budgets; the
deterministic evaluator on the selected edit even if a role skips it; closed loop only after an offline pass;
acceptance = deterministic criteria only (an LLM 'accept' never overrides them); every candidate and evaluation in
the ledger. No reasoning model runs with the edited policy.
"""
import glob
import json
import os
import time

from . import agent, lab as LB, localize as LZ

S, I, N = {"type": "string"}, {"type": "integer"}, {"type": "number"}
ARM = {"enum": ["left", "right"], "description": "the DELAYED (lagging / held) arm; the measured contrast is the OTHER "
       "arm's response to that delay"}
TASK = {"enum": list(LB.TASKS)}
SITE = {"enum": LB.SITES}
TOK = {"enum": sorted({g for t in LB.TASKS for g in getattr(LB.Lab._plat(t), "TOKEN_GROUPS", LB.AL.TOKEN_GROUPS)}),
       "description": "encoder token group of the session's policy (see inspect_policy)"}
SPECS = {
    "list_tasks": ("Admitted tasks: registered phases (simulator stages) with C1-C6 categories, attributes and "
                   "declared/verified status; admission evidence.", {}, []),
    "inspect_policy": ("Architecture, token groups, localization sites, editable tensors and operators.", {"task": TASK}, ["task"]),
    "inspect_tensor": ("Shape, norm, singular values of one editable tensor (names as in inspect_policy) or parameter.", {"task": TASK, "name": S}, ["task", "name"]),
    "baseline": ("Nominal rollouts on discovery seeds: success, stage reached, stage-entry and grasp times, collisions.",
                 {"task": TASK, "n": I}, ["task"]),
    "intervene": ("Physical intervention: hold one arm for duration_s from a trigger (start | stage:<k> | grasp:<arm> "
                  "| release:<arm>); the other arm's next-event delay (inheritance), stage delays, success, each relative to "
                  "the protocol's sham (matched sham under replan_on_release).",
                  {"task": TASK, "arm": ARM, "trigger": S, "duration_s": N, "n": I, "executed_steps": {"type": "integer",
                   "description": "executor diagnostic: actions executed per policy query (re-planning frequency / "
                   "reaction latency test); default = the policy's own"}}, ["task", "arm"]),
    "necessity": ("Open-loop necessity replay: one arm delayed vs both delayed (control).",
                  {"task": TASK, "arm": ARM, "trigger": S, "duration_s": N, "n": I}, ["task", "arm"]),
    "make_pairs": ("Rendered counterfactual pairs on discovery seeds (all stages, both arms lagging 1-2 s): other-arm "
                   "response and input attribution per stage. declare_target reuses this discovery set, so use n >= 4 seeds "
                   "(fewer can leave too few target pairs to lock).", {"task": TASK, "n": I}, ["task"]),
    "declare_target": ("Lock ONE target for the session: task, target phases (stages), category (must be registered "
                       "for those phases), objective (suppress for C1; strengthen for C2-C6), and arm = the DELAYED arm "
                       "whose delay the other arm should (strengthen) or should not (suppress) respond to. Refused "
                       "unless every split has >= 8 target pairs (that delayed arm at those stages) and >= 8 protected "
                       "pairs; the refusal lists the available counts. Once locked it cannot be changed.", {"task": TASK, "phases": {"type": "array", "items": I},
                       "category": {"enum": ["C1", "C2", "C3", "C4", "C5", "C6"]}, "objective": {"enum": ["suppress", "strengthen"]},
                       "arm": ARM, "rationale": S, "cause": {"enum": LB.CAUSES, "description": "causal class of the "
                       "coordination failure you established"}}, ["task", "phases", "category", "objective", "arm"]),
    "report_unsuitable": ("Record a failure you judge NOT suitable for weight editing (e.g. executor or physical "
                          "coupling, missing competence, chunking/latency), with its causal class and evidence. Does "
                          "not lock a target; you may still lock another one.", {"task": TASK, "phases": {"type": "array",
                          "items": I}, "cause": {"enum": LB.CAUSES}, "reason": S, "evidence": S},
                          ["task", "phases", "cause", "reason"]),
    "patch": ("Activation patching on discovery pairs: share of the target and protected contrasts carried by one "
              "site (optionally one encoder token group). Patching ALL tokens of a layer on the residual path "
              "carries the whole contrast (1.0) by construction; token groups and linear2 sites are informative.", {"layer": SITE, "arm": ARM, "tokens": TOK, "task": TASK,
              "phases": {"type": "array", "items": I}}, ["layer", "arm"]),
    "localize": ("Localisation map: activation patching at EVERY candidate location of the policy (encoder, decoder "
                 "and action-head sites; each encoder token group): share of the target and protected contrasts each "
                 "carries, sorted by selectivity, plus per-tensor editability headroom once a target is locked. No "
                 "location is privileged.", {"arm": ARM, "task": TASK, "phases": {"type": "array", "items": I}}, []),
    "subspace": ("Feature-subspace overlap of target vs protected contrasts at a site/token group: principal cosines, "
                 "energy outside protected and normal subspaces.", {"layer": SITE, "arm": ARM, "tokens": TOK, "k": I,
                 "task": TASK, "phases": {"type": "array", "items": I}}, ["layer", "arm"]),
    "phase_probe": ("Leave-one-seed-out decodability of target vs protected phase from activations at a site.",
                    {"layer": SITE, "tokens": TOK, "task": TASK, "phases": {"type": "array", "items": I}}, ["layer"]),
    "ablate_subspace": ("Diagnostic activation intervention (not an edit): remove k protected-orthogonalised target "
                        "directions at a site; resulting ratios and drift.", {"layer": SITE, "arm": ARM, "k": I,
                        "strength": N, "tokens": TOK}, ["layer", "arm"]),
    "editability": ("Selectivity headroom per compatible tensor for the locked target (discovery pairs): share of the "
                    "target contrast's input energy outside the span of normal inputs (90%/99% energy). A linear edit "
                    "of a tensor with little energy outside cannot change the target without moving normal outputs "
                    "(drift). No edit is registered.", {"tensors": {"type": "array", "items": {"enum": LB.COMPAT}}}, []),
    "edit": ("Construct a persistent forward-only weight edit with one operator on one compatible tensor, fitted on "
             "calibration pairs; returns fit and held-out discovery ratios.", {"operator": {"enum": LB.OPERATORS},
             "tensor": {"enum": LB.COMPAT}, "strength": N, "k": I, "protect_tol": N, "ridge": N}, ["operator", "tensor"]),
    "allocate": ("Response-based multi-layer allocation: measures (forward finite differences on calibration pairs) how "
                 "k candidate directions per tensor move the target contrast, the protected contrast and normal outputs, "
                 "then solves a preservation-penalised least-squares split of the desired target change across the given "
                 "tensors under a per-tensor relative-norm cap (protect_weight trades target gain against protected "
                 "change and drift). Reports its linear prediction and whether the caps bind.",
                 {"tensors": {"type": "array", "items": S}, "k": I, "strength": N, "protect_weight": N,
                  "max_rel_norm": N}, ["tensors"]),
    "compose": ("New candidate = weighted sum of registered edits, weights in [-2, 2] (default 1 each), e.g. combine an "
                "edit that reaches the target with one that cancels its drift or protected change, or rescale one edit "
                "(single id with a weight). Counts as a candidate edit.", {"edit_ids": {"type": "array", "items": S},
                "weights": {"type": "array", "items": N}}, ["edit_ids"]),
    "list_candidates": ("Registered candidate edits.", {}, []),
    "evaluate": ("Deterministic evaluator on development-validation data against the locked criteria; closed_loop "
                 "true runs paired rollouts of the saved, reloaded edited checkpoint (only after an offline pass).",
                 {"edit_id": S, "closed_loop": {"type": "boolean"}}, ["edit_id"]),
}
ROLE_TOOLS = {
    "analyst": ["list_tasks", "inspect_policy", "inspect_tensor", "baseline"],
    "investigator": ["list_tasks", "baseline", "intervene", "necessity", "make_pairs", "patch", "subspace",
                     "phase_probe", "report_unsuitable", "declare_target"],
    "programmer": ["inspect_tensor", "patch", "subspace", "phase_probe", "ablate_subspace", "editability", "edit", "allocate",
                   "compose", "list_candidates"],
    "evaluator": ["list_candidates", "evaluate"],
}
PROMPTS = {
    "analyst": "Survey the admitted tasks and the policy. Run baselines where useful, find where each task fails "
               "stage-wise, and map where both arms' information enters and mixes. Return JSON {tasks_considered, "
               "stage_failures, architecture_map, candidate_sites}.",
    "investigator": "Choose ONE task phase whose coordination is wrong for physical reasons you establish yourself: "
                    "form competing hypotheses, test them with interventions, necessity replays and counterfactual "
                    "pairs, localize them (layers, token groups, subspaces, phase decodability). Then call "
                    "declare_target. Return JSON {hypotheses:[{claim, prediction, test, result, status}], target, "
                    "evidence}.",
    "programmer": "Design persistent weight programs for the locked target: choose sites and operators from your "
                  "localization, adapt their parameters, compose complementary programs across tensors/operators "
                  "when one family cannot satisfy all criteria, predict effects before evaluation. Return JSON "
                  "{selected_edit_id, rationale, predicted_effects, risks}.",
    "evaluator": "Evaluate the programmer's selected edit (or the best registered one) with the deterministic "
                 "evaluator, offline first, closed loop only if every offline criterion passes. Decide accept, refine "
                 "(name a specific feasible change) or reject. Return JSON {edit_id, decision, reasons}.",
}
BRIEF = ("Agentic weight-space programming of bimanual coordination in frozen pretrained policies: persistent, "
         "forward-only edits of existing weights (no training, no gradients). Coordination categories per task phase: "
         "C1 independent, C2 event-dependent/sequential, C3 symmetric spatial, C4 asymmetric, C5 conflict-aware, C6 "
         "adaptive. Suppress unnecessary cross-arm dependence or strengthen necessary dependence, preserving the rest. "
         "Fixed criteria per objective (protocol {protocol}): {criteria}{executor}{admitted}")

EXECUTOR = (" Hold executor (replan_on_release): a held arm's frozen command is released by re-querying the policy and "
            "executing the fresh chunk from its first step; every held run is compared with a matched sham (same seed, "
            "no hold, one extra query at the release step). Earlier fixed-clock hold results (protocols G1/G2) were "
            "confounded by a release jump of the held arm's command and must not be used as evidence. A failure under a "
            "hold is a candidate for causal investigation (it may be perception, executor, physical or missing "
            "competence), not automatically a learned coordination failure; report_unsuitable is a valid outcome.")


def brief(protocol):
    ex = EXECUTOR if LB.PROTOCOLS[protocol].get("hold_executor") == "replan_on_release" else ""
    adm = (" Under this protocol declare_target accepts only targets admitted beforehand (list_tasks: admitted_targets, "
           "with their evidence and hold length); investigate within them." if LB.PROTOCOLS[protocol].get("admission") else "")
    return BRIEF.format(admitted=adm, protocol=protocol, criteria=json.dumps({o: LB.criteria(protocol, o) for o in ("suppress", "strengthen")}),
                        executor=ex)


def _unsuitable(lab):
    """The locked target's task and phases were reported unsuitable for weight editing in this session."""
    T = lab.target or {}
    return any(r.get("event") == "unsuitable_for_editing" and r.get("task") == T.get("task")
               and set(r.get("phases") or []) & set(T.get("phases") or []) for r in lab.records)


def role_tools(role, localization="patch"):
    """Harness v7 localisation modes: patch (v6: the per-site patch tool), map (+ the generic localisation map as a
    tool and, for the programmer, by default), nopatch (comparison arm: no patch-share information)."""
    t = list(ROLE_TOOLS[role])
    if localization == "map" and role in ("investigator", "programmer"):
        t.insert(t.index("patch") + 1, "localize")
    if localization == "nopatch":
        t = [x for x in t if x != "patch"]
    return t


def tools_for(lab, role, localization="patch"):
    fn = lambda n: (lambda **kw: LZ.localization_map(lab, **kw)) if n == "localize" else getattr(lab, n)
    return {n: {"description": SPECS[n][0], "schema": {"type": "object", "properties": SPECS[n][1], "required": SPECS[n][2]},
                "fn": fn(n)} for n in role_tools(role, localization)}


KEYS = ("target_ratio", "untargeted_direction_ratio", "protected_ratio", "normal_drift_rms", "target_wait_ratio")


def state(lab):
    """Locked target and every candidate with its numbers: held-out discovery metrics and, once evaluated, the
    development-validation metrics with per-criterion pass flags and the closed-loop summary."""
    def cand(v):
        ev, d = v.get("evaluation") or {}, v.get("discovery") or {}
        out = {"operator": v["operator"], "where": v["where"], "params": v.get("params"),
               "heldout_discovery": {k: d.get(k) for k in KEYS if d.get(k) is not None}}
        if ev:
            out["validation"] = {k: (ev.get("offline") or {}).get(k) for k in KEYS}
            out["criteria_pass"] = ev.get("offline_pass")
            cl = ev.get("closed_loop")
            if cl:
                out["closed_loop"] = {k: cl.get(k) for k in ("relative_effect", "threshold", "ci95", "effect_resolved",
                                                              "nominal_time_ratio_median", "nominal_success_original",
                                                              "nominal_success_edited", "accept", "error") if k in cl}
        if v.get("from_session"):
            out["from_session"] = v["from_session"]
        if v.get("prior_evaluation") and not ev:          # evaluated under an earlier protocol: not yet here
            pe = v["prior_evaluation"]
            out["prior_protocol_validation"] = {"protocol": pe.get("protocol"),
                                                **{k: (pe.get("offline") or {}).get(k) for k in KEYS}}
        return out
    return {"target": lab.target and {k: lab.target[k] for k in ("task", "phases", "category", "objective", "arm")},
            "candidates": {k: cand(v) for k, v in lab.edits.items()}, "budget_used": lab.budget}


def run(backend, log_dir, port=8091, rounds=None, resume=None, protocol="G1", localization="patch"):
    """resume: a previous session directory; its locked target, candidates and notes carry over and the session
    starts at the programmer (diagnosis and the lock are inherited, not repeated)."""
    lab, lim = LB.Lab(log_dir, protocol), LB.OBJ["budgets"]
    log, notes, usage = os.path.join(log_dir, f"session_{backend}_{int(time.time())}.jsonl"), {}, {}
    order = ["analyst", "investigator", "investigator#lock", "programmer", "evaluator"]
    if resume:
        res = lab.resume(resume)
        if "error" in res:
            raise RuntimeError(f"resume failed: {res}")
        prev = json.load(open(sorted(glob.glob(os.path.join(resume, "verdict_*.json")))[-1]))
        notes = {"previous_session": os.path.basename(resume.rstrip("/")), "carried_candidates": res["candidates"],
                 **{f"previous:{k}": v[:1500] for k, v in prev["notes"].items() if k.startswith(("investigator", "evaluator"))}}
        order = ["programmer", "evaluator"]
    for r in range(int(rounds if rounds is not None else lim["refine_rounds"])):
        order += [f"programmer#{r + 2}", f"evaluator#{r + 2}"]
    last_eval, sessions, lmap = None, {}, {}
    for step in order:
        role = step.split("#")[0]
        if step == "investigator#lock" and lab.target is not None:
            continue
        if role == "programmer" and lab.target is None:
            notes["orchestrator"] = "no target declared; session ends without edits"
            break
        if role == "programmer" and _unsuitable(lab):
            notes["orchestrator"] = ("the investigator reported the locked target unsuitable for weight editing; "
                                     "session ends without edits")
            break
        if ("#" in step or resume) and role in ("programmer", "evaluator") and step != "investigator#lock":
            if any(e.get("evaluation", {}).get("accepted") for e in lab.edits.values()):
                break
            if role == "programmer" and lab.budget["candidate_edits"] >= lim["candidate_edits"]:   # refine while budget
                break   # remains; harness v6: the evaluator after the last programming round always runs
        if role == "programmer":
            first = "#" not in step
            lab.round_cap = lim["first_round_edits"] if first else lab.budget["candidate_edits"] + lim["edits_per_refine"]
        if step == "investigator#lock":   # same conversation: the investigator keeps its own evidence
            s = sessions["investigator"]
            s.budget["calls"], s.budget["tool_calls"] = s.used["calls"] + 4, s.used["tool_calls"] + 2
            s.budget["tokens"] = s.used["prompt_tokens"] + s.used["completion_tokens"] + 100_000   # reserved for the lock
            text, used = s.run("You have not called declare_target. Decide now from your own evidence above (no new "
                               "probes needed): call declare_target once, then return the JSON.")
        else:
            s = sessions[role] = agent.Session(backend, role, tools_for(lab, role, localization), log,
                                               budget={"calls": lim["agent_calls_per_role"]}, port=port)
            extra = ""
            if role == "programmer":
                k = 1 if "#" not in step else int(step.split("#")[1])   # harness v5: state the whole budget structure
                n_ref = int(rounds if rounds is not None else lim["refine_rounds"])
                extra = (f" You may register up to {lab.round_cap - lab.budget['candidate_edits']} candidate edits in this "
                         f"round. Budget structure: this is programming round {k} of {n_ref + 1}; the session total is "
                         f"{lim['candidate_edits']} candidate edits ({lab.budget['candidate_edits']} used so far); after "
                         f"this round the evaluator reviews your candidates, and each later round allows up to "
                         f"{lim['edits_per_refine']} more edits. Reaching this round's cap does not end the session.")
            if role == "programmer" and localization == "map" and lab.target is not None and "map" not in lmap:
                lmap["map"] = LZ.localization_map(lab)          # harness v7: computed once, given by default
                s._log("orchestrator", {"action": "localisation map computed for the locked target"})
            lm = ("\nLocalisation map of the locked target (every candidate location; none privileged): "
                  + json.dumps(lmap["map"], default=str)) if role == "programmer" and "map" in lmap else ""
            ctx = brief(lab.protocol) + lm + "\nSession state: " + json.dumps(state(lab), default=str) + "\nNotes from other roles: " + json.dumps(notes)[-9000:]
            text, used = s.run(ctx + "\n\nTask for you: " + PROMPTS[role] + extra)
        if not (text or "").strip():
            text = "[orchestrator digest: the role returned no final text]\n" + digest(s)
            s._log("orchestrator", {"action": "digest substituted for empty final answer"})
        notes[step], usage[step] = text[:3000], dict(used)
        if role == "evaluator":
            last_eval = step
            enforce(lab, text or "", s, notes, step)
    for k, v in lab.edits.items():   # sealed final-test confirmation, once per accepted edit, never shown to agents
        if v.get("evaluation", {}).get("accepted") and "final_test" not in v:
            lab.confirm(k)
    verdict = {"target": lab.target, "harness": {"version": "v7", "localization": localization}, "notes": notes, "usage": usage, "records": lab.records, "resumed_from": resume,
               "final_test": {k: v["final_test"] for k, v in lab.edits.items() if "final_test" in v},
               "accepted": [k for k, v in lab.edits.items() if v.get("evaluation", {}).get("accepted")],
               "edits": {k: {kk: vv for kk, vv in v.items() if kk != "tensors"} for k, v in lab.edits.items()}}
    with open(os.path.join(log_dir, f"verdict_{backend}.json"), "w") as f:
        json.dump(verdict, f, indent=1, default=str)
    return verdict


def digest(session, n=8, width=360):
    """Last tool calls and results of a role (used when it returns no final text), oldest first."""
    calls, out = {}, []
    for m in session.messages:
        for c in m.get("tool_calls") or []:
            calls[c["id"]] = f'{c["function"]["name"]}({c["function"].get("arguments", "")})'
        if m.get("role") == "tool":
            out.append(f'{calls.get(m.get("tool_call_id"), "tool")} -> {m["content"][:width]}')
    return "\n".join(out[-n:])


def enforce(lab, text, session, notes, step):
    """Deterministic acceptance: evaluate the named edit if the role did not; run the closed loop if the role
    accepted an offline-passing edit without it; record the deterministic decision next to the agent's."""
    eid = next((e for e in sorted(lab.edits, key=len, reverse=True) if e in text), None)
    if eid is None:
        return
    ev = lab.edits[eid].get("evaluation")
    if ev is None:
        ev = lab.evaluate(eid)
        session._log("orchestrator", {"action": "evaluated (role skipped evaluator)", "edit_id": eid})
    if ev["offline_accept"] and "closed_loop" not in ev and "accept" in text.lower():
        ev = lab.evaluate(eid, closed_loop=True)
        session._log("orchestrator", {"action": "closed loop run before acceptance", "edit_id": eid})
    notes[step] += f"\n[orchestrator] deterministic: offline_pass={ev['offline_pass']} accepted={ev['accepted']}"
