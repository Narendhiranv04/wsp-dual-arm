"""G1 generic agentic WSP lab: the tools that reasoning agents call over admitted tasks (configs/tasks.yml).

Diagnosis on discovery seeds (baselines, stage-wise failures, one-arm holds at any trigger, open-loop necessity
replays), rendered counterfactual pairs, localization (layer, token group, feature subspace, phase decodability,
selective activation ablation), forward-only operators on compatible internal tensors, response allocation,
composition, and a deterministic evaluator bound to ONE locked target (task, phases, category, objective, arm).
Pretrained-only: forward passes, closed-form solves and direct tensor assignment; no training, no gradients.
Agents see discovery data only; calibration pairs fit edits; development-validation pairs/seeds are used only
inside `evaluate`. Internally the target phases carry allocate's 'approach' label and all other registered phases
the 'carry' label, so the response-allocation and patching code is shared with the earlier case study.
"""
import copy
import glob
import json
import os
from collections import Counter

import numpy as np
import yaml

from . import allocate as AL, contrast as C, operators as O, pi05 as PI
from .edit import contrast_edit

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.environ.get("WSP_WORK_ROOT", ".")


def _cfg(name):
    return yaml.safe_load(open(os.path.join(REPO, "configs", name)))


_REG = _cfg("tasks.yml")
TASKS = {**{k: {**v, "platform": "duobench"} for k, v in _REG["duobench"].items()},
         **{f"aloha_{k}": {**v, "platform": "aloha"} for k, v in (_REG.get("aloha") or {}).items()},
         **{f"robotwin_{k}": {**v, "platform": "robotwin"} for k, v in (_REG.get("robotwin") or {}).items()}}
# one simulator stack per Python env (DuoBench needs mujoco 3.10, Gym-ALOHA 3.8): sessions select their platforms
TASKS = {k: v for k, v in TASKS.items() if v["platform"] in os.environ.get("WSP_PLATFORMS", "duobench").split(",")}
OBJ, SPLITS = _cfg("acceptance.yml")["objectives"], _cfg("splits.yml")
PROTOCOLS = {"G1": {}, **(_cfg("acceptance.yml").get("protocols") or {})}


def criteria(protocol, objective):
    """Locked criteria for an objective under a protocol: G1 = `objectives`; later protocols override parts of it."""
    ov = PROTOCOLS[protocol]
    return {**OBJ[objective], **ov.get(objective, {}), "protocol": protocol,
            "closed_loop": {**OBJ["closed_loop"], **ov.get("closed_loop", {})}}
HZ, OTHER = 30, {"left": "right", "right": "left"}
CAUSES = ["perception", "representation", "attention", "feature_entanglement", "temporal_abstraction",
          "action_generation", "physical_coupling", "executor_coupling", "missing_competence", "context_selection"]
MIN_PAIRS = 8   # target and protected pairs required in every split before a target can be locked
ALLOWED = {"suppress": {"C1"}, "strengthen": {"C2", "C3", "C4", "C5", "C6"}}
COMPAT = ([f"model.encoder.layers.{i}.{x}" for i in range(4) for x in ("linear1", "linear2", "self_attn.value")]
          + [f"model.decoder.layers.0.{x}" for x in ("linear1", "linear2", "self_attn.value", "multihead_attn.value")]
          + ["model.action_head"])
SITES = [f"model.encoder.layers.{i}" for i in range(4)] + [f"model.encoder.layers.{i}.linear2" for i in range(4)] + [
    "model.decoder.layers.0", "model.decoder.layers.0.linear2", "model.action_head"]
OPERATORS = ["protected_contrast", "alphaedit", "memit", "emmet", "rank_one", "leace", "project_out", "neuron"]
KIND = os.environ.get("WSP_POLICY", "act")      # policy family edited in this session: act | pi05 (src/wsp/pi05.py)
ALLOC = AL.ALL_GROUPS
if KIND == "pi05":
    COMPAT, SITES, ALLOC = PI.COMPAT, PI.SITES, PI.COMPAT


def _cached(fn):
    """Identical repeated probes return the earlier result without charging the probe budget."""
    def wrap(self, *a, **k):
        key = json.dumps([fn.__name__, a, k], sort_keys=True, default=str)
        cache = self.__dict__.setdefault("_probe_cache", {})
        if key not in cache:
            out = fn(self, *a, **k)
            if isinstance(out, dict) and "error" in out:
                return out
            cache[key] = out
            return out
        return {"cached": True, **cache[key]}
    wrap.__name__, wrap.__doc__ = fn.__name__, fn.__doc__
    return wrap


def _r(x, n=4):
    return round(float(x), n) if x is not None and np.isfinite(x) else None


def _med(v):
    v = [x for x in v if x is not None]
    return _r(np.median(v)) if v else None


def boot(x, n=2000, seed=0):
    """Mean and 95% bootstrap CI over SCENES (one value per scene/seed; fixed RNG)."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not len(x):
        return {"mean": None, "ci95": [None, None], "n_scenes": 0}
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return {"mean": _r(x.mean()), "ci95": [_r(np.percentile(m, 2.5)), _r(np.percentile(m, 97.5))], "n_scenes": len(x)}


def scene_wait(meta, b, c, it, b_ref, rows="all"):
    """Normalised waiting per scene (G3): over a scene's target pairs, the change of the other arm's planned command
    over the executed chunk (rows="all": joints AND gripper, since the awaited action of a C2 handover is a gripper
    event; "joints": the G1.1 joint path) in the base minus the counterfactual, summed, divided by its summed change
    in the ORIGINAL base `b_ref` (so a generic slow-down of both runs is not waiting). 1 = the partner's lag stops all
    planned change; < 0 = the arm moves MORE when its partner lags. {seed: value}"""
    adv = lambda x, r: float(np.linalg.norm(x[-1, r] - x[0, r]))
    num, den = {}, {}
    for i in it:
        o = meta[i]["other_rows"]
        r, s = {"all": o, "joints": o[:-1], "gripper": o[-1:]}[rows], meta[i]["seed"]
        num[s] = num.get(s, 0.0) + adv(b[i], r) - adv(c[i], r)
        den[s] = den.get(s, 0.0) + adv(b_ref[i], r)
    return {s: num[s] / den[s] for s in num if den[s] > 1e-9}


class Lab:
    def __init__(self, log_dir, protocol="G1"):
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {list(PROTOCOLS)}")
        self.log_dir, self.protocol = log_dir, protocol
        self.executor = PROTOCOLS[protocol].get("hold_executor", "fixed_clock")
        os.makedirs(os.path.join(log_dir, "pairs"), exist_ok=True)
        self._pol, self._env, self._sham, self._ref = {}, {}, {}, {}
        self.target, self.pairs, self.edits, self.records = None, {}, {}, []
        self.lim = OBJ["budgets"]
        self.budget = {"candidate_edits": 0, "closed_loop": 0, "probes": 0}
        self.round_cap, self._task, self.kind = None, None, KIND

    # ----- infrastructure -------------------------------------------------------------------------------------
    @staticmethod
    def _plat(task):
        """Simulator platform module (duobench | aloha), same interface: rollout, shifted_commands, contrast API."""
        import importlib
        return importlib.import_module(f".{TASKS[task]['platform']}", __package__)

    def _hz(self, task):
        return getattr(self._plat(task), "HZ", HZ)

    def _horizon(self, task, kind=None):
        """Executed open-loop chunk steps: the platform's evaluation protocol, for every policy (DuoBench 30; pi0.5
        admission and published rates use 30 of its 50-step chunks)."""
        return getattr(self._plat(task), "HORIZON", 30)

    def _groups(self, task=None):
        task = task or (self.target or {}).get("task") or self._task
        return getattr(self._plat(task), "TOKEN_GROUPS", AL.TOKEN_GROUPS) if task else AL.TOKEN_GROUPS

    def _policy(self, task, kind=None):
        kind = kind or self.kind
        if (task, kind) not in self._pol:
            from . import policy as P
            d = TASKS[task]["policies"].get(kind)
            if d is None:
                raise KeyError(f"no admitted {kind} checkpoint for {task}")
            if len(self._pol) >= 2:
                self._pol.pop(next(iter(self._pol)))
            self._pol[(task, kind)] = P.load(os.path.join(ROOT, "models", d), kind)
        return self._pol[(task, kind)]

    def _envr(self, task):
        if task not in self._env:
            self._env[task] = self._plat(task).make_env(task)
        return self._env[task]

    def _sham_run(self, task, seed, kind=None):
        kind = kind or self.kind
        if (task, kind, seed) not in self._sham:
            pol, pre, post = self._policy(task, kind)
            r = self._plat(task).rollout(pol, pre, post, task, seed, env=self._envr(task), horizon=self._horizon(task, kind))
            self._sham[(task, kind, seed)] = {k: r[k] for k in ("gt", "exec", "layout", "success", "max_stage")}
        return self._sham[(task, kind, seed)]

    def _probe_ok(self, task):
        if task not in TASKS:
            return {"error": f"unknown task; admitted: {list(TASKS)}"}
        if self.budget["probes"] >= self.lim["probes_per_session"]:
            return {"error": "probe budget exhausted"}
        self.budget["probes"] += 1
        return None

    def _seeds(self, split, n):
        a, b = SPLITS[split]
        return list(range(a, min(b, a + n)))

    @staticmethod
    def _events(rec):
        ev = {}
        for a in OTHER:
            g = [bool(x[f"grasp_{a}"]) for x in rec["gt"]]
            ev[a] = [(t, "grasp" if g[t] else "release") for t in range(1, len(g)) if g[t] != g[t - 1]]
        st = [x["stage"] for x in rec["gt"]]
        ev["stage"] = {k: next((t for t, s in enumerate(st) if s >= k), None) for k in range(max(st) + 1)}
        return ev

    def _t0(self, rec, trigger):
        if trigger in (None, "start"):
            return 0
        kind, _, arg = str(trigger).partition(":")
        if kind == "stage":
            return self._events(rec)["stage"].get(int(arg))
        if kind in ("grasp", "release"):
            return next((t for t, k in self._events(rec)[arg] if k == kind), None)
        raise ValueError("trigger: start | stage:<k> | grasp:<arm> | release:<arm>")

    # ----- inspection -----------------------------------------------------------------------------------------
    def inspect_policy(self, task):
        pol = self._policy(task)[0]
        if PI.is_pi05(pol):
            d = PI.describe(pol, TASKS[task]["platform"], self._hz(task))
            return {**d, "predicted_chunk_steps": d["executed_chunk_steps"], "executed_chunk_steps": self._horizon(task),
                    "operators": OPERATORS}
        cfg, P = pol.config, dict(pol.named_parameters())
        dof = "0..6" if TASKS[task]["platform"] == "duobench" else "0..5"
        return {"type": "ACT (LeRobot)", "platform": TASKS[task]["platform"], "control_hz": self._hz(task),
                "executed_chunk_steps": self._horizon(task), "params_total": int(sum(p.numel() for p in pol.parameters())),
                "inputs": {k: list(v.shape) for k, v in cfg.input_features.items()},
                "action_layout": f"[left_joint_{dof}, left_gripper, right_joint_{dof}, right_gripper]",
                "encoder_sequence": "latent token, state token (both arms, one linear projection), then ResNet-18 "
                                    "feature tokens per camera (token_groups give the slices)",
                "decoder": "1 layer; input is all zeros, so observations reach actions only through cross-attention",
                "token_groups": {k: [v.start, v.stop] for k, v in self._groups(task).items()}, "localization_sites": SITES,
                "editable_tensors": {t: list(AL.weight_of(pol, t)[1][AL.weight_of(pol, t)[2]].shape) for t in COMPAT},
                "editability": "tensors downstream of the encoder input tokens (exact token replay); backbone and "
                               "input projections are not editable in this version", "operators": OPERATORS}

    def inspect_tensor(self, task, name):
        pol = self._policy(task)[0]
        P, rows = dict(pol.named_parameters()), None
        if name in COMPAT or name.removesuffix(".weight") in COMPAT:       # editable tensor (value = in_proj rows)
            name, W, rows = AL.weight_of(pol, name.removesuffix(".weight"))
            W = W[rows]
        elif name in P:
            W = P[name].detach().double().cpu().numpy()
        else:
            return {"error": f"unknown parameter; use an editable tensor {COMPAT} or a parameter name"}
        sv = np.linalg.svd(W.reshape(W.shape[0], -1), compute_uv=False) if W.ndim > 1 else np.abs(W)
        return {"name": name, "rows": rows and [rows.start, rows.stop], "shape": list(W.shape), "fro_norm": _r(np.linalg.norm(W)), "top_singular_values":
                [_r(x) for x in sv[:8]], "effective_rank_99pct": int(np.searchsorted(np.cumsum(sv ** 2) / (sv ** 2).sum(), 0.99) + 1)}

    # ----- task selection and behavioural diagnosis ----------------------------------------------------------
    def list_tasks(self):
        return {t: {"phases": v["phases"], "admission": v.get("admission"), "policies": list(v["policies"]),
                    "editable": self.kind, "admitted_targets": (v.get("g3_admitted") or {}).get(self.kind) or []}
                for t, v in TASKS.items()}

    @_cached
    def baseline(self, task, n=10, policy=None):
        if (e := self._probe_ok(task)):
            return e
        policy = policy or self.kind
        hz = self._hz(task)
        runs = {s: self._sham_run(task, s, policy) for s in self._seeds("discovery", min(int(n), self.lim["probe_seeds_max"]))}
        ev = {s: self._events(r) for s, r in runs.items()}
        stages = sorted({k for e in ev.values() for k in e["stage"]})
        return {"task": task, "policy": policy, "seeds": list(runs), "success": sum(r["success"] for r in runs.values()),
                "n": len(runs), "max_stage_histogram": {k: sum(r["max_stage"] == k for r in runs.values()) for k in stages},
                "median_stage_entry_s": {k: _med([e["stage"][k] / hz if e["stage"].get(k) is not None else None
                                                  for e in ev.values()]) for k in stages},
                "median_first_grasp_s": {a: _med([next((t / hz for t, k in e[a] if k == "grasp"), None)
                                                  for e in ev.values()]) for a in OTHER},
                "collisions": {a: sum(any(g[f"collision_{a}"] for g in r["gt"]) for r in runs.values()) for a in OTHER}}

    def _held(self, D, pol, task, seed, hold, env, hor, sham):
        """One held run and its sham under the protocol's hold executor. fixed_clock: the chunk index keeps running
        during the hold (G1/G2; release discontinuity) and the sham is the nominal run. replan_on_release: the policy
        is re-queried when the hold ends and that chunk executes from its first step; the sham is matched (same seed,
        no hold, one extra query at the release step), so both have the same query schedule."""
        p, a, b = pol
        if self.executor != "replan_on_release":
            return D.rollout(p, a, b, task, seed, hold=hold, env=env, horizon=hor), sham
        held = D.rollout(p, a, b, task, seed, hold=hold, env=env, horizon=hor, replan_on_release=True)
        if held.get("replanned_at") is None:
            return held, sham
        return held, D.rollout(p, a, b, task, seed, env=env, horizon=hor, replan_at=held["replanned_at"])

    @_cached
    def intervene(self, task, arm, trigger="start", duration_s=2.0, n=8, policy=None, executed_steps=None):
        """Hold one arm (joints + gripper frozen at its last command) for duration_s from the trigger; report the
        other arm's next event delay (inheritance = delay / hold) and stage-entry delays, paired with the sham.
        executed_steps: EXECUTOR diagnostic (not an edit): actions executed per policy query for sham and held run,
        to test re-planning frequency / reaction latency as the cause of a coordination failure."""
        if (e := self._probe_ok(task)):
            return e
        D, HZ = self._plat(task), self._hz(task)
        pol, pre, post = self._policy(task, policy)
        hold, other, rows = int(float(duration_s) * HZ), OTHER[arm], []
        hor = int(executed_steps) if executed_steps else self._horizon(task, policy)
        if not 1 <= hor <= int(getattr(getattr(pol, "config", None), "chunk_size", None) or self._horizon(task, policy)):
            return {"error": "executed_steps must be between 1 and the policy's chunk length"}
        for s in self._seeds("discovery", min(int(n), self.lim["probe_seeds_max"])):
            sham = self._sham_run(task, s, policy) if not executed_steps else \
                D.rollout(pol, pre, post, task, s, env=self._envr(task), horizon=hor)
            t0 = self._t0(sham, trigger)
            if t0 is None:
                rows.append({"seed": s, "skipped": "trigger not reached in sham"})
                continue
            held, sham = self._held(D, (pol, pre, post), task, s, (arm, t0, hold), self._envr(task), hor, sham)
            es, eh = self._events(sham), self._events(held)
            nx = lambda e: next(((t, k) for t, k in e[other] if t >= t0), (None, None))
            (ts, ks), (th, kh) = nx(es), nx(eh)
            delay = (th - ts) if ts is not None and th is not None and ks == kh else None
            rows.append({"seed": s, "t0_s": _r(t0 / HZ, 2), "other_next_event": ks, "delay_s": _r(delay / HZ, 2) if delay is not None else None,
                         "inheritance": _r(delay / hold) if delay is not None else None,
                         "stage_entry_delay_s": {k: _r((eh["stage"].get(k) - v) / HZ, 2) for k, v in es["stage"].items()
                                                 if v is not None and v > t0 and eh["stage"].get(k) is not None},
                         "success_sham": sham["success"], "success_held": bool(held["success"])})
        ok = [r for r in rows if "skipped" not in r]
        return {"task": task, "held_arm": arm, "trigger": trigger, "hold_s": duration_s, "per_seed": rows,
                "intervention_type": "diagnostic arm hold" + (f" + executor re-planning every {hor} steps" if executed_steps else "")
                + f" (hold executor: {self.executor})",
                "median_inheritance": _med([r["inheritance"] for r in ok]),
                "success_sham": sum(r["success_sham"] for r in ok), "success_held": sum(r["success_held"] for r in ok)}

    @_cached
    def necessity(self, task, arm, trigger="start", duration_s=2.0, n=8):
        """Open-loop physical necessity: replay each successful sham's commands with only `arm` delayed by
        duration_s at the trigger (other arm on schedule) and, as control, with both arms delayed. If the control
        succeeds but the one-arm delay fails, the partner's timing in that phase is physically required."""
        if (e := self._probe_ok(task)):
            return e
        D, HZ = self._plat(task), self._hz(task)
        hold, res = int(float(duration_s) * HZ), {"one_arm": 0, "both": 0, "n": 0}
        for s in self._seeds("discovery", min(int(n), self.lim["probe_seeds_max"])):
            sham = self._sham_run(task, s)
            t0 = self._t0(sham, trigger)
            if not sham["success"] or t0 is None:
                continue
            lay = {a: (slice(l[0], l[1]), l[2]) for a, l in sham["layout"].items()}
            one = D.shifted_commands(sham["exec"], lay, arm, t0, hold)
            both = D.shifted_commands(sham["exec"], lay, arm, t0, hold, other_wait=t0)
            res["n"] += 1
            for k, ex in (("one_arm", one), ("both", both)):
                res[k] += bool(D.rollout(None, None, None, task, s, replay=ex, env=self._envr(task))["success"])
        return {"task": task, "delayed_arm": arm, "trigger": trigger, "delay_s": duration_s,
                "successful_shams_replayed": res["n"], "success_one_arm_delayed": res["one_arm"],
                "success_both_delayed_control": res["both"]}

    # ----- counterfactual pairs -------------------------------------------------------------------------------
    def _build(self, task, split, n, stages=None, attribution=False):
        D, hz = self._plat(task), self._hz(task)
        pol, pre, post = self._policy(task)
        files, a, b = [], *SPLITS[split]
        onset = PROTOCOLS[self.protocol].get("pair_query") == "onset"     # G3.1: + stage-onset query steps
        for s in range(a, b):
            if len(files) >= n:
                break
            g = os.path.join(self.log_dir, "pairs", f"{task}_{'' if self.kind == 'act' else self.kind + '_'}{split}_s{s}")
            f = g + ("_onset" if onset else "") + ".npz"
            if os.path.exists(g + ".nosuccess"):             # recorded unsuccessful sham: never re-rolled (fixed set)
                continue
            if not os.path.exists(f):
                sham = D.rollout(pol, pre, post, task, s, env=self._envr(task), horizon=self._horizon(task))
                if not sham["success"]:
                    open(g + ".nosuccess", "w").close()
                    continue
                if self.kind == "pi05":                 # stored exact inputs + sample ids (fixed-noise replay)
                    meta, smp = PI.build_pairs(pol, pre, post, self._envr(task), task, s, sham["exec"], sham["gt"], D,
                                               lags=(hz, 2 * hz), horizon=self._horizon(task), attribution=attribution,
                                               stages=stages, onset=onset)
                    if meta:
                        PI.save_pairs(f, meta, smp, ("seed", "t", "lagging_arm", "lag", "stage", "resp", "other_rows")
                                      + tuple(k for k in meta[0] if k.startswith("attr_")))
                        files.append(f)
                    continue
                pairs = C.build(pol, pre, post, self._envr(task), task, s, sham["exec"], sham["gt"],
                                attribution=attribution, stages=stages, D=D, lags=(hz, 2 * hz), onset=onset)
                if not pairs:
                    continue
                keep = ("seed", "t", "lagging_arm", "lag", "stage", "resp", "other_rows") + tuple(
                    k for k in pairs[0] if k.startswith("attr_"))
                np.savez_compressed(f, meta=np.array([json.dumps({k: p[k] for k in keep}) for p in pairs]),
                                    base_tok=np.stack([p["base_act"]["tokens"] for p in pairs]),
                                    cf_tok=np.stack([p["cf_act"]["tokens"] for p in pairs]), pos=pairs[0]["base_act"]["pos"])
            files.append(f)
        return PI.load_pairs(files, self._horizon(task)) if self.kind == "pi05" else C.load_pairs(files)

    @_cached
    def make_pairs(self, task, n=4):
        """Discovery counterfactual pairs for a task (all stages, both arms lagging 1 s and 2 s), with the other
        arm's response and input attribution summarised per stage."""
        if (e := self._probe_ok(task)):
            return e
        meta, A = self._build(task, "discovery", min(int(n), 6), attribution=True)
        self.pairs[(task, "discovery")] = (meta, A)
        out = {}
        for arm in OTHER:
            for st in sorted({m["stage"] for m in meta}):
                sel = [m for m in meta if m["lagging_arm"] == arm and m["stage"] == st]
                if not sel:
                    continue
                out[f"{arm}_lagging_stage{st}"] = {"n_pairs": len(sel), "other_arm_response_rad": _med([m["resp"] for m in sel]),
                                                   **{k[5:]: _med([m[k] for m in sel]) for k in sel[0] if k.startswith("attr_")}}
        return {"task": task, "seeds": sorted({m["seed"] for m in meta}), "per_direction_and_stage": out,
                "definition": "response = max |change| of the other arm's executed 30-step plan when only the lagging "
                              "arm's configuration is replaced by its own configuration 1-2 s earlier (rendered); "
                              "attribution = response when only that input of the counterfactual is patched in"}

    # ----- target lock ----------------------------------------------------------------------------------------
    def report_unsuitable(self, task, phases, cause, reason, evidence=""):
        """Record a failure the agent judges unsuitable for weight editing (e.g. executor coupling, physical
        coupling, missing competence), with its causal class and evidence. Does not lock a target."""
        if cause not in CAUSES:
            return {"error": f"cause must be one of {CAUSES}"}
        row = {"event": "unsuitable_for_editing", "task": task, "phases": phases, "cause": cause, "reason": reason,
               "evidence": evidence}
        self.records.append(row)
        self._ledger(row)
        return {"recorded": row}

    def declare_target(self, task, phases, category, objective, arm, rationale="", cause=None):
        """Lock ONE target for the session (cannot be changed). Builds calibration and development-validation pairs."""
        if self.target is not None:
            return {"error": "target already locked", "target": self.target}
        if task not in TASKS or self.kind not in TASKS[task]["policies"]:
            return {"error": f"task has no admitted editable ({self.kind}) checkpoint"}
        reg = TASKS[task]["phases"]
        phases = [int(p) for p in (phases if isinstance(phases, list) else [phases])]
        if not phases or any(p not in reg for p in phases):
            return {"error": f"phases must be registered stages of {task}: {list(reg)}"}
        if any(category not in reg[p]["categories"] for p in phases):
            return {"error": f"category {category} is not assigned to all of phases {phases} in the registry"}
        if objective not in ALLOWED or category not in ALLOWED[objective]:
            return {"error": f"objective must match the category: {ALLOWED}"}
        if arm not in OTHER:
            return {"error": "arm: left | right (the intervened arm)"}
        proto = PROTOCOLS[self.protocol]
        if proto.get("admission"):        # G3: only targets admitted before the session (src/wsp/admit.py)
            adm = (TASKS[task].get("g3_admitted") or {}).get(self.kind) or []
            if not any(a["arm"] == arm and sorted(a["phases"]) == sorted(phases) for a in adm):
                return {"error": f"protocol {self.protocol} accepts only admitted targets; admitted for {task}/{self.kind}: {adm}"}
        self.target = {"task": task, "phases": phases, "category": category, "objective": objective, "arm": arm,
                       "protected_phases": [p for p in reg if p not in phases], "rationale": rationale,
                       "cause": cause if cause in CAUSES else None,
                       "criteria": criteria(self.protocol, objective),
                       "phase_status": {p: reg[p]["status"] for p in phases}}
        target, self.target = self.target, None          # locked only if every split can measure the target
        counts, scenes = {}, {"discovery": 4, "calibration": 6, "validation": 6, **proto.get("scenes", {})}
        for split, n in scenes.items():   # n = successful scenes (seeds) whose pairs are built
            meta, A = self.pairs.get((task, split)) or self._build(task, split, n)
            self.pairs[(task, split)] = (meta, A)
            tgt = [m for m in meta if m["lagging_arm"] == arm and m["stage"] in phases]
            counts[split] = {"target": len(tgt), "protected": sum(m["stage"] not in phases for m in meta),
                             "scenes": len({m.get("seed") for m in meta}), "target_scenes": len({m.get("seed") for m in tgt}),
                             "by_delayed_arm_and_stage": dict(sorted(Counter(f'{m["lagging_arm"]}@{m["stage"]}' for m in meta).items()))}
        short = [s for s, c in counts.items() if c["target"] < MIN_PAIRS or c["protected"] < MIN_PAIRS
                 or c["target_scenes"] < proto.get("min_target_scenes", 0)]
        if short:
            return {"error": f"not locked: fewer than {MIN_PAIRS} target or protected pairs (or fewer than "
                             f"{proto.get('min_target_scenes', 0)} scenes with target pairs) in {short} for delayed arm "
                             f"{arm} at phases {phases}; choose phases/arm where pairs exist", "pair_counts": counts}
        self.target, self._ref = target, {}
        out = {"locked": self.target, "pair_counts": counts}
        if objective == "strengthen":   # sign of the learned response before any edit (discovery pairs, no edit applied)
            off = self._offline({}, "discovery")
            w0 = off["target_wait_original"]
            out["target_wait_original_discovery"], out["scene_wait_original_discovery"] = w0, off.get("scene_wait_original")
            if self.target["criteria"].get("signed_absolute"):   # G3: signed absolute gain; a wrong-sign response
                self.target["wait_original"] = off.get("scene_wait_original")   # is redirected (see _sign)
                out["operator_direction"] = "reverse (toward waiting)" if self._sign() < 0 else "amplify"
            elif w0 is not None and w0 <= self.target["criteria"].get("wait_original_min", 0.0):
                out["warning"] = ("the original response of the other arm to this delay does not wait (target_wait_original "
                                  f"{w0} <= {self.target['criteria'].get('wait_original_min', 0.0)}): amplifying it amplifies "
                                  "the failure and no strengthen edit can pass the waiting criterion. The missing behaviour is "
                                  "a response the policy does not express here; consider report_unsuitable (e.g. "
                                  "missing_competence / context_selection) rather than edits.")
        return out

    def _split(self, split, task=None, phases=None):
        """(meta relabelled to target/protected, arrays) for the locked target or an explicit (task, phases)."""
        task = task or (self.target or {}).get("task")
        phases = [int(p) for p in (phases if phases is not None else (self.target or {}).get("phases", []))]
        if task is None or not phases:
            raise ValueError("declare a target first, or pass task and phases")
        if (task, split) not in self.pairs:
            self.pairs[(task, split)] = self._build(task, split, 4)
        meta, A = self.pairs[(task, split)]
        meta = copy.deepcopy(meta)
        for m in meta:
            m["phase"] = "approach" if m["stage"] in phases else "carry"
        return meta, A

    # ----- localization ---------------------------------------------------------------------------------------
    def _norm(self, layer, tokens=None):
        layer = layer if layer.startswith("model.") else "model." + layer
        if layer not in SITES + COMPAT:
            raise ValueError(f"unknown site {layer}; sites: {SITES}")
        if tokens is not None and tokens not in self._groups():
            raise ValueError(f"token groups of this policy: {list(self._groups())}")
        return layer, (tokens if layer.startswith("model.encoder") else None)   # token groups: encoder sites only

    def patch(self, layer, arm, tokens=None, task=None, phases=None):
        self._task = task or self._task
        layer, tokens = self._norm(layer, tokens)
        meta, A = self._split("discovery", task, phases)
        f = AL.patch_layer(self._policy(task or self.target["task"])[0], A, meta, arm, layer, tokens=tokens,
                          groups=self._groups(task))
        return {"layer": layer, "tokens": tokens, "share_of_target_contrast": f["approach"],
                "share_of_protected_contrast": f["carry"]}

    def _site(self, layer, which, idx, A, tokens=None):
        """Output activations of a module during exact replay, as d x n columns (decoder: first 30 chunk tokens)."""
        pol, keep = self._policy(self.target["task"] if self.target else self._task)[0], []
        mod = dict(pol.named_modules())[layer]
        first = lambda o: o[0] if isinstance(o, tuple) else o
        h = mod.register_forward_hook(lambda m, a, o: keep.append(first(o).detach().double().cpu().numpy()))
        C.replay(pol, A[f"{which}_tok"][idx], A["pos"], batch=max(len(idx), 1))
        h.remove()
        if PI.is_pi05(pol):
            return PI.site_columns(keep, pol.config.num_inference_steps)
        X = keep[0]
        if layer == "model.action_head":
            X = X.transpose(2, 0, 1)[:, :, :30]
        elif layer.startswith("model.decoder"):
            X = X[:30].transpose(2, 1, 0)
        else:
            X = X[self._groups()[tokens] if tokens else slice(None)].transpose(2, 1, 0)
        return X.reshape(X.shape[0], -1)

    def subspace(self, layer, arm, tokens=None, k=6, task=None, phases=None):
        """Do the unnecessary (target-phase) and necessary (protected-phase) contrasts share feature directions at
        this site? Principal cosines, energy of the target contrast outside the protected / normal subspaces."""
        self._task = task or self._task
        layer, tokens = self._norm(layer, tokens)
        meta, A = self._split("discovery", task, phases)
        it = [i for i, m in enumerate(meta) if m["lagging_arm"] == arm and m["phase"] == "approach"]
        ip = [i for i, m in enumerate(meta) if m["phase"] == "carry"]
        if not it or not ip:
            return {"error": "need pairs in both target and protected phases"}
        Dt = self._site(layer, "cf", it, A, tokens) - self._site(layer, "base", it, A, tokens)
        Dp = self._site(layer, "cf", ip, A, tokens) - self._site(layer, "base", ip, A, tokens)
        Xn = self._site(layer, "base", list(range(len(meta))), A, tokens)
        Xn = Xn - Xn.mean(1, keepdims=True)

        def basis(M, e):
            U, s, _ = np.linalg.svd(M, full_matrices=False)
            return U[:, :int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), e) + 1)]
        Ut, Up = O.principal(Dt, k), O.principal(Dp, k)
        out = lambda B: _r(1 - np.linalg.norm(B.T @ Dt) ** 2 / np.linalg.norm(Dt) ** 2)
        P90, P99, N99 = basis(Dp, 0.9), basis(Dp, 0.99), basis(Xn, 0.99)
        return {"layer": layer, "tokens": tokens, "principal_cosines_target_vs_protected":
                [_r(c, 3) for c in np.linalg.svd(Ut.T @ Up, compute_uv=False)],
                "target_energy_outside_protected_90pct_subspace": out(P90), "dims_protected_90pct": P90.shape[1],
                "target_energy_outside_protected_99pct_subspace": out(P99), "dims_protected_99pct": P99.shape[1],
                "target_energy_outside_normal_variance_99pct": out(N99), "dims_normal_99pct": N99.shape[1],
                "target_effective_dims_90pct": basis(Dt, 0.9).shape[1]}

    def phase_probe(self, layer, tokens=None, task=None, phases=None):
        """Is the target-vs-protected phase linearly decodable from normal activations here (closed-form ridge
        discriminant, leave-one-seed-out)? Decodable phase context is a precondition for context-dependent edits."""
        self._task = task or self._task
        layer, tokens = self._norm(layer, tokens)
        meta, A = self._split("discovery", task, phases)
        idx = list(range(len(meta)))
        X = self._site(layer, "base", idx, A, tokens)
        reps = X.shape[1] // len(idx)
        X = X.reshape(X.shape[0], len(idx), reps).mean(2)
        y = np.array([1.0 if m["phase"] == "approach" else -1.0 for m in meta])
        seeds, acc = np.array([m["seed"] for m in meta]), []
        for s in np.unique(seeds):
            tr, te = seeds != s, seeds == s
            mu = X[:, tr].mean(1, keepdims=True)
            Xt = X[:, tr] - mu
            w = np.linalg.solve(Xt @ Xt.T + 1e-2 * np.trace(Xt @ Xt.T) / X.shape[0] * np.eye(X.shape[0]), Xt @ y[tr])
            acc.append(float(np.mean(np.sign(w @ (X[:, te] - mu)) == y[te])))
        return {"layer": layer, "tokens": tokens, "leave_one_seed_out_accuracy": _r(np.mean(acc), 3),
                "chance": _r(max(np.mean(y > 0), np.mean(y < 0)), 3)}

    @_cached
    def editability(self, tensors=None):
        """Per compatible tensor, on discovery pairs of the locked target: share of target-contrast input energy
        outside the span of normal inputs (selectivity headroom of a linear edit). No edit is registered."""
        from .audit import separability
        if self.target is None:
            return {"error": "declare_target first"}
        tensors = [t for t in (tensors or COMPAT) if t in COMPAT]
        meta, A = self._split("discovery")
        pol = self._policy(self.target["task"])[0]
        return {"split": "discovery", "tensors": {t: separability(pol, A, meta, self.target["arm"], t) for t in tensors}}

    def ablate_subspace(self, layer, arm, k=2, strength=1.0, tokens=None):
        """Diagnostic activation intervention (not an edit): remove k target-contrast directions, orthogonalised
        against the protected contrast, from this module's output (all or one token group) and measure the target,
        untargeted and protected contrast ratios and normal drift on discovery pairs."""
        layer, tokens = self._norm(layer, tokens)
        import torch
        meta, A = self._split("discovery")
        it = [i for i, m in enumerate(meta) if m["lagging_arm"] == arm and m["phase"] == "approach"]
        ip = [i for i, m in enumerate(meta) if m["phase"] == "carry"]
        Dt = self._site(layer, "cf", it, A, tokens) - self._site(layer, "base", it, A, tokens)
        Dp = self._site(layer, "cf", ip, A, tokens) - self._site(layer, "base", ip, A, tokens)
        Up = O.principal(Dp, max(1, min(Dp.shape) // 2))
        Q = O.principal(Dt - Up @ (Up.T @ Dt), int(k))
        Pm = torch.as_tensor(np.eye(Q.shape[0]) - float(strength) * Q @ Q.T, dtype=torch.float32)
        pol = self._policy(self.target["task"])[0]
        mod, dev = dict(pol.named_modules())[layer], next(pol.parameters()).device
        sl = self._groups()[tokens] if tokens else slice(None)

        def hook(m, a, o):
            x = (o[0] if isinstance(o, tuple) else o).clone()
            x[sl] = (x[sl].float() @ Pm.to(dev)).to(x.dtype)  # project in fp32; bf16 policies (π0.5) keep their dtype
            return (x, *o[1:]) if isinstance(o, tuple) else x
        self._offline({}, "discovery")                    # cache unablated references before hooking
        h = mod.register_forward_hook(hook)
        try:
            res = self._offline({}, "discovery")
        finally:
            h.remove()
        return {"layer": layer, "tokens": tokens, "k": int(k), **res}

    # ----- editing --------------------------------------------------------------------------------------------
    def _sign(self):
        """Operator direction: -1 suppress, +1 strengthen. G3 strengthen moves TOWARD waiting: with a wrong-sign
        learned response (scene-mean waiting < 0 on discovery at lock) the response is reversed (sign -1; strength > 1
        flips it), so a strengthen edit can redirect, not only amplify."""
        T = self.target
        if T["objective"] == "suppress":
            return -1.0
        w = (T.get("wait_original") or {}).get("mean")
        return -1.0 if T["criteria"].get("signed_absolute") and w is not None and w < 0 else 1.0

    def _cap_ok(self):
        cap = self.lim["candidate_edits"] if self.round_cap is None else min(self.lim["candidate_edits"], self.round_cap)
        return self.budget["candidate_edits"] < cap

    def edit(self, operator, tensor, strength=0.5, k=None, protect_tol=None, ridge=None):
        """Apply one operator to one compatible tensor for the locked target, fitted on calibration pairs."""
        if self.target is None:
            return {"error": "declare_target first"}
        if tensor not in COMPAT or operator not in OPERATORS:
            return {"error": f"tensor must be one of {COMPAT}; operator one of {OPERATORS}"}
        if operator == "neuron" and not (tensor.endswith(("linear2",) + PI.NEURON_OK) or tensor == "model.action_head"):
            return {"error": "neuron programming applies to tensors whose inputs are hidden units (linear2, action_head)"}
        if not self._cap_ok():
            return {"error": "candidate-edit budget for this round exhausted"}
        T, s = self.target, float(strength)
        sign = self._sign()
        pol = self._policy(T["task"])[0]
        meta, A = self._split("calibration")
        it = [i for i, m in enumerate(meta) if m["lagging_arm"] == T["arm"] and m["phase"] == "approach"]
        ip = [i for i, m in enumerate(meta) if m["phase"] == "carry" or m["lagging_arm"] != T["arm"]]
        if not it:
            return {"error": "no calibration pairs in the target phases for this arm"}
        try:
            return self._edit(operator, tensor, s, sign, pol, meta, A, it, ip, k, protect_tol, ridge)
        except np.linalg.LinAlgError as err:          # e.g. inputs identically zero at this tensor (decoder query)
            self._ledger({"event": "refused_numerical", "operator": operator, "where": tensor, "error": str(err)})
            return {"error": f"operator is numerically undefined at this tensor ({err}); not registered, budget not charged"}

    def _edit(self, operator, tensor, s, sign, pol, meta, A, it, ip, k, protect_tol, ridge):
        allp = list(range(len(meta)))
        Kt = AL.layer_inputs(pol, A, it, "cf", tensor) - AL.layer_inputs(pol, A, it, "base", tensor)
        Kp = AL.layer_inputs(pol, A, ip, "cf", tensor) - AL.layer_inputs(pol, A, ip, "base", tensor)
        Kb = AL.layer_inputs(pol, A, allp, "base", tensor)
        pname, Wfull, rs = AL.weight_of(pol, tensor)
        W = Wfull[rs]
        P = dict(pol.named_parameters())
        bname = pname.replace("in_proj_weight", "in_proj_bias") if ".value" in tensor else f"{tensor}.bias"
        b = P[bname].detach().double().cpu().numpy()[rs] if bname in P else np.zeros(W.shape[0])
        rows = np.array(meta[it[0]]["other_rows"]) if tensor in ("model.action_head", PI.HEAD) else np.arange(W.shape[0])
        K0 = np.hstack([Kb, Kp])
        tol, rg = (1e-3 if protect_tol is None else float(protect_tol)), (0.0 if ridge is None else float(ridge))
        R = sign * s * (W[rows] @ Kt)
        db, info = np.zeros_like(b), {}
        if operator == "protected_contrast":
            Cd = W @ Kt
            Cd[rows] = (1 + sign * s) * Cd[rows]
            rep = contrast_edit(W, Kt, Cd, K0, rows=rows, rtol=tol, ridge=rg)
            dW, info = rep.dW, {"status": rep.status, "protected_rank": rep.protected_rank, "editable_rank": rep.editable_rank}
        elif operator == "alphaedit":
            dW, info = O.alphaedit(W, rows, Kt, R, K0, eig_tol=tol)
        elif operator == "memit":
            dW, info = O.memit(W, rows, Kt, R, K0, lam=1.0 / max(tol, 1e-12))
        elif operator == "emmet":
            U = O.principal(Kt, int(k or 8))
            dW, info = O.emmet(W, rows, U, (1 + sign * s) * (W[rows] @ U), K0, ridge=max(rg, 1e-6))
        elif operator == "rank_one":
            kk = Kt.mean(1)
            dW, info = O.rank_one(W, rows, kk, (1 + sign * s) * (W[rows] @ kk), Kb)
        elif operator == "leace":
            Xb = AL.layer_inputs(pol, A, it, "base", tensor)
            X = np.hstack([Xb, Xb + Kt])
            dW, db, info = O.leace(W, b, rows, X, np.r_[np.zeros(Xb.shape[1]), np.ones(Xb.shape[1])])
        elif operator == "project_out":
            if sign > 0:
                return {"error": "project_out removes directions; use it for suppress objectives"}
            Yp = W[rows] @ np.hstack([Kp, Kb - Kb.mean(1, keepdims=True)])
            dW, db, info = O.project_out(W, b, rows, W[rows] @ Kt, Yp, k=int(k or 2), strength=s)
        else:
            dW, info = O.neuron(W, Kt, Kp, Kb, k=int(k or 16), strength=s if sign < 0 else -s)
        dWf = np.zeros_like(Wfull)
        dWf[rs] = dW
        tensors = {pname: dWf}
        if np.any(db):
            dbf = np.zeros(P[bname].shape[0])
            dbf[rs] = db
            tensors[bname] = dbf
        return self._register(operator, tensor, tensors, {"strength": s, "k": k, "protect_tol": tol, "ridge": rg},
                              {kk: v for kk, v in info.items() if not isinstance(v, np.ndarray)}, W, dW)

    def allocate(self, tensors, k=4, strength=1.0, protect_weight=10.0, max_rel_norm=0.05):
        """Response-based multi-layer allocation over the given compatible tensors (forward finite differences,
        preservation-penalised least squares, per-tensor norm caps)."""
        if self.target is None:
            return {"error": "declare_target first"}
        groups = [g for g in tensors if g in ALLOC]
        if not groups or len(groups) != len(tensors):
            return {"error": f"tensors must be a subset of {ALLOC}"}
        if not self._cap_ok():
            return {"error": "candidate-edit budget for this round exhausted"}
        T = self.target
        ed, alloc, pred = AL.allocate(self._policy(T["task"])[0], self._split("calibration"), T["arm"], groups, k=int(k),
                                      strength=float(strength), lam=float(protect_weight), max_rel_norm=float(max_rel_norm),
                                      sign=self._sign())
        return self._register("response_allocation", "+".join(groups), ed,
                              {"k": k, "strength": strength, "protect_weight": protect_weight, "max_rel_norm": max_rel_norm},
                              {"allocation": alloc, **pred})

    def _register(self, operator, where, tensors, params, info, W=None, dW=None):
        if not any(np.any(v) for v in tensors.values()):     # infeasible / empty: not a candidate, no budget used
            self._ledger({"event": "refused_empty", "operator": operator, "where": where, "params": params, "solver_info": info})
            return {"error": "operator produced no weight change (e.g. no editable directions remain after "
                             "protection); not registered, budget not charged", "solver_info": info}
        for k, e in self.edits.items():                       # exact duplicate of an existing candidate
            if set(e["tensors"]) == set(tensors) and all(np.array_equal(e["tensors"][n], tensors[n]) for n in tensors):
                return {"error": f"identical to {k} (a parameter had no effect for this operator); not registered, "
                                 "budget not charged", "duplicate_of": k}
        self.budget["candidate_edits"] += 1
        eid = f"E{len(self.edits) + 1:02d}_{operator}"
        self.edits[eid] = {"tensors": tensors, "operator": operator, "where": where, "params": params}
        if not getattr(self, "_rebuilding", False):          # weight deltas kept for videos/audit/resume
            os.makedirs(os.path.join(self.log_dir, "edits"), exist_ok=True)
            np.savez_compressed(os.path.join(self.log_dir, "edits", f"{eid}.npz"),
                                **{n.replace(".", "__"): np.asarray(v, np.float32) for n, v in tensors.items()})
        out = {"edit_id": eid, "operator": operator, "where": where, "params": params, "solver_info": info,
               "changed_scalars": int(sum(np.count_nonzero(v) for v in tensors.values())),
               "fit_on_calibration": self._offline(tensors, "calibration"),
               "heldout_discovery": self._offline(tensors, "discovery")}
        if W is not None:
            out["rel_fro_norm"] = _r(np.linalg.norm(dW) / np.linalg.norm(W))
        self.edits[eid]["discovery"] = out["heldout_discovery"]
        self._ledger({"event": "rebuilt" if getattr(self, "_rebuilding", False) else "candidate", **out})
        return out

    def compose(self, edit_ids, weights=None):
        """Weighted sum of registered edits (agent-chosen coefficients, |w| <= 2); a new budgeted candidate."""
        ids = [e for e in edit_ids if e in self.edits]
        w = [1.0] * len(ids) if weights is None else [float(x) for x in weights]
        if len(ids) < 1 or len(ids) != len(edit_ids) or len(w) != len(ids) or (len(ids) < 2 and w[0] == 1.0):
            return {"error": "need known edit ids (>= 2, or one with a weight != 1) and one weight per id"}
        if any(abs(x) > 2.0 for x in w):
            return {"error": "weights must lie in [-2, 2]"}
        if not self._cap_ok():
            return {"error": "candidate-edit budget for this round exhausted"}
        tensors = {}
        for e, x in zip(ids, w):
            for n, d in self.edits[e]["tensors"].items():
                tensors[n] = tensors.get(n, 0) + x * d
        return self._register("compose", "+".join(f"{x:g}*{e}" for e, x in zip(ids, w)), tensors,
                              {"parts": ids, "weights": w}, {})

    def resume(self, prev):
        """Continue a previous session: same locked target (same pairs), its candidates and their latest recorded
        evaluations, following the resume chain back to the session that created each candidate. Tensors come from
        the creating session's saved delta, else its saved closed-loop checkpoint, else the logged operator call
        re-run and verified against the ledger (discovery and calibration within 2%). Budget starts fresh."""
        chain, d = [], prev.rstrip("/")
        while d:
            chain.insert(0, d)
            led = [json.loads(l) for l in open(os.path.join(d, "edits_ledger.jsonl"))]
            parent = next((r["from"] for r in led if r["event"] == "resumed"), None)
            d = os.path.join(os.path.dirname(d), parent) if parent else None
        T = json.load(open(sorted(glob.glob(os.path.join(prev, "verdict_*.json")))[-1]))["target"]
        for f in glob.glob(os.path.join(chain[0], "pairs", "*.npz")):
            q = os.path.join(self.log_dir, "pairs", os.path.basename(f))
            if not os.path.exists(q):
                os.symlink(os.path.realpath(f), q)
        disc = sorted(glob.glob(os.path.join(self.log_dir, "pairs", f"{T['task']}_discovery_s*.npz")))
        if disc:                                   # the original session's discovery set (make_pairs may use > 4 seeds)
            self.pairs[(T["task"], "discovery")] = C.load_pairs(disc)
        lock = self.declare_target(T["task"], T["phases"], T["category"], T["objective"], T["arm"], T.get("rationale", ""))
        if "error" in lock:
            return lock
        status, cap = {}, self.lim
        self.lim, self.round_cap, self._rebuilding = {**cap, "candidate_edits": 10 ** 6}, None, True
        evals = {}
        for sess in chain:
            ledger = [json.loads(l) for l in open(os.path.join(sess, "edits_ledger.jsonl"))]
            for r in [r for r in ledger if r["event"] == "candidate"]:
                ts = self._recover(sess, T, r, status)
                if ts is not None:
                    self.edits[r["edit_id"]] = {"tensors": ts, "operator": r["operator"], "where": r["where"],
                                                "params": r.get("params") or {}, "discovery": r.get("heldout_discovery"),
                                                "from_session": os.path.basename(sess)}
            vs = sorted(glob.glob(os.path.join(sess, "verdict_*.json")))
            proto = ((json.load(open(vs[-1]))["target"] or {}).get("criteria") or {}).get("protocol", "G1") if vs else "G1"
            evals.update({x["edit_id"]: (proto, x) for x in ledger if x["event"] == "evaluation"})   # latest wins
        for eid, (proto, x) in evals.items():
            if eid in self.edits:                 # another protocol's verdict is context only: re-evaluated here
                key = "evaluation" if proto == self.protocol else "prior_evaluation"
                self.edits[eid][key] = {**{k: v for k, v in x.items() if k not in ("event", "target")}, "protocol": proto}
        os.makedirs(os.path.join(self.log_dir, "edits"), exist_ok=True)
        for eid, e in self.edits.items():          # exact deltas under their original ids, for later resumes/videos
            np.savez_compressed(os.path.join(self.log_dir, "edits", f"{eid}.npz"),
                                **{n.replace(".", "__"): np.asarray(v, np.float32) for n, v in e["tensors"].items()})
        self.lim, self.budget, self._rebuilding = cap, {"candidate_edits": 0, "closed_loop": 0, "probes": 0}, False
        self._ledger({"event": "resumed", "from": os.path.basename(prev.rstrip("/")),
                      "chain": [os.path.basename(c) for c in chain], "candidates": status})
        return {"locked": self.target, "candidates": status}

    def _recover(self, sess, T, r, status):
        eid, pr, f = r["edit_id"], r.get("params") or {}, os.path.join(sess, "edits", f"{r['edit_id']}.npz")
        ck = os.path.join(ROOT, "models", "edited", f"g1_{T['task']}_{os.path.basename(sess)}_{eid}")
        if os.path.exists(f):
            z = np.load(f)
            status[eid] = "saved"
            return {k.replace("__", "."): z[k].astype(np.float64) for k in z.files}
        if os.path.exists(os.path.join(ck, "model.safetensors")):          # closed-loop checkpoint: exact delta
            from safetensors.numpy import load_file
            a = load_file(os.path.join(ROOT, "models", TASKS[T["task"]]["policies"]["act"], "model.safetensors"))
            b = load_file(os.path.join(ck, "model.safetensors"))
            status[eid] = "from saved edited checkpoint (exact)"
            return {n: b[n].astype(np.float64) - a[n].astype(np.float64) for n in b if not np.array_equal(a[n], b[n])}
        if r["operator"] in ("response_allocation", "compose"):
            status[eid] = "not rebuilt (no saved deltas)"
            return None
        res = self.edit(r["operator"], r["where"], **{k: pr.get(k) for k in ("strength", "k", "protect_tol", "ridge")})
        close = lambda g, w: bool(g) and all(abs((g.get(k) or 0) - (w.get(k) or 0)) <= 0.02 * max(abs(w.get(k) or 0), 1e-3)
                                             for k in ("target_ratio", "protected_ratio", "normal_drift_rms"))
        got = res.get("heldout_discovery") or {}
        ok = close(got, r.get("heldout_discovery") or {}) and close(res.get("fit_on_calibration") or {},
                                                                    r.get("fit_on_calibration") or {})
        popped = self.edits.pop(res["edit_id"]) if res.get("edit_id") in self.edits else None   # never keep unverified
        status[eid] = "rebuilt, metrics match ledger" if popped is not None and ok else f"not reproducible ({json.dumps(got)})"
        return popped["tensors"] if popped is not None and ok else None

    def list_candidates(self):
        return {k: {"operator": v["operator"], "where": v["where"], "evaluated": "evaluation" in v} for k, v in self.edits.items()}

    # ----- deterministic evaluation ---------------------------------------------------------------------------
    def _offline(self, tensors, split):
        T = self.target
        meta, A = self._split(split)
        pol, idx = self._policy(T["task"])[0], list(range(len(meta)))
        if (split, "ref") not in self._ref:
            self._ref[(split, "ref")] = (AL.outputs(pol, A, idx, "base"), AL.outputs(pol, A, idx, "cf"))
        b0, c0 = self._ref[(split, "ref")]
        b1, c1 = AL.outputs(pol, A, idx, "base", tensors), AL.outputs(pol, A, idx, "cf", tensors)

        def ratio(sel):
            num = np.concatenate([(c1[i] - b1[i])[:, meta[i]["other_rows"]].ravel() for i in sel] or [np.zeros(1)])
            den = np.concatenate([(c0[i] - b0[i])[:, meta[i]["other_rows"]].ravel() for i in sel] or [np.zeros(1)])
            return _r(np.linalg.norm(num) / max(np.linalg.norm(den), 1e-12)) if sel else None
        sel = lambda arm, ph: [i for i, m in enumerate(meta) if (arm is None or m["lagging_arm"] == arm) and m["phase"] == ph]

        def wait(b, c, it):   # G1.1: base minus counterfactual advance of the other arm's planned joint path
            adv = lambda x, r: float(np.linalg.norm(x[-1, r] - x[0, r]))
            return float(np.mean([adv(b[i], meta[i]["other_rows"][:-1]) - adv(c[i], meta[i]["other_rows"][:-1])
                                  for i in it])) if it else None
        it = sel(T["arm"], "approach")
        w0, w1 = wait(b0, c0, it), wait(b1, c1, it)
        s0, s1 = scene_wait(meta, b0, c0, it, b0), scene_wait(meta, b1, c1, it, b0)
        return {"target_ratio": ratio(it), "untargeted_direction_ratio": ratio(sel(OTHER[T["arm"]], "approach")),
                "protected_ratio": ratio(sel(None, "carry")), "normal_drift_rms": _r(np.sqrt(np.mean((b1 - b0) ** 2))),
                "target_wait_original": _r(w0), "target_wait_edited": _r(w1),
                "target_wait_ratio": _r(w1 / w0) if w0 not in (None, 0.0) else None,
                "scene_wait_original": boot(list(s0.values())),          # G3: per scene, CI over scenes
                "scene_wait_gain": boot([s1[s] - s0[s] for s in s0 if s in s1])}

    def _offline_pass(self, off):
        c, ok = self.target["criteria"], {}
        if c.get("signed_absolute"):       # G3 strengthen: signed absolute per-scene gain, no multiplicative ratio
            g = off["scene_wait_gain"]
            ok["target"] = bool(g["mean"] is not None and g["mean"] >= c["wait_gain_min"] and g["ci95"][0] > 0
                                and g["n_scenes"] >= c.get("min_scenes", 1))
        elif self.target["objective"] == "suppress":
            ok["target"] = off["target_ratio"] is not None and off["target_ratio"] <= c["target_ratio_max"]
            ok["untargeted"] = off["untargeted_direction_ratio"] is None or off["untargeted_direction_ratio"] <= c["untargeted_direction_ratio_max"]
        else:
            ok["target"] = off["target_ratio"] is not None and off["target_ratio"] >= c["target_ratio_min"]
            if "wait_ratio_min" in c:                         # protocol G1.1
                ok["waiting"] = bool(off["target_wait_original"] is not None and off["target_wait_original"] > c["wait_original_min"]
                                     and off["target_wait_ratio"] is not None and off["target_wait_ratio"] >= c["wait_ratio_min"])
        lo, hi = c["protected_ratio_range"]
        ok["protected"] = off["protected_ratio"] is None or lo <= off["protected_ratio"] <= hi
        ok["drift"] = off["normal_drift_rms"] <= c["normal_drift_rms_max"]
        return ok

    def evaluate(self, edit_id, closed_loop=False):
        e = self.edits.get(edit_id)
        if e is None:
            return {"error": "unknown edit"}
        if (e.get("evaluation") or {}).get("closed_loop"):   # one closed loop per edit (no re-rolling):
            return {**e["evaluation"], "note": "already evaluated in closed loop; the recorded result stands"}
        off = self._offline(e["tensors"], "validation")
        ok = self._offline_pass(off)
        res = {"edit_id": edit_id, "split": "development_validation", "offline": off, "offline_pass": ok,
               "offline_accept": all(ok.values())}
        if closed_loop:
            if not res["offline_accept"]:
                res["closed_loop"] = {"error": "refused: offline criteria not all met"}
            elif self.budget["closed_loop"] >= self.lim["closed_loop_evaluations"]:
                res["closed_loop"] = {"error": "closed-loop budget exhausted"}
            else:
                self.budget["closed_loop"] += 1
                res["closed_loop"] = self._closed_loop(edit_id)
        res["accepted"] = bool(res["offline_accept"] and res.get("closed_loop", {}).get("accept", False))
        if res["accepted"] and self.target["criteria"]["closed_loop"].get("final_test_required"):
            ft = self.confirm(edit_id)                        # G2: sealed final-test seeds must confirm
            res["final_test"] = {k: ft.get(k) for k in ("accept", "relative_effect", "ci95", "n_seeds")}
            res["accepted"] = bool(ft.get("accept"))
        e["evaluation"] = res
        self.records.append(res)
        self._ledger({"event": "evaluation", **res})
        return res

    def confirm(self, edit_id, n=16):
        """Sealed final-test closed loop, once, for an edit accepted on development validation (never agent-visible)."""
        e = self.edits[edit_id]
        if "final_test" in e:
            return e["final_test"]
        e["final_test"] = self._closed_loop(edit_id, n=n, split="final_test")
        self._ledger({"event": "final_test", "edit_id": edit_id, **e["final_test"]})
        return e["final_test"]

    def _closed_loop(self, edit_id, n=16, hold=None, split="validation"):
        from . import closedloop as CL
        if hold is None and self.target:            # an admitted target fixes its hold length (e.g. ALOHA receiver lag 1 s)
            T = self.target
            adm = [a for a in (TASKS[T["task"]].get("g3_admitted") or {}).get(self.kind) or []
                   if a["arm"] == T["arm"] and sorted(a["phases"]) == sorted(T["phases"]) and a.get("hold_s")]
            hold = int(round(float(adm[0]["hold_s"]) * self._hz(T["task"]))) if adm else None
        return CL.closed_loop(self, edit_id, n=n, hold=hold, split=split)

    def _cl_score(self, rows, T, c, reps):
        from . import closedloop as CL
        return CL.score(self, rows, T, c, reps)

    def _ledger(self, row):
        with open(os.path.join(self.log_dir, "edits_ledger.jsonl"), "a") as f:
            f.write(json.dumps({"target": self.target and {k: self.target[k] for k in ("task", "phases", "category", "objective", "arm")},
                                **row}, default=str) + "\n")
