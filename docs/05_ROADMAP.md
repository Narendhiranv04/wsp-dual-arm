# 05 — Baby-step roadmap and acceptance gates

Each phase is a bounded milestone with a scientific acceptance check; continue autonomously unless a stop condition in `AGENTS.md` applies (owner directive, 2026-12-09). Keep major status in README, details here or in the existing relevant docs; do not create a new report file per run. Raw manifests/artifacts live on the external work root. Estimated effort depends on measured hardware/checkpoints; no promised timeline.

| Gate | Action | Required evidence / stop rule |
|---|---|---|
| P0a (first session) | Read-only local, GitHub, server, storage and upstream feasibility audit | Exact local/remote state; GPU/free VRAM and mount/free space; checkpoint compatibility and artifact sizes; proposed paths, pinned dependency plan, code budget; no writes/downloads/training. If blocked, report exact error and safe next step. |
| P0b | Minimal repo scaffold and isolated external environment; toy affine compiler | Repo tree <=5 dirs; concise README; .gitignore; runnable tiny synthetic test for rank-one/contrast/preservation/infeasible full span; no target training. |
| P0b-S | Blackwell software compatibility (inserted by owner) | Isolated workspace; GPU smoke tests for PyTorch, upstream-pinned JAX, SAPIEN headless rendering/physics; llama.cpp build prerequisites and plan; PASS/FAIL/UNVERIFIED matrix with versions, disk and peak VRAM; no model/dataset downloads. |
| P0b-T | User-space CUDA 12.8 toolkit (inserted by owner) | nvcc sm_120 compile+execute; pytorch3d and cuRobo build and execute; pinned versions and deviations recorded. |
| P0c | Local Qwen Q5_K_M smoke test | Verified GGUF revision/hash and serving build; local JSON response; actual VRAM/time/context; no cloud fallback; shut down own service if memory needed. |
| P1a | Native simulator smoke, task admission audit, on ALOHA-AgileX **and** dual Franka | Three candidate tasks reviewed on both embodiments, ≥3 expert demos each, expert predicates/contact phases/action layout; one native rollout/replay per task; no custom physics shortcut. |
| P1a-C | Checkpoint and benchmark admission (owner directive) | Public checkpoints verified (license, revision, hashes, format, action layout, normalization, native precision, editability, reload); DuoBench environment and controlled executor; provisional tasks frozen. |
| P0c-B | GPT-OSS connection | Free-tier model ids, quotas, tool calling and data handling verified; no paid usage. |
| P1b | ACT native baseline | Verified public pretrained checkpoint (no training); reproduce a fixed-seed episode and log both arms and activations; assess feasibility of shared multitask ACT. |
| P1c | π0.5 native baseline | Same as ACT, plus flow trajectory/noise, writable tensor path and reload parity. No editing before parity. |
| P2a | Baseline dependency characterization | T01 development delay/sham both directions on both models, matched scene validity, meaningful behavior deficit/causal contrast; do not assume failure. |
| P2b | Localize one dependency | Patch/ablate plausible latent direction or output mapping; matched random control, dose/sign; record desired response and protected contexts; reject if no causal signal. |
| P3a | Exact single-layer edit on ACT | Frozen source, contrast/protection solve, residuals and reversible patch, fresh checkpoint inference, paired closed-loop validation; compare single-state/rank-one/random/sham. |
| P3b | Port same operator to π0.5 | Per-step local effect and complete flow validation; do not assume exact final action response. Verify resource and action semantics; retain native precision. |
| P3c | Optional multi-group allocation | Only if one layer insufficient or complementarity hypothesis warranted: small forward response dictionary, constrained allocation, compare best single group and uniform/random allocation at matched budgets. |
| P4 | Shared checkpoint transfer/preservation | Same frozen edit across T02 and protected tasks, no refit. If ACT is task-specific, report cross-task preservation as unsupported for ACT; do not conflate separate checkpoints. Agent-assisted comparison under matched budgets. |
| P5 | Event and spatial families | T03 and T05 discovery, T04/T06 transfer with verified phase semantics; T07/T08 protection; no new task-specific controller disguised as emergence. |
| P6 | Locked final PoC | Both ACT and π0.5 real simulator rollouts; exact manifests; sealed transfer; task success and coordination metrics; agent-free edited inference; summary, limitations and reproducibility commands. |

## P0a deliverable (only task for the initial coding-agent prompt)
Report: (1) current local `pwd`, `git status`, existing files/remotes and remote default branch status; (2) non-destructive SSH preflight output, GPU availability and server resource constraints; (3) verified mount and proposed exclusive work-root, estimated sizes for one GGUF, selected demos, simulator, checkpoints, caches and extraction peak (distinguish estimates); (4) pinned candidate revisions and exact sources for RoboTwin, ACT, π0.5, Qwen and backend, noting unresolved compatibility/permission issues; (5) first three tasks with justification and proposed observation/action instrumentation; (6) intended minimal file tree, LOC budget and sequence of first actual implementation; (7) commands run, any failures, and GO/HOLD recommendation for P0b. Do not modify server, repository or Git state yet. No large downloads, installations or background jobs. If local files are not in the intended repo, report that and propose safe clone/init steps for next gate.

## Target repository layout (create only when needed)

```
wsp-dual-arm/
├── README.md
├── AGENTS.md
├── .gitignore
├── pyproject.toml
├── docs/              # six stable research docs; one decision/status section
├── configs/           # minimal task/policy/seed configs (no private values)
├── src/               # small package, single CLI; adapters, traces, edit, metrics, agent
├── scripts/           # minimal bootstrap/repro wrappers only if useful
└── tests/             # synthetic/compiler and adapter/manifest sanity tests
```

Hard limit: 1,000 physical lines per project-owned file (owner decision, 2026-12-08). Indicative sizes, not targets: CLI/config 100; native adapters + rollout/trace 250; contrast/probe/edit 220; metrics + evaluation 100; bounded agent 50; tests 180; scripts 70; other executable snippets 30. Report per-file and total LOC at every gate. Reuse native inference/evaluation rather than reimplementing ACT/π0.5 or simulator. If both architectures cannot be supported within the limit, report why and seek an explicit decision before extending. Avoid code duplication between adapters; differences in inference semantics are not optional. No code generated merely to fill the budget.

## Per-gate evidence format (use in response and update relevant doc only on meaningful decision)
- Gate / status (GO, HOLD, STOP) and concrete objective.
- What was executed; command, pinned versions, local/remote path redacted in public docs.
- Evidence: artifacts + hashes; unit test outcomes; measured behavior; failures and exclusions; no-edit parity; compute usage.
- What changed, why, actual LOC by file and total; git diff summary; any deviations.
- Scientific conclusion limited to evidence; decision required and exactly one next milestone.

## Current status
- P0a (2026-12-08, complete): read-only local/remote/server/upstream audit. Measured: one 48 GB Blackwell GPU (compute capability 12.0) and adequate project storage; exact server details are kept private. Unresolved: RoboTwin pins `torch==2.4.1` and XPolicyLab ACT pins PyTorch 2.0/CUDA 11.8, both unlikely to support sm_120; the released π0.5 RoboTwin co-train checkpoint is an Orbax/JAX checkpoint (step 29999) served by openpi (`jax[cuda12]==0.5.3`, `torch==2.10.0`); no released ACT RoboTwin checkpoint found. GPU compatibility must be smoke-tested before large downloads.
- P0b (2026-12-08, complete): numpy implementation of the section-C protected contrast edit and ridge variant (`src/wsp/edit.py`) and a hand-written SYNTHETIC dual-arm policy (`src/wsp/toy.py`); `python -m wsp.cli toy` prints the report, `pytest` runs 22 tests. Synthetic evidence only: it shows the operator behaves as derived when an editable, context-specific feature direction exists by construction. It is not evidence that real ACT/π0.5 representations contain such a direction.
- P0b-S (2026-12-09, complete): measured Blackwell compatibility; see the matrix in `04_INFRASTRUCTURE.md`. RoboTwin's torch pin fails on sm_120; torch 2.7.1/2.10 (cu128), JAX 0.5.3 and SAPIEN 3.0.0b1 pass smoke tests; llama.cpp and RoboTwin CUDA extensions need a user-space CUDA 12.8 toolkit (planned, not installed).
- P0b-T (2026-12-09, complete): user-space CUDA 12.8; nvcc sm_120, pytorch3d and cuRobo build and execute; Warp pinned to 1.11.1. See `04_INFRASTRUCTURE.md`.
- P1a (2026-12-09, complete with blockers): 18/18 expert demos on both embodiments; interface, observability, phase and delay-grid audit in `02_BENCHMARK.md`. Blockers and decisions: Franka handover expert about 0.3% successful; OIDN denoiser fails on Blackwell; ACT and Franka π0.5 superseded by the pretrained-only directive (see checkpoint inventory).
- No policy installation, training, evaluation, real weight edits or agent calls yet. No policy results are claimed; P1a findings concern the expert scripts and physics only.
- P1a-C (2026-12-09, in progress): checkpoint inventory in `02_BENCHMARK.md`; DuoBench ACT transfer_gate admitted (7/20 = 35%, published 42.7%); controlled fixed-clock DuoBench executor with stage-triggered one-arm holds; seed splits frozen in `configs/splits.yml`. P2 discovery so far (2 seeds, not yet a claim): giver release follows receiver grasp under 1–3 s receiver holds (0 premature releases in 5 holds), i.e. necessary event dependence intact.
- P0c (2026-12-09, in progress): llama.cpp built; Qwen GGUF downloading; GPT-OSS-120B agent loop verified (`src/wsp/agent.py`).
- P2 (2026-12-09, discovery complete for carry_pot ACT): unnecessary approach-phase delay inheritance measured, physically justified by open-loop necessity replays, mechanism localized to visual inputs by exact rendered counterfactuals; findings in `02_BENCHMARK.md`.
- P3 (2026-12-09, in progress): agent-driven case running with GPT-OSS-120B (Groq) and local Qwen3.8-27B (llama.cpp v1.1.1, Q5_K_M, 22.3 GB VRAM); operator library in `src/wsp/operators.py`; frozen criteria in `configs/acceptance.yml`. Two earlier agent runs crashed on infrastructure bugs (provider schema rejection; missing evaluator prompt); logs kept.
- P3/P4 (2026-12-10, in progress): agent runs v1 (action head only) and v2 (layer patching + allocation) produced no accepted edit: GPT-OSS candidates were rejected by the frozen criteria (its programmer misreported tool numbers once; the deterministic evaluator caught it); Qwen v1 failed on a tool-discovery defect (fixed), Qwen v2 running. Exact token replay, activation patching and response-based allocation over FFN and attention value projections added; localization shows distributed mediation (see `03_METHOD.md`).
- P3/P4 (2026-12-10): Qwen3.8-27B v3 (refinement loop) got E08 (head protected contrast) to approach 0.70 / carry 0.88 but drift 0.107; GPT-OSS on the Groq free tier stopped on its 200k tokens/day cap, so the second model is now local Qwen3-14B (Q8_0). Protocol v4: per-round edit caps (4 + 2 per refinement round). First offline+closed-loop pass: the no-agent head + FFN composition (`03_METHOD.md`); agent-driven reproduction of a passing case is running.
- P3 (2026-12-10, agent v4 results): Qwen3.8-27B v4 (8 edits; head protected contrast, ridge, value allocation, LEACE, AlphaEdit) best AlphaEdit approach 0.63 / carry 1.01 / drift 0.142, rejected; Qwen3-14B v4b (4 edits) rejected; its first evaluator skipped the deterministic evaluator (harness now enforces it). Neither model composed edits across layer groups. Protocol v5: a lab notebook of earlier agent sessions' candidates with discovery-split numbers only (no validation data, no no-agent sweep results) is given to every role.
- P3/P4 (2026-12-10, agent v5 result): Qwen3.8-27B v5 composed 6-group FFN allocations for both arms (left approach 0.797, right 0.881, drift 0.017) and was rejected; no agent session (27B v3/v4/v5, 14B v4b/v5/v5b) produced an accepted edit. Every agent candidate sits on one side of the head (approach ✓, drift ✗) / FFN (drift ✓, approach ✗) trade-off; none composed head + FFN. Reported as a negative result for agent-driven discovery under this protocol.
- P4 sealed test (declared before running, 2026-12-10): the accepted no-agent edit (head 0.25 / tol 0.05 + FFN cap 0.1) and the original, final-test seeds 1000-1049 (n = 50), nominal and 2 s left/right holds from t = 0, run once; no selection or re-run after viewing. Reported: paired inheritance difference with 95% bootstrap CI, success counts.
- P4 sealed test result (2026-12-10): the no-agent edit misses the frozen closed-loop criterion on test (−24% vs ≥ 25%, CI includes 0) and raises untargeted-direction inheritance; offline criteria and nominal success hold. The single-case PoC pipeline (diagnosis → localization → operator → persistent edit → reload → validation → sealed test, with videos and weight maps) is complete; the scientific claim of selective decoupling is not supported on this case.
