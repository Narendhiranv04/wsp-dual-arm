# 03 — Candidate method: coordination-contrast weight allocation

**Working hypothesis, not an established new algorithm.** The first implementable operator should be simple enough to derive exactly. The proposed extension distributes a limited parameter budget across causally supported groups and optimizes a *relational* target instead of memorizing corrected actions. Do not claim novelty until comparisons with WSP, model editing, neural repair, and prior coordination work have been made.

## A. Trace a dependency, not merely an error
Let `x` be a physically reachable observation/history and `x̃` a matched intervention on one arm (same task, other arm local progress, object geometry when physically possible). Let `a_i(x; ξ)` be one arm's executed-horizon action channels, in a documented normalized coordinate system. Define the signed contrast `c_i = a_i(x̃; ξ) - a_i(x; ξ)`; use the same randomness ξ. The intervention can alter multiple sensory channels; record confounds. Evaluate closed-loop progress and event/contact metrics as well. No probe alone proves causality.

- Unwanted dependence: in verified independent phases, the desired contrast for the unaffected arm is near zero (or a nonzero reference accounting for genuine local state changes). Keep the intervened arm's proper behavior and normal trajectory protected. Do not flatten all cross-arm responses.
- Required dependence: desired contrast is derived from successful matched calibration examples, e.g. giver retains grip in insecure vs secure receiver cases; protect other action channels. If the desired behavior is an explicit guard, call it rule installation, not emergence.
- Spatial: derive target direction from successful matched trajectories / feasible teacher or a validated local geometric residual, with separate position and orientation errors. Never use future simulator information as an online policy input. A constraint is not a complete action script; avoid prescribing one for the strongest recomposition claim.

For each candidate direction, record the behavior being changed, affected arm/channel and phase, source of desired contrast, preserved arms/contexts and units. Start with matched independence pairs, not all three families simultaneously.

## B. Causal localization before weight writes
1. Freeze original model, record forward activations at named modules, per token/chunk/flow step, and action predictions for pairs. Record activation differences, correlation/probe AUC only as a ranking signal. Stratify by phase, local progress and role; fit probes on calibration episodes, validate on distinct episodes. Compare task identity/time/progress-only probes and matched random feature directions.
2. Use interchange patching or directional addition/removal at candidate layers on identical inputs; vary dose/sign and test both arms. Establish predicted change in the signed cross-arm response and preservation behavior. Activation edits may be runtime interventions only during diagnosis; final evaluation must remove hooks. Report whether manipulation affects other tasks/arm local competence and whether patching produces out-of-distribution activations.
3. Candidate groups: ACT final affine action projection, then FFN output projection/attention output if needed; π0.5 action expert output projection, then verified internal FFN/attention output groups if supported. Enumerate actual module names/shapes from the loaded checkpoint, not assumed naming. For an affine layer `y = W h + b`, `h` is its actual input vector (include token/time axes as sample columns), not an arbitrary upstream activation. Avoid editing normalization, attention Q/K, or embedding matrices first because effects are nonlinear/less localized. The group may be a whole projection, selected rows (known action channels) or selected input subspace. No assumed dedicated coordination neuron.

## C. Exact affine-layer contrast edit (first baseline)
Use column convention: W is m×d, hidden input h is d×1, y is m×1; normalized action indices and masks must come from checkpoint adapter. Define paired hidden differences `Hc = [h(x̃_j)-h(x_j)]`, with `n` columns. Desired corrections to existing *output* contrasts are `D = C_desired - W Hc`, m×n, for the simple case of a final affine action head with fixed input and all outputs observed. Include anchors as separate preservation columns `Hp`: normal conditions and required coordination, including individual h's or differences depending on what should be unchanged. If only some output channels are constrained, solve row/channel groups separately with appropriate edit/protect columns; zero targets on unwanted rows are not equivalent to ignoring them. Preserve baseline intercept b initially.

Let U_p span protected activation columns, using SVD. Exact orthogonal projector `P = I - U_p U_p^T` for retained protected rank. Form `Z = P Hc`. A minimum-Frobenius-norm solution in the permitted input subspace is

`ΔW = D Z⁺ P`.

For a full protected span this gives `ΔW Hp = 0` on those samples and `ΔW Hc = D` only if D lies in the row space of Z. Otherwise it fits a least-squares approximation; no exact guarantee. If protected data span the entire d-dimensional space, the exact feasible edit is zero. Do not conceal this failure by quietly dropping protected directions.

Optional ridge version: `ΔW = D Zᵀ (Z Zᵀ + λ I)⁻¹ P` (λ > 0; implement via SVD/solve without explicit inverse, choosing dual form if cheaper). For reduced protected rank, discarded protection residual must be measured and disclosed. Work in float32/float64 for the solve; cast once to target dtype and remeasure. Use thin SVD and factorized projectors `x - U_p(U_pᵀx)` rather than materializing enormous d×d matrices. Test rank, consistency residual, conditioning, normalized edit magnitude and preservation residual. Constrain rank via truncated factors if needed, then re-evaluate both residuals; rank truncation may break target fit. A row mask that zeros non-target outputs is allowed for the final projection only when the adapter validates their semantics. Do not assume FFN dimensions map to robot arms.

This extends ordinary low-rank fitting to *paired differences*; the algebra itself is known linear regression/model editing. It is a baseline and a component, not by itself a novel research claim. The interesting question is whether relational contrast edits transfer better than single-state action repair at the same budget.

### Concrete toy example (for understanding, not empirical evidence)
Suppose h normal=(1,1,0), h delayed=(1,0,1), and right-arm velocity row W=(0.5,0.5,0). Normal velocity is 1, delayed is 0.5. Desired delayed-minus-normal contrast is 0, so D=+0.5. Protect the normal activation. Hc=(0,-1,1); its projection onto the orthogonal complement of h normal is (0.5,-0.5,1). The minimum-norm row edit is (1/6,-1/6,1/3). It keeps normal velocity at 1 and raises delayed velocity to 1. A real policy needs causal evidence that such differences reflect irrelevant opposite-arm progress, and multiple protected contexts including handovers. Do not interpret the toy feature indices as actual neuron identities.

### Retained observations from the synthetic prototype (P0b, synthetic only)
1. The synthetic policy shows mathematical feasibility of the operator, not learned or emergent robot coordination.
2. Its clean, context-specific editable units were assumed by construction. Whether such editable directions exist in ACT and π0.5 is an open research question (P2).
3. The P0b single-action baseline received fewer behavioural constraints than the contrast edit, so it is not a fair superiority test. Compare absolute-action and contrast editing with identical calibration data, output channels, protection sets and parameter budgets.
4. When the matched normal activation `h(x)` is exactly protected, a contrast target `ΔW(h(x̃)-h(x)) = d` and an absolute-action target `ΔW h(x̃) = d` are the same constraint, because `ΔW h(x) = 0`. Any advantage of contrast editing must therefore come from what is specified and protected, not from the algebra.
5. Dense FP16/BF16 edits drift measurably on protected inputs. Staying within a rounding bound is not evidence of behavioural preservation.
6. Real-policy edits must be verified on the actually stored and freshly reloaded checkpoint, in native inference precision.
7. Every solve reports one status: `already_satisfied` (no change requested), `full` (target met within tolerance), `partial` (least-squares or ridge residual remains) or `infeasible` (no editable direction outside the protected span).

## D. Candidate novelty: how to allocate a global edit budget across groups
Instead of selecting an arbitrary fixed layer or distributing weight magnitude uniformly, use measured forward causal response and protected leakage. The following is a proposed, testable extension; build only after the exact affine baseline works. The budget measures **effective changed scalar parameters and relative per-tensor Frobenius norm**, plus rank, not merely the number of stored low-rank factors. A dense rank-one update can change every element. Report both patch storage size and actual changed scalar count. Quantify realized change after casting and reload.

1. For each causally supported group g, generate a small family of candidate update directions `B_gk` from contrast/protection solve, activation directions, and selected output rows/input bases where justified. Normalize a direction by a declared group norm, e.g. `||B_gk||_F / max(||W_g||_F, ε) = 1` for relative scale (also log absolute). If using an intermediate layer, local activation targets come from successful patching, not raw action corrections interpreted as hidden features. No new modules at deployment.
2. Probe the *actual closed inference mapping* with reversible small +/− edits, same inputs/noise/flow steps. With step η, estimate a directional sensitivity column `s_gk = [c(θ+η B_gk) - c(θ-η B_gk)]/(2η)` for stacked desired contrasts; `p_gk` similarly from protected actions/contrasts. Include arm-specific channels, phase, normalization, per-episode weighting. Validate linearity with at least two η values, measure errors, and bound per-group magnitude. This is a forward-only finite-difference estimate, not a gradient-based optimization of the target network. Cost scales with candidate directions; cap candidates (initially <=8 directions, <=2 groups) and forward evaluations; cache paired activations. Use validation, not held-out, to assess candidate directions.
3. Choose coefficients α over this finite dictionary via a small deterministic constrained least-squares problem:

`min ||Sα - d||² + λ||P_resp α||² + ρ||α||²`

subject to per-group relative-norm and global effective-support/rank budgets, plus hard protected response tolerance `||P_resp α|| ≤ τ` if feasible. `d` is the target change in signed normalized contrasts, S contains measured sensitivities, and P_resp contains protection sensitivities (distinct from projection P above). A practical first solver: greedy forward selection over groups with a fixed small maximum number of groups, constrained/refitted ridge coefficients on selected columns, evaluate feasibility of resulting actual union support and tensor norms after composing, reject if over budget. Explicitly check protected tolerance, do not present a penalty as a hard guarantee. The all-zero update is an allowed result. Tie-break by smaller effective parameter count and smaller predicted leakage. Do not repeatedly optimize weights on environment reward. All search/evaluation budgets predeclared and matched across controls.
4. Materialize `ΔW_g = Σ_k α_gk B_gk` in the existing tensor, on isolated checkpoint. Compare predicted vs measured offline contrasts and protection, then closed-loop. If linearization error or protection failure exceeds predeclared tolerance, shrink the step or reject within a fixed development budget. A nonlinear network may violate the approximation; do not claim the linear model is exact beyond the affine case. Lock the patch after validation, then test once.

**Why distribute weights?** A single action head may have little edit-able space once required coordination is protected; different layers may expose complementary context representations. Allocate to measured response and complementarity, not to raw neuron count, activation magnitude, attention scores or visual intuition. If one layer suffices, use one layer and report that multi-layer allocation was unnecessary. A credible contribution requires matched budget comparisons showing benefit of contrast targets, protected directions and response-based allocation separately.

### Potential ablations and falsifiers
- Single-state action target vs matched relational contrast target (same examples/amount of information).
- No protection vs exact/full protection vs approximate protection with residual reported.
- Best one layer, equal norm across candidate groups, random groups, proposed response-based allocation at matched norm/support/forward budget.
- Agent-free compiler vs local Qwen choosing among the same approved candidates; no unrestricted trial-and-error.
- Sign reversal, random matched patch, sham reload, activation-only steering, runtime correction (separately labeled). No trained comparators (pretrained-only directive).
- Transfer without refitting, role reversal where valid, phase-specific behavior and protected unrelated tasks. If all gains reduce to memorized actions or explicit event guard, call it repair/installation, not emergence.

## E. ACT vs π0.5 implementation details that matter
ACT: inspect real native model and decoder output. If the action head is affine and applied across chunk tokens, stack token inputs as columns and match actual action time/channel normalization. The same W is used for multiple tokens; constraints must consider all relevant chunk positions and actual execution/temporal aggregation. No edit to vision backbone initially. If output postprocessing is nonlinear, derive exact claim only for pre-postprocessing output and measure final actions.

π0.5: flow-matching action expert generally predicts a vector field/velocity during iterative denoising; do not equate an action-projection update with an exact final action update. Lock sampled initial noise, timestep schedule, preprocessing, masks, instruction and inference precision; record per-step h and vector field. If editing final flow projection, local affine formula is exact for fixed h, but after one step the state changes and later h changes. For desired final-action contrasts, use actual inference finite-difference responses and re-run complete flow, not a shortcut `ΔW h = δa_final`. Select candidates from validated activation patching and diagnose multiple flow steps; report costs and whether step-level representation generalizes. Verify action slice/normalization and any padded inactive dims. Keep original model in native precision and edit only floating policy tensors; Qwen GGUF is the separate reasoning agent, never the robot policy edit target. No requirement to edit both models at identical layer names or tensor shapes.

### Cross-embodiment requirements (owner revision, 2026-12-09)
- Never hardcode arm or action dimensions. Read per-arm DoF and the action layout `[left_arm(dL), left_grip, right_arm(dR), right_grip]` from the robot (`len(get_*_arm_jointState()) - 1`); ALOHA-AgileX gives dL = dR = 6 (action 14), dual Franka gives 7 (action 16). Output rows for an arm's edit come from that layout, not fixed indices.
- Contrasts and targets compared across embodiments use embodiment-independent quantities: TCP/object positions in metres, geodesic rotations, progress fractions, contact and success events, times in physical seconds. Joint-space quantities are reported per embodiment only, normalized by joint range.
- The compiler, statuses and tolerances are identical across embodiments; only the policy adapter (tensor names, layout, normalization) differs.
- First real compiler runs use FP64 solves. Report tolerances, singular values, effective rank, residuals and the error introduced by casting the patch to the policy's native precision. Never change the policy's inference precision to improve preservation numbers.

## E2. Adaptive agentic WSP (owner amendment, 2026-12-09)
Reasoning agents (local Qwen3.8-27B; GPT-OSS-120B via a free API) play four logical roles over a fixed, whitelisted tool set (`src/wsp/agentic.py`): **analyst** (architecture map, candidate tensors), **investigator** (chooses the coordination target, states falsifiable hypotheses with numeric predictions, tests them with probes, exact counterfactuals and attribution), **programmer** (chooses, parameterizes and composes operators; tools compute the exact update), **evaluator** (calls the deterministic evaluator; criteria in `configs/acceptance.yml` are frozen and cannot be changed). Agents see discovery data and edit diagnostics only; edits are fitted on calibration pairs; acceptance uses validation; final-test seeds are sealed. No reasoning model runs with the edited policy.

Operator library (`src/wsp/operators.py`, forward-only adaptations; targets are physical contrasts or concepts, never gradient-optimized values):

| Operator | Source formulation | Our adaptation |
|---|---|---|
| protected contrast | this project (section C) | zero/partial other-arm response to a partner counterfactual; exact null-space protection of normal states and necessary-phase contrasts |
| AlphaEdit-style | Fang et al. 2410.02355: ΔP = R K₁ᵀ P (K₁K₁ᵀP + I)⁻¹, P = null-space projector of K₀K₀ᵀ | K₁ = counterfactual contrast keys, R = −W K₁ on the responding arm's rows; final update right-multiplied by P so ΔW K₀ = 0 |
| MEMIT-style | Meng et al. 2210.07229: Δ = R Kᵀ (C₀ + K Kᵀ)⁻¹ | C₀ = λ × second moment of normal and necessary-phase keys (soft preservation); single layer |
| EMMET-style | Gupta et al. 2403.14236 (equality-constrained batch): Δ = (V − W K_E)(K_Eᵀ C₀⁻¹ K_E)⁻¹ K_Eᵀ C₀⁻¹ | K_E = principal contrast keys, V = desired outputs (target response scaled by 1 − strength) as hard equalities; C₀ = normal + necessary-phase second moment + ridge |
| protected projection | this project | W ← (I − s Q Qᵀ) W, Q = top output directions of the target contrast after removing the protected contrast's energy subspace |
| neuron-level programming | this project | units ranked by target/protected/normal activation-contrast selectivity; their outgoing columns scaled by 1 − s (linear2 / action head only) |
| ROME-style rank-one | Meng et al. 2202.05262: Δ = (v* − Wk*)(C⁻¹k*)ᵀ / (k*ᵀC⁻¹k*) | k* = mean contrast key, v* = desired other-arm output (no gradient search for v*) |
| LEACE-style erasure | Belrose et al. 2306.03819: r(x) = x − W⁺P_{WΣxz}W(x − μ), W = Σ^(−1/2) | concept z = "partner lagging" from counterfactual pairs; eraser folded into the responding arm's rows (weights + bias) |

Measured at the ACT action head on discovery pairs (in-sample dry run, not evidence): the unnecessary approach contrast concentrates in ~20 dimensions but is closely aligned with the necessary carry-phase contrast (principal cosines 0.99, 0.97, 0.94), so operators differ sharply in selectivity. This makes operator choice a genuine decision for the agent rather than a formality.

Exact replay (ACT): the decoder input is all zeros, so actions are a deterministic function of the encoder input tokens (latent, state, 3×49 image tokens). Storing these tokens per counterfactual pair lets any encoder/decoder/head edit be evaluated exactly offline (parity with native inference 9e-7). Measured on carry_pot discovery pairs (activation patching, share of the unnecessary approach contrast carried by one component's output): decoder cross-attention 100% (the only observation→action path), encoder self-attention 19-26% per layer, encoder FFN 16-21% per layer, decoder FFN 14% (≈0% of the necessary carry contrast), action head 100% but entangled with carry. The dependence is distributed, which motivates multi-layer allocation (`src/wsp/allocate.py`; groups: encoder/decoder FFN projections, attention value-projection rows of existing `in_proj_weight`, action head).

Measured offline trade-offs on validation (frozen criteria: approach ≤ 0.75, carry ≥ 0.80, drift ≤ 0.05): action-head operators either keep drift ≤ 0.05 with approach ≥ 0.83 or reach approach 0.33-0.61 with drift 0.14-0.28 (no configuration passes); FFN allocation (cap 0.05-0.1 per tensor, λ = 10) reaches approach 0.83-0.85 with drift ≤ 0.008 and carry ≥ 0.998; value-projection allocation 0.97-0.98. The allocation is preservation-dominated at λ = 10; the remaining trade-off (λ, directions, budgets, layer sets) is left to the agents.

Composition (no-agent ablation, 2026-12-10; selection on discovery only, validation once): a weak action-head protected contrast (strength 0.15-0.3) summed with the 6-group FFN allocation (cap 0.05-0.1). 7/16 configurations pass on discovery; the selected one (head 0.25, protect_tol 0.05; FFN cap 0.1) passes on validation (approach 0.696, carry 0.978, drift 0.041). Head-only sweeps (105 configurations) never pass: strength ≥ 0.4 is needed for approach ≤ 0.75, at drift ≥ 0.07. The head removes approach contrast; the FFN groups add approach reduction at near-zero drift; neither alone suffices.

Closed loop of that edit (independently reloaded copy; validation seeds 300-315; 2 s hold from t = 0): left-held other-arm delay inheritance 1.04 → 0.65 (paired n = 13: mean −0.35, 95% bootstrap CI [−0.82, +0.02]); nominal success 8 → 9/16; passes the frozen criteria (≥ 25% reduction, ≤ 10-point nominal drop). Adverse effects, reported: the untargeted direction (right held) rises 0.17 → 0.40 (CI of the paired difference includes 0); held-condition successes 6 → 5 and 7 → 5; the largest head change is the right-gripper row and its continuous command drifts negative (binary gripper in simulation). n = 16 is underpowered; the sealed test split is not yet used.

Sealed test of that edit (declared before running; seeds 1000-1049, run once; a first launch crashed on GPU memory before writing any row): left-held inheritance 0.92 → 0.70 (−24%, paired n = 49: mean −0.22, 95% CI [−0.66, +0.11]), **missing the frozen ≥ 25% criterion**; untargeted right-held inheritance 0.35 → 0.59 (CI [−0.07, +0.69]); nominal success 32 → 29/50 (within the 10-point limit); held-condition successes unchanged (30/30, 33/33). Across validation and test the edit shifts inheritance from the targeted to the untargeted direction rather than removing it, and the effect is not statistically resolved. Means are dominated by single outlier episodes (10.6, 9.4); future criteria should pre-specify a robust statistic. This test is not re-scored post hoc.

Bidirectional composition (2026-12-10; head + FFN for both lagging arms, summed; 8 configurations, discovery): no configuration passes. Left-lagging approach reaches 0.70-0.79 but right-lagging stays at 0.83-0.89, while drift grows with head strength (0.050 at strength 0.15 to 0.098 at 0.3). Within forward-only head + FFN edits and the frozen drift budget, this checkpoint's approach-phase coupling cannot be suppressed in both directions; the one-directional edit above shifts inheritance to the untargeted direction instead (validation and test).

Audit of the 54 autonomous candidates (v1-v5; 25 Qwen3.8-27B, 19 GPT-OSS-120B, 10 Qwen3-14B; discovery-split numbers). Locations: 33 action head, 10 FFN, 11 attention values; operators: 25 protected contrast, 22 allocation, 3 ROME-style, 3 AlphaEdit-style, 1 LEACE-style; failures: approach only 26, approach + drift 17, drift only 8, carry + drift 3; none passed. Head candidates reach approach 0.04 but never with drift ≤ 0.05; FFN and value allocations stay at approach ≥ 0.83 / 0.89 with drift ≤ 0.01. No candidate composed across layer groups. Attribution of the failure: (i) **restricted editing locations and operator scope** — the operator tool acted on the head only, allocation on fixed groups only, so the operator families could not be adapted to internal tensors; (ii) **missing diagnostic tools** — agents could not request new interventions, phases or pairs, nor analyse token groups, subspace overlap or phase-conditioned representations; (iii) **insufficient behavioural specification** — the v1-v5 criteria constrained only the targeted direction, so an edit could shift inheritance to the untargeted arm (observed in closed loop); (iv) **representation entanglement** at the output (head contrast subspaces: principal cosines 0.99/0.97/0.94 between approach and carry) and in token groups (head-camera tokens carry most of both contrasts) — whether the feature subspaces overlap inside the network is untested; (v) **operator selection** was conservative and repetitive (mostly protected contrast) and some hypotheses were wrong (Qwen3-14B targeted the VAE encoder, unused at inference; one 14B evaluator skipped the evaluator); (vi) numerical infeasibility holds only for the tested head/FFN/value families; (vii) baseline capability is not the cause for carry_pot ACT (14/20). Design consequences are the generic framework below.

Token localization (carry_pot ACT, discovery pairs; share of the contrast reproduced by patching one token group of an encoder layer output): at encoder L3, head-camera tokens carry 0.59 (left lagging) / 0.80 (right lagging) of the approach contrast and 0.45 / 0.58 of the necessary carry contrast; the lagging arm's own wrist-camera tokens 0.23 / 0.46; the state token ≤ 0.08. Co-location in a token group does not establish shared feature subspaces; that is tested by principal angles and phase-conditioned analysis in the generic framework.

### G1 generic agentic framework (2026-12-10)
Orchestrator-enforced loop over admitted tasks and policies (`configs/tasks.yml`): the agents choose task, phase and hypothesis, request physically meaningful interventions and counterfactual pairs, localize by layer, token group and feature subspace, select/adapt/compose operators on compatible internal linear tensors (protected contrast, AlphaEdit-, MEMIT-, EMMET-, ROME-, LEACE-style, output-subspace projection, neuron-level programming, response allocation), predict effects and revise. The orchestrator locks one declared target (task, phase, category, objective, intervened arms) per session, applies the fixed G1 criteria (`configs/acceptance.yml: objectives`, both intervention directions protected), refuses closed-loop evaluation before an offline pass, runs the deterministic evaluator whenever an agent omits it, overrides any LLM accept that fails a criterion, keeps every edit reversible until saved and reloaded, and records all accepted and rejected edits. The carry_pot no-agent pipeline is retained as the limited no-agent ablation.

Status (2026-12-10): `src/wsp/lab.py` (tools) and `src/wsp/orchestrate.py` (roles, enforcement) are implemented, unit-tested with a stub lab and scripted agent, and smoke-tested on the server with ACT carry_pot (every tool family ran; EMMET, projection, neuron and LEACE edits on encoder/decoder/head tensors were built and evaluated). Smoke-test subspace reading at encoder L3 head-camera tokens (discovery, left lagging, target phase 0 vs protected phases 1-2): principal cosines between the target and protected contrasts 0.93, 0.85, 0.63, 0.39; 27% of target energy lies outside the protected 90%-energy subspace (28 dims) but only 7% outside its 99% subspace (195 dims); phase decodable from the full layer output at 0.78 (chance 0.65). This indicates partial feature-subspace overlap, not only token co-location; it is a single diagnostic, not a conclusion, and the agents are expected to probe further sites.

Platforms (2026-12-10): the lab is platform-generic (`WSP_PLATFORMS`): DuoBench FR3 Duo (7-DoF, 30 Hz, three cameras) and Gym-ALOHA (6-DoF, 50 Hz, one top camera, contact-based grasp/collision ground truth). Smoke test on ALOHA ACT transfer_cube: a 1 s giver hold after the lift breaks the closed loop (3 → 0/3) while the open-loop necessity replay with the giver delayed and the receiver on schedule still succeeds (3/3), so the failure comes from the policy's reaction to the delay rather than from physical necessity; the target and protected contrasts at encoder L3 are less aligned than on DuoBench (37% of target energy outside the protected 99% subspace), and phase is decodable at 0.93 (chance 0.62). Protocol fixes from the first 27B session: the lock step continues the investigator's own conversation (a fresh session lost its evidence and re-investigated another task; that run is kept as aborted), empty final answers are replaced by a digest of the role's tool results, and identical repeated probes are served from cache without charging the budget.

Policies (2026-12-10): the lab is policy-generic (`WSP_POLICY=act|pi05`; `src/wsp/pi05.py`). π0.5 editable tensors are the action expert's `v_proj`/`o_proj`/`down_proj` (layers 0, 3, 6, 9, 12, 15, 17) and `action_out_proj`; they lie downstream of the PaliGemma prefix, so pairs store the exact preprocessed inputs (uint8 images, prompt tokens with the discretized state; verified exact) and replay = native prefix forward per sample (KV cached) + upstream `denoise_step` × 10 from fixed noise (seed 0), the same for base/counterfactual and original/edited. Measured on DuoBench carry_pot: the lab replays one sample at a time, which equals native inference exactly (max |Δ| = 0), is repeatable and is exactly restored after a temporary edit (batched replay padded to 16 rows is composition-invariant but differs by ≤ 0.0046, rms 0.0010 vs action rms 0.57, and its padded rows reach hooks, so it is not used); a rank-one `action_out_proj` edit changes the first denoising velocity by exactly ΔW·h (error 1e-6) and the chunk linearly (2ε/ε = 2.00). Localization columns: every 5th chunk token at all 10 denoising steps. π0.5 closed loops build the edited copy on CPU and reload it with unchanged tensors sharing the original's GPU storage (bitwise-checked), so one GPU copy suffices. DuoBench π0.5 is loaded without `torch.compile` (eager, reproducible). The executed open-loop chunk is the platform's protocol for every policy (DuoBench 30 steps, as in admission and the published rates): with the earlier lab default of π0.5's full 50-step chunks only 5/49 carry_pot shams succeeded (seeds 100–109 and 200–238) against 9/20 at 30 steps. RoboTwin π0.5 (openpi JAX): openpi's own converter (upstream commit 215abfb) gives PyTorch weights that match JAX in openpi's PyTorch model (corr 0.999996 / 0.998); in the LeRobot class used here (commit c8ce413d, the DuoBench training commit, with transformers 5.5) the whole prefix is scaled by √2048 relative to openpi, so `pi05.convert_openpi` divides the image projector and tied token embedding by √2048 (format conversion, no training); the result matches JAX on identical inputs (rms 0.0007 / 0.0045 vs action rms 0.26; corr 0.999997 / 0.99988). DuoBench π0.5 itself was trained at that LeRobot commit, so its scaling is native (published 26.0/23.3/26.7/19.7% on carry_pot/transfer_gate/hinge_chest/spring_door).

Ablations kept for the paper: a no-agent pipeline with predefined localization and operator, a single-operator agent versus the multi-operator agent, and coordination-aware allocation versus single-layer and uniform allocation.

## F. Reversible evidence artifact
Store per edit: base checkpoint and upstream revision/hash; exact named tensor, shape, dtype, layout, mask/indices or factorized patch, rank, effective support, absolute/relative norm, α coefficients and solver version; calibration/validation manifest hashes; desired contrast definition, protected contexts, patch prediction vs measured error; rollout results and adverse effects; agent prompt/tool proposal/decision (if used). Use safe tensor files or equivalent native non-executable checkpoint format, no untrusted pickle. Keep unmodified base and independently reload edited copy; verify tensor diffs and untouched tensors, then execute with hooks/agent disabled. Hash artifacts. Store externally and commit only sanitized small summaries. Never call planned outcomes measured.

### G1 results so far and protocol G1.1 (2026-12-10)
First agent-selected edit through the full pipeline (Qwen3.8-27B, DuoBench ACT spring_door stage 1, C4 strengthen, delayed arm = door arm): E04, MEMIT-style action-head edit (strength 0.5) passed every offline criterion on development-validation (target 1.42, protected 1.045, drift 0.044) and was rejected in closed loop: box-arm inheritance of a door-arm hold fell 0.48 → 0.12 (paired median, 9 pairs; required ≥ +25%), nominal 4 → 3/16. Diagnosis: the offline strengthen proxy measured the magnitude of the other arm's response, not its direction. Protocol G1.1 (fixed before any G1.1 session; adds requirements, re-scores nothing) requires the response to be waiting: the other arm's planned path must advance less under the counterfactual, the unedited policy must already wait (> 0), and the edit must raise that wait by ≥ 25%. Retrospective check on E04 (diagnostic only, reconstructed from the saved checkpoint; metrics within ~8% of the session's): wait ratio 0.97 (discovery) / 1.15 (validation) — G1.1 would have rejected it offline, consistent with the closed-loop result (one data point). Also: the investigator's own necessity replays did not show this phase's dependence to be physically required (phase category status: declared), so the target itself was weakly justified. Harness fixes from these sessions: infeasible locks refused (ALOHA phase 3 had zero pairs), empty (fully protected) and duplicate edits refused without charging the budget, token-group choices restricted to the session's platform.

### Confound: DuoBench closed-loop rollouts are not reproducible (2026-12-10)
Re-running the E04 closed loop (same seeds, same saved checkpoint) gave original-policy median inheritance 0.48 vs −0.03 and nominal success 4 vs 5/16. Diagnosis on spring_door seeds 300-301: repeated rollouts of the same seed diverge (fresh envs: first differing action at steps 150-330; reused env: from step 0-30 because the reset image differs by one intensity level), with success flipping between runs; synchronous control (`async_control=False`) does not remove it. Tiny rendering/GPU-level differences are amplified chaotically through contact. Gym-ALOHA rollouts are bit-identical (reused and fresh envs). Consequences: every DuoBench closed-loop statistic in this project (carry_pot validation and sealed test, E04) is a single stochastic sample per seed whose replicate variance was not quantified; the "paired" design pairs seeds, not trajectories. A replicate noise floor is being measured (`src/wsp/noise.py`); the lab now refuses a second closed loop of the same edit (no re-rolling). DuoBench closed-loop acceptance needs a replicate-aware protocol (repeats per seed, effect beyond the replicate noise) before further claims.

### Protocol G1.2 (fixed 2026-12-10 from the noise floor, before any further closed loop)
Noise floor (unedited spring_door ACT, door arm held 2 s at stage 1, validation seeds 300-315): median inheritance over five runs −0.05, 0.35, 0.55 (three replicates) and 0.48, −0.03 (the two E04 original-policy runs); nominal success 3-5/16; 3/16 seeds flip success between replicates. G1.2: per-seed outcomes are averaged over replicates (DuoBench 3, ALOHA 1 since its rollouts are bit-identical), the paired statistic needs a 95% bootstrap CI excluding 0, and for strengthen objectives the closed-loop metric is success with the delayed arm held (paired mean gain ≥ 0.25 absolute) because inheritance is undefined when the unedited policy fails under the hold (ALOHA giver hold: 0/9). Suppress objectives keep the relative paired-median inheritance reduction (≥ 25%). Nominal success may not fall by more than 10 points. Refinement rounds now continue while no edit is accepted and candidate budget remains (previously they required the evaluator to write "refine"; one session stopped after 4 of 10 candidates).

Sessions so far (Qwen3.8-27B): DuoBench spring_door stage 1 C4 (G1): 10 candidates, E04 passed offline and failed closed loop, 0 accepted; ALOHA transfer_cube phase 2 C2 (G1): 8 candidates, 0 accepted (head edits co-amplify the protected contrast, separable internal sites are inert); ALOHA (G1.1): 4 candidates, 0 accepted (every edit lowered waiting except E01, which failed protection and drift). Two further runs were aborted for harness defects (context loss at the lock step; an unmeasurable target) and are kept.

### Protocol G1.3 and framework changes (2026-12-10, owner priorities 1-10)
- **Allocation fix.** Per-tensor norm caps were applied after the least-squares solve by shrinking each tensor, which
  voided the optimum; the reported linear prediction (e.g. 1.82) referred to the uncapped edit. Caps are now
  constraints (group ridge), and the prediction refers to the applied edit (re-run of the GPT-OSS E03 call: linear
  1.047, measured 1.045). On ALOHA transfer_cube [2] the uncapped solution needs 2-4x the tensor norm: allocation in
  its rank-one direction basis is norm-inefficient here (method audit pending, `python -m wsp.audit methods`).
- **Resume, composition, feedback.** `g1 --resume <session>` inherits the locked target, pairs and candidates (saved
  deltas, or re-run operator calls verified against the ledger on discovery and calibration within 2%; E01-E07 of
  `aloha_llamacpp_g12_v1` all verified). `compose` takes agent-chosen weights in [-2, 2] and is budgeted. The
  programmer sees each candidate's numbers and per-criterion flags instead of pass/fail only.
- **G1.3 criteria (pre-registered before any ALOHA candidate passed offline):** nominal time-to-success of the
  edited policy <= 1.10x the original (an event-dependent response, not a generic slow-down); an unresolved CI with
  the point effect at threshold extends the same split once to 32 seeds; an accepted edit receives one sealed
  final-test closed loop; every closed loop verifies that only edited tensors differ and that buffers
  (normalisation), non-weight checkpoint files, executor settings and physics options are identical.
- **Agent outputs.** `declare_target` carries a causal class; `report_unsuitable` records failures the agent judges
  not editable (executor/physical coupling, missing competence, chunking/latency) without locking.

### Scientific requirements for the complete PoC (owner, 2026-12-10) and status
| # | Requirement | Status |
|---|---|---|
| 1 | Dynamics, kinematics, gains, physics, normalisation, observation interfaces identical original vs edited; logged | implemented (closed-loop invariance record); DuoBench physics options pending |
| 2 | Weight edits distinguished from arm holds, observation counterfactuals, executor changes, physical perturbations | by construction (holds and counterfactuals are diagnostics; edits are the only policy change); to be labelled in reports |
| 3 | Chunking, temporal aggregation, replanning frequency, reaction latency as causes | pending (planned: re-plan-frequency probe as a diagnostic tool) |
| 4 | Cooperative task-space metrics: absolute motion, relative SE(3) pose, object stability, role-dependent progress; forces only if reliable | pending |
| 5 | Gains not explained by speed changes, stationary arms or degraded progress | partial (G1.3 slowdown, nominal success drop); progress metrics pending |
| 6 | Causal taxonomy (perception ... context selection) | implemented as controlled vocabulary (`CAUSES`) |
| 7 | Agents may declare failures unsuitable for editing | implemented (`report_unsuitable`) |
| 8 | Observability, representability, editability, selectivity, generalisation, composability as explicit limitations | partial (site audit measures representability/selectivity) |
| 9 | Adaptive operator selection and allocation vs matched baselines; limited no-agent ablation | in progress (`wsp.audit methods`; no-agent ablation pending) |
| 10 | Dedicated C5/C6 experiments; repair is not emergence | pending (after the first accepted edit) |
| 11 | Replicate-aware statistics, effect sizes, preservation, untouched final scenes, selection bias, session variability | partial (G1.2/G1.3; final-test confirmation; selection-bias accounting pending) |
| 12 | No dynamics randomisation in the primary PoC; RoboTwin-Phys optional held-out robustness later | noted |

### Framework audits (2026-12-10; discovery/calibration only, never used for acceptance; `python -m wsp.audit`)
Target: ALOHA transfer_cube phase 2, C2 strengthen, delayed arm right (session `aloha_llamacpp_g12_v1`).
- **Site audit (priority 5).** Share of target-contrast input energy outside the normal-input span (99% energy):
  enc L0 value 0.040 (lowest active tensor), enc L1-3 linear2 0.20-0.23 (highest encoder), action head 0.20;
  decoder self-attention value 0 (its input is identically zero: not editable). One fixed operator (EMMET, s=1) per
  tensor: largest valid gain at enc L0 value (1.22, drift 0.109); linear2 tensors 1.06-1.15 at drift 0.03-0.05 (L3
  reverses waiting, 0.90); action head 2.35 but protected 1.73 and waiting reversed (the E04 pattern).
  Agent logs: both models saw state-token patching at L0 carry the largest share of the contrast (0.29, falling to 0
  by L3; camera tokens carry 0.55-0.93), with equal protected shares. **Reading:** the convergence on L0 value
  follows real causal evidence about where the lag enters and where a single edit moves the target most, but both
  models lacked any selectivity measure (shared diagnostic blind spot, not independent confirmation). Remedy: the
  `editability` tool.
- **Method audit (priority 9).** Drift at target ratio 1.25 (first crossing along each method's parameter path):
  EMMET at L0 value 0.195; protected contrast, MEMIT, AlphaEdit at L0 value never reach 1.25 at s <= 2 (AlphaEdit
  1.245 at drift 0.23); allocation over the four value tensors never reaches it (1.046 at cap 0.4, drift 0.036);
  **allocation over all twelve encoder tensors 0.046** (cap 0.1: 1.16/0.028; cap 0.2: 1.30/0.057, wait ratio 1.90,
  protected 1.11). Response allocation improves the trade-off only when its tensor set includes selective tensors;
  restricted to non-selective ones it is worse than a single EMMET edit at matched drift. Not given to agents.
- **Token audit.** Qwen3.8-27B spends ~4.5k completion (thinking) tokens per call, about equal to its prompt;
  GPT-OSS ~0.5k. Largest prompt per role <= 12k tokens (roles hold separate conversations), so history re-sending is
  not the main cost. Tool-error rates 10-36% (Qwen), 13% (GPT-OSS); most are interface errors (token groups at
  non-encoder sites, now ignored instead of refused). A greedy 19k-token runaway blocked the shared slot (fixed:
  8192-token cap; truncated replies retried).

### Diagnosis of rejected edits (priority: do not treat every rejection as an LLM failure)
| Edits | Proximate failure | Attributed cause |
|---|---|---|
| ALOHA E02/E07 (27B), E01/E02 (GPT-OSS), L0 value edits | target short of 1.25 and/or drift > 0.05 | representation entanglement at the chosen tensor + missing diagnostic (no selectivity measure); not infeasible (all-encoder allocation reaches ~1.25 at drift 0.046 on discovery) |
| ALOHA GPT-OSS E03 (allocation) | target 1.02 | framework bug: post-hoc norm-cap shrinking (fixed) |
| ALOHA LEACE / rank-one / MEMIT candidates | target ~1.0 | inadequate operator for a strengthen objective (LEACE erases; rank-one/MEMIT weak under protection) - agent operator choice |
| DuoBench spring_door E04 (MEMIT action head) | offline pass, closed loop rejected twice | incorrect target metric (magnitude, not waiting direction; wait ratio 0.97 -> G1.1) + simulator nondeterminism (same-policy statistic -0.05..0.55 -> G1.2); re-measurement under G1.3 running |
| ALOHA head edits in `aloha_qwen27_v2` | protected co-amplified | representation entanglement at the action head (target and protected cosines ~1.0) |
| Qwen3-14B session | never locked a target | agent reasoning / rule following (tried to suppress a C2 phase, then to relabel it C1; refused by the harness) |
| Early sessions `qwen27_v1`, `aloha_qwen27_v1` | aborted | framework: lost investigator context, infeasible lock (fixed) |

### Protocol G2 (owner decision, 2026-12-10) - for sessions started after this date
G1/G1.3 stay the criteria for every session started under them, including `aloha_qwen27_g13_resume_v3` (its best
candidate E14: validation target 1.20 < 1.25, drift 0.054 > 0.05; rejected). G2 (`g1 --protocol G2`;
`configs/acceptance.yml: protocols.G2`) treats the offline gate as a screen and lets behaviour decide:
- offline screen: strengthen target >= 1.10, waiting in the right direction (wait ratio >= 1.0), drift <= 0.06,
  protected 0.80-1.25; suppress target <= 0.90, untargeted <= 1.10, same drift/protected bounds;
- closed loop decides: paired improvement over the original with a 95% bootstrap CI excluding 0, effect at or above
  the platform noise floor (ALOHA bit-identical: 0; DuoBench: the G1 effect size until the zero-edit placebo measures
  its floor), nominal success drop <= 0.10, nominal slowdown <= 10%;
- acceptance additionally requires the same improvement on the sealed final-test seeds (one closed loop), so an
  edit whose development results were seen before G2 existed (e.g. E14) can only be accepted on fresh data.
Engineering in the same change: `Lab.resume` follows resume chains to the session that created each candidate and
saves exact deltas under the original ids (a non-reproducible rebuild previously shifted later ids; edit videos of
unverified rebuilds were quarantined under `_unverified_rebuilds/`); closed-loop evaluation moved to
`src/wsp/closedloop.py` (lab.py was at 966/1,000 lines).

Executor confound in ALOHA holds (2026-12-10, diagnostic rollouts of the original ACT only, validation seeds 300–331, 27 nominal successes). The hold executor is fixed-clock: the chunk index keeps running while one arm's command is frozen, so at release the held arm's command jumps to a point up to the hold length further along the chunk. Giver (right) held at stage 2 (fires at grasp, cube ~2 cm up): the release jump is 0.80–0.89 rad median (sham ≤ 0.21) and flings the cube (up to 1.8 m; off the table in 3 of 5 traced seeds), while the receiver does wait during the hold (gripper–cube 0.4 m vs 0.08 m in the sham). Success: 1 s hold 5/27 fixed-clock vs 23/27 when the policy is re-queried at release (`aloha.rollout(replan_on_release=True)`, jump 0.17 rad); 2 s hold 2/27 vs 15/27. Lengthening the episode to 700 steps adds only 3/27. The ALOHA C2 target and the closed-loop rejections of E11/E14 (G2) were therefore dominated by an executor artefact (taxonomy: executor coupling), which weight edits cannot remove; DuoBench uses the same rule with 30-step chunks (smaller jump, not yet measured). Fixed-clock results stay labelled as such.

Resolution: protocol G2.1 (2026-12-10). New perturbation experiments use the replan-on-release hold executor (`hold_executor: replan_on_release` in `configs/acceptance.yml`; `aloha.rollout`/`duobench.rollout(replan_on_release=True)`): when a hold ends the policy is re-queried and that chunk executes from its first step, so no stale chunk is executed; the policies are queried through the stateless `predict_action_chunk` (LeRobot's action queue and temporal ensembler live in `select_action`, which is never called), so there is no temporal-aggregation buffer to reset. Every held run has a matched sham: same seed, no hold, one extra query at the release step, so held and sham runs share the query schedule; original and edited policies run the identical protocol, and the closed-loop invariance record logs `hold_release`. G1/G2 closed-loop conclusions on held conditions are kept and labelled confounded; the G2 session `aloha_qwen27_g2_v1` was stopped (no further evaluation under the confounded protocol). Validation (`python -m wsp.executor_check`, original ACT, seeds 100–149): MuJoCo options and actuator gains/bias are unchanged across all runs; without a hold the new code path executes the same commands as the default except where rendering noise intervenes (below); the release discontinuity falls from 0.81–1.03 rad (median) to 0.08–0.19 rad; matched shams succeed 41/41 on transfer_cube, so the extra query alone does not create or remove coordination there. ALOHA admission (successes among nominal successes, 1 s / 2 s holds at stage 2): transfer_cube giver held 31/41 / 19/41 (fixed-clock 6 / 0), receiver held 17/41 / 6/41 (fixed-clock 36 / 20: the receiver's own release jump acted as an artificial catch-up). In all 24 failed 1 s receiver holds the receiver never contacts the cube again and the giver later opens and drops it; whether this is receiver re-acquisition or the giver releasing without receiver contact is left to the agents' causal investigation. Insertion (13 nominal successes): matched shams themselves fall to 6–7/13, i.e. that policy is sensitive to its query schedule (executor/temporal abstraction), so only held-vs-matched differences are interpretable (stage-2 left hold 2 vs 7). Rendering noise: MuJoCo physics is deterministic (identical states over repeats), but EGL rendering on the shared GPU differs in a few pixels on ~30% of frames between repeats, which perturbs image-conditioned rollouts slightly (max command difference ~1e-3 to 5e-3 on 4/49 seeds, also with deterministic cuDNN/TF32 off); ALOHA rollouts are therefore near-, not bit-, reproducible while the GPU is shared, and paired statistics treat this as within-seed noise.

DuoBench executor check (2026-12-10, original ACT, 2 s holds at stage 1, successes among nominal successes; change of the held arm's command at the release step, median). carry_pot (seeds 100–129, 18 nominal): left held fixed-clock 15/18, replan 15/18, matched sham 17/18; right held 12/18, 13/18, 17/18; release change 0.16–0.20 rad fixed-clock vs 0.03–0.11 replan (sham 0.02–0.03) — the confound is small here and a residual right-hold effect (13 vs 17) remains a candidate for investigation. spring_door (seeds 100–139, 13 nominal): left held fixed-clock 6/13, replan 10/13, matched 10/13; right held 10/13, 9/13, 9/13; release change 0.28–0.34 rad vs 0.01–0.05. The spring_door left-hold failure that earlier DuoBench sessions targeted (phase 1, C4, delayed left; E04) disappears under the corrected executor, so those closed-loop conclusions are confounded as well.

First G2.1 agent sessions (ALOHA transfer_cube, Qwen3.8-27B). v1 declared no target: the investigator's reasoning hit the 8192-token output cap 7 times without a tool call and exhausted its token budget before the lock prompt (fixed: a truncated turn is retried without thinking, with the tail of its own reasoning, and the lock step has a reserved budget). v2 locked phase 2, C2 strengthen, delayed arm left (the receiver), cause feature_entanglement, from its own evidence (receiver hold 9→5 vs giver hold 9→7; necessity replay receiver-delayed 5/9 vs both-delayed 7/9; encoder L2/L3 top tokens). All five candidates (AlphaEdit, MEMIT, two rank-one, LEACE on encoder L2/L3 `linear2`) failed offline on the waiting criterion: the giver's learned response to a late receiver points away from waiting (target_wait_original −0.20 on validation), so amplifying it amplified the failure (−0.20 → −0.26/−0.27), and only LEACE (erasure) moved toward waiting (−0.13) while failing the strengthen target by construction. A strengthen objective cannot repair a response whose sign is wrong; `declare_target` now reports the sign of the learned waiting response at lock and warns when a strengthen target cannot pass (report_unsuitable, e.g. missing competence, is then the expected outcome unless another objective is defined).

π0.5 closed-loop noise pairing (2026-12-10). π0.5 samples flow-matching noise at every query from the global torch RNG, so before this fix closed-loop rollouts were unseeded: original and edited runs of a seed did not share noise, and baselines were not repeatable (transfer_gate seeds 100–109: 4/10 and 1/10 in two sessions). Both platform rollouts now seed the policy RNG per episode (`torch.manual_seed(seed)`); measured on carry_pot seed 100, two runs give an identical first chunk (max difference 0.0) and executed commands within 0.007 over 95 steps (rendering noise). ACT inference draws no random numbers, so ACT results are unchanged. The first π0.5 agent session (stopped during investigation, before any edit) is kept as aborted; earlier π0.5 admission rates (unseeded) remain valid as rates, not as paired baselines.

### Protocol G3: admission before agents, per-scene statistics, signed absolute screen (owner directive, 2026-12-11)
Why. The first π0.5 G2.1 session (`duobench_pi05_qwen27_g21_v1`, carry_pot stage 1, C3 strengthen, delayed left) shows the failure mode this protocol removes: nominal success 1/10 on discovery, so its 46 calibration "pairs" came from 6 successful scenes; every candidate fitted calibration (MEMIT target 1.13, wait 1.12) and fell back on validation (1.01–1.08 < 1.10), while the target and protected key contrasts were nearly collinear at every carrying site (principal cosines 0.93–0.97). The agent spent its budget on near-identical operators that a feasibility analysis could have ruled out beforehand. G3 (`configs/acceptance.yml: protocols.G3`, fixed before any G3 measurement) keeps the G2.1 executor and the G2 closed loop and final test unchanged (no threshold relaxed) and adds:
- Admission (`python -m wsp.admit`, no agent, no edit; only admitted targets can be locked, `tasks.yml: g3_admitted`): nominal competence on screening seeds (≥ 0.40, Wilson CI reported); a coordination probe on ≥ 10 competent discovery scenes (selected on a separate nominal run, so the paired difference is not regression-to-the-mean) with the one-arm hold (replan on release), its matched sham and a physical oracle, both arms held over the same window (the partner waits exactly: a directly specified intervention, not an edit), replicated 3× on DuoBench; the failure must be reproducible (matched sham − held ≥ 0.20, scene-level 95% CI > 0), and the oracle must recover it (oracle − held ≥ 0.20, CI > 0), i.e. the target behaviour is physically sufficient; open-loop necessity replays are reported; the signed scene-level waiting response is reported before any edit.
- Mathematical editability before candidates: per editable tensor, overlap of target and protected key contrasts (principal cosines), target rank and singular values after projecting out the protected and normal key span (99% energy), and the minimal-norm protected-null edit for a +25% target change — a fixed analytical WSP edit fitted on calibration scenes — with its calibration residual, the share of the desired change it reaches on held-out discovery scenes, its leakage onto their protected/normal keys and its relative norm; the best tensors are then applied in action space (held-out discovery), with pairwise cosines of their target-response changes and their sum (complementary directions across layers). Admission requires one tensor reaching ≥ 50% held-out with ≤ 5% leakage.
- Independent scenes: pairs are built from more successful scenes (discovery 8, calibration 12, validation 12; ≥ 6 scenes contributing target pairs in every split) and every statistic is pooled per scene first, with CIs bootstrapped over scenes, not frames.
- Signed absolute screen for strengthen: normalised waiting per scene = (other arm's planned joint-path advance in the base − in the counterfactual) summed over the scene's target pairs ÷ its summed advance in the ORIGINAL base (`lab.scene_wait`; 0 = ignores the partner's lag, 1 = stops all planned motion; normalising by the original base means a generic slow-down of both runs is not waiting). An edit must add ≥ 0.10 of planned motion withheld (scene mean, 95% CI > 0, ≥ 6 scenes), protected 0.80–1.25, drift ≤ 0.06. Ratios are no longer used for strengthen: they are undefined near zero and invert for a wrong-sign response, which can now be redirected.

G3 amendment (2026-12-11, after the first admission measurements, before any G3 candidate edit or acceptance decision; thresholds unchanged). (a) Waiting is measured on the other arm's whole command, joints AND gripper (`scene_wait(rows="all")`); the joint-only G1.1 path missed the awaited action of a C2 handover, the giver's gripper opening (ALOHA receiver holds: the giver later opens and drops the cube). Joint-only and gripper-only values stay reported. (b) Direction: a strengthen edit moves the response TOWARD waiting. Every operator so far scaled the existing contrast, so for a wrong-sign response (ALOHA transfer_cube receiver lag: joint-only waiting −0.15, CI [−0.22, −0.08], 1/8 scenes waiting) strengthening amplified the failure and suppression could at best reach zero. Under G3 the lock records the discovery scene-mean waiting; if it is negative the operator direction is reversed (strength > 1 flips the response), and the feasibility probe uses the same direction (its shares and leakages are direction-free). First feasibility run on that target (12 calibration / 8 held-out discovery scenes; amplifying direction, so its action-space numbers are superseded): single tensors reach 0.43–0.93 of the desired change on held-out keys, but leak 0.13–0.23 onto held-out protected/normal keys, except the action head (reach 0.65, leakage 0.057 / 0.047 vs the 0.05 limit): not admitted under the fixed rule. The leakage arises because the protected/normal span fitted on 12 calibration scenes does not cover held-out scenes; whether more independent calibration scenes close it is measured as a diagnostic (`--cal-scenes`), and any change of the G3 scene counts will be fixed before it is used for admission.

### Agent capability benchmark (known answers; `python -m wsp.bench`, 2026-12-11)
Synthetic networks with planted structure (labelled synthetic, not robot evidence), criteria and budgets fixed before any agent run (investigator 10 calls / 20 tool calls, programmer 16 / 30, 8 edits). The enumerating solver uses the same operators and tools: it solves P1–P5 (P5 needs a composition across tensors, 34 edits) and declares P6 infeasible, so the operator set is sufficient on every feasible problem and P6 is representationally infeasible by construction. Qwen3.8-27B (3 sessions per problem, temperature 0.6): selected edit passes P1 1/3, P2 0/3, P3 1/3, P4 1/3, P5 0/3; P6 infeasibility declared correctly 1/3 (wrongly declared on feasible P5 once); localization correct whenever it reached a target (P1/P3/P4); tool-call validity 0.77–0.91. Dominant failure: the investigator patches units one at a time (12–15 of its 20 tool calls, although `patch` takes a unit list) and its `declare_target` arrives after the tool budget is exhausted, so most sessions never edit. Classification: agent planning / tool use, not operator limitation (solver passes) and not representational infeasibility (P1–P5 feasible). GPT-OSS-120B (local, MXFP4, reasoning effort medium; same budgets): selected edit passes 0/15 on P1–P5, P6 infeasibility correct 3/3, tool-call validity 1.00, localization correct when a target was reached (P4, P5); failures: it returns its final answer without calling `declare_target` (P1, P2) or registers edits that fail the criteria (P3–P5: 1.7–3.3 edits per session). Two complementary agent failure modes — Qwen over-explores and exhausts its budget, GPT-OSS under-acts — and neither is an operator or representability limit.

G3 admission results (2026-12-11; ACT; no target admitted). Competence (screening seeds 0–49): ALOHA transfer_cube 0.80, carry_pot 0.66, transfer_gate 0.40 pass; hinge_chest 0.36, spring_door 0.26, ALOHA insertion 0.18, DuoBench transfer_cube 0.08 fail. Coordination (replan executor, matched sham, physical oracle): ALOHA transfer_cube receiver held 1 s at stage 2: sham 26/26, held 9/26, oracle 26/26 (giver waiting −0.17 with gripper; the giver plans to release when the receiver lags); giver held: 26/26, 16/26, 26/26 (receiver waiting +0.42); carry_pot right held 2 s: 0.96 / 0.68 / 0.84, oracle recovery 0.16 < 0.20; carry_pot left held: gap 0.14, CI includes 0 (the right arm already waits +0.25; open-loop lift needs both arms, 0/19 vs 18/19). Feasibility: the binding constraint everywhere is held-out leakage of the calibration-fitted minimal-norm protected-null edit onto protected/normal keys of new scenes. For the receiver target it falls with independent calibration scenes at the action head (12: reach 0.65, leakage 0.057/0.047; 24: 0.86, 0.054/0.041; 36: 0.90, 0.048/0.037), and G3 calibration was fixed at 36 scenes before any session; the 36-scene pass did NOT replicate on fresh held-out discovery scenes 9–16 (reach 0.73, leakage 0.060/0.054), so the target is not admitted (scene-set variation of the leakage estimate ≈ ±0.01 around the 0.05 gate). Action space (fixed analytical edits toward waiting, +25% probe, held-out scenes): action head +0.063 waiting [0.035, 0.093] at drift 0.024; action head + encoder L3 `linear2` +0.074 [0.040, 0.116] at drift 0.031 (cosine 0.69); with 24 scenes action head + decoder `linear1` +0.090 [0.063, 0.117] at drift 0.067. The 5% tensor-level leakage gate is therefore far stricter than the action-level acceptance criteria it forecasts (drift ≤ 0.06); whether to replace it is an owner decision, not taken post hoc.

Giver-lag target (ALOHA transfer_cube, right arm held 1 s at stage 2; learned receiver waiting +0.42 [0.24, 0.61], so the operator amplifies): not admitted at 12, 24 or 36 calibration scenes. With 36 scenes the four candidate tensors reach 0.64–0.82 of the desired change on held-out keys but leak 0.20–0.37 (protected) and 0.13–0.32 (normal). In action space, amplifying the receiver's response by 25% REDUCES its waiting on held-out scenes: action head −0.089 [−0.154, −0.030] (drift 0.087, protected ratio 1.26), encoder L3 `linear2` −0.024, decoder L0 `linear1` −0.063, action head + encoder L3 −0.128. The contrast's dominant direction is therefore not the waiting direction (the receiver's response to a late giver is mostly re-positioning, not stopping), so scaling it cannot implement "wait longer"; this target would need a differently defined desired contrast, which is not derived post hoc.

carry_pot left-lag target (left arm held 2 s at stage 1; right-arm waiting +0.25 [0.15, 0.35]): not admitted. It already failed the failure-gap and oracle checks, and feasibility (12 calibration scenes, 17 tensors) is poor everywhere: held-out reach ≤ 0.35 at leakage 0.14–0.20 across the encoder tensors; decoder L0 `linear1` reaches 0.68 but leaks 0.40/0.18; the fixed analytic edits change waiting by +0.003 to +0.016 (drift 0.014–0.044).

π0.5 competence (DuoBench multitask checkpoint, screening seeds 0–49, frozen inference, per-episode seed): hinge_chest 16/50 = 0.32 [0.21, 0.46], carry_pot 15/50 = 0.30 [0.19, 0.44], transfer_gate 15/50 = 0.30 [0.19, 0.44], spring_door 12/50 = 0.24 [0.14, 0.37]. All four are below the 0.40 competence gate, so no π0.5 DuoBench target is admitted and the first end-to-end PoC uses ACT. The dominant failure is early: carry_pot 34/50 episodes stop at stage 1 (the joint lift), transfer_gate 21/50 and hinge_chest 21/50 at stage 0. The remaining ACT candidate is transfer_gate (competence 0.40, handover phase 2, each arm held 2 s; screening in progress).

ACT transfer_gate (competence 0.40; handover phase 2, each arm held 2 s, replan executor, matched sham, 3 replicates, 11 competent discovery scenes): neither direction is admitted, because the policy already coordinates. Left held: sham 1.00, held 0.91, oracle 0.88, gap 0.09 [0.00, 0.27], 1 reproducible failure scene; the right arm waits 0.62 [0.57, 0.68] (gripper 0.99, 8/8 scenes), and that waiting is necessary (open-loop with the left arm delayed alone: 4/11 vs 11/11). Right held: sham 0.97, held 0.85, oracle 0.85, gap 0.12 [0.00, 0.27], 0 reproducible failure scenes, held-replicate agreement 0.64; the left arm waits 0.22 [0.17, 0.28] (joints, not gripper), and open-loop delay of the right arm alone does not break the task (11/11). Feasibility was not run for these targets since the coordination checks already exclude them.

Admission summary (2026-12-11). Every competent task/target screened so far fails a G3 check under the fixed thresholds: ALOHA transfer_cube receiver lag (reproducible failure and oracle pass; tensor leakage 0.060/0.054 vs 0.05 on fresh held-out scenes), ALOHA transfer_cube giver lag (leakage ≥ 0.13; amplification reduces waiting), carry_pot right/left lag (oracle 0.16; gap 0.14), transfer_gate left/right lag (no failure: the learned dependence is already intact), all π0.5 DuoBench tasks (competence ≤ 0.32). No agent session is started until a target is admitted.

Admission screen 2 (pre-specified 2026-12-11 before any measurement; G3 thresholds unchanged; ACT only, the competent tasks): transfer_gate stage 1 (pass_through_ring, C4) and carry_pot stage 2 (place_on_stove, C3), each arm held 2 s (replan executor, matched sham, both-arm oracle, 3 replicates). Signed response and feasibility are computed only for conditions that pass the reproducible-failure and oracle checks.

Admission screen 2 results so far and protocol G3.1 (2026-12-11). transfer_gate stage 1: left held gap 0.00, right held gap 0.03, no reproducible failure (not admitted). carry_pot stage 2 (place_on_stove), left arm held 2 s: matched sham 1.00, held 0.07, both-arm oracle 0.74 (19 competent scenes, 17 reproducible failure scenes, replicate agreement 0.89); failure gap 0.93 [0.82, 1.00], oracle recovery 0.67 [0.47, 0.84]; open-loop necessity: delaying only the left arm 0/19 vs both 15/19, so the right arm must wait and the policy does not (load-sharing C3 failure). Its signed response could not be measured on the standard pairs: the counterfactual pairs are queried every 1 s before the last chunk, and stage 2 starts 127–247 steps in and ends with success shortly after, so only 1/8 discovery and 4/18 calibration scenes had stage-2 pairs (min_target_scenes 6). The response on that single scene (0.44) and a started grid-pair feasibility run are discarded (files kept as *_gridpairs*). Protocol G3.1 = G3 + pairs also queried at the first step of every stage (the instant a stage-triggered hold starts; `contrast.query_steps(onset=True)`), fixed and committed before any response, feasibility, session, edit or acceptance decision on such pairs; no threshold changed. Admission of this target is then decided by G3.1 response and feasibility, with replication on fresh held-out scenes as for G3.

carry_pot stage 2 under G3.1 (stage-onset pairs: target pairs in 8/8 discovery scenes; 29 calibration scenes have stage-2 pairs, fewer than the 36 requested because the split holds no more successful seeds with stage-2 queries). Left lag: the right arm waits +0.24 [0.14, 0.34] (8/8 scenes, partial waiting; sham 1.00 / held 0.07 / oracle 0.74). Feasibility: all 16 tensors leak ≥ 0.107 (protected) onto held-out keys at reach 0.25–0.73; fixed analytic edits toward waiting gain +0.009 to +0.024 per tensor and +0.034 [0.019, 0.051] for encoder L3 `linear1` + decoder L0 cross-attention value (drift 0.018, protected 1.00). Right lag: sham 0.98 / held 0.16 / oracle 0.86 (gap 0.82, oracle 0.70; open-loop one-arm delay 11/19 vs both 15/19, so part of this failure is the left arm's closed-loop reaction rather than physical necessity); the left arm's waiting is −0.12 [−0.29, 0.04] (3/8 scenes), so the operator direction is reversed; all tensors leak ≥ 0.125 and the reversed edits change waiting by −0.019 to +0.002. Both targets: competence, reproducible failure and physical oracle pass; linear feasibility fails; not admitted (replications on fresh held-out scenes skipped since they cannot change a failed verdict). Across all admission targets, the protected-null edit of a single tensor reaches at most a few hundredths of absolute waiting gain on held-out scenes, against the prespecified 0.10.

Strength sweep (diagnostic, pre-specified 2026-12-11 before measurement; admits nothing and changes no threshold; the owner decision on the leakage gate is pending). The admission action-space numbers are at a fixed +25% requested target change, which bounds the waiting gain; linear extrapolation suggested 0.10 might be reachable within drift 0.06. Measured instead: the minimal-norm protected-null edits (linear in the requested change, fitted once on calibration scenes) scaled to relative changes 0.25, 0.5, 1.0, 1.5, 2.0, scored for waiting gain (per-scene CI), normal drift and protected ratio on held-out discovery scenes 1–8 and on fresh scenes 9–16 (the tensors were chosen on scenes 1–8, so 9–16 is the unbiased read). Targets and tensors (the two best from each admission run): ALOHA transfer_cube receiver lag (G3, action head + encoder L3 `linear2`, 36 calibration scenes) and carry_pot stage-2 left lag (G3.1, encoder L3 `linear1` + decoder L0 cross-attention value, 29 calibration scenes). `python -m wsp.admit feasibility --strengths ...`.

Strength sweep results (gain = per-scene waiting gain [95% CI]; drift = normal drift rms; prot = protected ratio). carry_pot stage-2 left lag, encoder L3 `linear1` alone: scenes 1–8 at 1.0 / 1.5 / 2.0: +0.058 [0.046, 0.070] d 0.029; +0.095 [0.070, 0.117] d 0.044; +0.135 [0.095, 0.173] d 0.061 (prot 0.99 / 0.97 / 0.96); fresh scenes 9–16: +0.088 [0.069, 0.107] d 0.024; +0.139 [0.106, 0.172] d 0.038; +0.187 [0.140, 0.231] d 0.054 (prot 0.99 / 0.98 / 0.96). Gain and drift grow monotonically and nearly linearly, so at strength 1.5–2.0 this single-tensor protected-null edit meets the action-level G3 screen (gain ≥ 0.10 with CI > 0, drift ≤ 0.06, protected 0.80–1.25) on fresh scenes and is borderline on scenes 1–8; the decoder L0 cross-attention value tensor and the two-tensor sum reach similar gains at higher drift (> 0.06 from strength 1.0–1.5). ALOHA transfer_cube receiver lag, action head: scenes 1–8: 0.25 +0.063 d 0.024; 0.5 +0.114 [0.059, 0.171] d 0.048; 1.0 +0.149 d 0.097; ≥ 1.5 the gain falls and turns negative while drift keeps rising; fresh scenes 9–16: 0.25 +0.081 [0.067, 0.097] d 0.041; 0.5 +0.148 [0.119, 0.177] d 0.081: no tested strength meets both gain and drift on fresh scenes (non-monotonic, about twice the drift per unit gain of the carry_pot edit). Tensor-level leakage stays ≈ 0.11 for every edit, so under the fixed 5% gate nothing is admitted; the tensor gate and the action-level criteria disagree for carry_pot stage 2. Not yet shown: whether a +0.14 waiting gain changes closed-loop success under the hold (baseline waiting 0.24 with 93% failure); the strength would have to be fixed before validation-split and closed-loop tests.

Diagnostic closed-loop control (pre-specified 2026-12-11 before running; owner item 8; admits nothing, no agent, no selection on the evaluated seeds). Question: does the offline waiting gain of the fixed analytical edit change closed-loop behaviour? Edit: carry_pot stage-2 left lag, encoder L3 `linear1` protected-null edit at relative strength 1.5 (the lowest swept strength meeting the action-level screen on fresh scenes), fitted on the 29 calibration scenes. Procedure (`python -m wsp.admit control`): save the edited checkpoint, reload it independently, verify that only that tensor differs (invariance record), then paired original/edited closed-loop rollouts under protocol G3.1 (replan-on-release executor, matched shams, 3 replicates) on screening seeds 0–29: nominal success, and success with each arm held 2 s at stage-2 entry. Validation and final-test seeds are not used.

Diagnostic closed-loop control result (negative). The edited checkpoint (encoder L3 `linear1`, strength 1.5; sha256 4a72e94d…) reloads independently with exactly one tensor changed (invariance ok). Offline on held-out scenes 1–8 it gives +0.095 [0.070, 0.117] waiting at drift 0.044. Closed loop on screening seeds 0–29 (3 replicates, 16 seeds with a stage-2 entry): success with the left arm held 2 s 0.125 → 0.104 (paired change −0.02 [−0.19, 0.13]); matched sham 0.95 → 0.92; right arm held 0.17 → 0.21; nominal 0.64 → 0.61; nominal completion time ratio 1.01. The offline waiting gain does not transfer to closed-loop recovery: the physical oracle (right arm frozen exactly while the left is held, waiting 1.0) recovers 0.67, whereas the edit moves waiting from 0.24 to about 0.34. Implications: (i) the G3 screen's minimum gain (0.10) does not predict closed-loop improvement for this load-sharing target; the waiting needed is unknown and should be measured with a directly specified physical intervention (partial waiting dose-response) before further edit or agent work on it; (ii) under either admission gate, single-tensor protected-null edits at drift-safe strengths do not reach the target here.

Physical dose-response (pre-specified 2026-12-11 before running; owner item 8; no edit, no agent). carry_pot stage 2, each arm held 2 s at stage-2 entry (replan executor, 3 replicates, competent discovery scenes of seeds 100–129, the coordination-probe scenes) while the partner executes only (1 − α) of each planned command increment (joints and gripper), α ∈ {0, 0.25, 0.5, 0.75, 1.0}; α is waiting in the sense of `scene_wait` (0 = plain hold, 1 = physical oracle). `python -m wsp.admit dose` (`duobench.rollout(hold=(arm, t0, n, alpha))`). Purpose: the waiting a weight edit must produce for closed-loop recovery, before any further edit or agent work on this target.

Dose-response result, left arm held (19 competent scenes, 3 replicates): success at partner waiting α = 0 / 0.25 / 0.5 / 0.75 / 1.0: 0.07 [0.00, 0.19] / 0.14 [0.02, 0.30] / 0.63 [0.40, 0.82] / 0.68 [0.47, 0.86] / 0.77 [0.58, 0.93]. Recovery has a threshold between waiting 0.25 and 0.5; waiting 0.5 already gives most of the oracle's recovery. The policy's learned waiting is 0.24 (G3.1 response), i.e. just below the threshold, and the fixed edit (+0.095 offline, to ≈ 0.34) did not cross it, consistent with its null closed-loop result. A successful edit for this target must raise waiting by about +0.26 or more (to ≥ 0.5) on held-out scenes; the prespecified G3 screen (gain ≥ 0.10) is necessary but not sufficient here. Thresholds are not changed by this measurement (owner decision).

Protocol G4 (owner approval 2026-12-11; versioned in `configs/acceptance.yml`). Admission editability is decided at the action/behaviour level instead of by the fixed 5% tensor-leakage rule, which stays a reported diagnostic: some fixed analytical edit (single tensor or composed multi-layer) at one strength must pass on held-out discovery scenes 1–8, where edit and strength are chosen, and unchanged on fresh scenes 9–16: non-target drift ≤ 0.06, protected ratio 0.80–1.25 where defined, signed waiting gain with CI above 0 and mean ≥ max(0.10, required_gain), where required_gain is the target's physically required gain from its dose-response calibrated against the policy waiting metric. Mandatory and unchanged at session acceptance: nominal competence preservation, closed-loop improvement under the target perturbation, independent replication on fresh held-out scenes and the final test, parameter budgets, architecture and dynamics invariance. Previously rejected edits and targets are not relabelled. G4 verdicts on the two swept targets (required_gain not yet calibrated, so 0.10): carry_pot stage-2 left lag — not admitted (encoder L3 `linear1`: strength 1.5 gives +0.095 < 0.10 on scenes 1–8, strength 2.0 drifts 0.061 there); ALOHA transfer_cube receiver lag — not admitted (action head at 0.5 passes on 1–8 but drifts 0.081 on fresh scenes).

G4 work plan (pre-specified 2026-12-11 before running; forward passes and closed-form solves only). (1) Executed-vs-policy waiting calibration: `admit dose` now records, per held rollout, the partner's executed waiting over the hold window (1 − executed command displacement / nominal displacement over the same steps), so success can be read against executed waiting for the external intervention (α grid) and for edited policies; edited points: carry_pot stage-2 left lag, encoder L3 `linear1` protected-null edit at strengths 1.5, 3.0, 4.5 (α = 0; offline held-out gain recorded for each), on the dose scenes (discovery seeds 100–129, competent). The required neural response is then specified as the offline gain whose executed waiting reaches the success threshold. (2) Multi-layer response-based allocation and composition (`admit compose`): unit protected-null edits for every editable tensor; linear action-space responses on calibration scenes (central differences); coefficients maximising waiting gain under drift ≤ 0.06 and protected change ≤ 20% (closed form); actual nonlinear response of the composed edit at 0.5–1.5× scored on held-out scenes 1–8 and fresh 9–16 (G4 verdict). Targets: carry_pot stage-2 left lag (G4 pairs = G3.1) and ALOHA transfer_cube receiver lag (grid pairs, G3 data). (3) Both directional dose-response curves are completed and re-measured with executed waiting.

Dose-response result, right arm held (18 competent scenes, 3 replicates): success at partner (left-arm) waiting α = 0 / 0.25 / 0.5 / 0.75 / 1.0: 0.20 [0.04, 0.41] / 0.20 [0.06, 0.39] / 0.30 [0.11, 0.52] / 0.57 [0.35, 0.80] / 0.87 [0.70, 1.00]. In this direction recovery needs waiting between 0.5 and 0.75 and keeps rising to full waiting; the learned left-arm waiting is −0.12 [−0.29, 0.04], so the required change is ≥ +0.6 in α units (the mapping between α, executed waiting and the offline metric is measured next). Both directions together: the load-sharing step of carry_pot needs substantial partner waiting (left lag ≥ 0.5, right lag ≥ 0.75), well above what the policy shows (0.24, −0.12).

Candidate screening beyond carry_pot (G4). RoboTwin 2.0 π0.5 (aloha_agilex, joint, cotrain checkpoint; frozen inference through the unchanged XPolicyLab server): lift_pot 50/50 = 1.00 (demo_clean, seeds 100000+ with upstream expert check), so lift_pot (bimanual load sharing, C3) passes competence; handover_block is being screened. Coordination probe (`wsp.robotwin_hold`, pre-specified): 20 competent seeds from 200000 (separate from the evaluation range), each arm held 60 actions (2 s) from the grasp trigger (both grippers within 20% of their episode-minimum command in the nominal run), replan on release, matched sham with one extra query at the release step, both-held oracle, 3 replicates; G3/G4 admission thresholds (failure gap ≥ 0.20, oracle recovery ≥ 0.20, CIs > 0). Editing a JAX/Orbax checkpoint (activation capture and weight writes in the served model) is built only if a target passes these checks.

RoboTwin π0.5 edit path (lift_pot, in preparation). Edits are fitted on and served from openpi's PyTorch conversion of the checkpoint (`model.safetensors`, float32, converted by the upstream openpi converter; openpi's `create_trained_policy` serves it with the same transforms and norm stats as the JAX checkpoint), so no new modules or hooks remain in the served model. Parity (`wsp.robotwin_pi05 parity`, CPU, same inputs and the same flow-matching noise, 4 synthetic observations): relative RMS action difference 0.24%, 0.28%, 0.42% and 9.4% (max abs 0.11) on the fourth, so synthetic-input parity is not uniform; closed-loop competence of the PyTorch-served model on lift_pot (and parity on real observations) is required before any edit result on this path is used. Interim coordination probe, left arm held at grasp: 9 competent scenes, sham 3/3 in all, held 0/3 in 7 and 1/3 in 2, both-held oracle 3/3 in all.

Composition results (G4; `admit compose`, 16 tensors, unit edits and linear responses on 36 calibration scenes, allocation with drift ≤ 0.06 and protected change ≤ 20%, then the actual composed edit at 0.5–1.5 × the allocated coefficients; gain = per-scene waiting gain [95% CI], d = normal drift rms, p = protected ratio). carry_pot stage-2 left lag (baseline waiting +0.24): linear prediction 0.505 within the constraints (best single tensor 0.32); actual, scenes 1–8: 0.5 → +0.198 [0.121, 0.282] d 0.073; 0.75 → +0.271 d 0.109; 1.0 → +0.261 d 0.152; fresh scenes 9–16: 0.5 → +0.324 [0.246, 0.411] d 0.050; 0.75 → +0.400 d 0.083 (p 0.92–1.03 everywhere). The composed edit reaches the gain the dose-response asks for (waiting ≈ 0.5) but drifts 2.5× more than the linear calibration predicts and saturates above scale 0.75, so no scale passes both scene sets: G4 verdict NOT admitted (`verdict_G4_compose.json`). ALOHA transfer_cube receiver lag (baseline waiting −0.17 [−0.26, −0.10], wrong sign): prediction 0.347; actual, scenes 1–8: 0.5 → +0.106 [0.064, 0.163] d 0.039 p 0.99; 0.75 → +0.124 d 0.057; 1.0 → +0.125 d 0.077; fresh 9–16: 0.5 → +0.112 [0.093, 0.134] d 0.052 p 1.00; 0.75 → +0.134 d 0.081. The response saturates near +0.13 (a third of the linear prediction). G4 verdict: ADMITTED on action-level editability at composed scale 0.5 (all G4 checks pass, with the 0.10 floor as required gain), but the edited waiting stays negative (≈ −0.07) and the gain the target physically needs is not yet measured for ALOHA, so whether +0.11 is "physically meaningful" is open. No agent session is started on it until that is measured.

ALOHA dose-response and closed-loop calibration of the composed edits (pre-specified 2026-12-11 before running; diagnostic, admits nothing, thresholds unchanged). `aloha.rollout` now supports the same partial waiting as DuoBench. ALOHA transfer_cube, receiver (left) held 1 s at stage-2 entry (replan executor, deterministic so 1 replicate, competent discovery scenes of the coordination probe), partner waiting α ∈ {0, 0.25, 0.5, 0.75, 1.0}, recording success and executed waiting; edited points (α = 0): the admitted composed edit at scales 0.5 and 0.75 (rebuilt from `compose_skip0.json` and the cached unit edits). Decision rule fixed now: required_gain for the ALOHA target = the smallest α whose success CI lower bound exceeds the plain-hold success's upper bound, minus the baseline waiting, read through the measured executed-waiting mapping; if the composed edit's gain is below it, the admission stands only as action-level editability and the target is reported as not physically meaningful at the achievable response. Same edited-point run for the carry_pot composed edit (scales 0.5, 0.75, left lag; α grid already measured), to map offline gain to executed waiting and success.

ALOHA dose-response result and a dissociation (2026-12-11). Receiver (left) held 1 s at stage-2 entry, 26 competent discovery scenes, deterministic: success at partner waiting α = 0 / 0.25 / 0.5 / 0.75 / 1.0: 0.35 [0.15, 0.54] / 0.46 / 0.54 / 0.92 [0.81, 1.00] / 1.00, with executed giver waiting 0.30 / 0.48 / 0.64 / 0.84 / 0.92 (the plain hold already shows executed waiting 0.30 because the policy's own giver commands slow down). Physically, recovery needs executed waiting ≈ 0.84, i.e. about +0.55 over the plain hold: far beyond the achievable offline response (+0.11 to +0.13). Edited points (α = 0): the G4-admitted composed edit at scale 0.5 gives success 0.88 [0.73, 1.00] and at 0.75 0.96 [0.88, 1.00] (vs 0.35 unedited), but executed giver waiting FALLS to 0.14 and 0.08. The closed-loop rescue therefore does not come from the targeted mechanism (the giver waiting more); it is a different behavioural change, and these 26 scenes include the scenes the edit was selected on. Interpretation is withheld until the pre-specified diagnostic below. The G4 admission is not converted into a waiting claim: by the decision rule fixed before the run, the waiting target is not physically meaningful at the achievable response.

Diagnostic closed-loop control of the ALOHA composed edit (pre-specified 2026-12-11 before running; admits nothing). Composed edit at scale 0.5 (the G4-passing scale), saved as an edited checkpoint, reloaded independently with the invariance check, closed loop on screening seeds 0–29 (independent of every scene used to fit, select or score it): nominal, receiver held 1 s and giver held 1 s at stage-2 entry, matched shams, original vs edited. Reported: success per condition with paired differences, nominal preservation, completion time; then, on the recorded rollouts, giver release timing relative to receiver contact (premature releases), to name the mechanism (C2 event dependence vs spatial compensation) before any new target is formulated.

ALOHA composed-edit diagnostic control result (screening seeds 0–29, independent of fitting, selection and scoring; edited checkpoint sha256 770cae70…, 16 tensors changed, nothing else: invariance ok). Receiver held 1 s at stage-2 entry: success 0.43 → 0.80, paired change +0.37 [0.20, 0.53] (11 seeds 0 → 1, none 1 → 0); its matched sham 0.80 → 0.87, so the held-vs-sham gap falls from 0.37 to 0.07. Giver held 1 s (the other direction, not targeted): 0.57 → 0.53, change −0.03 [−0.20, 0.13]. Nominal 24/30 → 25/30, completion time ratio 1.00. Giver event timing when the receiver is held (next giver event after the hold onset, relative to the sham, in hold units): original −0.14 (3/13 seeds release early), edited 0.00, paired change +0.10 [0.00, 0.28]: not resolved, so premature release does not by itself explain the rescue. The behavioural improvement replicates on independent scenes with nominal behaviour preserved, but its mechanism is not the waiting target the edit was selected for. Next (pre-specified): event timelines of original vs edited held runs (each arm's grasp/release, stage onsets) on the same seeds (`admit events`), to name the mechanism; a target re-formulated from it is versioned and tested on untouched validation seeds before any agent session or claim.

ALOHA mechanism (event timelines, `admit events`, screening seeds 0–29, same fixed edit). Receiver held 1 s at stage-2 entry, unedited: in 18/30 runs the giver releases the cube without any receiver contact (giver release before the receiver's first grasp, chatter ≤ 5 steps excluded) at a median 52 steps after the hold onset, i.e. when the policy re-plans after the hold; 16 of the 17 failures contain this drop. Edited: 7/30 drops; paired over seeds 11 drop → no drop, 0 the reverse; matched shams unchanged (5 → 5 drops). In the successful edited runs the giver keeps its grasp until the receiver grasps, as in the unheld runs. The edit therefore strengthens the event dependence the task needs (C2: the giver releases only after receiver contact). The offline target measured exactly this response (its waiting rows include the giver's gripper over the planned chunk); the closed-loop dose metric "executed waiting over the hold window" ended two steps before the drop and so missed it. Found post hoc on screening seeds, hence versioned as protocol G4.1 (`configs/acceptance.yml`: C2 physical relevance = the drop event; all G4 thresholds unchanged) and confirmed below before admission.

Pre-registered G4.1 confirmation (2026-12-11, before running; validation seeds 300–349, n = 50, untouched by this edit). The SAME edited checkpoint (composed scale 0.5 from `compose_skip0.json`; nothing refitted or re-selected), `admit control --split validation` (reload invariance, nominal, each arm held 1 s at stage-2 entry, matched shams, original vs edited) and `admit events --split validation` (drop events). Admit the ALOHA transfer_cube stage-2 receiver-lag target as C2 strengthen if and only if: held success paired gain mean ≥ 0.25 with 95% CI lower bound > 0; held-run drop paired change 95% CI upper bound < 0; nominal success drop ≤ 0.10; giver-held success paired change mean ≥ −0.10; invariance ok. If admitted: register it, then autonomous Qwen3.8-27B and GPT-OSS-120B sessions on this target under the unchanged session protocol (their candidates are scored against this no-agent edit as the reference), and the sealed final test only for a locked edit. If not admitted: report and continue screening.

G4.1 confirmation result (validation seeds 300–349, the pre-registered rule above, same checkpoint sha256 770cae70…): ADMITTED. Receiver held 1 s at stage-2 entry (44 seeds with a stage-2 entry): success 0.45 → 0.95, paired gain +0.50 [0.34, 0.64]; giver drops (release without receiver contact) 26/44 → 4/44, paired change −0.50 [−0.64, −0.34] (22 drop → none, 0 the reverse), failures with a drop 23 → 1; matched shams 41/44 → 42/44 successes (drops 3 → 4); nominal 42/50 → 40/50 (drop 0.04 ≤ 0.10); giver held (untargeted) +0.05 [−0.09, 0.18]; invariance ok (`verdict_G41.json`). The ALOHA transfer_cube stage-2 receiver-lag target (C2 strengthen: the giver keeps its grasp until the receiver has contact) is registered in `configs/tasks.yml` (`g3_admitted`, hold 1 s). Scope of the claim so far: one fixed, no-agent, closed-form composed edit (16 tensors, forward passes and least squares only) repairs a learned event-dependence failure of a pretrained ACT policy on untouched scenes while preserving nominal behaviour; validation seeds 300–349 have now been seen by this edit, and the sealed final test is reserved for one locked edit. Next: autonomous Qwen3.8-27B then GPT-OSS-120B sessions on this target (protocol G4.1, unchanged session acceptance; the session closed loop uses the admitted 1 s hold), with this edit as the no-agent reference.

carry_pot executed-waiting calibration (dose v2, 3 replicates; success / executed partner waiting over the hold window at α = 0, 0.25, 0.5, 0.75, 1.0). Left held (19 scenes; reconstructed from the per-scene log lines after the run crashed in an edited point — `executed_wait` indexed past a run that ended before the hold onset, fixed and tested): 0.09 / 0.17, 0.11 / 0.33, 0.63 / 0.69, 0.75 / 0.88, 0.81 / 0.94; the single-tensor edit (encoder L3 `linear1`, strength 1.5, α = 0) 0.28 / 0.26 (discovery scenes, in-sample for the edit's selection). Right held (18 scenes): 0.15 / 0.13, 0.19 / 0.29, 0.31 / 0.49, 0.56 / 0.64, 0.89 / 0.76. carry_pot recovery therefore needs executed partner waiting ≈ 0.6–0.7 (left) and ≈ 0.65–0.75 (right), against 0.13–0.17 under a plain hold; remaining edited points (strengths 3.0, 4.5; composed scales 0.5, 0.75) are queued.

Agent session `aloha_qwen27_g41_v1` (Qwen3.8-27B, protocol G4.1, started 18:09; interim). The investigator re-derived the admitted target and its mechanism from its own probes (receiver held: sham 9/10 vs held 5/10, giver releases early; necessity replay one-arm 5/9 vs both 7/9; giver response to receiver lag largest at stage 2) and locked it. Round 1 (4 single-tensor edits: MEMIT, AlphaEdit, EMMET on encoder L1 `linear2`, EMMET on the action head) failed the offline target criterion only (gain +0.04 to +0.064, drift ≤ 0.052). Refinement round: EMMET L1 `linear2` at strength 2 / 3 and a composition with the action-head edit pass every offline criterion on 12 development-validation scenes: +0.110 [0.092, 0.127] d 0.016; +0.142 [0.122, 0.163] d 0.024; composed +0.164 [0.140, 0.188] d 0.026 (protected 0.97–0.98). Closed loop pending.

Agent session result: `aloha_qwen27_g41_v1` (Qwen3.8-27B, local, protocol G4.1, 7 candidates within budget) — ACCEPTED and passed the sealed final test. Locked edit E05: EMMET (closed-form, forward activations and least squares) on ONE tensor, `model.encoder.layers.1.linear2` (strength 2, k 3), chosen by the agent from its own localization (the target contrast is carried by the proprioceptive state tokens in the early encoder; image tokens are protected-heavy; 36–42% of the target energy lies outside the protected subspace). Offline (12 development-validation scenes): waiting gain +0.110 [0.092, 0.127], drift 0.016, protected 0.98. Closed loop (validation seeds 300–315, 1 s hold, replan executor, matched shams; edited checkpoint sha256 7d71baf6…, reload invariance ok, only that tensor differs): receiver-held success 0.36 → 0.79, paired +0.43 [0.14, 0.64]; giver held −0.04 (median paired); nominal 13/16 → 12/16; time ratio 1.01. Sealed final test (run once by the session protocol after acceptance; ALOHA final-test seeds 1000–1015, never opened before on this platform): receiver-held success 0.36 → 0.91, paired +0.55 [0.27, 0.82] (11 seeds with a stage-2 entry: 6 up, 0 down); giver held 0.45 → 0.82 (4 up, 0 down); matched shams 0.82 → 0.91; nominal 9/16 → 10/16; time ratio 1.00; invariance ok. This is the first complete pass of the pipeline with an agent: admitted target → the agent's own causal re-derivation and localization → a persistent single-tensor closed-form edit → reload equivalence → closed-loop improvement under the target perturbation → nominal preservation → untouched final scenes; no training, gradients or added modules. Limits: one task and policy (ACT, Gym-ALOHA), a 16-seed final test (11 target pairs), and the repaired behaviour is the C2 event dependence (giver keeps its grasp until receiver contact), not partner waiting. Compared with the no-agent reference (16 composed tensors, +0.50 on validation), the agent's edit touches one tensor with lower action drift (0.016 vs 0.039).

Mechanism check of the agent edit (pre-specified 2026-12-11 before running; diagnostic, decides nothing): `admit events --edited <E05 checkpoint>` on validation seeds 300–349 (the seeds of the no-agent G4.1 confirmation; the agent's closed loop used 300–315), receiver held 1 s: giver drops (release without receiver contact) original vs E05, to test whether the agent's single-tensor edit repairs the same C2 failure as the no-agent composed edit.
Result: the agent's single-tensor edit repairs the same C2 failure. Validation seeds 300–349 (44 with a stage-2 entry), receiver held 1 s: giver drops 25/44 → 4/44, paired −0.48 [−0.64, −0.32] (21 drop → none, 0 the reverse); held success 20/44 → 40/44; failures with a drop 23 → 2; matched shams 41 → 40 successes (drops 2 → 3). Same mechanism and effect size as the no-agent 16-tensor edit (26 → 4 drops, 20 → 42 successes on the same seeds) with one tensor.

carry_pot composed edit, closed-loop calibration (left held 2 s, 19 competent discovery scenes, 3 replicates, α = 0): composed scale 0.5 (offline gain +0.20, drift 0.073) → executed waiting 0.32 [0.17, 0.46], success 0.25 [0.07, 0.44]; scale 0.75 (+0.27, drift 0.109) → 0.45 [0.35, 0.55], success 0.33 [0.16, 0.53]; unedited 0.17 / 0.09. Offline waiting gain maps roughly one-to-one onto executed partner waiting, and success follows the physical dose-response curve (0.33 / 0.11 at α 0.25; 0.69 / 0.63 at α 0.5). Recovery needs executed waiting ≈ 0.6–0.7, i.e. an offline gain of ≈ +0.45–0.5, beyond what any edit reaches within drift 0.06 (best +0.20 at drift 0.073). carry_pot stage 2 is therefore reported as a target whose physically required response lies outside the achievable protected response space of these edit families (owner directive: report the limitation); the ALOHA C2 target is the one carried forward.

carry_pot single-tensor edited points, completed (same dose v2 run, left held 2 s, 18 competent discovery scenes, 3 replicates, α = 0; encoder L3 `linear1` protected-null edit; diagnostic, admits nothing). Strength 3.0 (offline held-out gain +0.21 [0.14, 0.27], drift 0.099, protected 0.92) → executed waiting 0.37 [0.25, 0.50], success 0.31 [0.11, 0.54]: on the physical dose-response curve. Strength 4.5 (+0.26 [0.17, 0.36], drift 0.165, protected 0.86) → executed waiting 0.75 [0.68, 0.82] but success 0.15 [0.04, 0.30], against 0.75 for the external intervention at similar executed waiting (α 0.75: 0.88 / 0.75). At high strength the edit therefore does make the partner wait as much as recovery requires, but the off-target action change (drift 2.7× the 0.06 limit) destroys the carry itself; the offline-gain → executed-waiting mapping also becomes strongly non-linear (+0.26 offline gives 0.75 executed). This confirms the limitation above from the other side: within drift 0.06 the waiting is too small, and the strength that yields enough waiting breaks the task. carry_pot stage 2 stays a reported limitation.

Agent session result: `aloha_gptoss_g41_v1` (GPT-OSS-120B, local llama.cpp, protocol G4.1, same admitted target, budgets and tools as the Qwen session) — NO accepted edit. The investigator re-derived the target (left held 2 s: sham 9/10 vs held 2/10; 52 counterfactual pairs, partner response 0.20 rad) but its one localization patch (state tokens at an encoder `linear2`) found no target share (−0.045), so it did not localize to the proprioceptive state tokens as Qwen did, and it edited broadly: 10 candidates (6 multi-tensor response allocations over 3–5 FFN tensors, 4 rank-one edits on decoder L0 `linear2`). Its two evaluations (12 development-validation scenes) both failed only the offline gain criterion: E04 (4-tensor allocation, strength 5) +0.060 [0.040, 0.079], drift 0.019; E06 (5-tensor allocation, strength 6) +0.044 [0.027, 0.061], drift 0.018 (the programmer chose E06 over E07, whose held-out score was higher). Refinement round 2 produced E09 (rank-one decoder L0 `linear2`, strength 9; held-out discovery gain +0.123 [0.077, 0.185], drift 0.034, protected 1.08), which would plausibly have passed the offline screen, but the evaluation budget was spent and the programmer's final selection was E10, the same direction at strength −6 (held-out gain −0.257, i.e. the opposite of the strengthen objective). E09 was not evaluated after the session and is not credited: the session's verdict stands as rejected. Agent comparison on the same G4.1 target: Qwen3.8-27B localized the target to the state tokens, edited one tensor and passed the sealed final test; GPT-OSS-120B spread edits across layers, made two selection errors (a dominated candidate and a sign error) and produced no accepted edit. One session per model, so this is an observation about these runs, not a model ranking.

Ablation controls of the agent edit E05 (pre-specified 2026-12-11 before running; diagnostic, decides nothing; `admit events --edited <E05> --ablate {negate,random}`; same validation seeds 300–349, receiver held 1 s, as the E05 mechanism check). (a) Sign control: −E05. Prediction if the edit acts through the identified direction: more giver drops and lower held success than the original (dose-response in the opposite direction). (b) Matched random control: same tensor, same singular values (rank, Frobenius norm), random orthonormal input and output singular vectors (seed 0). Prediction if the effect is direction-specific: drops and held success unchanged from the original (25/44 drops, 20/44 successes); if it also rescues, the effect is a generic perturbation of encoder L1 `linear2`, not the localized mechanism.
Result (both predictions met). Receiver held 1 s, validation seeds 300–349, original vs ablated edit in the same run: (a) −E05: giver drops 24/43 → 40/43, paired +0.37 [0.21, 0.53] (17 none → drop, 1 the reverse); held success 20/43 → 4/43; matched shams 40 → 41 successes, drops 2 → 2 — the reversed direction specifically worsens the C2 failure without touching unperturbed behaviour. (b) Spectrum-matched random edit of the same tensor: drops 26/45 → 30/45, paired +0.09 [0.02, 0.18] (0 none → drop reversed, 4 new drops); held success 21/45 → 16/45; shams 42 → 37 — no rescue, mild generic damage. Together with E05 (+E05: 25/44 → 4/44 drops) the edit gives a signed, direction-specific dose effect on the named event (−E05 / random / +E05: 40, 30, 4 drops), so the rescue is not a generic perturbation of encoder L1 `linear2`. Caveat found here: the unedited policy's counts differ slightly between runs on the same seeds (43–45 seeds reach stage 2; 24–26 drops; 20–21 held successes), so Gym-ALOHA rollouts are not bit-exact across processes; each comparison is paired within one run, and the run-to-run spread (≤ 2 drops) is far below the effects (+16, −21 drops).

Graded dose of E05 (pre-specified 2026-12-11 before running; diagnostic): `--ablate scale` at 0.5× and 1.5× E05, same seeds and hold. Prediction: giver drops decrease monotonically across −1×, 0.5×, 1×, 1.5× (40/43, between, 4/44, ≤ 4/44 or a rise if the larger edit starts to break the handover itself; matched shams reported to detect such damage).
Result: monotonic and saturating. Giver drops (receiver held 1 s, validation seeds with a stage-2 entry; each dose paired with its own unedited run): −1× 40/43, 0× 24–26 (per run), 0.5× 11/44 (paired −0.34 [−0.48, −0.20], 15 drop → none, 0 the reverse), 1× 4/44, 1.5× 4/43 (−0.47 [−0.60, −0.33], 20 → none, 0 reverse). Held success 4/43, 20–21, 35/44, 40/44, 40/43. Matched shams stay at 40–42 successes with 2–3 drops at every dose (1.5×: 41 → 40), so the larger edit does not yet damage unperturbed handovers. The single-tensor edit thus behaves as a graded, signed control of one named C2 event (giver keeps its grasp until receiver contact), with the effect saturating at the agent's chosen strength.

RoboTwin π0.5 lift_pot admission, behavioural stage (2026-12-11; replan executor, hold at the first both-gripper grasp step, 3 replicates, 20 competent discovery scenes per arm, RoboTwin seeds from 200000 that pass the upstream expert check; competence 50/50). Left held: matched sham 1.00, held 0.08 [0.03, 0.15], both-held oracle 1.00; failure gap 0.92 [0.85, 0.97], oracle recovery 0.92 [0.85, 0.97]. Right held: 1.00 / 0.20 [0.10, 0.32] / 1.00; gap 0.80 [0.68, 0.90], recovery 0.80. Competence, scenes, reproducible failure and physical oracle pass for both arms (G4 thresholds unchanged): when one arm is delayed at the grasp, π0.5 continues with the other and the lift fails; if the partner waits, it always succeeds — a partner-waiting (C3) target on a second policy family and benchmark. Action-level editability (G4) is pending pairs. Seed mapping for RoboTwin pairs (adapter decision, fixed before any pair was recorded; lab splits unchanged): only ~26% of RoboTwin seeds pass the upstream expert check (13 of 200000–200049), so 50 consecutive seeds per split would give ~13 scenes, fewer than the 16 held-out discovery scenes G4 uses. Lab seed lo + i of a split is therefore the i-th expert-eligible RoboTwin seed in the split's own range [199000 + 10·lo, +1000) (discovery from 200000 = the probe scenes; calibration 201000, validation 202000, final test 209000), which is RoboTwin's own evaluation convention; eligibility is decided by the scripted expert before any policy query and cached per seed.

lift_pot π0.5 action-level editability, selection run (G4, `admit compose`, left held, phase 2 both_grasped_before_lift; 36 calibration scenes, held-out discovery scenes 1–8 = lab seeds 100–108; 22 action-expert tensors: v_proj / o_proj / down_proj at layers 0, 3, 6, 9, 12, 15, 17 plus `action_out_proj`; forward passes and closed-form solves only; ~12 h on one GPU). Every single tensor's unit edit reaches the target on held-out keys but leaks heavily into the protected contrast (0.42–1.02) at 2–20× the tensor norm, i.e. no cheap single-site edit, as with ACT. The response-based composition cancels most of it: per-scene waiting gain at scale 0.5 / 0.75 / 1.0 / 1.25 / 1.5 × c*: +0.067 [0.057, 0.076], +0.099 [0.086, 0.110], +0.127 [0.115, 0.138], +0.160 [0.145, 0.173], +0.227 [0.196, 0.253]; drift 0.007 / 0.012 / 0.017 / 0.025 / 0.049; protected ratio 0.99 / 0.99 / 0.97 / 0.93 / 0.82 (baseline waiting 0.094; linear prediction at 1.0: +0.126, actual +0.127). Scales 1.0–1.5 pass the G4 action-level criteria on the selection scenes (required_gain 0.10 by default until a RoboTwin partial-waiting dose-response sets it). The fresh-scene replication (scenes 9–16 = the next eight eligible discovery scenes) re-scores the same fixed edit (`compose --reuse`, no refit; the calibration responses are deterministic).
Fresh-scene replication (same fixed edit, coefficients and cached unit edits reused, nothing refitted; discovery scenes 9–16 = lab seeds 109–116): scale 0.5 / 0.75 / 1.0 / 1.25 / 1.5: +0.059 [0.051, 0.066], +0.086 [0.073, 0.097], +0.113 [0.099, 0.126], +0.140 [0.125, 0.153], +0.215 [0.197, 0.235]; drift 0.007 / 0.012 / 0.017 / 0.025 / 0.044; protected 1.00 / 1.00 / 0.98 / 0.93 / 0.85. G4 verdict (`admit.action_level`, thresholds unchanged): scales 1.0, 1.25 and 1.5 pass on both the selection and the fresh scenes; with competence 50/50, 20 coordination scenes, failure gap 0.92 [0.85, 0.97] and oracle recovery 0.92, **robotwin_lift_pot / π0.5 / left lag at the both-grasped stage is G4-admitted** (`configs/tasks.yml`), the first π0.5 target. Open before any session or closed-loop claim: (i) required_gain is the default 0.10, because the physically required gain needs a RoboTwin partial-waiting dose-response (owner item: relate the external intervention to the policy waiting metric first); the edit's offline gain (+0.11–0.22 on a baseline waiting of 0.09) is far below the oracle's full wait, so closed-loop recovery is not implied; (ii) the edit must run in the served model (openpi PyTorch conversion, tensors mapped by name) with a reload-invariance check; (iii) the right-arm target (gap 0.80) has not been put through compose.

lift_pot π0.5 physical dose-response (pre-specified 2026-12-12 before running; calibrates required_gain, decides nothing else): `robotwin_hold --alphas 0 0.25 0.5 0.75 1.0`, left held 60 steps (2 s) at the both-grasp step, the partner executing (1 − α) of each planned increment, 3 replicates, the first 20 competent discovery scenes from RoboTwin seed 200000 (the coordination-probe scenes), served JAX model unchanged; per run success and executed partner waiting (1 − partner command displacement over the hold window / nominal). Rule (as for ALOHA): the required executed waiting is the smallest α whose scene-mean success CI lower bound exceeds the plain-hold (α = 0) success CI upper bound, read as executed waiting; required_gain = that minus the plain-hold executed waiting, mapped to the offline waiting metric through the edited-point calibration (closed loop of the composed edit, next item). If the composed edit's gain is below it, the admission stands as action-level editability only and the closed-loop claim is reported as not physically meaningful at the achievable response.

lift_pot π0.5 served edit and diagnostic closed-loop control (pre-specified 2026-12-12 before running; admits nothing). The composed edit at scale 1.0 (the smallest scale passing on both scene sets) was written into a copy of the served PyTorch conversion by tensor name (`robotwin_pi05 export`): 22 tensors changed and nothing else, each by its delta to 4.7e-7 (invariance ok; sha256 6321c213…). Closed loop (`robotwin_hold --no-oracle`), both checkpoints served by the unchanged openpi/XPolicyLab server, original = the unedited PyTorch conversion (so the pair differs only by the edit): the first 20 competent validation scenes (RoboTwin seeds from 202000, untouched by fitting, selection and scoring), nominal + left held 2 s at the both-grasp step + matched sham, 3 replicates. Reported: paired change in held success (scene means, 95% bootstrap CI), sham and nominal success change; the edit's executed waiting comes from the dose calibration. Expectation stated now: with an offline gain of +0.11 on a 0.09 baseline, a large closed-loop recovery is NOT expected unless the dose-response shows that small waiting suffices.
Correction (2026-12-12, before any dose result was used): the first dose run's executed-waiting metric compared the partner's displacement over the 60-step hold window in the held run with the nominal run over the same nominal steps, but a successful nominal lift_pot run ends ~20 steps after the grasp, so the reference window was truncated (plain hold read −0.83). Fixed to the common window m = min(60, steps both runs have after t0); the 4 scenes run with the old metric are kept as `dose_left_aborted_metric.jsonl` and the dose was restarted from scratch with the fixed metric (success values were unaffected).

Expansion plan (owner directive 2026-12-12: no timeline; run the full experimental scope, not one task per policy). Queued in GPU-compatible order: (a) a second Qwen3.8-27B G4.1 session on the admitted ALOHA target (`aloha_qwen27_g41_v2`, identical brief, budgets and seeds; session variability, requirement 11); (b) ALOHA transfer_cube giver (right) lag at stage 2 screened under G4 (pre-specified now: behavioural checks already pass — gap 0.38 [0.23, 0.58], oracle 0.38, 26 scenes — so `admit compose --arm right`, 36 calibration scenes, held-out 1–8 and fresh 9–16, verdict by `action_level`; its G3 rejection on tensor leakage stands as recorded and is not relabelled); (c) lift_pot π0.5 right-arm target (gap 0.80) compose; (d) RoboTwin π0.5 competence and coordination screening of further bimanual tasks (handover_block first); (e) a suppress-spurious-dependence target (transfer_gate right held: the left arm waits 0.22 although an open-loop right delay does not break the task); (f) methodology items 3–5 (replanning-rate probe, task-space and progress metrics). ACT on RoboTwin stays inadmissible: the only public RoboTwin ACT checkpoint found (Avakn) has no license (stop condition: licensing), so ACT coverage is Gym-ALOHA + DuoBench FR3.

Agent session replication: `aloha_qwen27_g41_v2` (Qwen3.8-27B, same G4.1 target, brief, budgets, seeds and tools as v1) — NO accepted edit. Investigation reproduced v1's findings: the same asymmetric necessity replay (one-arm-delayed 5/9 vs both-delayed 7/9) and the same localization to the proprioceptive state tokens of the early encoder; editing targeted the same tensor (encoder L1 `linear2`) as v1's accepted edit. Operators differed: protected contrast (k 8) and AlphaEdit (k 8) instead of v1's EMMET (k 3). Offline (12 development-validation scenes) every candidate failed the gain criterion only or gain and drift: E02 protected contrast (strength 1) +0.048, drift 0.031; E04 AlphaEdit +0.032, drift 0.086; E05 = E02 at strength 2 +0.061, drift 0.064; E01 allocation +0.008; E03 (encoder L0) +0.014. The two refinement rounds produced only one new candidate (E05) and re-selected E02 twice; 8 of the programmer's responses were truncated at the output limit (5 in round 1), which limited exploration. Session variability (requirement 11): with the same model, target and localization, one session of two found an accepted edit (v1: EMMET k 3 strength 2, +0.110 at drift 0.016) and one did not; operator choice and refinement breadth, not localization, separated them. Recorded as is; v1's acceptance and sealed test are unchanged.

Methodology items 3–5 on the accepted ACT edit (pre-specified 2026-12-12 before any run; diagnostics, admit nothing, select nothing, fit nothing; `python -m wsp.taskspace`). Edit: the locked E05 (`aloha_qwen27_g41_v1`, saved checkpoint, applied as its parameter differences), task `aloha_transfer_cube`, receiver (left) held 1 s at stage-2 entry, replan-on-release executor with matched shams, validation seeds (the E05 ablations used the same seeds; the final test is not reopened). Item 4 (task-space metrics, from the MuJoCo state at every step): per gripper, path length, mean speed and stationary fraction (< 0.02 m/s), inside and outside the hold and after release; gripper–gripper distance (minimum, at receiver contact) and relative rotation at contact; box lift height, peak speed, drops (lift then return to rest before success) and final displacement; stage times; receiver–box distance at release, release-to-contact and release-to-success times. Item 5 (rule fixed now, `taskspace.explained_by`; seeds 300–349, original vs edited paired per seed, nominal, held and matched sham): the gain is flagged as explained by *slowdown* if the median nominal time-to-success ratio (edited/original) exceeds 1.10; by a *stationary arm* if, in nominal runs, either arm's stationary fraction rises by more than 0.10 (paired mean) or its path length falls below 0.85× (median ratio), or if, in held runs, either arm's stationary fraction after release rises by more than 0.10; by *degraded progress* if the edited held runs' median release-to-success time exceeds 1.25× the original matched shams', or the nominal box-drop rate rises by more than 0.05. Item 3 (replanning-rate probe; seeds 300–329): executed-chunk length h ∈ {10, 25, 50, 100} steps (ACT chunk 100; the protocol uses 100), per h nominal, held, matched sham and both-held oracle, original and edited. Interpretation fixed now: the coordination failure is called replanning-latency-driven if the original's sham − held gap at h = 10 is less than half its gap at h = 100; the edit is called executor-robust if its paired held-success gain has CI > 0 at every h where the original's gap is ≥ 0.20; otherwise the E05 result is reported as specific to the protocol executor.

Amendment 1 to the item-5 rule (2026-12-12, after a 2-seed smoke on seeds 300–301 and before the full run; the pre-registered flag is still computed and reported). The pre-registered held-run check, stationary fraction after release for edited vs original held runs, compares unequal windows. A repaired C2 handover keeps the giver still with the cube until receiver contact, and its window ends at success. A failed original run is measured to the episode end. The smoke flagged exactly this: the giver's after-release stationary fraction was +0.83. Amended comparison: edited held vs the original matched sham (the unperturbed reference), on seeds where both succeed, so that both windows run from release to success. The flag is raised if either arm's stationary fraction is higher by more than 0.10 (paired mean). The verdict is reported under both rules.

RoboTwin π0.5 handover_block (pre-specified 2026-12-12 before any probe run). Competence passes: 24/50 = 0.48 (demo_clean, seeds 100000+ with the upstream expert check; G4 threshold 0.40). Coordination probe: same protocol and thresholds as lift_pot (`wsp.robotwin_hold`; 20 competent discovery scenes from RoboTwin seed 200000; each arm held 60 actions = 2 s; replan on release; matched sham; both-held oracle; 3 replicates). One addition: a hold-onset option, `--trigger any` = the first grasp of either arm. In a handover this is the giver's grasp, so holding the other arm there is the receiver-lag (C2 event) design that was admitted on ALOHA. `--trigger both` (both grippers closed, the handover moment; the lift_pot design) is run afterwards. Order: trigger `any` with left held, then right held, then trigger `both` for each arm. Admission requires the same reproducible-failure and oracle-recovery checks per arm and trigger. All four conditions are reported, whatever the outcome.

Protocol G4S: suppressing unnecessary dependence (versioned 2026-12-12 in `configs/acceptance.yml` before any G4S measurement; G4 thresholds kept, sign reversed). This addresses the owner objective "suppress spurious dependence", which G4 (strengthen only) did not cover. Allowed only in C1 phases. The admission checks are as follows.
- Competence.
- Dependence present: the signed scene waiting on discovery pairs is ≥ 0.10 with CI > 0.
- Physically unnecessary: open-loop replays with only the target arm delayed succeed at ≥ 0.80× the both-delayed control.
- Action-level suppression: the G4 allocation, negated, maximises (−g)·c under the same joint drift/protected constraint. The protected contrast includes the untargeted direction, which is exactly where the G1 E1 edit leaked. The waiting reduction must be ≥ max(0.05, 0.25 × baseline) with CI upper < 0, at drift ≤ 0.06 and protected ratio 0.80–1.25, on held-out scenes 1–8 and fresh scenes 9–16.

Closed-loop confirmation of an admitted fixed edit (validation n = 50, replan executor, matched shams): the paired median change in the partner's grasp-delay inheritance must be ≤ −25% of the original median, with CI upper < 0. This is a robust statistic, as recommended after the E1 sealed test, whose means were outlier-dominated. In addition, the untargeted median increase must be ≤ 0.10, and the held and nominal success drops must each be ≤ 0.10.

First G4S target (pre-specified): carry_pot ACT, phase 0 (approach_handles, C1), each lagging arm separately (left, then right). Holds and delays are 2 s from t = 0; 36 calibration scenes; held-out 1–8 then fresh 9–16. The earlier E1 (G1) verdicts stand as recorded: offline pass, closed-loop validation pass, sealed test −24% against the 25% criterion. G4S is a new protocol on the same physical target, not a re-score of E1.

RoboTwin π0.5 competence screen 2 (pre-specified 2026-12-12; G4 threshold 0.40; 50 episodes each; demo_clean; upstream evaluation protocol and seeds 100000+; frozen inference). It runs before the handover_block coordination probes so that coverage widens first. Tasks: handover_mic and hanging_mug (handovers, C2 event candidates); pick_dual_bottles and place_dual_shoes (simultaneous independent sub-tasks, C1 suppress candidates under G4S); dump_bin_bigbin (sequential bimanual). Each competent task then gets the G4 or G4S admission chain matching its phase categories. π0.5 on DuoBench FR3 stays out of scope because no task passes competence (0.24–0.32, recorded above); FR3 coverage is ACT.

Result, items 4–5 on E05 (2026-12-12; validation seeds 300–349; receiver held 1 s at stage-2 entry; replan executor and matched shams; original vs edited paired per seed; 95% bootstrap CIs over seeds). **The gain is not explained by slowdown, a stationary arm or degraded progress, under both the pre-registered rule and amendment 1.**
- Held condition (44 seeds). Success rises from 0.45 to 0.91 (+0.45 [0.30, 0.61]). Box drops fall from 0.50 to 0.05 (−0.45 [−0.61, −0.30]). Peak box speed falls from 1.46 to 1.00 m/s, so the cube is no longer flung. The giver's path falls by 0.12 m [−0.15, −0.08]. The receiver moves slightly faster (+0.006 m/s), and the gripper–gripper distance at contact is 2 cm shorter.
- Nominal (50 seeds). Time to success: ratio 1.00 (−0.03 s [−0.10, 0.03]). Path ratio 1.00 for each arm. Stationary fractions change by ±0.003. Success goes from 0.84 to 0.80 (−0.04 [−0.10, 0.00]); box drops go from 0 to 0.02.
- Matched shams. Success goes from 0.93 to 0.91. Every motion metric stays within ±0.03.
- Progress. Edited held successes take 1.94 s from release to contact, against 1.74 s in the original matched shams (ratio 1.12; the threshold is 1.25). Seeds where both original and edited held runs succeed (20) finish 0.16 s later [0.01, 0.29].
- Amendment 1 (39 seeds). After release, the edited held receiver is *less* stationary than the original sham (−0.19 [−0.24, −0.14]); the giver changes by −0.02.
- The +0.83 giver after-release flag from the 2-seed smoke was a small-sample artefact. Over 50 seeds the pre-registered comparison gives −0.06 for the receiver and +0.03 for the giver, so amendment 1 was not needed for the verdict; both are reported.

Mechanism in task space: the edit stops the giver from releasing and flinging the cube while the receiver lags. The receiver then catches up and completes the transfer at nominal pace. Nominal kinematics are unchanged.

G4S result, carry_pot ACT phase 0, left arm lagging (2026-12-12): **not admitted**.

| Check | Result |
|---|---|
| Competence | pass |
| Dependence present (discovery pairs) | fail: signed scene waiting −0.71 [−1.06, −0.38]; 1 of 8 scenes waits |
| Physically unnecessary (open-loop replays) | fail: left delayed 2 s from t = 0, partner on schedule, succeeds 0/8; both-delayed control 6/8 |
| Action-level editability | not run: the dependence gate stopped compose |

Closed-loop diagnostic (19 competent discovery scenes; replan executor and matched shams; 3 replicates): the partner does wait. Its executed waiting over the hold is 0.58 [0.51, 0.64], and its grasp-delay inheritance has mean 1.01 [0.66, 1.62] and median 0.64.

The two dependence measures therefore disagree in sign. The counterfactual-pair response at the 1 s query grid shows the partner's planned command moving *more* when the left arm's state lags. Executed behaviour over consecutive closed-loop queries shows the partner slowing. Both are reported; the pre-registered admission measure is the pair response.

Specification issue, recorded and not used to re-score: the pre-registered necessity replay delays the target arm for the rest of the episode. It therefore also desynchronises the physically coupled lift (phase 1, C3, 23/24 one-arm lift failures). It tests the coupled phase as well as the approach. The G1 physical specification (19/20) isolated the approach.

A phase-isolated replay would move the target arm late in the approach while the partner keeps to schedule there, then make the partner wait at the next phase onset. Such a replay, and a closed-loop dependence measure, can only enter as a versioned protocol (G4S.1). It would be fixed before being applied to new C1 targets; on carry_pot it would be reported as a post-hoc-versioned analysis. The right-arm direction runs under G4S unchanged: its pair response is −0.79 [−1.10, −0.47], with 0 of 8 scenes waiting.

Agent session replication 2: `aloha_qwen27_g41_v3` (Qwen3.8-27B; same G4.1 target, brief, budgets, seeds and tools as v1 and v2). **No accepted edit; 4 of 8 candidate edits were used.**

Localisation differed from v1 and v2. The state-token patch share at encoder L1 `linear2`, where v1's accepted edit sits, was measured at 0.009, so the session edited decoder L0 `linear2` and the action head instead.

| Candidate (offline, 12 development-validation scenes; baseline waiting −0.10) | Gain | Drift |
|---|---|---|
| E01 protected contrast, decoder L0 `linear2`, strength 1 | +0.054 | 0.117 |
| E02 MEMIT, action head | +0.109 | 0.067 |
| E03 AlphaEdit, decoder L0 `linear2`, strength 0.5 | +0.034 | 0.032 |
| E04 protected contrast, decoder L0 `linear2`, strength 0.5 | +0.031 | 0.059 |

E02 reached the gain but exceeded the 0.06 drift bound.

Process failure: after round 1 the programmer took the first-round cap (4 edits) for the whole budget ("The budget is exhausted (4 candidate edits)"). In both refinement rounds it returned `report_unsuitable` instead of new edits, and 5 of its completions hit the 8,192-token output limit.

Session variability so far on this admitted target:
- Qwen3.8-27B: 1 of 3 sessions accepted (v1: EMMET on encoder L1 `linear2`, +0.110 at drift 0.016).
- GPT-OSS-120B: 0 of 1.

The failures are of three kinds: a different localisation (v3), a different operator choice (v2), and the selection step (GPT-OSS: an unevaluated E09 at +0.123 / 0.034, while the final pick had the wrong sign). Budget misreading and output truncation limited refinement in v2 and v3. These are harness and brief issues, not limits of the edit space: a no-agent composed edit and v1's single-tensor edit both pass. Any change to the brief, the budget wording or the output limit will be versioned before a further session, and earlier sessions are not re-scored.

Harness v5 (versioned 2026-12-12 before Qwen v4; G4.1 thresholds, budgets, target, brief and seeds unchanged). Two changes:
- The programmer's round message now states the whole budget structure: the round number, the session total and the edits used so far, and that each later round allows 2 more edits after evaluator review. Qwen v3 read the round-1 cap as the total budget.
- The local llama.cpp output cap rises from 8,192 to 12,288 tokens, within the 32k context. Programmers were cut off 8 times in v2 and 5 times in v3.

Next session: `aloha_qwen27_g41_v4`, same model and target. It is recorded under harness v5 as its own session-variability entry. v1–v3 stand as recorded.

Result, item 3: the replanning-rate probe on E05 (2026-12-12). Setup: validation seeds 300–329; receiver held 1 s at stage-2 entry; replan-on-release; matched shams; both-held oracle; original vs edited paired per seed. Each row is the executed-chunk length h.

| h (steps) | Scenes reaching stage 2 | Original nominal / sham / held / oracle | Gap, sham − held | Oracle recovery | E05 held gain | E05 sham change |
|---|---|---|---|---|---|---|
| 10 | 3 of 30 | 0 / 0 / 0 / 0 (ACT is not competent when re-queried every 10 steps) | — | — | — | — |
| 25 | 27 | 0.67 / 0.67 / 0.52 / 0.52 | 0.15 [0.00, 0.30] | 0.00 | +0.07 [0.00, 0.19] | −0.07 |
| 50 | 27 | 0.85 / 0.89 / 0.59 / 0.81 | 0.30 [0.11, 0.48] | 0.22 | +0.30 [0.11, 0.48]; held reaches 0.89 = sham | +0.04 |
| 100 (protocol) | 27 | 0.96 / 0.96 / 0.41 / 0.93 | 0.56 [0.37, 0.74] | 0.52 | +0.48 [0.30, 0.67] | −0.04 |

Pre-registered readings:
- The latency rule compares the h = 10 gap with half the h = 100 gap. Literally it triggers: 0 < 0.28. But at h = 10 the policy itself fails (no scene completes), so that comparison carries no information about coordination.
- Over the competent range the failure grows with open-loop chunk length: 0.15 at h = 25, 0.30 at h = 50, 0.56 at h = 100. At h = 25 the gap is small and the oracle does not recover it. Reaction latency (chunking) is therefore a substantial component of the receiver-lag failure.
- The edit is executor-robust: its held gain has CI > 0 at every h where the original gap is ≥ 0.20 (50 and 100). At both it restores held success to the matched-sham level, and shams change by at most ±0.04.

Taxonomy reading: the C2 failure is partly latency-mediated. The persistent edit gives the open-loop chunk the event dependence that faster re-planning would otherwise supply, without changing the executor.

G4S result, carry_pot ACT phase 0, right arm lagging: **not admitted**, the same pattern as the left arm.
- Pair response: −0.79 [−1.10, −0.47]; 0 of 8 scenes wait.
- Full-delay open-loop replay: 0/8 with the target arm delayed, against 6/8 for the both-delayed control.
- Closed-loop diagnostic: partner executed waiting 0.37 [0.34, 0.40]; inheritance mean 0.63, median 0.53 (19 scenes).

Phase-isolated replay diagnostic (`admit isolation`, as in the G1 physical specification): the partner grasps on schedule, then waits before the coupled lift. With the left arm delayed, 17/19 succeed against 19/19 both-delayed (ratio 0.89). With the right arm delayed, 14/19 succeed against 18/19 (ratio 0.78, just under the 0.80 that G4S uses for its own replay). Under phase isolation the approach-phase waiting is physically unnecessary, consistent with the G1 specification. The measured C1 dependence is therefore real in closed loop and physically unnecessary. What blocks G4S is the wrong-sign counterfactual-pair response, which the pair-based editability machinery relies on. A G4S.1 with a closed-loop dependence measure and the phase-isolated replay would need an action-level editability measure that tracks closed-loop waiting. This is the main open methodological gap for the suppress objective.

G4 screen result, ALOHA transfer_cube giver (right arm) lag at stage 2 (expansion item b; G4 thresholds; verdict `right_stage2_1s/verdict_g4.json`). **Not admitted.** Competence, scenes, reproducible failure and the physical oracle pass. Action-level editability fails: 36 calibration scenes, 22 tensors, predicted composed gain 0.173.

| Strength | Held-out 1–8 (baseline waiting 0.42): gain / drift / protected | Fresh 9–16 (baseline 0.27): gain / drift / protected |
|---|---|---|
| 0.5 | +0.084 / 0.038 / 0.99 | +0.128 / 0.051 / 1.19 |
| 0.75 | +0.127 / 0.059 / 0.98 | +0.203 / 0.080 / 1.23 |
| 1.0 | +0.167 / 0.082 / 0.97 | +0.277 / 0.114 / 1.27 |

At 0.5 the selection gain is below 0.10. At 0.75 and above, drift on the fresh scenes exceeds 0.06, and so does the protected ratio from 1.0. The fresh scenes respond more strongly in both gain and drift, so no single strength passes on both scene sets. The earlier G3 rejection (tensor leakage) stands. This direction is recorded as behaviourally admissible but not editable within G4's preservation bounds by response-based composition.

Harness v5 applies to the GPT-OSS backend as well: the same 12,288-token output cap and the same round message. This was declared before `aloha_gptoss_g41_v2`, which runs concurrently with Qwen v4. It uses a separate local llama.cpp server (port 8094, experts in host RAM) and its own lab directory, with identical target, brief, budgets and seeds.

Agent session replication 3: `aloha_gptoss_g41_v2` (GPT-OSS-120B, local; harness v5; G4.1 target, brief, budgets and seeds unchanged). **No accepted edit.** Harness v5 fixed budget use: all 8 candidate edits plus 2 compositions were registered, against 4 in Qwen v3.

The programmer localised to encoder L0/L2 `linear2` and decoder L0, mostly with response allocation.

| Candidates (discovery, held-out) | Waiting change | Drift |
|---|---|---|
| Response allocations (7, including a composition) | −0.004 to −0.030 (wrong sign) | ≤ 0.006 |
| E03 rank-one, encoder L0 `linear2` | +0.051 | 0.008 |
| E10 rank-one, decoder L0 `linear2`, strength 5 | +0.085 | 0.019 |

The evaluator scored only E04 (−0.014), twice. E10 and E03 were never evaluated.

Harness defect found: once the candidate budget was spent, the orchestrator ended the session before the final evaluator round, so the last round's candidates (here E10) were never reviewed. E10 would still have missed the +0.10 gain. Harness v6 (versioned now, for sessions started after it; Qwen v4 runs under v5): the budget check applies only before programming rounds, so the final evaluator round always runs.

Session record on the admitted ALOHA target:
- Qwen3.8-27B: 1 of 3 sessions accepted (v4 running);
- GPT-OSS-120B: 0 of 2 (v1 under harness v4, v2 under v5).

Agent session replication 4: `aloha_qwen27_g41_v4` (Qwen3.8-27B; harness v5; G4.1 target, brief, budgets and seeds unchanged). **No accepted edit.** The full budget was used (8 edits plus 2 compositions) and 5 completions were still truncated. Localisation: decoder L0 `linear2` and encoder L2/L3 `linear2`, not v1's encoder L1 `linear2`.

| Candidate | Gain | Drift | Status |
|---|---|---|---|
| E01 protected contrast | +0.055 | 0.118 | evaluated, fails |
| E02 response allocation | +0.031 | 0.006 | evaluated, fails |
| E03 response allocation | +0.073 | 0.026 | evaluated, fails |
| E04 response allocation | +0.068 | 0.010 | evaluated, fails |
| E05 protected contrast | +0.032 | 0.060 | evaluated, fails |
| E06 protected contrast | +0.055 | 0.071 | evaluated, fails |
| E07 composition | +0.044 | 0.060 | evaluated, fails |
| E08 AlphaEdit, decoder L0 | +0.077 | 0.064 | discovery only, last round |
| E09 composition | +0.068 | 0.090 | discovery only, last round |
| E10 AlphaEdit, encoder L3 | +0.047 | 0.068 | discovery only, last round |

The last-round candidates were not reviewed because of the harness defect fixed in v6; none of them would pass. The programmer's own conclusion was that "the response_allocation family cannot add target gain".

Session record on the admitted ALOHA target:
- Qwen3.8-27B: 1 of 4 sessions accepted.
- GPT-OSS-120B: 0 of 2.

The only accepting session localised to encoder L1 `linear2` (state tokens) and used EMMET. The others localised elsewhere and reached at most +0.077 within the drift bound. The deciding factor is the localisation found during the session, not the operator set. Next: `aloha_qwen27_g41_v5` under harness v6, same everything else.

lift_pot π0.5 dose-response result. Setup: left arm held 2 s at the both-grasp step; 20 competent discovery scenes; 3 replicates; 5 further scenes were skipped for infrastructural hangs, independent of outcome. Scene means with 95% CI:

| Partner waiting α | Success | Executed waiting |
|---|---|---|
| 0 (plain hold) | 0.22 [0.12, 0.33] | 0.22 [0.14, 0.30] |
| 0.25 | 0.25 [0.12, 0.42] | 0.43 [0.36, 0.48] |
| 0.5 | 0.82 [0.65, 0.95] | 0.64 [0.60, 0.68] |
| 0.75 | 0.97 [0.90, 1.00] | 0.82 [0.79, 0.84] |
| 1.0 (oracle) | 0.95 [0.85, 1.00] | 1.00 |

Recovery is a threshold: success stays at plain-hold level up to executed waiting 0.43 and jumps between 0.43 and 0.64.

Pre-registered rule: α = 0.5 is the smallest level whose success lower bound (0.65) exceeds the plain-hold upper bound (0.33). The required executed waiting is therefore 0.64, a **required executed-waiting gain of +0.41** over the plain hold. The conversion to the offline metric uses the edit's executed waiting in the closed-loop control (computed from the cached held-run commands), which is now running.

The admitted composed edit's offline gain is +0.113 on a 0.094 baseline. On ALOHA, offline gains of this size gave executed gains far below +0.4. Unless the control shows otherwise, the lift_pot admission stands as action-level editability, and the closed-loop claim would be reported as not physically meaningful at the achievable response, as pre-registered.

Agent session replication 5: `aloha_qwen27_g41_v5` (Qwen3.8-27B; harness v6; everything else unchanged). **No accepted edit.**
- 4 candidates: three response allocations over encoder L2/L3 and decoder L0, at +0.032, +0.041 and +0.049 with drift ≤ 0.007; and a decoder L0 protected contrast at +0.057, drift 0.118.
- The refinement rounds registered nothing new.
- The investigator localised the effect to the image ("top") token group.

Session record on the admitted ALOHA target:

| Model | Accepted |
|---|---|
| Qwen3.8-27B | 1 of 5 |
| GPT-OSS-120B | 0 of 2 |

Each session's own localisation decides the outcome. Four different localisations appeared: state tokens at encoder L1 (v1, accepted), encoder L2/L3, decoder L0 and image tokens. Only the first gives a single-tensor edit that passes. This characterises session variability (requirement 11). Further identical sessions would add little, so none are queued. A change to how sessions localise, for example giving the investigator the patch-share probe across all layers by default, would be a protocol change requiring the owner's view.

lift_pot π0.5 closed-loop control result (pre-specified diagnostic, admits nothing). Setup: composed edit at scale 1.0 vs the unedited PyTorch conversion, both served unchanged; validation scenes from RoboTwin seed 202000; left arm held 2 s at the both-grasp step; matched sham; 3 replicates. Each policy's competent scenes come from its own nominal run, and 15 scenes are competent under both.

| Measure | Original | Edited | Paired change |
|---|---|---|---|
| Held success | 0.15 [0.05, 0.28] (20 scenes) | 0.35 [0.23, 0.47] (20 scenes) | +0.22 [0.07, 0.36] (15 common) |
| Matched sham success | 0.98 | 0.88 | −0.09 [−0.16, −0.02] |
| Partner executed waiting over the hold | 0.28 | 0.24 | −0.01 [−0.17, 0.15] |

- **Nominal.** On the original's 20 competent scenes the edited policy succeeds nominally on 15: 5 lost, 0 gained, a nominal drop of −0.25. It needed 26 eligible seeds to collect 20 competent scenes. Its successful nominal episodes are 9% longer (median ratio 1.09), and the grasp trigger comes a median 4 steps later.

**Verdict.** The held-success gain is real but comes with a nominal success drop of 0.25 (limit 0.10), a sham drop, and a general slowdown. Executed waiting during the hold is unchanged, so the gain is not produced by the waiting the dose calibration requires (+0.41). The lift_pot target therefore stays at action-level editability. Its closed-loop claim is **not supported: it fails nominal preservation**.

Methodological finding: an offline drift of 0.017 on normal outputs (within 0.06) did not predict closed-loop nominal preservation for π0.5. The flow-matching action expert executes 50-step chunks, so small per-query output changes compound over a lift. A closed-loop nominal check is therefore indispensable for π0.5 edits, as the G4 acceptance already requires. Offline drift alone is not a sufficient proxy on this policy family. No smaller-scale variant is run as a re-roll. A strength sweep in closed loop (scales 0.25 and 0.5) would be a diagnostic of the gain/preservation trade-off, fixed before running if pursued.

lift_pot π0.5 closed-loop strength sweep (pre-specified 2026-12-13 before running; diagnostic, admits nothing, no selection, nothing re-scored). It asks how closed-loop held gain trades against nominal preservation along the fixed composed edit. The same coefficients are exported at scales 0.25 and 0.5 (`robotwin_pi05 export`, invariance-checked) and run under the control protocol (validation scenes from RoboTwin seed 202000, left arm held 2 s, matched sham, 3 replicates). The scale-1.0 points and the unedited original are reused from the control run.

Reported per scale:
- paired held-success change;
- sham change;
- nominal success on the original's 20 competent scenes;
- nominal duration ratio;
- executed waiting.

The scale-1.0 result stands as recorded whatever the sweep shows.

### Localisation protocol, harness v7 (owner-approved 2026-12-13; pre-registered before any v7 run)

The owner approved one protocol change: give agents a generic per-layer patch-share probe by default, without privileging any location. Harness v7 (`src/wsp/localize.py`, `orchestrate.role_tools`) adds a `localize` tool. The tool patches every candidate location of the policy:
- every encoder, decoder and action-head site;
- every compatible tensor's module;
- each encoder token group.

For each location it reports the share of the target contrast and of the protected contrast, sorted by selectivity (target share − protected share). Residual-path layer outputs with all tokens patched are flagged as trivial. Once a target is locked, the per-tensor editability headroom is appended. Nothing about E05's location (encoder L1, state tokens) is encoded anywhere. The probe uses discovery pairs only and does not draw on the probe budget, because it is replay without rollouts.

Arms (`wsp g1 --localization`), all under protocol G4.1 on the same task and with the same budgets:

| Arm | Investigator / programmer tools | Programmer context |
|---|---|---|
| `patch` (v6, reference) | per-site `patch` | as v6 |
| `map` (v7 default) | `patch` + `localize` | map of the locked target, given by default |
| `nopatch` (comparison) | no `patch`, no `localize` | as v6 |

A deterministic arm with no agent (`python -m wsp.localize grid`) also runs on the same task:
- It locks the same target as the deterministic declaration: aloha_transfer_cube, phase 2, C2, strengthen, left arm.
- It fits every compatible tensor × operator {emmet, alphaedit, memit, protected_contrast, rank_one} × strength {0.5, 1, 2} × k {3, 8} on calibration pairs and scores each fit on held-out discovery pairs. Validation is never used for this.
- **Analysis (fixed now).** For each tensor × operator cell, take the best constrained discovery gain (drift ≤ 0.06, protected ratio 0.80–1.25; otherwise 0). Then report:
  - the two-way variance shares (eta²) of location, operator and their interaction;
  - screen-pass counts per tensor and per operator (screen = drift ≤ 0.06, protected ratio 0.80–1.25, gain ≥ 0.10 with CI > 0).
- **Interpretation.** "Causal localisation matters more than operator selection" is supported if eta²(location) > eta²(operator) and the passes concentrate in fewer tensors than operators. Otherwise it is not supported, and the result is reported either way. Multi-layer editing is not presumed to be a contribution.
- **Deterministic localisation** (`localize.pick`, rule fixed now). Take the map's top tensor by best non-trivial selectivity, with ties broken by editability headroom. Among its grid fits, take the screen-passing fit with the largest discovery gain. That single selection is then evaluated once under the standard G4.1 evaluator on development validation.

**Session plan.** Three Qwen3.8-27B sessions per agent arm (map, nopatch). The existing v1–v5 sessions serve as the patch reference, so no new patch sessions are needed. If the GPU budget allows, one GPT-OSS-120B session per arm is added. Per arm we report:
- the acceptance count;
- the localisations chosen;
- the best discovery gain.

With n = 3 the comparison is descriptive and makes no significance claim. Only one LLM server runs at a time, and never alongside RoboTwin π0.5 (GPU budget rule).

### G4S.1: closed-loop suppression objective (owner-approved 2026-12-13; pre-registered before any G4S.1 measurement)

**Motivation.** Under G4S on carry_pot phase 0, offline counterfactual-pair waiting (−0.71 left / −0.79 right) disagreed with the full-delay necessity replay and with closed-loop dependence. The owner judged this a fundamental methodological issue. G4S verdicts stand and are not relabelled.

**Measure.** `src/wsp/g4s1.py`; protocol `G4S.1` in `configs/acceptance.yml`.
- **Phase-isolated branches.** The ORIGINAL nominal run's executed commands are replayed open loop up to the phase onset t0, so every policy under test starts the phase from the same state and an edit cannot act earlier. The policy under test then takes over with a fresh query, in two branches over 2 × hold steps:
  - target arm held for 2 s (replan on release);
  - matched reference with no hold and the same query schedule.
- **Behavioural dependence** = 1 − ⟨ΔP_held, ΔP_ref⟩/|ΔP_ref|², where ΔP is the partner gripper's task-space displacement over the hold window. It is the share of phase-specific progress the partner gives up. Scenes where the reference partner moves < 1 cm are skipped.
- **Secondary measures:** joint-space executed waiting; next-event delay inheritance; branch-vs-nominal TCP deviation at t0 (replay fidelity).
- **Weight-direction responses.** The unit edits of the G4S `compose` run (cached per tensor) are reused. For each unit edit, a forward central finite difference of the surrogate at ε = 0.5 is taken, paired per scene, on 20 calibration seeds. The coefficients are c = −Q⁻¹b/√(b'Q⁻¹b), with compose's unchanged preservation constraint Q (offline drift ≤ 0.06, protected tolerance 0.2). This is a bounded closed-form fit of interpretable coefficients: no gradient, no training.

**Surrogate validation** (`g4s1 validate`; must pass for that task and arm before any admission use).
- **Seeds:** 20 discovery seeds.
- **Fixed conditions:**
  - original;
  - the existing G4S composed edit at scales 0.5 / 1 / 1.5 (fitted offline, so independent of the surrogate);
  - its negation;
  - a random-direction control with the same singular values.
- **Scoring:** each condition by the surrogate, by the full closed loop (`admit._closed_dependence`: full episodes of the policy under test, held vs matched sham, executed waiting and inheritance), and by offline scene waiting (reported for contrast).
- **Criterion:** Spearman ρ(surrogate dependence, closed-loop executed waiting) ≥ 0.8 across the conditions, AND every paired change against the original whose closed-loop 95% CI excludes 0 has the same sign under the surrogate.
- **If validation fails,** the surrogate admits nothing on that task, and this is reported as a result about surrogate fidelity.

**Admission** (`g4s1 verdict`).
- competence;
- behavioural dependence present: baseline mean ≥ 0.10 with CI > 0 over ≥ min_scenes;
- physically unnecessary under the phase-isolated replay: `admit isolation` ratio ≥ 0.80 over ≥ min_scenes. This replaces the full-delay replay, which desynchronises the coupled lift;
- surrogate validated;
- behavioural editability: the fixed edit reduces held-out surrogate dependence. Paired mean ≤ −max(0.05, 0.25 × baseline) with CI upper bound < 0, offline drift ≤ 0.06 and protected ratio 0.80–1.25. This must hold on discovery seeds 100–119 (strength selection) AND fresh seeds 120–139 (same strength).

Closed-loop confirmation, weight budget, held-out evaluation and reload invariance are unchanged from G4S (validation n = 50).

**Run order.** carry_pot ACT phase 0, left then right:
1. validate;
2. responses;
3. score on the selection seeds;
4. score on the fresh seeds;
5. isolation and competence (already measured under G4S; reused as is);
6. verdict.

Correction found while factoring compose's linear-response code (`admit._linear`): commit ec707a8 (2026-12-12) had pasted compose's `--reuse` block into `feasibility()`, so `admit feasibility` raised NameError from that date. No reported G4/G4S result used `feasibility` after that commit (all went through `compose`). The block was removed.

**G4S.1 amendment 1** (2026-12-13, before any G4S.1 validation run): the pre-registration referred to "the existing G4S composed edit". None exists for carry_pot phase 0. The G4S dependence gate failed there (offline scene waiting −0.71 left / −0.79 right), so `compose` never ran. The validation conditions are therefore built from a G4S `compose` run made now with the G4S settings unchanged (phase 0, 36 calibration scenes, allocation negated). It serves only as a fixed external edit family: its offline-chosen direction is independent of the surrogate, and the run admits nothing. Its unit edits are also the directions whose behavioural responses `g4s1 responses` measures.

Smoke check (3 discovery seeds, original policy, left held 2 s):
- branch replay fidelity: TCP deviation at t0 = 0.000 m;
- task-space dependence 0.10 [−0.05, 0.22];
- joint-space executed waiting 0.62 [0.40, 0.75];
- no partner event inside the 4 s window, so inheritance is undefined at phase 0.

The two behavioural measures already disagree in size. The pre-registered validation (task-space dependence against closed-loop executed waiting) decides which one, if either, tracks the closed loop.

**Harness v7, session map-1** (Qwen3.8-27B, `--localization map`, 2026-12-13, 03:14–06:02): **accepted E09**.

The agents locked the same admitted target unprompted: transfer_cube, phase 2, C2, strengthen, left. The investigator called `localize` once. The programmer then received the map and explored encoder L0–L2 and the action head. It moved from two single-tensor AlphaEdit edits (E01, E02) to response-based allocations over the top-ranked locations.

| Edit | Tensors | Offline gain | Drift | Closed loop (validation) |
|---|---|---|---|---|
| E04 | enc L0, L1 linear2; action head; dec L0 linear2 | 0.091 | 0.032 | not run (target criterion) |
| E05 | + enc L2, L3 | 0.157 | 0.063 | not run (drift) |
| E06 | as E04, strength 2 | 0.130 | 0.052 | **rejected**: +0.04 [−0.17, 0.25], nominal 27 → 19 |
| E07 | as E04, strength 2.5, tighter norm | 0.095 | 0.016 | not run (target criterion) |
| **E09** | as E04, strength 2.5, protect weight 0.5, max norm 0.4 | 0.119 | 0.025 | **accepted**: +0.36 [0.07, 0.64], nominal 13 → 12, time ratio 1.02 |

**Sealed final test (E09):** held success +0.29 [0.04, 0.54] over 24 pairs; nominal 19 → 19; time ratio 1.01; untargeted −0.02. Reload invariance passed. Exactly four tensors changed: encoder L0 and L1 linear2, decoder L0 linear2, and the action head.

**Observations:**
- **Offline drift near the limit did not predict closed-loop preservation.** E06 had drift 0.052 and lost 8 nominal successes, as with lift_pot on π0.5. Both accepted ALOHA edits (E05 and E09) had drift ≤ 0.025.
- **Multi-layer vs single-layer.** E09 is a multi-layer allocation, whereas the v1 acceptance (E05) was a single tensor. Whether the location or the operator decides is left to the deterministic grid; multi-layer editing is not presumed to be the contribution.
- **Diagnostics.** E09 gets the same diagnostics as E05: drop events, negate and random ablations, dose, and task-space metrics.
- **Running tally.** v7 map arm: 1 of 1 sessions so far. Patch reference: 1 of 7.

**lift_pot π0.5 strength-sweep result** (diagnostic; the scale-1.0 verdict "not supported: fails nominal preservation" stands). Each scale is paired with the original's held runs over the scenes competent under both; nominal success is measured on the original's competent scenes that were observed.

| Scale | Scenes | Held success change | Sham change | Executed-waiting change | Nominal kept | Steps ratio |
|---|---|---|---|---|---|---|
| 0.25 | 16 | +0.04 [−0.08, 0.19] | 0.00 | −0.01 [−0.06, 0.04] | 16/16 | 1.01 |
| 0.5 | 18 | +0.06 [−0.09, 0.20] | 0.00 [−0.06, 0.06] | +0.07 [0.01, 0.13] | 18/19 | 1.03 |
| 1.0 | 15 | +0.22 [0.04, 0.36] | −0.09 [−0.18, −0.02] | −0.01 [−0.18, 0.14] | 15/20 | 1.09 |

- **Trade-off.** Held gain and nominal loss appear together, only at scale 1.0. Below that the edit preserves nominal behaviour but does not change held success.
- **Waiting.** Executed waiting rises slightly only at 0.5, an order of magnitude below the +0.41 the dose calibration requires. At no scale does this composed edit produce the coordination change that would explain a held-success gain.
- **Infrastructure exclusions.** Seeds 202043 (×0.25) and 202020 (×0.5) were excluded after CUDA-graph capture failures (`docs/04_INFRASTRUCTURE.md`).

**E09 diagnostics** (validation, n = 50, G3 events; same protocol as E05):

| Condition | Held drops, original → edited | Held success | Sham success | Paired drop change |
|---|---|---|---|---|
| E09 | 26 → 11 of 45 | 21 → 35 | 42 → 40 | −0.33 [−0.49, −0.18] |
| E09 negated | 25 → 41 of 44 | 21 → 5 | 41 → 40 | +0.36 [0.20, 0.52] |
| E05, for reference | 25 → 4 of 44 | 20 → 40 | 41 → 40 | −0.48 [−0.64, −0.32] |

E09 repairs the same failure mechanism as E05: the giver releases the cube before the held receiver grasps it. Negating it reverses the effect. Its effect is smaller than E05's.

E09 ablations and dose (validation, n = 50):

| Condition | Held drops, original → edited | Held success | Sham success | Paired drop change |
|---|---|---|---|---|
| random direction, same spectrum (seed 0) | 25 → 18 of 44 | 20 → 25 | 41 → 40 | −0.16 [−0.30, −0.05] |
| scale 0.5 | 25 → 13 of 44 | 20 → 32 | 41 → 42 | −0.27 [−0.43, −0.14] |
| scale 1.0 (E09) | 26 → 11 of 45 | 21 → 35 | 42 → 40 | −0.33 [−0.49, −0.18] |
| scale 1.5 | 26 → 13 of 45 | 21 → 32 | 42 → 36 | −0.29 [−0.47, −0.13] |

**Caveat on E09's specificity.** Unlike E05's (+0.09, no repair), E09's random-direction control also reduces drops. Part of E09's effect may therefore be a non-specific consequence of perturbing these four tensors (the action head included) rather than the targeted direction. The dose plateaus above 0.5, and at 1.5 the sham success drops (42 → 36).

A single random draw cannot bound the null. Three more draws (seeds 1–3) for E09 and for E05 are queued; these are a diagnostic and do not change E09's session acceptance or its sealed result. The E05/E09 comparison is reported as found: in this pair, the single-tensor edit is the more specific one.

**E09 task-space metrics** (item 5, validation 300–349, n = 50; pre-registered rule). These use the same item-5 analysis as E05.
- **Held success:** 0.47 → 0.78 (+0.31 [0.16, 0.47]).
- **Box drops:** 0.49 → 0.18; peak box speed 1.44 → 1.05 m/s (a gentler handover).
- **Release to success:** +0.37 s [0.10, 0.72].
- **Nominal:** success 0.84 → 0.80 (−0.04 [−0.12, 0.04]); nominal time ratio 1.01.

The gain is not explained by slowdown, a stationary arm or degraded progress, under either rule. That makes it smaller than E05's (+0.45) on the same seeds.

**Random draw seed 1:** drops 24 → 18, paired −0.15 [−0.33, 0.03]. That is consistent with seed 0 (−0.16), so the non-specific share of E09's drop reduction is estimated at about half. Seeds 2–3 are still running.

**Random-direction null spread** (same-spectrum random edits, validation n = 50; paired change in held-run box drops):

| Edit | seed 0 | seed 1 | seed 2 | seed 3 | Random mean | The edit itself |
|---|---|---|---|---|---|---|
| E05 (1 tensor) | +0.09 | +0.02 | +0.02 | +0.02 | +0.04 | −0.48 [−0.64, −0.32] |
| E09 (4 tensors) | −0.16 | −0.15 | 0.00 | −0.05 | −0.09 | −0.33 [−0.49, −0.18] |

- **Both edits are direction-specific.** Each lies far outside its random spread.
- **E05:** random perturbations of its tensor never repair the failure.
- **E09:** random perturbations of its four tensors (action head included) sometimes reduce drops, by about a quarter of E09's effect on average.
- **Overall:** the single-tensor E05 is both larger and cleaner. This favours precise localisation over spreading an edit across layers, and it is input to the location-vs-operator analysis, not a conclusion from it.

**G4S.1 surrogate validation, carry_pot left phase 0** (13 competent discovery scenes; hold 2 s). **Not validated.**

| Condition | Surrogate dependence (primary) | Surrogate joint waiting (secondary) | Closed-loop executed waiting | Closed-loop scenes |
|---|---|---|---|---|
| original | 0.109 | 0.566 | 0.579 | 14 |
| composed ×0.5 | 0.137 | 0.611 | 0.592 | 12 |
| composed ×1.0 | 0.179 | 0.591 | 0.544 | 10 |
| composed ×1.5 | 0.207 | 0.444 | −0.025 | 3 |
| negated ×1.0 | 0.054 | 0.305 | 0.286 | 5 |
| random ×1.0 | 0.064 | 0.250 | — | 0 |

- **Spearman ρ** (primary vs closed loop) = −0.3, below the 0.8 threshold.
- **Decisive sign checks:**
  - negated: agrees;
  - ×1.5: disagrees (closed loop −0.61 over 2 scenes, surrogate +0.10).
- **Verdict.** The surrogate is not used for admission on this task and arm.
- **Lost competence under the edits.** Larger edits make the policy fail nominally: closed-loop competent scenes fall from 14 to 3, and to 0 for the random edit. The phase-isolated branch starts from the original's state and cannot see that.

**G4S.1 amendment 2** (pre-registered 2026-12-13, after the result above and before any further G4S.1 run): candidate surrogate **G4S.1b**.

The secondary measure follows the closed loop closely: branch joint-space executed waiting, the same metric as the closed-loop criterion but measured from the phase-isolated branch (0.57/0.58, 0.61/0.59, 0.59/0.54, 0.31/0.29). Rescored post hoc on the data above, it gives ρ = 0.8 over 5 conditions. Because that number was obtained after seeing the data, it is exploratory and validates nothing.

G4S.1b is validated only if it passes on **both** independent data sets below:
1. carry_pot **right** arm (its own compose; the run already queued in the lane, rescored with `g4s1 rescore --measure executed_wait --min-n 8 --min-conditions 4`);
2. carry_pot **left** arm on **fresh** discovery seeds 120–139 (`g4s1 validate --measure executed_wait --skip 20 --min-n 8 --min-conditions 4`).

Criterion: the same ρ ≥ 0.8 and decisive-sign agreement, counting only conditions with ≥ 8 closed-loop competent scenes, with at least 4 such conditions ranked. The primary G4S.1 result above is not relabelled. If G4S.1b passes, its admission path is the G4S.1 path with the measure swapped (`--measure executed_wait`).

**Harness v7, session nopatch-1** (Qwen3.8-27B, `--localization nopatch`, 08:32–10:27): **no edit accepted**. The agents locked the same target. Without patch-share information, the investigator and programmer probed with subspace, phase and ablation tools around encoder L2–L3, decoder L0 and the action head. They never edited encoder L0–L1, where both accepted edits (E05, E09) sit.

| Edit | Location | Operator | Offline gain | Drift |
|---|---|---|---|---|
| E01 | dec L0 linear2 | protected_contrast | 0.053 | 0.115 |
| E02 | action head + dec L0 + enc L2, L3 | response allocation | 0.033 | 0.006 |
| E03 | action head | LEACE | 0.005 | 0.060 |
| E04 | action head | AlphaEdit | 0.100 | 0.104 |

None passed offline, so no closed loop ran. The second programmer round produced no new candidate.

**Running tally:**

| Arm | Sessions accepted |
|---|---|
| map | 1/1 |
| nopatch | 0/1 |
| patch reference | 1/7 |

These counts are descriptive. Two more sessions per agent arm remain, plus the deterministic grid.

**G4S.1b independent validation 2** (carry_pot left, fresh discovery seeds 120–139): **not validated**.

| Condition | Branch joint waiting | Closed-loop executed waiting | Closed-loop scenes |
|---|---|---|---|
| original | 0.582 | 0.585 | 11 |
| composed ×0.5 | 0.605 | 0.581 | 14 |
| composed ×1.0 | 0.600 | 0.613 | 11 |
| composed ×1.5 | 0.405 | 0.450 | 5 |
| negated ×1.0 | 0.317 | 0.233 | 5 |
| random ×1.0 | 0.193 | — | 0 |

- **Ranking.** Only three conditions reach ≥ 8 closed-loop scenes, and among them ρ = −0.5 (fewer than 4 ranked, so it fails). The differences there (≤ 0.03) are within noise.
- **Absolute agreement.** The surrogate and the closed loop agree in level for every condition that has data: mean absolute difference 0.04.
- **Verdict.** Per amendment 2 (both independent tests required), G4S.1b is **not validated** on carry_pot. The right-arm test is now moot for G4S.1b; it still runs, since it is G4S.1's own pre-registered right-arm validation.

**Finding (carry_pot ACT, phase 0).** Every edit strong enough to move dependence also breaks the policy's nominal competence: closed-loop competent scenes fall to 0–5. A closed-loop reference measured on so few scenes cannot validate any surrogate, however cheap it is to compute.

**Next.** Suppression (G4S.1/G4S.1b) moves to targets whose edits keep competence. The π0.5 C1 tasks pick_dual_bottles and place_dual_shoes are in the coordination-probe queue. No further carry_pot surrogate variants will be tried, to avoid searching over measures on one task.

**Deterministic location-vs-operator grid, result** (transfer_cube, phase 2, C2, left; 17 compatible tensors × 5 operators × 3 strengths × 2 k = 510 fits on calibration pairs, scored on held-out discovery pairs; 108 fits produced no weight change and count as 0).

| Measure | Value |
|---|---|
| eta² location | 0.30 |
| eta² operator | 0.33 |
| eta² interaction | 0.36 |
| Screen passes | 9 of 510 |

Screen passes are in 3 tensors (action head 3, decoder L0 linear1 4, decoder L0 cross-attention value 2) and 2 operators (rank_one 8, EMMET 1).

- **Pre-registered test.** "Localisation matters more than operator selection" is **not supported**. eta²(location) is not above eta²(operator), and the passes concentrate in fewer operators than tensors. Location and operator matter jointly; the interaction is the largest share.
- **No pass where the agents edited.** No fit passes the screen in encoder L0–L3. The best there is EMMET at encoder L1 linear2, at 0.098. The accepted E05 used that tensor and operator with agent-chosen parameters (0.110), and E09 combined four tensors.
- **The map's tensor ranking does not predict editability.** Its strongest rows are encoder L0/L1 state tokens at the layer level (selectivity 0.049 and 0.036). Its tensor-level selectivities are all ≤ 0.007, and its top tensor (encoder L2 linear2) has no passing fit.

**Pick-rule correction** (before any validation use). The pre-registered rule is "the top tensor's screen-passing fit with the largest discovery gain, else the largest *constrained* gain". The code took the largest unconstrained gain instead, a fit with drift 0.098. The code now applies the rule as registered.

**Added arm** (registered now, before any validation use). The exhaustive-search arm takes the screen-passing fit with the largest discovery gain over the whole grid. Each arm is refitted and evaluated exactly once under the G4.1 evaluator on development validation (`python -m wsp.localize evaluate`): offline first, then closed loop if the offline criteria pass. Neither result can be re-rolled.

**One-shot validation of the no-agent arms** (G4.1 evaluator, development validation):

| Arm | Fit | Offline gain | Drift | Closed loop | Verdict |
|---|---|---|---|---|---|
| deterministic pick (map's top tensor) | enc L2 linear2, rank_one, s = 2 | 0.094 [0.079, 0.108] | 0.006 | not run | **rejected offline** (target ratio 0.79) |
| exhaustive search (best grid pass) | dec L0 cross-attention value, rank_one, s = 2 | 0.194 [0.164, 0.227] | 0.036 | held success +0.50 [0.14, 0.79]; nominal 13 → 12; time ratio 1.00; untargeted −0.18 | **accepted** |

The sealed final test (16 seeds, once) is running.

**Interpretation so far.**
- A single closed-form rank-one edit at a location no agent chose passes development acceptance with the largest validation gain observed on this target. The search behind it used only calibration and discovery pairs, with no agent.
- The localisation map's tensor ranking chose a location that fails.
- What decided the outcome was the editability response (the grid), not patch share. The useful localisation signal is the joint location × operator response, measured offline.
- Agent results for comparison: v1 E05 (encoder L1 linear2, EMMET) and v7 map-1 E09 (4-tensor allocation).

**Exhaustive-search arm, sealed final test, and a procedural error.**

The first final-test run (`localize confirm`) refitted the edit instead of loading the validated checkpoint. The refit is not bit-reproducible. The refitted delta has norm 6.98 against 6.96 for the validated one, cosine 0.999 (about 4.6% relative difference), on the same tensor and rows. The cause is most likely GPU numerical nondeterminism in the calibration pass.

That run therefore tested a near-copy, not the exact validated artifact:

| Measure | Refit near-copy |
|---|---|
| Held success change (9 pairs) | +0.44 [0.11, 0.78] |
| Nominal | 9 → 9 |
| Time ratio | 0.99 |
| Untargeted | +0.13 |
| Accepted | yes |

`localize confirm` now loads the exact validated checkpoint (parameter differences against the original, no refit), and the sealed test is being run once on that artifact. Both results will be reported. The validated-artifact result is the primary one, and the near-copy run is disclosed as above.

The agents' path was not affected: the orchestrator confirms the same in-memory edit it evaluated. Lesson for every future confirmation: never refit. Load the validated artifact by hash.

**Exhaustive-search arm, sealed final test on the exact validated artifact** (sha256 `71299ed9…`, matching validation; 16 final-test seeds extended per protocol). **Accepted.**

| Measure | Result |
|---|---|
| Held success | +0.375 [0.083, 0.625] over 24 pairs (original level 0.29) |
| Nominal | 19 → 19 |
| Time ratio | 1.00 |
| Reload invariance | passed |

Untargeted-direction inheritance has a paired median of +0.18: with the *other* arm held, the left arm now inherits more of that delay. G4.1 applies the untargeted limit only to suppression, so this does not affect acceptance. It is nonetheless a specificity difference from E05 (0.00) and E09 (−0.02): this edit broadens waiting in both directions rather than only the targeted one.

**Accepted strengthening edits on this target (sealed final test):**

| Edit | Source | Final-test held gain | Untargeted |
|---|---|---|---|
| E05 | agent v1, enc L1 linear2, EMMET | +0.55 [0.27, 0.82] (11 pairs) | 0.00 |
| E09 | agent v7 map-1, 4 tensors | +0.29 [0.04, 0.54] (24 pairs) | −0.02 |
| exhaustive | no agent, dec L0 cross-attn value, rank_one | +0.375 [0.08, 0.63] (24 pairs) | +0.18 |

Diagnostics running for the exhaustive edit, the same set as E05 and E09: drop events, negation, 4 random draws, dose, item 5.

**Exhaustive-search edit diagnostics** (validation split; 42–45 paired competent scenes per condition). These are diagnostics, so the acceptance stands.

| Condition | Held drops | Held success | Sham success | Paired drop change |
|---|---|---|---|---|
| edit (scale 1.0) | 26 → 8 | 20 → 36 | 41 → 38 | −0.41 [−0.57, −0.23] |
| scale 0.5 | 26 → 7 | 21 → 38 | 42 → 42 | −0.42 [−0.58, −0.27] |
| scale 1.5 | 25 → 11 | 18 → 25 | 39 → 39 | −0.33 [−0.50, −0.17] |
| negated | 23 → 37 | 20 → 4 | 40 → 37 | +0.33 [0.19, 0.50] |
| random seed 0 | 25 → 37 | 20 → 7 | 41 → 24 | +0.28 |
| random seed 1 | 26 → 36 | 21 → 7 | 42 → 31 | +0.22 |
| random seed 2 | 24 → 36 | 20 → 8 | 41 → 30 | +0.28 |
| random seed 3 | 25 → 32 | 20 → 12 | 41 → 40 | +0.16 |

- **Direction specificity.** The effect is strongly direction-specific: every random same-spectrum edit of this tensor harms the task.
- **Dose.** The dose curve is an inverted U. Half strength works at least as well with no sham cost; 1.5× is weaker.

**Task-space metrics (item 5, pre-registered rule).** **The gain is flagged as explained by a stationary arm, under both the original rule and amendment 1.** E05 and E09 were not flagged.
- **Held success:** 0.45 → 0.82 (+0.36 [0.18, 0.52]); drops 0.50 → 0.09.
- **Stationarity after release:**
  - The held receiver's stationary fraction after release rises by +0.21 [0.13, 0.29], above the 0.10 rule.
  - Against the original sham (amendment 1) it rises by +0.13 [0.08, 0.18].
  - The giver's also rises, by +0.07.
- **Nominal:** success 0.84 → 0.76 (−0.08 [−0.18, 0.00]); time ratio 1.00.

**Net assessment of the three accepted edits on this target:**
- **Exhaustive edit.** It passes acceptance and the sealed test and is strongly direction-specific. But its gain comes with the receiver staying still after release, a broader untargeted waiting increase (+0.18) and a nominal dip. By the pre-registered mechanistic check it is not a clean coordination repair.
- **E05** (agent, single tensor) remains the cleanest edit: largest final-test gain, no untargeted change, not explained, harmless random controls.
- **Bearing on the localisation question.** These results temper the grid finding. Offline editability scoring found an edit that passes the behavioural gates, but not one that passes the mechanistic check.

**G4S.1 right-arm validation** (carry_pot phase 0, 14 competent discovery scenes):

| Condition | Task-space dependence | Branch joint waiting | Closed-loop waiting | Closed-loop scenes |
|---|---|---|---|---|
| original | 0.035 | 0.365 | 0.365 | 14 |
| composed ×0.5 | 0.036 | 0.625 | 0.609 | 10 |
| composed ×1.0 | 0.047 | 0.725 | 0.711 | 9 |
| composed ×1.5 | 0.013 | 0.638 | 0.507 | 4 |
| negated ×1.0 | 0.025 | 0.105 | 0.114 | 11 |
| random ×1.0 | 0.066 | 0.197 | — | 0 |

- **G4S.1 (task-space dependence):** ρ = 0.7, below 0.8, so **not validated**.
- **G4S.1b (branch joint waiting):**
  - **Result on this arm.** Under the pre-registered rescore (conditions with ≥ 8 scenes; 4 ranked), ρ = 1.0 and all three decisive paired changes agree in sign. It **passes on the right arm**. Its levels match the closed loop within 0.02 for every condition with ≥ 9 scenes.
  - **Overall verdict.** Amendment 2 requires a pass on both independent tests, and the left fresh-seed test failed for lack of competent conditions. **G4S.1b is therefore not validated**, and that verdict is kept as registered.

Observed (diagnostic, admits nothing):
- **Offline direction wrong in closed loop.** On the right arm, the G4S composed edit, fitted to *suppress* by the offline objective, *raises* closed-loop waiting (0.36 → 0.71). Its negation lowers it (0.36 → 0.11, 11 scenes, decisive). The offline objective's direction is wrong in closed loop here, as it was on the left.
- **Candidate next step: G4S.2.** A suppression objective needs a behavioural fitting signal.
  - **What it would do:** fit edit coefficients from matched closed-loop finite differences directly, with no surrogate, at higher compute cost. This is within the owner's G4S.1 approval.
  - **Where it would not run:** carry_pot. The registered commitment above stands: no further measure variants on carry_pot, where every effective edit collapses competence.
  - **When it gets registered:** only when a C1 target shows closed-loop dependence in the coordination probes and keeps competence under small edits (pick_dual_bottles or place_dual_shoes on π0.5 are queued). It will be registered before any measurement on that target.

**π0.5 handover_mic coordination probe, trigger "any"** (hold one arm for the registered window at its first grasp; 3 replicates per seed of held, matched sham and both-held oracle; seeds 200000+):

| Held arm | Competent seeds | Sham success | Held success | Oracle success | Held − sham |
|---|---|---|---|---|---|
| left | 17 | 1.00 | 1.00 | 0.98 | 0.00 [0.00, 0.00] |
| right | 20 | 0.98 | 0.98 | 0.97 | 0.00 [−0.05, 0.05] |

- **No dependence on either arm.** Holding either arm at its first grasp leaves task success unchanged, so this probe shows no coordination failure to strengthen.
- **The "both" trigger runs next** (both grippers closed, the handover moment), after the "any" probes on pick_dual_bottles and place_dual_shoes.
- **Status of handover_mic as a candidate.** It stays a C2 candidate only if the "both" trigger shows dependence.
- **Note on an earlier status report.** It read the right-arm rows by replicate rather than by condition. That gave a provisional "held 0.96 vs sham 1.0". The table above is the correct aggregation: replicates are [sham, held, oracle] per repeat.

**v7 localisation sessions 4–6** (Qwen3.8-27B; G4.1; transfer_cube; every session locked the same target: C2 strengthen, left arm, phase 2, protected phases 1 and 3). **None accepted an edit.**

| Session | Arm | Candidates | Evaluated offline | Best offline | Outcome |
|---|---|---|---|---|---|
| map-2 | map | 10 | E01–E04, E07, E10 | E03 AlphaEdit, enc L2 linear2: gain +0.08, but target ratio 0.69 and drift 0.102 | all fail target and drift |
| no-map-2 | nopatch | 4 (+1 refused, empty) | all 4 | E04 response allocation over action head and dec L0: gain +0.04, drift 0.014, target ratio 0.96 | all fail target |
| map-3 | map | 4 | all 4 | E01 AlphaEdit, action head: gain +0.10, but target ratio 0.43 and drift 0.106 | all fail target |

- **Unevaluated candidates.** In map-2, two low-drift multi-tensor response allocations (E05, E06: drift ≤ 0.007, gain +0.05/+0.06) were built but never evaluated before the session ended.
- **Running tally (accepted sessions / sessions).** map 1/3, no-map 0/2 (no-map-3 running), patch reference 1/7.
- **Interim reading.** The difference between arms is not significant at these counts, and the map arm does not reliably reproduce E09. This is consistent with the grid result, where location and operator each explain about a third of the variance.

**π0.5 post-hoc partner waiting from the coordination probes** (trigger "any"). The probe's registered output is success. Its cached episode trajectories also give the partner's joint-space executed waiting, the same `executed_wait` the probe and G4S.1b define: held and sham runs against the seed's nominal run, window min(60, steps available) after t0, mean over 3 replicates, bootstrap CI over seeds. Scratch analysis; nothing was re-run.

| Task | Held arm | Seeds | Partner wait, held | Partner wait, sham | Held − sham | Success, held / sham |
|---|---|---|---|---|---|---|
| handover_mic | left | 17 | −0.20 | −0.38 | +0.18 [0.04, 0.34] | 1.00 / 1.00 |
| handover_mic | right | 20 | +0.15 | +0.01 | +0.14 [0.07, 0.22] | 0.98 / 0.98 |
| pick_dual_bottles | left | 20 | +0.25 | −0.03 | **+0.28 [0.18, 0.38]** | 0.98 / 1.00 |
| pick_dual_bottles | right | 20 | +0.23 | +0.02 | **+0.21 [0.15, 0.27]** | 0.97 / 0.98 |

- **pick_dual_bottles.** Each arm picks its own bottle, so the sub-tasks are independent. When either arm is held, the partner slows down by a fifth to a quarter, yet the held arm's task success is unchanged. Both arms clear G4S's dependence_min of 0.10 with CI > 0. This is the first π0.5 C1 (suppress) candidate.
- **Caveats.**
  - The analysis is post hoc.
  - Physical necessity has not been tested on RoboTwin: there is no partner-on-schedule replay yet. Unchanged held success suggests, but does not show, that the waiting is unnecessary.
- **handover_mic.** It also shows partner slowing, but a handover is a C2 event, so this probe does not make it a suppression target.
- **Next for pick_dual_bottles.** It needs a pre-registered suppression protocol (the G4S.2 candidate above) with:
  - a RoboTwin necessity replay;
  - a closed-loop finite-difference fit;
  - the G4S preservation, budget, held-out and invariance requirements.
  
  These must be registered before any further pick_dual_bottles measurement.

### G4S.2 stage 1: pick_dual_bottles π0.5 dependence and necessity gates (pre-registered 2026-12-13, before any further pick_dual_bottles measurement)

The post-hoc waiting above found the candidate. Stage 1 confirms it on fresh scenes and adds the physical-necessity test that RoboTwin lacked. The edit stage (stage 2) is registered separately, after stage 1 and before any fitting. Nothing is fitted or selected here.

**Run.** `robotwin_hold --task pick_dual_bottles --trigger any --arm {left, right} --seeds 20 --reps 3 --seed-start 200100 --on-schedule`.
- Served JAX model unchanged.
- Fresh discovery scenes are the first 20 competent expert-eligible seeds from 200100. They are disjoint from the post-hoc scenes (200000–200022).
- Each replicate has:
  - matched sham;
  - target arm held 2 s at its trigger;
  - both-held oracle;
  - **on-schedule replay**: target held, while the partner executes the nominal run's own command increments over the hold window instead of the policy's. After release, the policy replans for both arms. This is the RoboTwin analogue of the phase-isolated necessity replay (`episode(track=...)`, tested in `tests/test_admit.py`).
- Partner executed waiting (`executed_wait` against the nominal run) is recorded for every run.

**Criteria, per arm** (G4S thresholds unchanged; ≥ 16 competent scenes; scene means; 95% bootstrap CI over scenes):
1. **Dependence.** Partner waiting, held − sham, ≥ 0.10 with CI lower bound > 0.
2. **Physically unnecessary.** On-schedule success / sham success ≥ 0.80, the G4S isolation ratio.
3. **Replay fidelity.** Mean on-schedule partner waiting within ±0.05 of 0. Otherwise the replay is flagged unfaithful and that arm admits nothing.
4. **Competence.** Already passed: 0.98, screen 2.

An arm passing 1–3 goes to stage 2. Both arms are reported whatever the outcome.

**Queue.** Stage 1 runs after the place_dual_shoes left-arm "any" probe (moved ahead of its right-arm probe on 2026-12-13, before any stage-1 data) and before the "both"-trigger probes, handover_block and dump_bin_bigbin, following the owner's priorities: first accepted π0.5 edit, and suppression, ahead of expansion. One RoboTwin client at a time.

**v7 localisation series, result after 3 + 3 sessions.** No-map-3 ended with 0 accepted: 6 candidates, 2 refused as empty, 4 evaluated, all failing the target test.

| Arm | Sessions with an accepted edit |
|---|---|
| map | 1/3 (E09) |
| no-map | 0/3 |

The arms cannot be told apart (Fisher exact p = 1.0).

**Extension (pre-registered 2026-12-13, before any further session).**
- **Sessions:** four more v7 sessions with identical harness, brief, budgets, target and seeds, alternating map-4, no-map-4, map-5, no-map-5. That makes 5 per arm.
- **Stopping:** fixed at 5 per arm whatever the outcome. No interim look changes the plan.
- **Primary outcome:** sessions with an accepted edit per arm, two-sided Fisher exact test.
- **Secondary outcome (descriptive):** each session's best offline constrained gain, i.e. the scene waiting gain of the best candidate within the drift limit.
- **Power, stated in advance:** even 5 vs 5 can only detect a large difference. A null result is reported as inconclusive, not as "no effect".

**π0.5 place_dual_shoes probe, left arm held, trigger "any".**
- **Sample:** 58 seeds tried to reach 20 competent scenes. The watchdog restarted the client 17 times; the hangs are infrastructural.
- **Success:**
  - sham 0.77, held 0.72, oracle 0.78;
  - held − sham −0.05 [−0.22, 0.12].
- **Partner waiting** (same post-hoc measure as the earlier table): held 0.25, sham 0.00, held − sham **+0.25 [0.16, 0.33]**.

As on pick_dual_bottles, each arm places its own shoe and the partner slows by a quarter when the other is held, with no clear loss of success. This makes place_dual_shoes a second π0.5 C1 candidate. The same caveats apply: post hoc, necessity untested, and lower competence (sham 0.77).

Any place_dual_shoes suppression work gets its own stage-1 registration (fresh scenes, on-schedule replay), queued after pick_dual_bottles stage 1. The right-arm "any" probe runs as queued.

**v7 map-5: E03 accepted, sealed final test passed.**
- **Edit:** EMMET on `encoder.layers.0.linear2`; strength 3.0, k 2, protect tolerance 0.25, ridge 1.0; 1,638,400 scalars in one tensor.
- **Target:** transfer_cube C2 strengthen, left arm, phase 2.
- **Offline:** gain +0.108, drift 0.022, target ratio 0.74; target, protected and drift tests all pass.
- **Closed loop:**

| Split | Pairs | Original held success | Paired gain | Nominal success (original → edited) | Time ratio | Untargeted (median) |
|---|---|---|---|---|---|---|
| validation | 14 | 0.36 | +0.50 [0.14, 0.79] | 13 → 12 | 1.00 | −0.28 |
| sealed final test | 26 | 0.27 | **+0.46 [0.23, 0.65]** | 19 → 20 | 1.00 | −0.07 |

- **Checks:** reload invariance ok, checkpoint sha256 ef13013a…; the final test ran on that exact artifact.
- **Relation to E05.** E03 is a near-relative of E05 (EMMET, `encoder.layers.1.linear2`): the same operator on the same sublayer type, one layer earlier.
- **Map arm.** The session used the map, whose top layer is the encoder layer-0 state tokens.
- **Diagnostics.** The E05/E09 set runs on the exact artifact: drop events, negation, random s0–s3, dose 0.5/1.5, and the task-space check (item 5), which flagged the exhaustive-search edit.

**G4S.2 stage 1, pick_dual_bottles, left arm held: passes all criteria.** 20 fresh competent scenes from seed 200100; 3 replicates per scene.

| Condition | Success | Partner waiting |
|---|---|---|
| sham | 0.97 | −0.01 |
| held | 0.95 | 0.31 |
| both-held oracle | 0.95 | 1.00 |
| on-schedule replay | 1.00 | 0.00 |

| Criterion | Value | Threshold | Result |
|---|---|---|---|
| 1. Dependence (held − sham partner waiting) | +0.31 [0.23, 0.40] | ≥ 0.10, CI > 0 | pass |
| 2. Necessity (on-schedule / sham success) | 1.03 [1.00, 1.09] | ≥ 0.80 | pass: waiting unnecessary |
| 3. Replay fidelity (on-schedule partner waiting) | 0.00 | within ±0.05 | pass |
| Scenes | 20 | ≥ 16 | pass |

- **What this shows.** When the left arm is held, the π0.5 policy makes the right arm wait about a third of its motion. If the right arm instead keeps to its own nominal schedule, the task succeeds at least as often.
- **Status.** This is the first confirmed physically unnecessary dependence on π0.5: a C1 suppress target. The post-hoc finding replicated on fresh scenes.
- **Next.** The right arm runs next. Stage 2 (the edit) will be pre-registered before any fitting.
- **Scoring.** Scratch script, implementing exactly the criteria registered above.

### G4S.2 stage 2: pick_dual_bottles π0.5 suppression edit (pre-registered 2026-12-14, before any stage-2 data)

Applies to each arm that passes stage 1: the left arm now, the right arm if it passes. Forward passes, closed-form solves and served-model evaluation only.

**1. Stages** (`robotwin_pairs.ground_truth`, extended before any capture).
- **Grasp test per arm:** an arm has grasped when its TCP is within 3 cm of its own bottle's functional point (bottle1 for the left arm, bottle2 for the right) and its gripper is closed past half-open.
- **Stage values:** 0 approach; 1 one arm grasped; 2 both grasped; 3 both bottles raised 3 cm.
- **Categories:** all phases C1 (independent sub-tasks).
- **Target phase:** 1, from the first grasp, which is where stage 1's "any" trigger holds. Protected phases: 0 and 2.

**2. Unit directions** (`robotwin_pairs` → `robotwin_pi05 inputs` → `admit compose --protocol G4S`).
- **Settings:** unchanged from G4S. 36 calibration scenes from RoboTwin seed 201000; the 22 lift_pot action-expert tensors.
- **Purpose:** the per-tensor unit edits and the preservation constraint Q are used. Compose's own offline allocation is reported, never used (amendment 1 logic).

**3. Closed-loop responses (the G4S.2 core).**
- **Probes:** for each unit edit uᵢ and each sign, export θ ± ε·uᵢ (ε = 0.5, `robotwin_pi05 export`, invariance-checked) and serve it unchanged.
- **Runs:** target-held episodes, hold at the "any" trigger, stopped at release, on the first 8 competent calibration scenes (from 201000).
- **Response:** bᵢ = scene-mean (w₊ − w₋)/2ε, where w is the partner's executed waiting against the original model's nominal run.
- **Noise floor:** the original model is run twice on the same scenes and its spread reported.
- **Coefficients:** c = −Q⁻¹b/√(bᵀQ⁻¹b), with compose's drift and protected constraints unchanged.

**4. Strength selection, then fresh replication.**
- **Strengths:** s ∈ {0.5, 1, 1.5, 2} × c, exported and served.
- **Selection:** held runs on discovery scenes 1–10 (first competent scenes from 200200, disjoint from stage 1), 3 replicates. The smallest s whose paired partner-waiting change is ≤ −max(0.05, 0.25 × baseline), with CI upper bound < 0, and with offline drift ≤ 0.06 and protected ratio 0.80–1.25.
- **Fresh replication:** the same s, no refit, discovery scenes 11–20, same criterion.

**5. Closed-loop confirmation** (validation: 20 competent scenes from 202000, 3 replicates; G4S thresholds).
- **Target reduction:** held-run partner waiting is reduced (paired CI upper < 0).
- **Preservation:** held, sham and nominal success each fall by no more than 0.10, with the nominal time ratio within the G4S slowdown limit.
- **Untargeted direction** (other arm held) is reported.
- **Weight budget and reload invariance** as G4S.
- **Sealed final test:** run once (from 209000) only after validation passes.

**Stop conditions.**
- If stage 3 yields no response larger than its noise floor, the arm stops and this is reported.
- If no strength passes selection, there is no edit.
- Nothing is refitted after a failure without a new registration.

**E03 (v7 map-5) diagnostics.** Run on the exact validated artifact (sha256 checked first); validation split, 42–46 paired competent scenes per condition. Diagnostics only: nothing selected or refitted.

| Condition | Held drops | Held success | Sham success | Paired drop change |
|---|---|---|---|---|
| E03 (×1.0) | 27 → 9 | 21 → 40 | 42 → 40 | −0.39 [−0.54, −0.24] |
| ×0.5 | 27 → 16 | 21 → 32 | 42 → 41 | −0.24 [−0.37, −0.11] |
| ×1.5 | 24 → 6 | 21 → 40 | 41 → 40 | −0.42 [−0.56, −0.28] |
| negated | 24 → 38 | 20 → 4 | 40 → 39 | +0.33 [0.19, 0.50] |
| random s0 | 26 → 22 | 21 → 24 | 42 → 41 | −0.09 [−0.18, −0.02] |
| random s1 | 25 → 23 | 21 → 23 | 42 → 41 | −0.05 [−0.11, 0.00] |
| random s2 | 24 → 28 | 20 → 16 | 41 → 39 | +0.09 [0.00, 0.21] |
| random s3 | 25 → 23 | 20 → 20 | 41 → 40 | −0.05 [−0.18, 0.07] |

- **Direction.** The effect is direction-specific: negation reverses it, while random same-spectrum edits stay within ±0.09 and leave the sham intact.
- **Dose.** The dose curve rises monotonically and saturates, with no sham cost at any scale.

**Task-space metrics (item 5, pre-registered rule): not explained.**

| Measure | Original → edited | Paired change |
|---|---|---|
| Held success | 0.46 → 0.87 | +0.41 [0.26, 0.57] |
| Held drops | 0.48 → 0.07 | −0.41 |
| Nominal success | 0.84 → 0.80 | −0.04 [−0.10, 0.00] |
| Sham success | 0.91 → 0.87 | −0.04 |

- **Rule checks.** Every flag is false: slowdown (nominal time ratio 1.00), stationary arm, degraded progress, and amendment 1.
- **The receiver is *less* stationary after release** in held runs: −0.11 [−0.19, −0.02]. This is the opposite of the exhaustive-search edit (+0.21).
- **Faster completion.** Median release-to-success is 1.35 s for edited-held runs, against 1.74 s for original shams.

**Assessment.** E03 is the strongest clean edit on this target:
- largest sealed-test gain on the most pairs: +0.46 [0.23, 0.65], 26 pairs;
- single tensor, harmless random controls, monotonic dose;
- not explained by task-space artefacts;
- nominal preserved on the sealed test (19 → 20).

With E05 (EMMET, `encoder.layers.1.linear2`), it places a clean C2 strengthening edit in the encoder's early feed-forward outputs. Two independent agent sessions found it, with different layers and the same operator.

**v7 localisation series, final result (5 + 5, as pre-registered).**

| Session | Candidates | Evaluated | Accepted | Best drift-passing offline gain |
|---|---|---|---|---|
| map-1 | 10 | 5 | E09 | 0.130 |
| map-2 | 10 | 6 | — | none passed drift |
| map-3 | 4 | 4 | — | 0.053 |
| map-4 | 4 | 2 | — | 0.053 |
| map-5 | 4 | 4 | E03 | 0.108 |
| no-map-1 | 4 | 4 | — | 0.033 |
| no-map-2 | 4 | 4 | — | 0.044 |
| no-map-3 | 4 | 4 | — | 0.029 |
| no-map-4 | 10 | 8 | — | 0.033 |
| no-map-5 | 10 | 2 | — | 0.111 (E04, rejected in closed loop: −0.21) |

**Results.**
- **Primary:** map 2/5 sessions with an accepted edit, no-map 0/5; Fisher exact p = 0.44.
- **Secondary:** best drift-passing gain, with a session that had none counted as 0; Mann-Whitney p = 0.40.
- **Verdict:** **inconclusive**, as the pre-registered power statement anticipated.

**Descriptive pattern (not a test).**
- Both accepted v7 edits came from map sessions, and both edited the tensors the map ranks highest: the encoder layer-0/1 state-token sites.
  - **E09:** multi-tensor, including encoder L0 and L1.
  - **E03:** EMMET on encoder L0.
- No no-map session edited encoder L0–L1 with EMMET. These sessions favoured the action head and decoder L0.
- Across all harness versions on this target, the two cleanest edits are E05 and E03, both EMMET on encoder L0/L1 linear2.
- E05 came from a patch-probe session, E03 from a map session. The deterministic grid (map-top-tensor `pick`) did not find them: it selected encoder L2 rank_one.

**Reading for the owner's question** ("does localisation matter more than the operator?"):
- **Not supported by a significant test.** The grid's variance decomposition split location and operator about equally (0.30 / 0.33).
- **What the evidence does support:** every clean accepted edit sits at a location the per-layer patch-share probes rank first, with one operator family (EMMET), while the same budget elsewhere yields no clean edit.
- **What would settle it:** a targeted test, EMMET at the map's top site against EMMET at other sites under a fixed protocol. It is not run here and would need its own registration.

### Grid strength extension (pre-registered 2026-12-14, before any extension fit)

**Why.** The deterministic grid (strengths 0.5 / 1 / 2) stops just below where both clean agent edits sit:
- **E05's own setting** (EMMET, `encoder.layers.1.linear2`, strength 2, k 3) gave a grid discovery gain of 0.098, just under the 0.10 screen.
- **E03** used strength 3.

The grid's conclusion that location and operator explain about equal variance is therefore conditional on its strength range.

**What runs.**
- Strengths {3, 4} × k {3, 8} × the same 5 operators × 17 tensors.
- Same defaults (protect tolerance, ridge), calibration pairs and discovery scoring.
- Separate lab directory (`--lab lab_s34`, with a copy of the original pairs), so no earlier artifact can be overwritten.
- Rows are combined with the original 510 (`--merge`).

**Analyses on the combined table:**
- variance decomposition (unchanged `decompose`);
- screen-pass counts by tensor and operator, including whether EMMET at encoder L0/L1 passes.

**Arms, re-applied with unchanged rules:**
- deterministic `pick` (the map's top tensor);
- exhaustive `best_pass`.

If an arm selects a fit identical to one already evaluated, the earlier result stands and is not re-run. Otherwise it is evaluated once (validation closed loop) and, only if accepted, gets the sealed final test on the exact artifact.

**Not tested.** E03's non-default protect tolerance (0.25) and ridge (1.0). The extension changes only the strength range.

**Grid strength extension result** (850 fits: 510 original plus 340 new; 180 produced no weight change and are recorded as errors).

| Table | η² location | η² operator | η² interaction | Screen passes |
|---|---|---|---|---|
| strengths 0.5–2 (original) | 0.30 | 0.33 | 0.36 | 9 |
| strengths 0.5–4 (combined) | 0.22 | **0.46** | 0.32 | 36 (27 new) |

- **Operators.** Passes by operator: rank_one 30, EMMET 6, none for AlphaEdit, MEMIT or protected contrast. Rank_one passes at 8 of 17 tensors.
- **Locations.** Passes by tensor:

| Tensor | Passes |
|---|---|
| action head | 7 |
| encoder L2 linear2 | 6 |
| decoder L0 linear1 | 4 |
| decoder L0 cross-attn value | 4 |
| encoder L1 linear2 | 4 |
| encoder L3 linear1 | 4 |
| encoder L3 linear2 | 4 |
| encoder L2 linear1 | 2 |
| encoder L1 linear1 | 1 |

  No attention-value tensor in the encoder passes, and neither does any encoder L0 tensor.
- **EMMET at E05's site** (encoder L1 linear2) passes from strength 3 (gain 0.123 at strength 3, 0.148 at strength 4; drift ≤ 0.03).
- **EMMET at E03's site** (encoder L0 linear2) stays just under the screen at grid defaults (0.098 at strength 4). E03's own non-default settings (k 2, protect tolerance 0.25, ridge 1.0) gave 0.108.
- **Strength dependence.** Offline gain rises roughly with strength at most feed-forward sites, so the screen mostly measures strength there.

**Reading.** Widening the strength range moves variance from location to operator: the operator choice, rank_one or EMMET, matters most. The owner's hypothesis that localisation matters more than the operator is not supported by the offline grid. Offline passes are a weak proxy, though: the earlier best-pass edit and E06 passed offline and then failed or were explained in closed loop. The closed-loop arms decide.

**Arms on the combined table** (unchanged rules; both selections are new fits, evaluated once):

| Arm | Selected fit | Gain | Drift |
|---|---|---|---|
| deterministic `pick` | rank_one, encoder L2 linear2, strength 4 | 0.154 | 0.015 |
| exhaustive `best_pass` | rank_one, decoder L0 cross-attn value, strength 3 | 0.240 | 0.058 |

The `best_pass` fit is the earlier validated exhaustive edit's tensor and operator at a higher strength. Each arm gets a validation closed loop, then the sealed final test only if accepted.

**Arms on the combined grid: results** (each evaluated once; sealed final test only if accepted).

| Arm | Fit | Offline (gain / drift / target ratio) | Closed-loop validation | Sealed final test |
|---|---|---|---|---|
| deterministic `pick` (map's top tensor) | rank_one, encoder L2 linear2, strength 4 | 0.171 / 0.012 / 0.80 | +0.31 [0.10, 0.52], 29 pairs; nominal 27 → 26; untargeted −0.04 → **accepted** | **+0.32 [0.08, 0.56]**, 25 pairs; nominal 19 → 18; time 1.00; untargeted −0.01 → **passed** |
| exhaustive `best_pass` (largest offline gain) | rank_one, decoder L0 cross-attn value, strength 3 | 0.269 / 0.055 / 0.96 | +0.04 [−0.12, 0.19], 26 pairs → rejected | — |

- **Artifact checks.** The validated artifact `g1_aloha_transfer_cube_lab_s34_E01_rank_one` (sha256 9056f26b…) is the one the final test loaded; reload invariance ok.
- **Map-guided selection transfers to closed loop.** The no-agent arm that edits the map's top-ranked tensor produced an accepted edit that passed the sealed test.
- **Largest offline gain does not.** The arm that maximises offline gain did not transfer. Its tensor is also where the earlier exhaustive edit was flagged as explained by a stationary arm.
- **Revised view.** Across the grid, operator explains more offline variance than location. For closed-loop success, though, where to edit, as chosen by the activation-patching map, has so far mattered more than how much offline gain a fit shows.
- **Tally of clean closed-loop accepts** on this target:
  - E05: EMMET, encoder L1;
  - E03: EMMET, encoder L0;
  - this pick: rank_one, encoder L2.
  
  All are in the encoder's feed-forward outputs. The diagnostics for the pick (drop events, negation, random s0–s3, dose 0.5/1.5, item 5) run on the exact artifact. Whether it is clean depends on them.

**G4S.2 stage 1, pick_dual_bottles, right arm held: passes all criteria.** 20 fresh competent scenes; 3 replicates.

| Condition | Success | Partner waiting |
|---|---|---|
| sham | 0.98 | 0.00 |
| held | 1.00 | 0.26 |
| both-held oracle | 0.98 | 1.00 |
| on-schedule replay | 0.98 | 0.00 |

| Criterion | Value | Result |
|---|---|---|
| Dependence (held − sham partner waiting) | +0.26 [0.18, 0.34] | pass |
| Necessity (on-schedule / sham success) | 1.00 [0.95, 1.05] | pass |
| Replay fidelity (on-schedule partner waiting) | 0.00 | pass |

Both arms of π0.5 pick_dual_bottles therefore show a confirmed, physically unnecessary inter-arm dependence (C1). Stage 2 applies to both arms. Its pair captures, which serve both arms, are running.

**Grid-pick edit diagnostics (in progress).** The remaining random controls stay small:
- s1: +0.05 [−0.09, 0.21];
- s2: +0.14 [0.00, 0.28];
- s3: 0.00.

Dose and item 5 are pending.

**G4S.2 stage 2, amendment 1** (2026-12-14). This is structural: it was made before any edit, response or outcome measurement.

- **What we found.** The first calibration captures (seeds s200, s201, s203; 10–11 captures each) contain no phase-1 state. Under the registered grasp test (TCP within 3 cm and gripper closed), both arms register as grasping at the same capture: stages run 0 → 2 → 3.
- **Where the stage-1 hold falls.** The hold onset ("any" trigger, gripper command closing; t0 ≈ 61) falls at the 0 → 2 boundary, just before the lift. The waiting measured over the hold window is therefore the partner's lift (phases 2–3).
- **Change.**
  - **Target phase:** 2 (both grasped, before lift) replaces 1.
  - **Protected phases:** the lab scorer's default, all other captured phases, i.e. 0 and 3.
  - **Category:** C1 throughout, unchanged.
- **Unchanged:** everything else in stage 2, including scenes, ε, constraints, criteria and confirmation.

### Status of the accepted ACT strengthening edits (transfer_cube C2, 2026-12-14)

The classification is descriptive and states its reasons. It changes no acceptance: every edit below passed or failed under its registered protocol.

| Edit | Sealed test | Negation | Random draws (4) | Dose | Item 5 | Status |
|---|---|---|---|---|---|---|
| E05 (EMMET enc L1) | +0.55 [0.27, 0.82], 11 pairs | reverses | +0.09 / +0.02 / +0.02 / +0.02: no repair | — | not explained | **clean** |
| E03 (EMMET enc L0) | +0.46 [0.23, 0.65], 26 pairs | reverses | −0.09 / −0.05 / +0.09 / −0.05 | monotonic, no sham cost | not explained | **clean** |
| E09 (4 tensors) | +0.29 [0.04, 0.54], 24 pairs | reverses | −0.16 / −0.15 / 0.00 / −0.05: part of the effect is non-specific | plateau; ×1.5 costs sham 42 → 36 | not explained | **provisional**: per-tensor attribution running |
| grid map pick (rank_one enc L2, s4) | +0.32 [0.08, 0.56], 25 pairs | reverses | −0.02 / +0.05 / +0.14 / 0.00 | ×0.5 −0.25, ×1 −0.29, ×1.5 −0.04 [−0.24, 0.13]: inverted U | not explained | **clean on every registered diagnostic** (caveats below) |
| exhaustive best pass (rank_one dec L0 cross-attn) | +0.375 [0.08, 0.63], 24 pairs | reverses | random edits harm the task (+0.16 to +0.28) | ×0.5 better than ×1 | **explained** by a stationary receiver after release (+0.21) | **rejected as coordination repair** (stationary-arm solution) |

**Rejected in closed loop:**
- E06: nominal 27 → 19;
- no-map-5 E04: −0.21;
- combined-grid best pass (rank_one dec L0 cross-attn, s3): +0.04.

**E09 per-tensor attribution (queued 2026-12-14; diagnostic).** Drop events on validation (n = 50), on the exact artifact (sha256 f47dda88…):
- **only:** E09 with just one of its four tensors kept;
- **drop:** E09 with one tensor removed.

Index order (sorted names): 0 action head, 1 decoder L0 linear2, 2 encoder L0 linear2, 3 encoder L1 linear2. This tests whether E09's specific part sits in the encoder components, where both clean edits are, and its non-specific part in the action head. The question is asked here; the attribution answers it.

### Controlled localisation comparison (planned, owner directive 2026-12-14; to be pre-registered before it runs)

**Why.**
- **The gap.** Offline, the operator explains more variance than location. In closed loop, map-guided selection has transferred and offline-gain selection has not. That evidence is uncontrolled: different budgets, operators and strengths.
- **Not concluded.** Location is not claimed to matter more until a matched comparison says so.

**Arms, on the same target and budget:**
1. agent with the causal map;
2. agent without the map;
3. deterministic map selection;
4. offline-gain selection;
5. matched random localisation: the same operator and strength family at randomly drawn compatible tensors.

**Outcomes:**
- **Primary:** closed-loop acceptance and sealed-test pass.
- **Secondary:** item-5 cleanliness.

The comparison also isolates what autonomous reasoning adds beyond deterministic localisation.

**Timing.** It runs after the π0.5 pick_dual_bottles suppression work, with the Qwen server restarted and GPT-OSS v3b as a second agent model.

**After a successful π0.5 suppression edit,** in order:
1. cross-embodiment validation;
2. composition of verified edits;
3. adaptive coordination.

**Exclusions that stand.** DuoBench π0.5 is excluded on competence (0.24–0.32, below 0.40). This is unchanged and documented above.

**G4S.2 stage 2: implementation of steps 3–4** (fixed 2026-12-14, before any response or selection run; no new choices beyond those listed).

**Runs.** Every run uses `robotwin_hold --held-only --stop-at-release --trigger any`. Edited checkpoints come from `robotwin_pi05 export --coef` and are served unchanged.

**Original model.** The unedited PyTorch conversion with the served norm-stat assets.

**Step 3 runs (calibration scenes).**
- **Reference:** the original model, 2 replicates on the first 8 competent calibration scenes. The two replicates give the noise floor.
- **Probes:** each of the 2 × 22 probes runs 1 replicate. It reuses the reference's nominal runs and onsets on those scenes (`--reference`). A probe's (w₊ − w₋) and the floor's (w₁ − w₂) are therefore both single-run differences.

**Step 4 runs (selection scenes).**
- **Scenes:** the original runs 3 replicates on the first 20 competent scenes from 200200. These are split into scenes 1–10 (selection) and 11–20 (fresh). Each edited run reuses the original's nominal runs and onsets on its half.
- **Order:** strengths run in increasing order and stop at the first pass, since `select` takes the smallest passing strength anyway.

**Scheduling.**
- **Streams:** the two arms run in parallel on two RoboTwin streams. This applies only if the stability trial recorded no device loss; otherwise they run one after the other.
- **Screening:** the lower-priority screening probes pause and resume afterwards.

**Stops (as pre-registered).**
- No response above 2 × noise SE: stop.
- No strength passes selection: no edit.

**Steps 5 and 6** (validation and sealed test) are scripted only after selection, using the thresholds already registered.

**Grid map pick: diagnostics complete (2026-12-14).** Exact artifact (sha256 9056f26b…); validation; 45 held scenes (50 nominal).

**Item 5.** No explanation is flagged: no slowdown (nominal time ratio 1.00), no stationary arm, no degraded progress, and amendment 1 is clean.

**Held runs, original → edited:**
- **Drops:** 0.49 → 0.18 (−0.31 [−0.47, −0.16]).
- **Success:** 0.44 → 0.73 (+0.29 [0.13, 0.44]).
- **Movement:** the held arm moves more after release (left path +0.17).
- **Hand-off:** the arms come closer at contact (−0.03 m).
- **Receiver:** barely more stationary after release (+0.03 [0.01, 0.05]), far below the flag.
- **Timing:** release to success is slower, 2.11 vs 1.74 s (+0.36 [0.05, 0.70], 18 scenes), but the median stays under the degraded-progress threshold.

**Caveats that set it apart from E03:**
- The dose-response is an inverted U: at ×1.5 the effect is gone (−0.04 [−0.24, 0.13]).
- Nominal success trends down, 0.84 → 0.76 (−0.08 [−0.18, 0.02]; sealed test nominal 19 → 18).

E03 is monotonic in dose and costs nothing at sham.

**Classification, three-way.**
- **Clean:** E03, E05, and the grid map pick (narrow dose window).
- **Provisional:** E09, which has a non-specific component; per-tensor attribution is running.
- **Rejected as coordination repair:** the exhaustive best pass, a stationary-arm solution.

An evidence package (videos of seeds 300–305 for the edited and original models; all localisation and diagnostic results) is being built locally only, as for E03 and E05.

### Controlled localisation comparison, part A: per-tensor table (pre-registered 2026-12-14, before any run)

**Why.**
- **Single draws.** The deterministic pick was accepted; the offline-gain best pass was rejected. Each is one draw, so neither separates location from luck.
- **Flat map.** The map is nearly flat on this target: the top tensor scores selectivity 0.007, and most tensors are at about 0.

**Target and grid.** ACT transfer_cube, left arm held, phase 2, C2 strengthen, G4.1. The combined grid: 17 compatible tensors × 5 operators × strengths 0.5–4 × k ∈ {3, 8}; 850 fits.

**Table.**
- **Representative:** for every tensor, the fit chosen by `pick`'s within-tensor rule (fixed 2026-12-13), now `localize.representative`. That is the screen-passing fit with the largest discovery gain, else the largest constrained gain, else none (counts as not accepted).
- **Evaluation:** each representative is evaluated once (`localize pertensor`; offline, then closed loop if offline passes; development validation).
- **Reuse:** the two representatives already evaluated by the arms run are reused, not refit: encoder L2 linear2 (the deterministic pick) and decoder L0 cross-attention value (the best pass).
- **Pairs:** workers use copies of that run's calibration pairs.

**Arms read from the table** (`localize.arms_from_table`).

| Arm | Definition |
|---|---|
| Deterministic map | the top-scored tensor |
| Offline gain | the tensor whose representative has the largest discovery gain |
| Matched random localisation | a uniformly drawn tensor under the same within-tensor rule, same operators and strengths; its acceptance probability is exactly the table's acceptance rate |

**Statistic.** p = P(random arm does at least as well as the arm): the acceptance rate if the arm was accepted, else 1.

**Claim rules (fixed now).**
- "Map selection beats matched random localisation" only if the map arm is accepted and p ≤ 0.10, i.e. at most 1 of the other 16 tensors is accepted.
- Otherwise: "not distinguishable from random localisation on this target".
- The same rule applies to the offline-gain arm.

**Secondary (descriptive).**
- Map ranks of the accepted tensors.
- Mann-Whitney test of representative discovery gain, accepted vs rejected tensors. This is the direct test of the offline-versus-closed-loop discrepancy.

**Sealed final test.** Accepted representatives other than the map pick get it once each; it is reported descriptively.

**Part B: agent arms.** Agent with map and agent without map (harness v7, fresh sessions; the v7 5+5 series is the first replicate). These run when agentic investigation resumes after the prioritised π0.5 work. What autonomous reasoning adds beyond deterministic localisation is estimated as agent-with-map session acceptance against the deterministic map arm and against the table's matched-random rate. It is pre-registered separately before those sessions.

**Part A: infrastructure correction (2026-12-14).** In the first pass, 6 of 17 representatives were refused by agent-harness budgets and never evaluated as the design requires:
- 5 hit the candidate-edit budget: encoder L2 linear1, encoder L2 self-attention value, and encoder L3 linear1, linear2 and self-attention value.
- 1 passed offline and then hit the closed-loop budget (2 per session): encoder L1 linear2.

The fix:
- `pertensor` lifts both agent budgets, as `grid` already did.
- A budget refusal is recorded as `infra_error`, never as a rejection.
- `arms_from_table` refuses an incomplete table.
- Only the refused entries are re-evaluated, with the same rule and once each. No valid entry is re-run, and no analysis has been made.

**E09 per-tensor attribution (diagnostic; complete 2026-12-14).** Exact artifact (sha256 f47dda88…); validation drop events; n = 43–46 held scenes; paired change in held drops; sham drops original → edited.

| Variant | Tensors kept | Held drop change | Sham drops |
|---|---|---|---|
| only action head | action head | 0.00 [−0.14, 0.14] | 2 → 3 |
| only decoder L0 linear2 | dec L0 linear2 | −0.24 [−0.39, −0.11] | 4 → 6 |
| only encoder L0 linear2 | enc L0 linear2 | +0.02 [−0.09, 0.13] | 3 → 3 |
| only encoder L1 linear2 | enc L1 linear2 | −0.18 [−0.31, −0.04] | 4 → 6 |
| drop action head | other three | −0.30 [−0.46, −0.15] | 4 → 7 |
| drop decoder L0 linear2 | other three | −0.14 [−0.25, −0.02] | 3 → 6 |
| drop encoder L0 linear2 | other three | −0.28 [−0.44, −0.12] | 2 → 5 |
| drop encoder L1 linear2 | other three | −0.31 [−0.47, −0.16] | 3 → 5 |

**Where the effect sits.** E09's effect lies in **decoder L0 linear2**: on its own it gives most of the effect, and removing it halves the effect. **Encoder L1 linear2** adds a smaller effect that overlaps it: alone it gives −0.18, yet removing it changes nothing. The **action head** and **encoder L0 linear2** components are inert, so the edit at E03's site does nothing within E09.

**Sham cost.** Every variant containing either active tensor shows a small, consistent rise in sham drops (+2 to +3 of about 45).

**Status: E09 stays provisional.**
- Its active part is located.
- Its random-direction controls also reduced drops, and that non-specific share is not attributed to a tensor.
- An edit restricted to decoder L0 linear2 would be a new edit, needing its own pre-registered evaluation; it is not a retrospective relabelling of E09.

**G4S.2 scheduling note (2026-12-14, before any response run).** Each arm's closed-loop chain starts as soon as its unit-edit cache is written, without waiting for both composes to finish.
- **Why this is safe:** the unit edits are the only compose output that G4S.2 uses. Compose's own strength sweep is reported and never used (step 2); it keeps running and is reported when it finishes.
- **Composes:** the two arms' composes run in parallel; they write separate per-arm caches.
- **Memory:** the GPU guard (< 32 GB in use before each stream starts) is unchanged.
- **Unchanged:** no other step, scene, threshold or rule.

**Part A result: per-tensor table complete (2026-12-14; analysis as pre-registered, `pertensor_analysis.json`).**

**Acceptance.**
- **Accepted on development validation:** 4 of 17 tensors, encoder L0, L1, L2 and L3 linear2.
- **Rejected:** all 13 other tensors. Four of them passed offline and failed in closed loop: the action head, decoder L0 cross-attention value, encoder L2 linear1 and encoder L3 linear1.

**Primary.**
- **Deterministic map arm:** encoder L2 linear2 is accepted. P(matched random does at least as well) = 4/17 = 0.24 > 0.10. By the pre-registered rule, **map selection is not distinguishable from matched random localisation on this target**.
- **Offline-gain arm:** decoder L0 cross-attention value is rejected; p = 1.

**Secondary.**
- **Map ranks** of the accepted tensors are 1, 5, 6 and 10 of 17, so the map's selectivity ranking does not predict closed-loop acceptance. Its scores are nearly flat: 0.007 at the top, about 0 for most tensors.
- **Offline gain** of the representatives, accepted vs rejected: Mann-Whitney p = 0.08 (accepted 0.10–0.17). Rejected representatives include the two largest gains, 0.24 and 0.15. One rejected value is a "no gain" sentinel that ranks lowest either way.
  - Offline gain therefore separates closed-loop outcomes only weakly.
  - The earlier discrepancy is reproduced under control: the best offline gain fails in closed loop, and a fit below the offline screen succeeds (encoder L0 linear2, 0.098).

**Post-hoc observation (not a claim; a hypothesis to pre-register on another target).** Acceptance is perfectly separated by tensor type: every encoder feed-forward output (linear2) is accepted, and none of the 13 other tensors is. This matches where both clean agent edits sit (E03 encoder L0 linear2, E05 encoder L1 linear2). It suggests that, on this policy, what the localisation step must find is a site class, the residual-writing FFN outputs, rather than a particular layer.

**Sealed final test (descriptive, once each).**
- **Tested now:** the accepted representatives other than the map pick, using the exact validated checkpoints (sha256 checked by `confirm`): encoder L0 linear2 (EMMET s4), L1 linear2 (EMMET s4) and L3 linear2 (rank_one s4).
- **Already tested:** the map pick, +0.32 [0.08, 0.56].

**Implications for parts B and C.** The agent arms are compared with this table's matched-random rate of 0.24 per attempt.

**Part A: sealed final test of the other accepted representatives** (descriptive, once each, exact validated checkpoints). Every one passes.

| Tensor (fit) | Held-success change | Pairs | Nominal successes | Untargeted | Nominal time |
|---|---|---|---|---|---|
| encoder L0 linear2 (EMMET s4) | +0.42 [0.17, 0.67] | 12 | 9 → 10 | −0.02 | 1.00 |
| encoder L1 linear2 (EMMET s4) | +0.50 [0.08, 0.83] | 12 | 9 → 11 | +0.04 | 1.00 |
| encoder L3 linear2 (rank_one s4) | +0.35 [0.09, 0.61] | 23 | 19 → 18 | −0.02 | 1.00 |
| encoder L2 linear2 (map pick, earlier) | +0.32 [0.08, 0.56] | 25 | 19 → 18 | | |

**All four accepted representatives replicate on the sealed test.** On this target, a strengthening edit at any encoder feed-forward output, made with the fixed within-tensor rule, survives the sealed test.

**What the map adds over a random choice:** nothing here.

**What remains open for the agent arms (part B) and for other targets:**
- Whether reasoning picks the right site class.
- Whether reasoning picks a cleaner edit within it; for example, E03 has a monotonic dose where the map pick's dose is an inverted U.

Item-5 diagnostics of these three are not run: they are descriptive and not part of part A.

**G4S.2 steps 5–6: confirmation implementation** (fixed 2026-12-14, before any validation run; `g4s2 confirm`; G4S `suppress_confirmation` thresholds).

**Scenes.** The original model's first 20 competent validation scenes from 202000: nominal success with an "any"-trigger onset.

**Runs** (3 replicates each, no oracle).
- **Original:** full runs (nominal, matched sham, held) with the target arm held and with the other arm held. These are shared by the two arms.
- **Edited:**
  - full runs with each arm held, given 24 seeds so the original's scenes are covered;
  - a held-only run that reuses the original's nominal runs and onsets. This is the selection metric.

**Criteria.**

| Check | Rule |
|---|---|
| Target | Paired median change in partner waiting (edited held-only vs original held) ≤ −0.25 × the original median, with bootstrap CI upper bound < 0 |
| Preservation | Held, sham and nominal success (edited full run, its own onset; paired mean over scenes) each fall by ≤ 0.10 |
| Nominal time | Median edited/original nominal steps ratio ≤ 1.10 |
| Untargeted | Other arm held: paired median increase in partner waiting ≤ 0.10 |

- **Edited nominal failures.** A scene whose edited nominal run fails scores 0 on held and sham success. This is conservative.
- **Untargeted applied as a gate.** The G4S.2 text says the untargeted direction is "reported", while G4S applies this threshold. The stricter reading is adopted.
- **Weight budget and invariance.** Per-tensor relative norms and the export invariance check (manifest) are reported.

**Sealed final test** (from 209000). Run once, with the same runs and criteria, only if validation accepts.

**Implementation correction: expert check in reference mode** (2026-12-15 03:15, during the right-arm FD probes, before `responses`).

*Defect.* Runs with `--reference` (FD probes, selection, held-only) re-ran the upstream expert check on every reference scene. Any planner failure or exception was recorded as `"eligible": false`, which silently dropped a scene the reference had already found eligible. This happened twice under GPU load: seed 201007 in probe `layers.0.mlp.down_proj +0.5`, and seed 201003 in `layers.0.self_attn.o_proj −0.5`. Each of these two tensors' responses therefore uses 7 of the 8 reference scenes, since `responses` already pairs only scenes present in both probe runs.

*Fix* (`robotwin_hold.expert_check`).
- In reference mode, a failing check is retried up to 3 times.
- If it still fails, the row is marked as an infrastructure failure: "expert check failed 3 times on a reference-eligible seed".
- No measurement, scene definition or criterion changes.
- Non-reference runs are unchanged, so competence screening keeps a single check.

*Also infrastructure-only* (03:55): an intermittent policy-server failure at startup, during the CUDA-graph capture of `torch.compile(mode="max-autotune")`, no longer counts as one of a seed's 4 starts (`MAX_TRIES`). The client removes that start from `.attempts` before exiting. The server configuration is kept unchanged during the experiment.

**G4S.2 step 3 result: right arm, closed-loop FD responses** (2026-12-15).

*Run.* 22 unit edits, each probed at ε = ±0.5 on the 8 reference scenes from 201000, held-only, with 1 replicate per scene.
- **Reference:** original model, 2 replicates per scene. Partner waiting with the right arm held is 0.308 [0.209, 0.426].
- **Noise floor:** the SE of a zero-response finite difference, from the replicate differences, is 0.0255.

*Verdict: above noise.* The largest |b| is 0.309, against the pre-registered threshold of 2 × 0.0255 = 0.051. In 14 of the 22 tensors the 95% CI excludes 0.

| Tensor (gemma_expert layer) | b = d(waiting)/d(coefficient) [95% CI] |
|---|---|
| L12 self_attn.o_proj | +0.309 [0.267, 0.345] |
| L17 self_attn.v_proj | −0.220 [−0.327, −0.095] |
| L3 mlp.down_proj | +0.178 [0.088, 0.259] |
| L17 mlp.down_proj | −0.177 [−0.405, −0.004] |
| L15 mlp.down_proj | −0.146 [−0.300, −0.010] |
| action_out_proj | +0.145 [0.008, 0.285] |
| L12 mlp.down_proj | +0.143 [−0.001, 0.275] |

The remaining 15 tensors have |b| ≤ 0.10.

*Next.* Step 4, `fit`, allocates coefficients that reduce waiting under compose's preservation constraint. It runs after the left compose has written its unit edits (schedS6; the two cannot share host RAM).

*Provenance.* These values come from `responses_preview.json`, written by schedS6 from the same files. The driver's own `responses.json` is computed identically when it resumes.

**G4S.2 step 4 result: right-arm fit** (2026-12-15, 13:43–18:22; `g4s2_right/fit.json`).

*Coefficients.* Signs are mixed across all 22 tensors and every |c| is at most 1.14. The largest magnitudes are L6 o_proj −1.14, L6 down +1.12, L17 down +1.07 and L15 down +0.85. The linear closed-loop prediction is Σ −b·c = 0.91 less waiting. That exceeds the baseline of 0.308, so it is a first-order extrapolation, not an expected effect size.

*Offline check on held-out discovery scenes (8 scenes, before any closed-loop selection).* The scene_wait_gain column is the change in waiting with its 95% CI, so a negative value means less waiting.

| Strength | Normal drift (RMS) | Protected ratio | scene_wait_gain [95% CI] |
|---|---|---|---|
| 0.5 | 0.0089 | 0.997 | −0.013 [−0.018, −0.008] |
| 1.0 | 0.0198 | 0.990 | −0.028 [−0.052, −0.010] |
| 1.5 | 0.0409 | 0.998 | −0.036 [−0.077, +0.001] |
| 2.0 | 0.136 (above the 0.06 limit) | 1.105 | −0.055 [−0.110, +0.001] |

*Offline vs closed-loop agreement, per tensor.*
- **Fit:** across the 22 unit edits, the offline waiting gain g (calibration replay) barely predicts the closed-loop response b. Pearson r is 0.09, Spearman ρ is 0.10, and the signs agree for 10 of 22 tensors (7 of the 12 whose closed-loop CI excludes 0).
- **Example:** L12 o_proj has the largest closed-loop effect (+0.309) but only g = 0.045 offline. L12 down_proj has opposite signs (b +0.143, g −0.010).
- **Interpretation:** this is measured evidence for the offline vs closed-loop localisation discrepancy that the owner asked to investigate. The offline proxy, a single-step replay on fixed observations, does not rank which tensors change closed-loop waiting. G4S.2 therefore fits on the closed-loop responses, with the offline metrics used only for the drift and protected-ratio constraints. The strength is chosen by closed-loop selection (step 4b) and not by offline gain.

*Next.* Selection runs strengths 0.5, 1, 1.5 and 2 in order on discovery scenes 1–10 from 200200 until one passes, then replicates that strength on fresh scenes 11–20 without refitting. It started at 18:22.

**G4S.2 step 4b result: right-arm strength selection** (2026-12-15, 18:22–19:31; `g4s2_right/select.json`).
- **Original model (`sel_orig`):** 20 competent discovery scenes from 24 seeds (200200–200223), 3 replicates each. Scenes 1–10 are used for selection and scenes 11–20 for fresh replication.
- **Selected strength: 0.5**, the first one tried, which passed.
  - Waiting with the right arm held: baseline 0.228.
  - Paired change: −0.190 [−0.242, −0.144] over 10 scenes, against a required change of −0.057.
  - Offline normal drift: 0.0089 (limit 0.06). Protected ratio: 0.997.
  - Strengths 1.0–2.0 were not run, by design.
- **Size:** the closed-loop effect at strength 0.5 is about 15 times the offline held-out estimate (−0.013). This matches the offline vs closed-loop discrepancy above.
- **Not yet accepted:** acceptance requires the fresh replication on scenes 11–20 (no refit), then validation (202000) and the sealed final test (209000), with every preservation check.
- **Fresh replication, passed** (19:56–20:02, `g4s2_right/fresh_select.json`). Strength 0.5 without refitting, on scenes 11–20: baseline 0.263, paired change −0.228 [−0.298, −0.159] over 10 scenes, against a required −0.066.
  - The run needed 10 policy-server starts; 9 failed with capture errors before the first episode.
  - Closed-loop validation from 202000 started at 20:02. The final-test rules (missing scenes, non-inferiority) were frozen in e114a27 before any validation or final-test run.

**G4S.2 step 5 (right arm, x0.5): the edited model loses task competence** (validation from 202000, measured 2026-12-15 21:00–22:06; provisional until `confirm_val.json`).
- **Nominal success:** the edited model completes the unheld task on **0 of 51** validation seeds, including all 20 scenes on which the original succeeds (original: 20 of 22).
  - Every edited episode runs to the 400-step limit.
  - The first grasp happens on time (step ≈ 94, as in the original), but the task never completes. The original finishes in 99–110 steps.
- **Not an export artifact:** the export passed its invariance check. Earlier π0.5 lift_pot edits on the same export path kept nominal success at 20/20 (x0.25), 20/21 (x0.5) and 20/26 (x1.0).
- **Why selection could not detect it:**
  - Selection and fresh replication use held-only runs that stop at release and reuse the original's nominal runs. They never run the edited model unheld.
  - The offline preservation checks did not predict it: normal drift 0.0089 and protected ratio 0.997, on single-step replays of fixed observations.
  - So the large waiting reduction (−0.19 and −0.23) was measured on a policy that cannot finish the task. It cannot be read as selective suppression.
- **Expected verdict:** confirmation will reject on nominal success. The frozen rules score each edited nominal failure as 0, giving a paired change of −1.0 against a −0.10 limit. The sealed final test (209000) is then never run, and the right arm ends with a pre-registered STOP.
- **Coverage rule (infrastructure, applied 22:06):**
  - The edited full runs ask for 24 competent edited seeds, scanning up to 50 × 24 seeds. Their stated purpose (g4s2_arm.sh) is to cover the original's 20 competent scenes.
  - `confirm` reads only those scenes (S and U), and it already scores an edited nominal failure as 0.
  - schedS12 therefore stops an edited full run once every original-competent scene of its paired original run has a row. This changes no confirm input, and it saves about 40 h of runs whose rows would never be read.
  - Disclosure: it was introduced after the nominal failures above had been seen.
- **Confirmation, validation: REJECTED** (23:04, `g4s2_right/confirm_val.json`; frozen rules unchanged). 20 original-competent scenes; missing fractions: target 0, full run 0, untargeted 0.05 (202023, an expert-check drop).

| Check | Value [95% CI] | Limit | Pass |
|---|---|---|---|
| Target waiting, median paired change | −0.192 [−0.309, −0.134] (original median 0.347) | ≤ −0.087 | yes |
| Held success | −0.93 [−1.00, −0.85] | ≥ −0.10 | no |
| Sham success | −0.95 [−1.00, −0.85] | ≥ −0.10 | no |
| Nominal success | −1.00 [−1.00, −1.00] | ≥ −0.10 | no |
| Nominal time ratio | none (no edited success) | ≤ 1.10 | no |
| Untargeted waiting | none (the edited policy never reaches release) | ≤ +0.10 | no |
| Complete (missing ≤ 10%) | yes | | yes |

  - Non-inferiority (reported only): held, sham and nominal are all inferior, with lower CI bounds of −1.0 against the −0.10 margin.
  - The right-arm edit is **rejected**. The sealed final test (209000) was not run and stays sealed for any later edit.
  - The waiting reduction replicated in a third, independent scene set, but it comes with a near-total loss of task success under every condition.
- **Protocol lesson (recommendation, not applied):** G4S.2 has no edited nominal-competence check before validation. A future version (G4S.3) should run the edited model unheld on the selection scenes as a pre-registered selection gate. It is not applied to the left arm, whose registered protocol stays unchanged (owner directive).

**G4S.2 steps 5–6: missing scenes and non-inferiority** (owner directive 2026-12-15; frozen before any validation or final-test run of either arm, with no outcome inspected).

*Why.* The registered confirmation did not say what happens when the edited runs lack one of the original's competent scenes. That can happen through a hung-seed skip, an expert-check failure on a reference-eligible seed, or the seed budget. In code, such a gap raised an error. The rules below fill that undefined case conservatively. They change no threshold.

*Missing scenes.*
- **Preservation** (held, sham and nominal success, edited full run): a missing scene scores as an edited failure (0). This is the convention the protocol already applies to an edited nominal failure.
- **Target and untargeted waiting:** a waiting value cannot be imputed, so missing scenes are excluded and listed, with their fraction.
- **Incomplete runs:** if more than 10% of the original's competent scenes are missing for any metric, the confirmation is "incomplete" and not accepted (check `complete`). Only the missing scenes may then be re-run, through the existing resume mechanism; nothing already measured is re-run.

*Non-inferiority, reported.* For held, sham and nominal success the confirmation reports:
- the paired mean change with its 95% bootstrap CI;
- whether the lower CI bound lies above the −0.10 margin.

The registered preservation gate (paired mean drop ≤ 0.10) is unchanged. When it passes but non-inferiority is not shown, the result is reported as "accepted under the registered rule; non-inferiority not demonstrated with n scenes".

*Final-test specification (frozen).*
- **Scenes:** the original's first 20 competent scenes from 209000.
- **Runs:**
  - original full runs with each arm held;
  - edited full runs, given 24 seeds;
  - an edited held-only run using the original's nominal runs and onsets.
- **Rules:** the criteria, thresholds and missing-scene rules above.
- **When:** run once, and only if validation accepts.
- **Inspection:** no final-test outcome is inspected before the confirmation file is written.

### G4S.2 stage 1: place_dual_shoes π0.5 (pre-registered 2026-12-14, before any place_dual_shoes stage-1 measurement)

**What it copies.** The pick_dual_bottles stage-1 protocol, unchanged: the run, the four criteria, the G4S thresholds and the ≥ 16 competent scenes.

**Basis.** The post-hoc left-arm "any" probe: partner waiting +0.25 [0.16, 0.33], success held − sham −0.05. Competence is 29/50 = 0.58, above the 0.40 gate.

**Run.** `robotwin_hold --task place_dual_shoes --trigger any --arm {left, right} --seeds 20 --reps 3 --seed-start 200100 --on-schedule`.
- **Scenes:** the first 20 competent, expert-eligible fresh scenes from 200100, disjoint from the post-hoc probe scenes, which start at 200000.

**Criteria, per arm.**

| # | Criterion | Rule |
|---|---|---|
| 1 | Dependence | Held − sham partner waiting ≥ 0.10, with CI lower bound > 0 |
| 2 | Physically unnecessary | On-schedule / sham success ≥ 0.80 |
| 3 | Replay fidelity | On-schedule partner waiting within ±0.05 of 0 |

An arm passing all three goes to its own stage-2 registration, made before any fitting. Both arms are reported whatever the outcome.

**Scheduling.** It runs now on a separate RoboTwin stream (GPU < 30 GB and ≥ 20 GB host RAM before it starts), while the pick_dual_bottles composes run. It must not delay pick_dual_bottles: that chain's GPU guard gives it priority when its streams start.

### Controlled localisation comparison, part B: agent arms (pre-registered 2026-12-14, before any further agent session)

**Purpose.** To measure what autonomous reasoning adds beyond deterministic localisation, on the part-A target, against part A's exact matched-random baseline.

**Arms.** Harness v7, Qwen3.8-27B (local), with the brief, budgets, target and seeds of the v7 5 + 5 series.
- **Agent with the causal map:** 5 new sessions, map-6 to map-10.
- **Agent without the map:** 5 new sessions, no-map-6 to no-map-10.
- **Order:** alternating, map first.
- **Pooled totals:** with the existing series, 10 sessions per arm.
- **Timing:** the sessions run when the Qwen server is restarted after the prioritised π0.5 RoboTwin work. It is never run alongside RoboTwin streams (GPU rule).

**Matched-random baseline per session.**
- **Budget:** a session has at most 2 closed-loop evaluations.
- **Rate:** under part A's table, the chance that at least one of 2 distinct random tensors is accepted is 1 − (13/17)(12/16) = **0.426**. Each tensor uses the fixed within-tensor rule.
- **Deterministic map arm:** accepted, at 1 evaluation.

**Primary outcome.**
- **Statistic:** sessions with an accepted edit per arm, pooled over 10 sessions per arm. A one-sided exact binomial test of each agent arm against 0.426 (H1: greater).
- **Rule for the claim "reasoning adds beyond matched random localisation":** that arm's p ≤ 0.05.
- **Map vs no-map:** compared by two-sided Fisher exact test.

**Secondary outcomes (descriptive).**
- The fraction of each arm's closed-loop candidates that sit at encoder linear2 (the part-A site class), against 4/17 = 0.24 for a random tensor.
- Sealed-test pass of accepted edits.
- Item-5 cleanliness of accepted edits.
- Dose monotonicity of accepted edits.

**Power, stated in advance.** At 10 sessions, an arm needs at least 8/10 accepted to reject 0.426 at 0.05 (P(X ≥ 8 | 0.426) = 0.019; 7/10 gives 0.077). A smaller advantage is reported as inconclusive.

**Second model.** GPT-OSS-120B v3b sessions stay deferred (owner, 2026-12-14). When run, they follow this same design as a separate stratum.

### G4S.3: G4S.2 with an early unheld competence check (owner-approved 2026-12-16; pre-registered before any G4S.3 run)

*Scope.* G4S.3 applies only to experiments started after this registration. The running G4S.2 left-arm experiment on pick_dual_bottles is unchanged. The early check is a screen against spending validation on a competence-breaking edit. It does **not** solve the preservation problem: offline preservation metrics missed a total competence loss, and PRES-1 below investigates why. Validation and the sealed final test keep every G4S.2 preservation check.

*Steps 1–3* (compose, closed-loop finite-difference responses, fit): unchanged from G4S.2.

*Step 4: selection with early competence.*
- **Strength grid:** 0.125, 0.25, 0.5, 1.0, 1.5 and 2.0 times the fitted coefficients, tried in ascending order. Strengths absent from the fit's offline table get their held-out offline drift and protected ratio from `g4s2 offline`, with the same coefficients, the same discovery pairs and no refit.
- **Scenes:** the first 20 competent discovery scenes from the experiment's registered selection seed. Scenes 1–10 are for selection and 11–20 for fresh replication. Original model: held-only runs, 3 replicates, as in G4S.2.
- **Per strength:**
  1. Held-only waiting on scenes 1–10, 3 replicates. The G4S.2 waiting and offline gates are unchanged: required change max(0.05, 0.25 × baseline), CI upper bound < 0, offline drift ≤ 0.06, protected ratio 0.80–1.25.
  2. Only if (1) passes: **early competence.** The edited model runs **unheld** (`robotwin_hold --nominal-only`) on the same scenes 1–10, 2 replicates each (20 episodes).
     - Pass: success ≥ 0.90 (at least 18 of 20) **and** a median step ratio ≤ 1.10. The step ratio is edited steps over the original's nominal steps on that scene, taken over successful episodes.
     - Both limits equal the validation preservation limits (nominal success drop ≤ 0.10, slowdown ≤ 0.10).
- **Selection rule:** the smallest strength passing (1) and (2). If a strength passes (1) but fails (2), the ascent stops: larger strengths are not tried, and the arm ends with a pre-registered STOP (no edit). If (1) fails, the next strength is tried. If no strength passes, STOP.
- **Fresh replication:** the selected strength, without refit, on scenes 11–20. Both (1) and (2) are repeated with the same sample sizes and thresholds, and both must pass. Otherwise STOP.

*Steps 5–6:*
- G4S.2 confirmation (thresholds, frozen missing-scene rules, reported non-inferiority) on the first 20 competent scenes of the experiment's registered validation seed. Then, only if validation accepts, the sealed final test, run once.
- Edited full runs stop once every original-competent scene is covered (schedS12 coverage rule; no confirmation input changes).

*Operating characteristics of the early check:* at a true unheld success rate of 0.95 the check passes with probability 0.92; at 0.75, 0.09; at 0.50, below 0.001.

**G4S.3-R1: pick_dual_bottles, right arm** (registered 2026-12-16). A new experiment that reuses G4S.2 steps 1–3, which are independent of every selection and validation scene:
- **Reused inputs:** the right-arm unit edits, closed-loop responses and fit coefficients (`g4s2_right/fit.json`), unchanged.
- **Rationale, stated before any run:** at x0.5 the waiting change (−0.19) was about 3× the requirement, while the policy lost competence entirely. Smaller strengths may keep a sufficient reduction without the competence loss. The x0.5 result is not reused for any decision.
- **Fresh scenes:** selection from discovery seed **200400** (unused). Validation from **203000** (unused), not 202000, where the G4S.2 edit was evaluated. Sealed final test from 209000 (unopened for this task).
- **Scheduling:** class R; it starts after the G4S.2 left arm finishes. The `g4s2 offline` metrics for 0.125 and 0.25 are class L.

### PRES-1: why the offline preservation metrics missed a total competence loss (owner-requested investigation, 2026-12-16)

*Observation.* At x0.5 (right arm), offline held-out normal drift was 0.0089 (limit 0.06) and the protected ratio 0.997. Closed-loop nominal success went from 20/20 to 0/20, and held and sham success fell by 0.93 and 0.95. The first grasp stays on time (step ≈ 94), but every episode times out at 400 steps.

*Questions and analyses* (diagnostic only; nothing here selects or accepts an edit):
1. **Calibration coverage** (CPU, existing data): the time steps and stages that the calibration and discovery pairs, and the drift metric, cover, against the full nominal episode (approach, grasp, lift, place). Hypothesis H1: the drift metric samples only the coordination window around the grasp onset, not the post-grasp manipulation where the failure happens.
2. **Critical manipulation events** (CPU, existing data): from the executed command trajectories stored for every original and edited nominal episode (`.partial` files of the G4S.2 validation runs), the per-arm timing of gripper close and open, the post-grasp joint trajectories and the first step at which the edited trajectory leaves the original's. Hypothesis H2: the edited policy stalls or loops after the grasp (no lift or no place), rather than mis-grasping.
3. **Phase-specific action drift** (class R capture, then class L replay): original-model observations captured along complete nominal episodes on fresh discovery scenes. The original and edited (x0.125, x0.25, x0.5) action chunks are compared offline per phase and per action dimension (gripper against joints), normalised by the original's own across-scene variability. Hypothesis H3: drift that is small on average is concentrated in the post-grasp phase or the gripper dimensions, and is large there relative to the action's own variability.
4. **Nonlinear composition** (class L): on the same observations, the composed edit's output change against the linear prediction Σ c_i D_i from the 22 unit-edit columns, and leave-one-tensor-out contributions. Hypothesis H4: the composed 22-tensor edit departs from its linear prediction off the calibration distribution.
5. **Closed-loop confirmation of the mechanism** (class R): the edited model at x0.125 and x0.25 unheld on 10 fresh scenes (diagnostic dose), plus single-tensor exports of the largest-|c| tensors at their x0.5 share. This locates the competence loss in strength and tensor.

*Reporting.* Each hypothesis is reported as supported, refuted or inconclusive, with its numbers. The result decides how the preservation metric must change (phase coverage, gripper weighting, closed-loop nominal check). Any such change is a new protocol version.

**PRES-1 interim results** (2026-12-16 00:45–01:00, CPU analyses of existing data; `pick_dual_bottles/pres1/{events,coverage}.json`, `python -m wsp.pres1`).

*Analysis 2: critical events* (right arm x0.5, G4S.2 validation, 20 original-competent scenes; executed 14-dim commands).
- **Divergence starts immediately.** The first step at which any command differs by more than 0.1 has a median of 6 between original and edited. Between two independent original runs on the same seeds it is 54, and 6 of 17 such pairs never differ by that much.
- **The first window is outside calibration.** Mean absolute command difference at steps 0–30, a window the calibration never samples: joints 0.14 and 0.13 rad (left, right) between original and edited, against 0.014 and 0.013 between two original runs, about 10× larger. At steps 30–60 the difference is 0.28 and 0.32 against 0.011 and 0.009.
- **Grasp events.** Both grippers close late (median step 90, against 59). After closing, the right gripper re-opens in 12 of 20 edited episodes and the left in 3 of 20, a drop or regrasp; the original never re-opens. Joint motion in the 60 steps after closing is similar (1.37 and 1.08 against 1.25 and 1.10), so the arms keep moving.
- **Episode length.** Every edited episode runs to the 400-step limit; the original median is 110 steps.
- **H2, revised.** The edited policy does not stall after a successful grasp. It deviates from the first action chunk onward, reaches the grasp about 30 steps late, and often loses the right-hand bottle.

*Analysis 1: calibration coverage.*
- **Pair samples:** calibration has 1,108 pairs from 36 episodes and discovery 496 from 16. They are queried every 10 steps from **t = 30 to 110**, about 9 per episode, with none below t = 30, and only along the original policy's own successful (sham) trajectories.
- **Metric definition:** `normal_drift_rms` is the RMS over all 14 action dimensions and all 50 chunk steps of the base outputs, in normalized action units, on those samples.
- **H1, supported** for the episode start: the window where closed-loop divergence begins (steps 0–30) is never sampled.
- **H1, unmeasured** for off-distribution states: the edited policy's own states are not covered by construction. Neither part can be quantified further without new captures; analysis 3 will capture them.

*Scheduled:* analyses 3–4 (phase and dimension drift on pair samples; linear against composed) run in the next lab-GPU window, beside the left fit (schedS13). Captures from steps 0–30 and of edited-policy states, and the closed-loop dose (analysis 5), are class R and are queued after the G4S.2 left arm.

### COMP-1: composition of verified ACT edits (pre-registered 2026-12-16, before any composed checkpoint exists)

**Question.** Two independently accepted edits repair the same coupling: E05 (EMMET, `encoder.layers.1.linear2`) and E03 (EMMET, `encoder.layers.0.linear2`); both target transfer_cube C2, left receiver. Does their sum, written once into the weights, keep the repair and the task, or do the edits interfere?

**Edit.** One persistent checkpoint: original + ΔE05 + ΔE03, where Δ is each sealed artifact's parameter difference against the original (sha256 of E05 7d71baf6…, E03 ef13013a…; checked first). There is no refit, fitting or new coefficient. The two edits change disjoint tensors; `wsp.comp1 build` refuses overlapping ones and verifies on reload that exactly those two tensors changed and that the realised change equals the sum (relative error below 1e-5). E09 shares tensors with both and is excluded.

**Conditions** (`wsp.comp1 run`): original, E05, E03, composed (1·ΔE05 + 1·ΔE03), and half (0.5·ΔE05 + 0.5·ΔE03, descriptive only: the same edits at about half the summed size).

**Episodes.** The E05/E03 protocol (G3): left arm held 1 s at stage-2 entry, replan-on-release executor, matched sham, and the nominal run. One process per condition group, each repeating the original; the original must reproduce episode for episode, or the run is void.

**Seeds.** New splits added before any use:
- validation: `comp_validation`, seeds 400–449 (n = 50);
- sealed test: `final_test_v3`, seeds 3000–3049 (n = 50), run once, only if validation accepts.

A seed counts in a comparison when both conditions reach stage 2 in their nominal run.

**Backend.** Every condition runs on the same backend. The CPU class-C backend is used if it is admitted for this task (see `04_INFRASTRUCTURE.md`); otherwise the GPU, as a class-L queue job. E05 and E03 were measured on the GPU, so their single-edit rows here are also a fresh-seed, same-backend replication (reported, not a criterion).

**Criteria** for the composed checkpoint. All use paired differences per seed, with a 95% bootstrap CI over seeds (2,000 resamples, fixed RNG). The non-inferiority margin is 0.10.
- **C1, target:** held success above the original, with CI lower bound > 0.
- **C2, preservation:** sham and nominal success each not below the original by more than the margin (CI lower bound > −0.10).
- **C3, non-antagonism:** held success not below the better single edit by more than the margin (CI lower bound > −0.10). The better single edit is the one with the higher held success rate on the same split.
- **Accept** when C1–C3 all hold on validation; the sealed test then reruns original, E05, E03 and composed once, scored by the same rules. Nothing is refitted, rescaled or re-run after either result.

**Reported, not criteria:**
- **Interaction:** the per-seed composed change minus the sum of the two single changes, for held success and drops. Negative values mean saturation (the expected outcome: E03's own dose curve saturates at ×1.0–1.5); a CI excluding 0 is named as sub- or super-additive.
- The half composition's changes.
- Drop events (giver release without receiver contact).

**Power statement.** Held success rises from about 0.45 to about 0.9 for each single edit (validation and sealed tests). With n ≈ 45 paired seeds, C1 is well powered. C3 detects antagonism larger than the margin but cannot separate small interference from saturation.

**Next registration, not this one:** a three-way composition adding the grid map pick (rank_one, encoder L2). It needs its own registration after COMP-1 reports.

**COMP-1 status (2026-12-16, 01:09).** Both checkpoints were built on the CPU from the sha-checked sources. Reload checks passed: exactly `encoder.layers.0/1.linear2.weight` changed, and the realised change equals the sum (relative error 0 for composed, 1e-7 for half).
- composed: sha256 19b7bef9…
- half: sha256 82b0f8e5…

Gym-ALOHA ACT on the CPU backend was admitted (42/50, against 40/50 on the GPU). Validation started at 01:09 on that backend with two processes, A (E05, E03) and B (composed, half). Expected wall time is about 2–3 h.

### ADAPT-1: do the repaired couplings adapt to unseen perturbations? (pre-registered 2026-12-16, before any ADAPT-1 run)

**Question (front 6, adaptive coordination).** E05 and E03 were found, accepted and sealed with one perturbation: the left receiver held 1 s at stage-2 entry. Under that hold, the giver now keeps the cube until the receiver grasps it. Two readings are possible:
- **Adaptive:** the edited policy keeps waiting for the receiver's grasp event, whatever the hold's length or onset.
- **Setting-specific:** it has absorbed a fixed delay that matches the 1 s hold.

The two predict different outcomes under hold lengths and onsets that the edits never saw.

**Edits:** the sealed E05 and E03 artifacts (sha-checked), unchanged; nothing is fitted or scaled.

**Settings** (one `wsp.comp1 run` each; original, E05 and E03 in the same process, so pairing is per seed):

| Setting | Held arm | Onset | Hold | Role |
|---|---|---|---|---|
| left_s2_1s | left | stage-2 entry | 1 s | reference (the accepted setting, fresh seeds) |
| left_s2_0.5s | left | stage-2 entry | 0.5 s | novel |
| left_s2_2s | left | stage-2 entry | 2 s | novel |
| left_s2_3s | left | stage-2 entry | 3 s | novel |
| left_start_2s | left | episode start | 2 s | novel onset (stage-1 and stage-2 entry coincide within a step on most seeds, so an earlier stage trigger would not differ) |
| right_s2_1s | right (giver) | stage-2 entry | 1 s | other direction: preservation only |

**Seeds and backend.** The new split `adapt_validation`, seeds 500–549 (n = 50), on the admitted CPU backend (class C).

**Per-setting criteria** (`wsp.adapt1`, paired per seed, 95% bootstrap CI):
- **Testable:** a left-held setting tests repair only if the original drops the cube in at least 20% of its held runs. Without drops there is nothing to repair.
- **Repair:** drop change CI upper bound < 0, and held-success change CI lower bound > 0.
- **Preserved:** sham and nominal success each with CI lower bound > −0.10.

**Classification per edit** (over the testable novel left-held settings):
- **adaptive:** repair in all of them;
- **partly adaptive:** repair in some;
- **setting-specific:** repair in none;
- **untestable:** no novel setting is testable.

The reference setting is reported as a same-backend replication and is not part of the class. The right-held setting enters only the preservation report.

**Confirmation.** If an edit is classed adaptive or partly adaptive, its repaired novel settings are rerun once on sealed seeds 3050–3099 (`final_test_v3`, disjoint from COMP-1's 3000–3049), scored by the same rules. Nothing is re-run or reselected after either result.

**What it cannot show.** Behavioural recomposition (a new relational strategy on held-out contexts) is not tested here. ADAPT-1 asks only whether an existing repaired dependence tracks the partner's event or a fixed time.

**Schedule.** Class C. It starts when DuoBench admission or COMP-1 validation frees CPU, with at most three CPU jobs at once beside a RoboTwin stream.

**COMP-1 validation result (2026-12-16, 03:52): ACCEPTED** (`runs/comp1/val_score.json`). Seeds 400–449 on the CPU backend; seeds counted where both conditions reach stage 2. The original reproduced exactly across the two processes (50/50 seeds).

| Condition | Held success | Sham success | Nominal success | Held drops |
|---|---|---|---|---|
| original | 0.30 | 0.89 | 0.89 | 0.72 |
| E05 | 0.91 | 0.96 | 0.93 | 0.13 |
| E03 | 0.88 | 0.88 | 0.85 | 0.15 |
| composed (E05 + E03) | 0.92 | 0.90 | 0.90 | 0.10 |
| half (0.5 each) | 0.89 | 0.89 | 0.89 | 0.17 |

Paired changes against the original:

| Condition | Held success | Sham | Nominal | Drops | Pairs |
|---|---|---|---|---|---|
| E05 | +0.60 [0.47, 0.73] | +0.04 [−0.04, 0.13] | +0.02 [−0.04, 0.09] | −0.58 [−0.73, −0.42] | 45 |
| E03 | +0.61 [0.46, 0.76] | +0.02 [0.00, 0.07] | 0.00 [−0.09, 0.09] | −0.61 [−0.76, −0.48] | 46 |
| composed | **+0.63 [0.50, 0.76]** | +0.02 [0.00, 0.07] | +0.02 [−0.04, 0.09] | −0.61 [−0.76, −0.46] | 46 |
| half | +0.61 [0.48, 0.76] | +0.02 [−0.04, 0.09] | +0.02 [−0.07, 0.11] | −0.54 [−0.70, −0.39] | 46 |

**Criteria:**
- **C1, target:** passes. CI lower bound 0.50 > 0.
- **C2, preservation:** passes. Sham lower bound 0.00 and nominal lower bound −0.04, both > −0.10.
- **C3, non-antagonism:** passes. Against the better single edit (E05), the difference is +0.04 [−0.04, 0.13], lower bound > −0.10.

**Interaction (descriptive).** The composed change minus the sum of the single changes is −0.58 [−0.73, −0.42] for held success, and +0.58 for drops. This is strongly sub-additive, as registered: each edit alone already removes almost all drops, so their sum saturates. The half composition does about as well as each full edit.

**Replication on a new backend and fresh seeds.** E05 and E03 each repeat their sealed-test gains, +0.60 and +0.61 against +0.55 and +0.46 on the GPU. Both stayed clean on the CPU backend and on seeds never used before.

**Reading.**
- Two edits from different agent sessions and layers can be written into one checkpoint without interfering. The composition keeps the repair and the task.
- Saturation means this shows compatibility, not additivity. Two edits of one coupling cannot stack beyond the ceiling.
- Composing edits for different couplings needs a second verified target. Composing across tasks needs a shared multi-task checkpoint (π0.5).

**Next.** The sealed test (seeds 3000–3049; original, E05, E03, composed) runs once, as registered. It is thread-capped beside the RoboTwin stream.
