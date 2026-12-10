# 01 — Research charter: editable coordination in frozen bimanual policies

## Question and boundaries
Can a targeted, persistent parameter intervention reorganize the task-conditioned relationship between two arms of an already trained policy, while preserving local motor competence and necessary cooperation? The focus is emergent *coordination*, not generic robot success, speed, language grounding, or an LLM searching randomly for a patch. A working result must connect behavior → evidence of an internal computation → parameter update → predicted action change → actual closed-loop behavior → transfer/preservation.

For a joint policy `πθ(o, qL, qR, g; ξ) → (aL, aR)`, `ξ` denotes any sampling randomness. We want `θ′ = θ + Δθ`, with no target-policy training, architecture additions, external execution correction, or agent calls during edited-policy inference. There is no policy training of any kind: all policies are public pretrained checkpoints (owner directive, 2026-12-09). Forward-only weight construction and numerical solvers are allowed. The Qwen agent proposes and explains experiments; the deterministic compiler and validator decide the actual edit.

### Coordination is task-, phase- and variable-specific
- **Selective independence (primary):** an arm should progress despite irrelevant changes/delays to the other, but should retain collision/contact-related dependence when required. Remove spurious scheduling, not all cross-arm information.
- **Event-gated dependence (second):** the giver's release should depend on the receiver securing the object rather than elapsed time alone; grasp must actually be observable to the policy. Direction reverses if roles reverse and task is feasible.
- **Spatial cooperation (third):** shared-object carrying needs compatible relative grasp transforms and stable object motion, not just correlated arm trajectories. Translation, orientation, support and contact can matter differently.
- **Context switching:** independent reaching can precede a coupled phase; retaining this distinction in one frozen multitask checkpoint is central. Do not impose a permanent master/slave relationship or equal timing.

### Coordination taxonomy (owner, 2026-12-10)
Six operational categories, assigned per task **phase** and allowed to overlap: **C1** independent execution; **C2** event-dependent or sequential coordination; **C3** symmetric spatial cooperation; **C4** asymmetric cooperation; **C5** conflict-aware coordination; **C6** adaptive coordination (changing roles and coupling patterns). Temporal synchrony, event ordering, relative pose, force/load sharing, physical coupling, workspace interference and role assignment are physical coordination **attributes**, not categories. Force/load sharing is evaluated only where simulator measurements and physical modelling support it. Phase assignments live in `configs/tasks.yml` with status `declared` (task semantics) or `verified` (necessity probes).

Physical independence and event necessity are hypotheses to establish from task mechanics, expert behavior and reachable interventions; not labels inferred from task names alone.

### What qualifies as emergence?
| Outcome | Appropriate claim |
|---|---|
| More reliable execution of already successful strategy | Coordination repair |
| Rare pre-edit strategy becomes reliably selected | Latent elicitation |
| Existing components recombine into a previously unobserved relational strategy on held-out contexts | Candidate coordination recomposition |
| Explicit event rule/trajectory written into weights | Rule installation (not spontaneous emergence) |
| Robust new strategy, not specified as action sequence or rule, that transfers and survives controls | Candidate emergent coordination; bounded by available pre-edit evidence |

The strongest claim is not that the network invents new motor competence. Demonstrate context-sensitive selective dependence and transfer before discussing emergence. For pretrained π0.5, unknown training coverage prevents absolute claims about never-seen strategies. For published ACT checkpoints, record their declared training data so held-out combinations can be audited. No claims of first-ever robot WSP or first-ever bimanual policy repair: W14/W16 are close precedents.

## Research hypotheses (falsifiable)
H1. A competent shared policy exhibits measurable unnecessary cross-arm dependence on reachable independent-task states. Its magnitude exceeds natural variation and a time/sampling-matched control.
H2. Some dependency computation is causally accessible in frozen hidden representations; perturbing an identified pathway changes the appropriate arm's action response more than matched random interventions.
H3. A persistent, budgeted edit constructed from dependency-specific contrasts and protected states can reduce unwanted coupling without removing necessary event/spatial coupling.
H4. The same edit (no refit or task-specific mask) transfers to a different task in the same dependency family and/or a novel role/timing context within the same shared checkpoint.
H5. The same *operator*, not necessarily the same weights, works on ACT and π0.5. Separate calibration and architecture adapters are allowed and reported. Cross-model generalization means method transfer, not tensor reuse.

H6. The WSP *algorithm* (contrast/protection construction, compiler, validation protocol) applies unchanged to two embodiments with different arm DoF: dual ALOHA-AgileX (6+1 per arm) and dual Franka Panda (7+1 per arm; the real target platform is dual xArm7, also 7-DoF). This is mandatory. Separate per-embodiment policies, calibration sets and edits are expected. Directly transferring an *identical patch* across embodiments is optional and only meaningful for one shared cross-embodiment checkpoint with a common action space; report it separately and never as evidence for H6.

Null outcomes are valid: no baseline defect, lack of observable information, no separable latent direction, no safe editable direction, a simpler action guard matching performance, or opposite effects on held-out episodes. Record which failed and why.

## Policy architecture decision
Primary target: **one unified dual-arm actor per policy family**, ideally task-conditioned and shared across all selected tasks. Joint observation and joint action generation enable hidden dependence. Both ACT and π0.5 must be instrumented and evaluated in the PoC; they are not interchangeable neural architectures.

- ACT: start with its native joint action projection and verify the real tensor layout. For transfer, use one shared multitask model only if a pretrained multitask ACT exists; never train one. Task-specific checkpoints are acceptable only for initial within-task feasibility, not as evidence of cross-task transfer or preservation of another task.
- π0.5: begin with a compatible released RoboTwin co-trained checkpoint. Prefer native inference and a writable backend; inspect action expert, flow steps, state/instruction normalization and active action dimensions. A plain inference API is not enough for parameter editing. Use a verified writable implementation or parity-checked conversion, not arbitrary approximation.
- Separate independently trained arms: comparison only if feasible and task information matches. An independent pair is expected to fail some necessary interactions. Separate interacting branches (B51/CoDex) provide a structured comparison, not the primary target. Do not spend the entire PoC implementing those methods; use minimal diagnostic baselines and explicitly label proxies.
- A tiny deterministic MLP is a unit test of the compiler, not a third robot policy or headline result.

## Scope of the first prototype
Eight tasks in one simulator, on two embodiments (owner revision, 2026-12-09), phased as three discovery tasks plus family-transfer and preservation tasks. Start with independent delays; progress to necessary event gating and spatial coupling only after measuring real failure modes. Require both target policy families to complete an edit-or-documented-negative outcome on the selected primary problem; the goal is a working targeted edit for both, not a guarantee. Expand only when the basic causal chain is demonstrated. See the benchmark and roadmap for gates.

## Proposed contribution, not established novelty
A coordination-contrast, preservation-constrained **weight allocation** procedure that chooses where and how much of a frozen policy's weights to change using causal response, dependency-specific constraints, and finite-sample feasibility. Unlike generic low-rank repair, the target is a relationship between arm responses in matched counterfactual states, not merely an action label at one state. Unlike a B51-style new interaction architecture, the target is a pre-existing computation. This is a candidate combination to compare against prior WSP/ROME/AlphaEdit/robot repair; a novelty claim requires verifying closest papers and empirical advantage. See `03_METHOD.md`.
