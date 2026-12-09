# 06 — Essential reading and evidence discipline

The attached research review (WSP_review.pdf) is the background bibliography, not a verified claim of novelty. Its entries include discovery leads and cross-references. The references below are the minimum working set, organized around implementation decisions. Read the method, assumptions, actual evaluation and failure cases, not just abstracts. Do not make the PoC wait for the entire bibliography. Before publishing, verify exact titles, versions, results, licensing and competing work. The handoff uses existing report IDs; no claim that every source was freshly full-text checked.

| Priority | Reference | What to extract for implementation |
|---|---|---|
| 1 | B66 [Learn the Task, Not the Schedule](https://arxiv.org/abs/2610.26507) | How demonstration timing creates spurious coupling; intervention and rescheduling controls. Define independence in T01 and phases. |
| 2 | B51 [Decoupled Interaction Framework](https://openaccess.thecvf.com/content/ICCV2025/papers/Jiang_Rethinking_Bimanual_Robotic_Manipulation_Learning_with_Decoupled_Interaction_Framework_ICCV_2025_paper.pdf) | Learned cross-arm feature modulation and separate actors; comparison to changing implicit rather than explicit interactions. |
| 3 | B63 [SimDuoReal](https://arxiv.org/abs/2611.10410) | Object-centric training-induced cooperation; distinguish training from post-training recomposition. |
| 4 | W01 [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) | Direct construction/inspection of weights; separate an agent from the operator. |
| 5 | W14 Repairing Robot Policies with WSP ([research report](https://jstranghoener.github.io/blog/robotic-weight-space-programming/)) | Unused-unit/state-dependent repairs in smaller policies; identify assumptions and transfer limits. Verify primary source. |
| 6 | W16 [Sparks of WSP for Robot Foundation Models](https://arxiv.org/abs/2611.31715) | Most direct π0.5/RoboTwin precedent. Read both positive and failed repairs, paired rescue/harm, exact edit locations, reliance on simulator labels. Already bimanual; novelty cannot be just editing a bimanual robot. |
| 7 | M06 [ROME](https://arxiv.org/abs/2202.05262) | Rank-one updates, localization and preservation assumptions. |
| 8 | M19 [AlphaEdit](https://arxiv.org/abs/2410.02355) | Null-space constraints, finite calibration, full-span limitations. |
| 9 | W08 [Forward-only WSP](https://arxiv.org/abs/2611.34612), W09 [Edits Without Abilities](https://arxiv.org/abs/2611.39858) | Feasibility of deterministic editing and limits of pre-existing representations. |
| 10 | M04 [Causal Abstractions](https://arxiv.org/abs/2106.02997), M11 [Activation Patching](https://arxiv.org/abs/2309.16042), M05 [Toy Models of Superposition](https://arxiv.org/abs/2209.10652) | Intervention design and correlation vs causal mediation; distributed rather than one-neuron-one-skill assumptions. |
| 11 | B41 [ACT](https://arxiv.org/abs/2304.13705), F08 [π0](https://arxiv.org/abs/2410.24164), F11 [π0.5](https://arxiv.org/abs/2504.16054) | Native action generation, chunks, flow dynamics and actual editable modules. Read source code alongside paper. |
| 12 | B67 [Duo](https://arxiv.org/abs/2611.32108), B68 [CoDex](https://arxiv.org/abs/2611.37396), R01 [VLA steering](https://arxiv.org/abs/2509.00328) | Cross-arm attention/messaging, activation-level robotics comparators. |
| 13 | B15 Cooperative Dual Task-Space (Adorno et al., IROS 2010); B31 Coupling Movement Primitives (DOI 10.1109/TRO.2014.2304775) | Absolute vs relative geometry; coupling only when needed. No need to implement dual quaternion Jacobians unless the experiment requires them. |
| 14 | M37 [Provable Repair](https://arxiv.org/abs/2104.04413), M42 [Neural Policy Repair with Preservation](https://doi.org/10.1145/3716550.3722012), M33 [Trajectory-Calibrated Merging](https://arxiv.org/abs/2611.25575) | Safety/preservation and competing policy repair/merging, when claiming novelty. |

## Source check (2026-12-09; full text where marked, otherwise abstract)
Labels: **V** = full text/HTML read, **A** = abstract or listing only. Nothing here is our result.

| Source | Check | What it establishes for this project |
|---|---|---|
| AgentMimic, arXiv 2612.12289 | V | Four LLM roles (network, study, edit, sim-to-real) sharing a claim log with numeric predictions; edits as short programs θ_k = ℰ_k(θ_{k−1}); accept only if no metric worsens; 7.1% of weights changed **plus inserted layers**; proprietary LLMs, one run per setting, no confidence intervals. We borrow the role split, claim log and edit records; we do not insert layers. |
| Sparks of WSP (blog, Takehi et al.) | V | LLM-written weight edits on non-robot nets; capability statement, not a method; preservation asserted, not measured. |
| Repairing Robot Policies with WSP (blog, Stranghöner et al.) | V (part summarized) | Single-arm BC policy; idle-unit edits; fixed-target edits do not generalize (0% at an unseen position). |
| WSP for targeted repair of robot foundation models, arXiv 2611.31715 | A | π0.5 action-expert near-silent neuron repurposing (~0.0002% params); single-arm. Closest VLA precedent. |
| Forward-only WSP, arXiv 2611.34612 | V (part summarized) | Closed-form forward-only operators with retention covariance; single-layer frozen-upstream edits hit a representational floor. No robots. |
| Distilling instructions into weights, arXiv 2611.11894 | V (part summarized) | Ridge key-value edit ΔW = Kᵀ(KKᵀ+λI)⁻¹V on π0.5 VLM MLPs (27/128 → 106/128); action-expert/head edits helped less. Single-arm. |
| Edits Without Abilities, arXiv 2611.39858 | V (part summarized) | Edits change output form, not missing skills; teacher-forced checks overstate quality. |
| Extinguishing the Sparks, arXiv 2612.07194 | A | Counter-evidence: LLM editors often fail to read function from weights alone. |
| Can LLMs debug robots by editing weights?, arXiv 2611.09376 | V (part summarized) | π0.5 token-embedding row edits (0.004%), 86.3% → 92.0% LIBERO, random control n.s. Single-arm. |
| Learn the Task, Not the Schedule, arXiv 2610.26507 | V (part summarized) | Measured spurious cross-arm delay inheritance (π0.5: 2.56 s of a 4 s opposite-arm pause transferred); fixed by data retiming **and retraining**, not editing. |
| Decoupled Interaction Framework, arXiv 2503.09186 (ICCV 2025) | A | Trained architectural decoupling of arms; a structural comparator, not an edit. |
| ROME 2202.05262; MEMIT 2210.07229; AlphaEdit 2410.02355 | V (part summarized) | Closed-form rank-one / multi-layer key-value edits; AlphaEdit's null-space projector gives exact preservation of protected keys. Our operator is in this family; target values in ROME/MEMIT are found by gradient descent, ours are not. |
| Activation patching best practices 2309.16042; VLA steering 2509.00328 | A | Localization depends on metric and corruption choice; VLA steering is inference-time, not persistent. |
| DuoBench 2606.11901 | V (part summarized) | FR3 Duo, MuJoCo/RCS, 11 tasks in 4 coordination categories with stage signals; ACT/π0.5/X-VLA trained on 50 demos/task; 30-step chunks at 30 Hz. |

Gap (verified within this set): no source edits learned cross-arm coordination in a pretrained bimanual policy. The operators are established; the candidate contribution is the coordination contrast, selective protection and response-based allocation, which must still beat simpler baselines.

## Minimum concepts to learn by implementation
1. Task-level coordination: independent progress, necessary temporal/event constraints, relative pose and support. Distinguish a shared goal from causal arm dependence.
2. Joint policy vs two actors; ACT action chunks and flow-based action expert dynamics; action normalization and joint-channel mapping.
3. Matrix products, rank, outer products, thin SVD, pseudoinverse, conditioning, null-space projection, least squares and Frobenius norms. Derive the exact affine edit and when it fails. The toy in method doc should be reproducible by hand.
4. Counterfactual state pairing, probing, activation patching, dose and sign controls; causal claims depend on the intervention validity.
5. Frozen checkpoint writes, low-rank/dense support, finite-difference response, budget-constrained allocation and nonlinear error; explain every edited tensor and predicted physical effect.
6. Closed-loop distribution shift, paired rescue/harm, uncertainty and transfer without refit. Distinguish offline equality from trajectory-level preservation.

## Public infrastructure sources checked for handoff (Dec 2026)
- [RoboTwin official repo](https://github.com/RoboTwin-Platform/RoboTwin), [task index](https://robotwin-platform.github.io/doc/tasks/index.html), [ACT setup](https://robotwin-platform.github.io/doc/usage/ACT.html), [Pi_05 archive](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/cotrain_ckpt/Pi_05), [LeRobot benchmark docs](https://huggingface.co/docs/lerobot/en/robotwin).
- [Qwen3.8-27B official model](https://huggingface.co/Qwen/Qwen3.8-27B), [GGUF candidate](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF), [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server).

Existence/listing is not compatibility. Verify exact files/revisions, licenses, architecture, action normalization and server measurements in P0a/P1. No SSH access or downloads performed in this handoff.

## Evidence ledger requirements
For every method decision, label `hypothesis`, `literature-reported`, `measured`, `rejected` or `unresolved`. Attach concrete source URL/version or local artifact hash/manifest. In particular, state whether the task has a genuine coordination defect, whether the agent proposal is supported by an actual causal intervention, whether a weight edit has a verified action effect, and whether that effect produces a new strategy or known repair. The report should never quietly promote a proposed novelty or successful toy to an empirical robot result.
