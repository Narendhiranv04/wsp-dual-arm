# 02 — Benchmark, task selection and causal evaluation

## Dataset and environment
Use RoboTwin 2.0 (SAPIEN) on two embodiments, dual ALOHA-AgileX (`embodiment: [aloha-agilex]`) and dual Franka Panda (`[franka-panda, franka-panda, 0.8]`), with its native task definitions and official expert validity/success checks. Pin repository revision, task configs, observation cameras, action convention, simulation timestep/control frequency, success horizon, action chunk execution, normalization and checkpoint revision. Use `demo_clean` first; add `demo_randomized` as robustness after baseline parity. The perturbation protocol is our diagnostic extension, not an official benchmark score. Keep unperturbed official results separate.

Sources: [paper](https://arxiv.org/abs/2506.18088), [official code](https://github.com/RoboTwin-Platform/RoboTwin), [task index](https://robotwin-platform.github.io/doc/tasks/index.html), [dataset](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0), [ACT setup](https://robotwin-platform.github.io/doc/usage/ACT.html), [π0.5 co-training archive](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/cotrain_ckpt/Pi_05). Inspect checkpoint config and licenses before use. The ACT guide is task-specific; do not assume an eight-task pretrained ACT is released. No data downloaded or checkpoint tested as of handoff.

## Candidate eight-task set (validate against expert code)
| ID | Official task key | Intended dependency / role | Diagnosis / transfer |
|---|---|---|---|
| T01 | `pick_dual_bottles` | Two independent object pickups, if goal permits asynchronous completion and no shared interference | Primary discovery: left/right delay during independent reaching |
| T02 | `place_dual_shoes` | Independent transport, shared shoebox may require coordination near placement | Sealed transfer: independent phase only; protect shared-box phase |
| T03 | `handover_block` | Giver to receiver; receiver must secure before giver releases | Event discovery: delay receiving-arm approach/grasp |
| T04 | `handover_mic` | Handover on a different object | Sealed event-family transfer; verify role direction and grasp semantics |
| T05 | `lift_pot` | Both arms support a rigid shared object | Spatial discovery: controlled asymmetry before/after confirmed contact |
| T06 | `grab_roller` | Candidate cooperative grasp/relative geometry | Sealed spatial transfer only if expert/contact audit confirms actual shared-object coupling; otherwise replace before lock with another verified shared-object task |
| T07 | `place_burger_fries` | Candidate shared-workspace selective dependence | Context switching/preservation; inspect whether roles are actually independent, parallel or sequential |
| T08 | `click_bell` | Candidate arm-local task, other arm may be idle | Unrelated motor preservation; verify active/inactive arm mapping |

Official definitions: [pick_dual_bottles](https://robotwin-platform.github.io/doc/tasks/pick_dual_bottles.html), [place_dual_shoes](https://robotwin-platform.github.io/doc/tasks/place_dual_shoes.html), [handover_block](https://robotwin-platform.github.io/doc/tasks/handover_block.html), [lift_pot](https://robotwin-platform.github.io/doc/tasks/lift_pot.html). Other keys appear in the benchmark; check exact scripts. Initial three tasks: T01, T03, T05. T02/T04/T06 never used to choose or fit their family's transfer edit. T07/T08 can have protected calibration subsets, plus separately held-out preservation tests. If these share the same checkpoint, all tasks can be part of base-policy training; "held-out task" means held out from *edit discovery*, not necessarily pretraining. Mark actual training overlap explicitly.

### Task admission before experiments
Inspect `play_once`, success predicates, demonstration traces, arm role mappings and object/contact phase semantics. Determine whether asynchronous completion is allowed; e.g., a lifting predicate requiring both bottles held simultaneously could still permit independent approach but impose a terminal overlap requirement. Record phase definitions and limits rather than guess. Verify both policies have adequate local competence and same task semantics. If a policy fails ordinary tasks (floor) or already solves interventions robustly (ceiling), do not edit blindly. Replace candidate task only before locking tests, with documented physical and empirical rationale. Do not choose solely on a favorable edit result.

### P1a admission audit (measured 2026-12-09, expert scripts only, no policy)
Interfaces, read from the running simulator (`wsp.cli robotwin`). Never hardcode them.

| | ALOHA-AgileX | Dual Franka Panda |
|---|---|---|
| Articulations | one (`dual_arm`), joints `fl_joint1-6` / `fr_joint1-6` | two robots 0.8 m apart; **both arms use the names `panda_joint1-7`** (index by arm, never by joint name) |
| Action / `joint_action` | 14 = [L6, Lgrip, R6, Rgrip] | 16 = [L7, Lgrip, R7, Rgrip] |
| Gripper | `fl/fr_joint7` + mimic `joint8`, command in [0, 1] | `panda_finger_joint1` + mimic `joint2`, command in [0, 1] |
| Cameras saved | head (D435, 320×240, same pose on both), left/right wrist; front exists but is not saved | head, left/right wrist; the head view is often occluded by the larger arms |
| Timing | physics 250 Hz, frames every 15 steps (16.7 Hz) | same; XPolicyLab eval uses `collect_freq` 25 for Franka vs 15 |
| Expert success (collection) | 3/3, 3/3, 3/4 attempts | pick 3/142, handover 3/1075, lift 3/8 |

**Observability.**
- **Policy can observe:** RGB from the three cameras, `joint_action` and end-effector poses. `joint_action` holds **commanded drive targets**, not measured joints.
- **Simulator-only ground truth:** measured joints (`get_*_real_jointState`), TCP poses, object poses, per-arm contact impulses, and the success predicates.
- **Consequence:** contact/grasp state is visible to the policy only through images and gripper commands. Gate T03 on this (information-limited outcome if needed).

**Expert planning is nondeterministic for a fixed seed.**
- **Variation:** cuRobo plans differ from run to run (ALOHA ±0.5% steps; Franka seed 115 succeeded 2 of 3 times).
- **Rule:** a seed fixes the scene, not the expert trajectory.
- **Instrument:** P1a records the exact per-physics-step drive commands and replays them; the sham replay reproduces the expert's final object poses exactly (0.000 m, all 13 successful episodes).

**External pause.**
- **How:** hold one arm at its current joint target (`set_arm_joints(held, 0)`) for D steps, then time-shift only that arm's recorded commands. The other arm's commands are bit-identical; the gripper keeps its state.
- **Scope:** this is an open-loop *physical-necessity* test of the expert schedule, not a policy test.
- **Upstream executor confound:** the policy executor `take_action` runs TOPP per arm and stretches both arms to the slower arm's duration. A zero-length (held) path makes TOPP fail and falls back to 50 steps.
- **Consequence:** holding one arm re-times the other arm's commanded motion inside the executor (measured up to 97 physics steps over 12 actions on ALOHA; 10 on Franka). For P2, use a per-arm executor or match executor timing in all conditions; otherwise executor coupling is mistaken for policy coupling.

**Delay grid at the dependency onset (0.25/0.5/1/2 s, both arms, 3 seeds per cell; Franka pick 1 seed).** All columns compare against the sham replay:
- **Other-arm ΔTCP** is the maximum deviation of the *non-delayed* arm's TCP;
- **Δtilt** is the object's maximum tilt relative to its own initial orientation, minus the same quantity in the sham replay.

| Task, onset | ALOHA-AgileX | Dual Franka | Reading |
|---|---|---|---|
| T01 pick_dual_bottles, start of reach | 24/24 success; other-arm ΔTCP ≤ 0.1 mm; Δtilt ≤ 1.8° | 8/8 success; ΔTCP 2–5 mm (19 mm at 2 s, unexplained: the arms are separate articulations) | The expert's shared-duration barriers (both arms finish each `together_move_to_pose` within 2 steps) are **synchronized, not physically necessary**, within 2 s |
| T03 handover_block, giver (L) start / receiver (R) approach | L: 3,3,2,0 of 3 successes at 0.25–2 s; R: 3,3,3,0 of 3 (box drops, Δtilt ≈ 87°) | no probe: 0/24 expert attempts (23 planning failures) | Purely sequential script. Both directions are **necessary orderings**; the slack is about 1–2 s, mostly the 1.2 s gripper-closing phase. Release must follow the receiver's grasp |
| T05 lift_pot, lift onset | 24/24 success, but Δtilt 11°/20°/24°/24° at 0.25/0.5/1/2 s | 15/24 success; Δtilt 12–16° at 0.25 s, up to 48° with pot tipped out (8 cm shift) | **Necessary spatial/timing coupling** from 0.25 s; Franka is more sensitive. ALOHA's success predicate tolerates a 26° tilt, so report tilt, not only success |

**Implications.**
- **Not policy evidence.** These are expert-schedule facts. Whether a trained policy exhibits *unnecessary* coupling on T01 remains the P2 hypothesis.
- **T03 on Franka is not admissible as-is.** Its expert is about 0.3% successful; replace it, change the geometry, or use ALOHA-only for the event family (owner decision).
- **Embodiment-independent metrics.** Use metres, degrees, physical seconds, success and contact events, as above.

## Pretrained checkpoint inventory and admission (2026-12-09, pretrained-only)
Verified from the hosting pages and files; revisions are pinned in the run manifests. "Published" success is the authors' number; "ours" is measured with our harness.

| Policy × embodiment | Checkpoint | License | Format / size | Status |
|---|---|---|---|---|
| ACT × dual FR3 (Franka) | `RobotControlStack/duobench-act-sim-<task>` (11 single-task) | Apache-2.0 | LeRobot safetensors, 51.6M params, FP32, 0.21 GB | **Admitted** for transfer_gate (ours 7/20 = 35%, Wilson 95% [18, 57]; published 42.7%); carry_pot, hinge_chest, spring_door, transfer_cube downloaded, screening pending |
| π0.5 × dual FR3 | `RobotControlStack/duobench-pi05-sim` (one multitask model, 11 tasks) | Gemma Terms of Use | LeRobot safetensors, BF16, 9.35 GB | Downloaded; blocked: LeRobot loads the PaliGemma config/tokenizer from the gated `google/paligemma-3b-pt-224` (Gemma license acceptance by the owner required; no unofficial mirror) |
| π0.5 × dual ALOHA | RoboTwin official `cotrain_ckpt/Pi_05/...aloha_agilex-joint-0` (multitask) | inspect at download | Orbax/JAX, 12.4 GB | Pending download |
| ACT × dual ALOHA | `Avakn/robotwin2-checkpoints` (handover_block, move_can_pot, put_bottles_dustbin, place_phone_stand, place_a2b_left) | **none stated** | PyTorch `.ckpt`, ~0.34 GB each | License-unclear: evaluation only after owner decision; not redistributed |
| ACT × ALOHA (fallback) | `lerobot/act_aloha_sim_{transfer_cube,insertion}_human` (Gym-ALOHA) | Apache-2.0 | LeRobot safetensors, 0.21 GB | Approved fallback if RoboTwin ACT is inadmissible |
| π0.5 × Franka / ALOHA (RoboTwin) | `lyuyiqi/RoboTwin_s2r` Google Drive links | repo MIT; weights unstated | openpi | Lead only; Gemma-derived, license to verify |

DuoBench interface facts (measured): FR3 Duo in MuJoCo via Robot Control Stack (`rcs-core` 0.7.4, AGPL-3.0, used unmodified as a dependency); state and action `[left_joint_0..6, left_gripper, right_joint_0..6, right_gripper]` (16-D, dataset metadata); three 224×224 cameras (head, left_wrist, right_wrist) resized from 1280×720 renders, verified against training frames; 30 Hz absolute joint control, binary gripper (1 = open at reset); ACT chunk 100 with 30 executed per query and no temporal ensembling, π0.5 chunk 50 with 10 flow steps (paper Table 5). Simulator ground truth per step: task stage, per-arm `is_grasped`, collision, gripper width, TCP pose.

Determinism (measured): ACT inference is deterministic for identical inputs (cuDNN deterministic kernels, native FP32/TF32 unchanged); MuJoCo replay of recorded commands is bit-exact; EGL rendering of the wrist cameras varies by ≤1 intensity level on a few pixels between resets, which closed-loop contact dynamics can amplify. Exact counterfactual contrasts are therefore computed on recorded inputs; closed-loop effects use paired seeds with uncertainty.

Executor: DuoBench steps both arms on one 30 Hz clock with independent joint-position targets (no shared trajectory retiming of the RoboTwin `take_action` kind). Our controlled executor queries the policy on a fixed schedule and implements a hold by freezing only the held arm's executed joints and gripper; raw policy actions and executed commands are logged separately.

Cross-benchmark caveat: ALOHA results come from RoboTwin (SAPIEN) and Franka results from DuoBench (MuJoCo), so embodiment, simulator and training data change together. We report applicability of the method across both, not morphology-attributable differences.

### P2 discovery: learned coordination of pretrained DuoBench ACT (discovery seeds 100-119; not yet an edit result)
- **carry_pot, approach phase (independent).** A 2 s one-arm hold from t = 0 delays the other arm's grasp by 0.90 of the hold when the left arm is held (95% bootstrap CI [0.48, 1.48], n = 19) and 0.49 when the right is held ([0.23, 0.78]); 1 s holds are within closed-loop noise. The other arm's *arrival* at its grasp pose is delayed while its arrival-to-grasp time is unchanged (≈ 10-15 steps), i.e. the policy slows its approach rather than waiting at the handle.
- **Physical necessity (open-loop replays of recorded commands, one arm shifted 1-2 s).** If the other arm grasps on time and waits only before the lift, 19/20 replays succeed (seeds whose unmodified replay succeeds); if it also lifts on its original schedule, 1/24 succeed. Synchronized lifting is necessary; synchronized grasping is not.
- **Exact counterfactuals.** Rendering the scene with only one arm's configuration replaced by its own configuration 1-2 s earlier (other arm unchanged to < 1e-3 rad) changes the other arm's executed 30-step plan by 0.14-0.25 rad (median) during approach and 0.36-0.42 rad during carry. Input patching: the joint-state token carries ≈ 0.02 rad of it; images carry nearly all, mainly the lagging arm's wrist camera plus the head camera.
- **Action-head geometry.** The unnecessary approach contrast spans ≈ 20 of 512 dimensions and is closely aligned with the necessary carry contrast (principal cosines 0.99, 0.97, 0.94): necessary and unnecessary dependence are entangled at this layer.
- **transfer_gate (event dependence).** Under 1-3 s receiver holds the giver released 0-9 steps after the receiver's ground-truth grasp in 23/24 holds (one release one step early): the necessary event gate is already implemented and is a protected behaviour.

## Perturbations and controls
Use physically reachable states produced by simulator actions, with scene seed, object pose, role, phase, local progress and camera history recorded. A delay holds *one arm* at its current joint target while preserving gripper state unless the experimental variable is specifically release; do not freeze a shared object against the other arm after contact unless vetted as physically feasible. Intervene at verified control boundary; record executed versus predicted actions, flush or account for queued action chunks and replan scheduling. For primary tests, match identical policy inference schedules in both arms and all conditions, not a hidden difference in receding horizon. Record delays in physical seconds and control steps (choose a small development grid, e.g. 0/0.25/0.5/1 s after verifying timing). Delay only while collision-free. Run both directions and sham delay with identical evaluation machinery but no actual change. Compare reachable, matched local states; a delay alone can change global scene/time and is not proof of neural cross-arm mediation.

- T01: hold one arm during independently feasible reaching; measure other arm's progress, completion, velocity/stalls. Test reverse direction. Include normal no-delay, sham, alternative local progress (positive control), and genuine shared constraint states (negative protection).
- T03: delay receiver before secure grasp, do not force premature release artificially. Log receiver contact, relative object-gripper transform and support duration; use a validated simulator-only label for secure grasp (not merely gripper closure). Measure predicted giver release and physical drop. If observability of contact is absent, test proxies and mark an information-limited failure.
- T05: perturb feasible pre-grasp approach or small safe compliant disturbances when appropriate; measure relative pose after dual contact and object motion. Use a verified feasible teacher or successful matched reference, not a kinematic correction that conflicts with object support.
- T02/T04/T06: freeze the edit and evaluate without adjusting its parameters, task gate or threshold. T07/T08: protect necessary shared-workspace and arm-local competence, with and without perturbation where meaningful.

## Splits and measurement
- Before touching weights, create disjoint episode-level seed manifests for discovery/calibration, development validation, and sealed final test; group near-duplicate scenes and perturbation branches by original seed. For each discovery task/model, target 30–50 paired episodes initially (pilot only). Use ~100 paired accepted episodes/task/condition for final evaluation if resources permit, with fixed exclusions and denominators; report smaller sample limitations. Use official unperturbed evaluation settings separately. Reserve transfer tasks/role variants and their seeds until edit is locked.
- Log all attempts, including infrastructure errors, invalid scenes and timeouts. Exclusion rules from simulator validity only and identical for paired arms; report denominators. Do not stop a failing variant early because it looks bad.
- For stochastic policies use common random numbers: same initial noise/sampling seed, flow step schedule, action chunk handling, reset state and deterministic settings. Repeat enough to estimate nondeterminism. Matched inputs for offline action contrasts; true rollouts for physical validation. Avoid treating correlated timesteps as independent samples.
- Primary behavioral outcome: family-specific coordination metric. Secondary: official task success, rescue/regression, action preservation, safety, edit magnitude and transfer. Report baseline success and intervention success separately.

| Family | Primary metric | Supporting physical metrics |
|---|---|---|
| Independence | Extra non-perturbed-arm wait / progress deficit vs sham during delay | Per-arm completion time, displacement in intended direction, safety and success |
| Event | Premature giver release rate conditional on insecure receiver | Secure-contact-to-release interval, support continuity, drop, completion |
| Spatial | Relative grasp pose error after dual contact (translation in m; rotation in rad or deg separately) | Object tilt, slip/contact loss, object motion, collisions |
| Preservation | Paired success regression and protected coordination violation rates | Off-target action change in physical units, unaffected-arm completion |

Cross-arm response `C(i←j)` is the directional action difference under a valid arm-j intervention at matched arm-i state, normalized per joint/range or expressed in physical units. Report individual channels and sign, not only a scalar norm. A necessary dependency is more than a larger norm: the response must be aligned with the desired event/geometry. Relative transformation `T_L^-1 T_R`; compute translation and geodesic rotation residual separately relative to grasp reference (SE(3) convention documented). Do not compare mixed metres/radians unscaled.

## Paired statistics and go/no-go
Report n00, n01 (rescue), n10 (harm), n11 for baseline/edit, success difference `(n01-n10)/n`, rescue among failed and harm among successful with denominators, exact paired McNemar where appropriate, episode bootstrap confidence intervals for continuous metrics and paired success differences. Multiple seeds and comparisons: label exploratory vs confirmatory. Predeclare thresholds after discovery and before validation/test lock. Initial suggested engineering gate: repeatable failure on >=10 paired scenes; relative reduction >=25% in target violation/deficit on development with no obvious contact/collision harm; preservation success drop <=5 percentage points on validation as provisional tolerance, report uncertainty (not a guarantee). A nonsignificant difference is not evidence of equivalence. Do not tune on final test.

## Minimal baseline matrix
Original frozen policy, sham edit, matched norm/rank/support random edit, sign-reversed edit, unconstrained low-rank same targets, protected-only single-state update, deterministic proposed contrast allocation, local Qwen-assisted same compiler under fixed budget, activation-only intervention, simple runtime action guard/controller (diagnostic comparator only), previously published (not trained by us) comparison checkpoints where compatible. Include capacity-matched one-layer and equal budget layer allocation baselines; otherwise claims about distributed allocation are unsupported. Use a minimal separate-arm or no-cross-arm information diagnostic only when interpretable; do not mislabel corrupted inputs as independent trained actors. For emergence claim, add exhaustive pre-edit perturbation assessment and a target-free held-out recombination condition; no exact reference trajectory in the edit for that condition.

## Task registry and admission (2026-12-10)
`configs/tasks.yml` lists DuoBench phases (simulator stages), C1-C6 categories and attributes per phase, admitted checkpoints and admission evidence. Verified so far: carry_pot approach C1 and lift C3 (open-loop necessity replays), transfer_gate handover C2 (receiver holds). ACT admission (discovery seeds 100-119, published rate from the model card over 300 rollouts): carry_pot 14/20 (54.0%), transfer_gate 7/20 (42.7%), hinge_chest 6/20 (26.7%), spring_door 6/20 (22.3%); transfer_cube 3/60 (seeds 100-159; published 10.0%): 44/60 never reach stage 1 because the giver's grasp (simulator contact flag, median 3.6 s) never lifts the cube the 1.2 cm the upstream stage check requires, a single-arm capability failure; yet the receiver grasps (median 8.8 s) and the giver opens 0.3-0.6 s after it in 57/59, so the handover release (C2) is present and testable by intervention. transfer_cube is admitted for diagnosis of that event coupling only, not for success-based edit evaluation. DuoBench π0.5 multitask runs natively after the owner accepted the Gemma license (gated PaliGemma config/tokenizer; token kept outside the repo): carry_pot smoke 0/5, all reaching stage 1 (published 26.0%); 20-seed admission pending. RoboTwin ALOHA π0.5 checkpoint downloading (pinned revision, sha256-verified).

### Admission update (2026-12-10, later)
- DuoBench π0.5 multitask (seeds 100-119): carry_pot 9/20 (published 26.0%; all 11 failures stall in the C3 lift, stage 1), transfer_gate 4/20 (23.3%), hinge_chest 3/20 (26.7%), spring_door 4/20 (19.7%).
- Gym-ALOHA ACT (LeRobot, Apache-2.0, pinned revisions, sha256-verified): transfer_cube 41/50 (published 83%), insertion 13/50 (no valid published rate: the card's eval file duplicates transfer_cube). Paired one-arm holds: holding the giver 1 s after the lift drops success to 6/41; the same with 25-step chunks (6/40), so the receiver's failure to wait is a policy property rather than an open-loop-chunk artefact. Candidate C2 strengthening target.
- RoboTwin 2.0 π0.5 (aloha_agilex, joint; OpenPI JAX, separate env): forward pass 50x14 chunk, 0.096 s/call, 7.3 GB peak; native closed-loop smoke on lift_pot 3/3. The training config is not published with the checkpoint; the XPolicyLab Pi_05 config is inferred and loads without shape mismatch.
