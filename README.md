# WSP Dual Arm

A research prototype for causal, post-training weight-space modification of bimanual coordination in ACT and π0.5 on RoboTwin 2.0, on dual ALOHA-AgileX and dual Franka Panda.

The target is selective coordination, not generic task repair. All edits are forward-only weight writes on pretrained checkpoints; there is no training.

**Status (2026-12-15)**
- **ACT, Gym-ALOHA transfer_cube** (strengthen the receiver's waiting at the handover):
  - two clean accepted edits, E05 and E03 (sealed tests +0.55 and +0.46 held success), plus a clean deterministic map pick;
  - E09 is provisional, and one edit was rejected as a stationary-arm solution;
  - evidence: [07_E05_EVIDENCE](docs/07_E05_EVIDENCE.md).
- **Localisation comparison, part A:** the map-selected tensor was accepted, but it is not distinguishable from matched random localisation (p = 0.24). Part B (agent arms) is pre-registered.
- **ACT, DuoBench FR3 carry_pot** (suppression): every edit strong enough to move dependence broke competence, so no edit was accepted.
- **π0.5, RoboTwin:**
  - lift_pot was admitted, but its closed-loop control lost nominal success (−0.25), so it was not accepted;
  - pick_dual_bottles suppression (G4S.2): the right arm was rejected in validation (waiting −0.19, but nominal success 1.0 → 0); the left arm is running;
  - place_dual_shoes stage 1 is queued.
- **π0.5, DuoBench:** excluded, because competence is 0.24–0.32, below the 0.40 gate.

## Research notes
- [Research charter](docs/01_RESEARCH.md)
- [Tasks and evaluation protocol](docs/02_BENCHMARK.md)
- [Weight-editing method](docs/03_METHOD.md)
- [Infrastructure and local reasoning agent](docs/04_INFRASTRUCTURE.md)
- [Milestones and gates](docs/05_ROADMAP.md)
- [Evidence and reading](docs/06_EVIDENCE.md)

## Commands
- `pytest`: compiler and synthetic-policy tests. `python -m wsp.cli toy`: synthetic edit report.
- `python scripts/smoke_gpu.py {torch|jax|sapien|nvcc|ext}`: GPU stack smoke tests.
- From a RoboTwin checkout, with `configs/robotwin/*.yml` copied to `task_config/`: `python -m wsp.cli robotwin --task lift_pot --config p1a_franka --seeds 0 1 --out <dir>` runs the expert, the exact sham replay, the one-arm delay grid, the executor-timing check and the interface audit.

See [AGENTS.md](AGENTS.md) for implementation rules. No datasets, weights, secrets, or raw rollouts are tracked in Git.
