# WSP Dual Arm

A research prototype for causal, post-training weight-space modification of bimanual coordination in ACT and π0.5 on RoboTwin 2.0, on dual ALOHA-AgileX and dual Franka Panda.

**Status:** simulator and expert-task audit done (P1a); no policy results yet. The target is selective coordination, not generic task repair.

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
