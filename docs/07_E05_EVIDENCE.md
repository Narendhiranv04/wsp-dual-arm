# 07 — E05 evidence index (first scientific PoC, ACT, Gym-ALOHA transfer_cube)

E05 is the first accepted edit. The owner has designated it the first scientific proof of concept (2026-12-13). This
page indexes its evidence. The evidence package itself (edited checkpoint, agent transcript and videos) lives in
`runs/evidence/E05/` under the work root. It is mirrored to the local results folder and is never committed: it holds
weights and transcripts. `python -m wsp.evidence --verify --out runs/evidence/E05` re-hashes it against
`MANIFEST.json`.

## The edit
- **Session.** `runs/g1/aloha_qwen27_g41_v1`: Qwen3.8-27B agents, protocol G4.1, harness v1. The agent chose the
  target, the location, the operator and the strength.
- **Target.** aloha_transfer_cube, phase 2 (handover), category C2 (necessary event coupling), objective strengthen,
  arm left (receiver).
- **Edit.** `model.encoder.layers.1.linear2.weight`, the only changed tensor (1,638,400 entries), set by the EMMET
  closed-form operator. No training, hooks or extra modules.
- **Edited checkpoint.** `models/edited/g1_aloha_transfer_cube_aloha_qwen27_g41_v1_E05_emmet`, sha256
  `7d71baf6cc27bddcc8e67b4db9d24a6ae686046cca0e211272ef4b8dfc609791`.
- **Reload invariance passed.** Nothing differs outside the edit: no buffers, no config files, the same physics and
  the same executor.

## Results (all paired per seed against the unedited policy)

| Evidence | Split | Result | Source file |
|---|---|---|---|
| Offline: held-out discovery waiting gain | validation pairs | +0.110 [0.092, 0.127], drift 0.016, protected ratio 0.98 | `verdict_llamacpp.json` |
| Closed-loop development acceptance | validation, 16 seeds | held success +0.43 [0.14, 0.64]; nominal 13 → 12; time ratio 1.01 | `closed_loop_E05_emmet.jsonl` |
| Sealed final test (opened once) | final_test, 16 seeds | held success +0.55 [0.27, 0.82]; nominal 9 → 10; time ratio 1.00 | `closed_loop_E05_emmet_final_test.jsonl` |
| C2 drop-event confirmation | validation | held-run box drops 25/44 → 4/44 (paired −0.48 [−0.64, −0.32]); held success 20 → 40 | `events_E05_validation.json` |
| Ablation: negated edit | validation | drops 24 → 40/43, held success 20 → 4 (sign reversal) | `events_E05_ablate_negate.json` |
| Ablation: random direction, same spectrum | validation | drops 26 → 30/45, held success 21 → 16 (no repair) | `events_E05_ablate_random.json` |
| Dose: scale 0.5 / 1.5 | validation | drops 26 → 11 / 24 → 4; held success 21 → 35 / 20 → 40 | `events_E05_scale_*.json` |
| Task-space metrics (item 5), n = 50 | validation 300–349 | held success 0.45 → 0.91 (+0.45 [0.30, 0.61]); drops 0.50 → 0.05; nominal time ratio 1.00; gain not explained by speed, stationarity or degraded progress (both rules) | `runs/taskspace/item5.json` |
| Replanning-rate probe (item 3) | validation | edit gain +0.07 / +0.30 / +0.48 at h = 10 / 25 / 50 / 100 (h = 10 incompetent) | `runs/taskspace/replan.json` |

## Limits stated with the claim
- **Session variability.** One accepted session of seven (Qwen 1/5, GPT-OSS 0/2). The deciding factor was
  localisation, which led to harness v7 (`docs/03_METHOD.md`).
- **Scope.** One task, one policy (ACT) and one embodiment (ALOHA). The claim is a repaired necessary coupling under
  a hold perturbation, not a general coordination skill.
- **Video.** Rollout videos (original vs E05, nominal and held, validation seeds 300–305) are rendered into the package
  by `python -m wsp.videos edits`.
