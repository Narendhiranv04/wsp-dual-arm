# Nine-model RPX VQA localization benchmark

This report combines nine completed full-benchmark runs on the identical 31,496-row manifest. It excludes both PaliGemma models and the still-running InternVL3.5 14B run.

## Validation and provenance

| Check | Result |
|---|---:|
| Models | 9 |
| Rows per model | 31,496 |
| Total model-sample evaluations | 283,464 |
| Complete coverage | 100% for every model |
| Total infrastructure failures | 0 |
| Manifest SHA-256 | `09d33d1559458f2e6f68b224935b40462297636efdd9845fee7041096f29ad89` |
| Metric implementation | `4e3b48361caa7c88ce477b1c5d0539447fb9bf75` |

All values are rescored from full benchmark outputs, not 104-row acceptance tests.

## Overall results

| Model | Rows | BBox valid | Acc@.25 | Acc@.50 | Acc@.75 | Mean 50:95 | Mean GIoU | Center in GT | Mean IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL 8B | 31,496 | 99.85% | 40.70% | 37.61% | 30.77% | 27.82% | 0.0761 | 42.21% | 33.90% |
| Cosmos Reason2 8B | 31,496 | 95.44% | 40.57% | 35.98% | 26.84% | 24.51% | 0.0013 | 43.60% | 32.09% |
| Qwen3-VL 2B | 31,496 | 80.12% | 29.18% | 27.23% | 21.76% | 19.48% | -0.1875 | 29.76% | 24.21% |
| InternVL3.5 1B | 31,496 | 100.00% | 29.44% | 23.26% | 12.17% | 12.62% | -0.0679 | 30.50% | 21.30% |
| DeepSeek-VL2 | 31,496 | 89.47% | 24.42% | 22.10% | 17.99% | 16.62% | -0.1022 | 27.29% | 21.03% |
| Cosmos Reason2 2B | 31,496 | 62.40% | 19.25% | 15.62% | 7.60% | 8.23% | -0.4629 | 20.04% | 13.64% |
| Florence-2 Large | 31,496 | 50.57% | 10.17% | 9.90% | 9.66% | 7.99% | -0.4959 | 12.19% | 9.67% |
| Florence-2 Base | 31,496 | 52.71% | 9.97% | 9.60% | 9.28% | 7.60% | -0.4887 | 11.98% | 9.42% |
| DeepSeek-VL2 Tiny | 31,496 | 90.21% | 11.76% | 5.77% | 1.50% | 2.27% | -0.1429 | 15.14% | 8.34% |

Models are ordered by Acc@.50.

## Empirical easy, medium and hard

The manifest does not contain a native `difficulty` label. These are transparent empirical tiers: question types are ranked by nine-model mean Acc@.50, split into rank tertiles (5 easy, 5 medium, 4 hard), and aggregated using their row counts. They must not be presented as dataset-authored difficulty labels.

### Tier assignment

| Rank | Tier | Question type | Rows/model | Nine-model mean Acc@.50 |
|---:|---|---|---:|---:|
| 1 | Easy | `attr_single_function` | 2,846 | 36.33% |
| 2 | Easy | `attr_composition` | 2,828 | 36.13% |
| 3 | Easy | `attr_single_color` | 2,836 | 33.83% |
| 4 | Easy | `spatial_lr_extreme` | 3,082 | 29.04% |
| 5 | Easy | `attr_single_material` | 2,812 | 27.91% |
| 6 | Medium | `depth_closest` | 2,834 | 23.65% |
| 7 | Medium | `inctx_attr_composition` | 265 | 18.20% |
| 8 | Medium | `spatial_farthest` | 3,084 | 12.85% |
| 9 | Medium | `attr_odd_one_out` | 675 | 10.77% |
| 10 | Medium | `inctx_attr_single_function` | 1,523 | 8.67% |
| 11 | Hard | `inctx_attr_single_material` | 1,656 | 7.78% |
| 12 | Hard | `inctx_attr_single_color` | 2,114 | 6.85% |
| 13 | Hard | `inctx_spatial_farthest` | 4,500 | 5.28% |
| 14 | Hard | `inctx_attr_odd_one_out` | 441 | 4.81% |

### Metrics by empirical difficulty

| Model | Stratum | Rows | BBox valid | Acc@.25 | Acc@.50 | Acc@.75 | Mean 50:95 | Mean GIoU | Center in GT | Mean IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL 8B | Easy | 14,404 | 99.68% | 58.66% | 57.19% | 51.76% | N/A | 0.3232 | 59.43% | 50.90% |
| Cosmos Reason2 8B | Easy | 14,404 | 93.57% | 58.91% | 56.21% | 44.06% | N/A | 0.2519 | 59.98% | 48.18% |
| Qwen3-VL 2B | Easy | 14,404 | 77.78% | 43.11% | 41.81% | 36.00% | N/A | -0.0106 | 43.39% | 36.66% |
| InternVL3.5 1B | Easy | 14,404 | 100.00% | 44.49% | 37.04% | 19.37% | N/A | 0.0967 | 44.29% | 31.88% |
| DeepSeek-VL2 | Easy | 14,404 | 99.65% | 41.51% | 38.86% | 32.48% | N/A | 0.2023 | 43.60% | 35.55% |
| Cosmos Reason2 2B | Easy | 14,404 | 62.08% | 30.82% | 26.94% | 13.80% | N/A | -0.3067 | 31.39% | 22.28% |
| Florence-2 Large | Easy | 14,404 | 67.20% | 14.67% | 14.42% | 14.10% | N/A | -0.3181 | 16.90% | 13.88% |
| Florence-2 Base | Easy | 14,404 | 70.00% | 13.36% | 12.97% | 12.66% | N/A | -0.3066 | 15.63% | 12.70% |
| DeepSeek-VL2 Tiny | Easy | 14,404 | 83.96% | 15.20% | 7.90% | 2.33% | N/A | -0.1605 | 17.44% | 10.23% |
| Qwen3-VL 8B | Medium | 8,381 | 99.98% | 29.85% | 26.81% | 21.67% | N/A | -0.0202 | 33.78% | 25.16% |
| Cosmos Reason2 8B | Medium | 8,381 | 93.90% | 33.58% | 29.79% | 22.40% | N/A | -0.0535 | 37.44% | 26.88% |
| Qwen3-VL 2B | Medium | 8,381 | 66.81% | 20.47% | 18.58% | 14.41% | N/A | -0.3524 | 21.54% | 16.89% |
| InternVL3.5 1B | Medium | 8,381 | 99.99% | 25.58% | 20.71% | 12.15% | N/A | -0.0728 | 28.02% | 19.47% |
| DeepSeek-VL2 | Medium | 8,381 | 93.15% | 16.31% | 14.04% | 11.36% | N/A | -0.0905 | 22.62% | 15.01% |
| Cosmos Reason2 2B | Medium | 8,381 | 45.42% | 10.91% | 7.91% | 3.48% | N/A | -0.6414 | 11.61% | 7.42% |
| Florence-2 Large | Medium | 8,381 | 42.78% | 9.32% | 8.95% | 8.75% | N/A | -0.5866 | 11.79% | 8.71% |
| Florence-2 Base | Medium | 8,381 | 48.19% | 9.52% | 9.08% | 8.78% | N/A | -0.5497 | 12.33% | 8.94% |
| DeepSeek-VL2 Tiny | Medium | 8,381 | 94.13% | 9.69% | 5.82% | 1.43% | N/A | -0.0619 | 15.05% | 7.61% |
| Qwen3-VL 8B | Hard | 8,711 | 100.00% | 21.44% | 15.62% | 4.81% | N/A | -0.2397 | 21.86% | 14.20% |
| Cosmos Reason2 8B | Hard | 8,711 | 100.00% | 16.98% | 8.47% | 2.62% | N/A | -0.3603 | 22.45% | 10.50% |
| Qwen3-VL 2B | Hard | 8,711 | 96.82% | 14.53% | 11.45% | 5.27% | N/A | -0.3213 | 15.13% | 10.65% |
| InternVL3.5 1B | Hard | 8,711 | 100.00% | 8.27% | 2.94% | 0.29% | N/A | -0.3353 | 10.09% | 5.56% |
| DeepSeek-VL2 | Hard | 8,711 | 69.10% | 3.95% | 2.14% | 0.42% | N/A | -0.6168 | 4.80% | 2.80% |
| Cosmos Reason2 2B | Hard | 8,711 | 79.28% | 8.15% | 4.33% | 1.32% | N/A | -0.5495 | 9.38% | 5.34% |
| Florence-2 Large | Hard | 8,711 | 30.57% | 3.54% | 3.35% | 3.21% | N/A | -0.7024 | 4.79% | 3.63% |
| Florence-2 Base | Hard | 8,711 | 28.46% | 4.79% | 4.52% | 4.17% | N/A | -0.7310 | 5.63% | 4.45% |
| DeepSeek-VL2 Tiny | Hard | 8,711 | 96.76% | 8.05% | 2.18% | 0.17% | N/A | -0.1916 | 11.41% | 5.90% |

## MOS phase-wise and EGO results

| Model | Stratum | Rows | BBox valid | Acc@.25 | Acc@.50 | Acc@.75 | Mean 50:95 | Mean GIoU | Center in GT | Mean IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL 8B | MOS phase 0 | 9,000 | 99.90% | 41.96% | 38.64% | 31.50% | 28.48% | 0.1445 | 44.10% | 35.23% |
| Cosmos Reason2 8B | MOS phase 0 | 9,000 | 93.20% | 40.60% | 35.32% | 25.70% | 23.21% | 0.0371 | 45.02% | 31.77% |
| Qwen3-VL 2B | MOS phase 0 | 9,000 | 77.38% | 26.08% | 23.71% | 18.84% | 16.62% | -0.1951 | 27.02% | 21.71% |
| InternVL3.5 1B | MOS phase 0 | 9,000 | 100.00% | 32.49% | 25.54% | 14.32% | 14.33% | 0.0194 | 33.52% | 24.01% |
| DeepSeek-VL2 | MOS phase 0 | 9,000 | 90.12% | 27.03% | 24.89% | 21.62% | 20.01% | -0.0317 | 30.42% | 24.27% |
| Cosmos Reason2 2B | MOS phase 0 | 9,000 | 63.69% | 19.47% | 14.93% | 6.16% | 7.26% | -0.4194 | 20.83% | 13.54% |
| Florence-2 Large | MOS phase 0 | 9,000 | 51.34% | 10.70% | 10.42% | 10.22% | 8.73% | -0.4621 | 13.26% | 10.60% |
| Florence-2 Base | MOS phase 0 | 9,000 | 54.56% | 10.77% | 10.16% | 9.83% | 8.36% | -0.4376 | 13.40% | 10.51% |
| DeepSeek-VL2 Tiny | MOS phase 0 | 9,000 | 92.36% | 14.14% | 6.90% | 1.52% | 2.58% | -0.0926 | 18.98% | 9.98% |
| Qwen3-VL 8B | MOS phase 1 | 9,000 | 99.83% | 32.40% | 28.96% | 22.87% | 20.29% | -0.0237 | 34.23% | 26.20% |
| Cosmos Reason2 8B | MOS phase 1 | 9,000 | 97.02% | 35.39% | 30.32% | 19.79% | 18.42% | -0.0881 | 38.63% | 26.61% |
| Qwen3-VL 2B | MOS phase 1 | 9,000 | 80.16% | 24.79% | 22.77% | 16.28% | 14.71% | -0.2640 | 25.12% | 19.70% |
| InternVL3.5 1B | MOS phase 1 | 9,000 | 100.00% | 26.01% | 20.29% | 10.07% | 10.70% | -0.1181 | 26.91% | 18.65% |
| DeepSeek-VL2 | MOS phase 1 | 9,000 | 90.09% | 17.30% | 15.48% | 13.11% | 11.86% | -0.1808 | 20.07% | 15.28% |
| Cosmos Reason2 2B | MOS phase 1 | 9,000 | 61.82% | 16.49% | 12.61% | 4.52% | 5.86% | -0.5244 | 16.94% | 11.00% |
| Florence-2 Large | MOS phase 1 | 9,000 | 52.28% | 9.82% | 9.50% | 9.22% | 7.41% | -0.4959 | 11.60% | 9.10% |
| Florence-2 Base | MOS phase 1 | 9,000 | 54.54% | 9.69% | 9.30% | 8.93% | 7.05% | -0.4920 | 11.53% | 8.93% |
| DeepSeek-VL2 Tiny | MOS phase 1 | 9,000 | 92.49% | 9.44% | 4.24% | 0.74% | 1.47% | -0.1485 | 12.20% | 6.63% |
| Qwen3-VL 8B | MOS phase 2 | 9,000 | 99.90% | 39.89% | 37.50% | 30.40% | 26.95% | 0.0110 | 40.93% | 32.86% |
| Cosmos Reason2 8B | MOS phase 2 | 9,000 | 93.99% | 39.26% | 34.64% | 25.18% | 22.54% | -0.0620 | 41.38% | 30.27% |
| Qwen3-VL 2B | MOS phase 2 | 9,000 | 75.62% | 25.74% | 24.49% | 19.48% | 16.98% | -0.2978 | 26.13% | 21.06% |
| InternVL3.5 1B | MOS phase 2 | 9,000 | 100.00% | 29.28% | 24.97% | 14.30% | 14.27% | -0.1037 | 30.14% | 21.71% |
| DeepSeek-VL2 | MOS phase 2 | 9,000 | 89.91% | 21.66% | 20.27% | 17.82% | 16.04% | -0.1412 | 24.59% | 19.35% |
| Cosmos Reason2 2B | MOS phase 2 | 9,000 | 56.07% | 15.37% | 12.64% | 5.27% | 6.17% | -0.5650 | 15.87% | 10.67% |
| Florence-2 Large | MOS phase 2 | 9,000 | 51.58% | 10.38% | 10.22% | 9.97% | 8.05% | -0.4999 | 12.32% | 9.65% |
| Florence-2 Base | MOS phase 2 | 9,000 | 53.20% | 10.03% | 9.89% | 9.57% | 7.63% | -0.4990 | 11.81% | 9.28% |
| DeepSeek-VL2 Tiny | MOS phase 2 | 9,000 | 92.58% | 11.41% | 5.23% | 1.34% | 2.01% | -0.1431 | 13.68% | 7.83% |
| Qwen3-VL 8B | EGO | 4,496 | 99.67% | 56.43% | 53.09% | 45.84% | 43.28% | 0.2696 | 56.96% | 48.74% |
| Cosmos Reason2 8B | EGO | 4,496 | 99.64% | 53.51% | 51.29% | 46.53% | 43.22% | 0.2353 | 55.16% | 47.33% |
| Qwen3-VL 2B | EGO | 4,496 | 94.57% | 51.07% | 48.69% | 43.10% | 39.74% | 0.2014 | 51.78% | 44.54% |
| InternVL3.5 1B | EGO | 4,496 | 99.98% | 30.52% | 21.24% | 7.81% | 9.74% | -0.0706 | 32.34% | 20.36% |
| DeepSeek-VL2 | EGO | 4,496 | 86.03% | 38.95% | 33.45% | 20.84% | 20.51% | -0.0077 | 40.86% | 29.38% |
| Cosmos Reason2 2B | EGO | 4,496 | 73.69% | 32.14% | 28.98% | 21.35% | 19.01% | -0.2224 | 33.01% | 25.07% |
| Florence-2 Large | EGO | 4,496 | 43.59% | 9.36% | 9.03% | 8.83% | 7.55% | -0.5551 | 10.97% | 9.00% |
| Florence-2 Base | EGO | 4,496 | 44.35% | 8.79% | 8.50% | 8.30% | 7.12% | -0.5634 | 10.39% | 8.49% |
| DeepSeek-VL2 Tiny | EGO | 4,496 | 76.58% | 12.30% | 7.61% | 3.25% | 3.77% | -0.2318 | 16.24% | 9.49% |

## Regular versus in-context results

| Model | Stratum | Rows | BBox valid | Acc@.25 | Acc@.50 | Acc@.75 | Mean 50:95 | Mean GIoU | Center in GT | Mean IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL 8B | Regular | 20,997 | 99.77% | 48.87% | 47.68% | 43.57% | 38.02% | 0.2193 | 51.05% | 42.94% |
| Cosmos Reason2 8B | Regular | 20,997 | 93.16% | 51.46% | 49.01% | 38.56% | 34.58% | 0.1674 | 53.33% | 42.27% |
| Qwen3-VL 2B | Regular | 20,997 | 71.68% | 34.94% | 33.99% | 29.63% | 25.80% | -0.1439 | 35.53% | 29.98% |
| InternVL3.5 1B | Regular | 20,997 | 100.00% | 40.11% | 33.53% | 18.12% | 18.53% | 0.0590 | 40.65% | 29.18% |
| DeepSeek-VL2 | Regular | 20,997 | 99.76% | 33.73% | 31.61% | 26.68% | 24.37% | 0.1370 | 37.53% | 29.60% |
| Cosmos Reason2 2B | Regular | 20,997 | 52.73% | 23.95% | 20.75% | 10.64% | 11.25% | -0.4384 | 24.46% | 17.30% |
| Florence-2 Large | Regular | 20,997 | 61.33% | 13.68% | 13.37% | 13.07% | 10.87% | -0.3839 | 16.14% | 12.88% |
| Florence-2 Base | Regular | 20,997 | 65.30% | 12.87% | 12.43% | 12.10% | 9.97% | -0.3606 | 15.49% | 12.16% |
| DeepSeek-VL2 Tiny | Regular | 20,997 | 88.73% | 14.04% | 7.71% | 2.17% | 3.14% | -0.1063 | 17.35% | 9.80% |
| Qwen3-VL 8B | In-context | 10,499 | 100.00% | 24.35% | 17.48% | 5.16% | 7.41% | -0.2101 | 24.55% | 15.83% |
| Cosmos Reason2 8B | In-context | 10,499 | 99.99% | 18.79% | 9.92% | 3.39% | 4.37% | -0.3308 | 24.15% | 11.73% |
| Qwen3-VL 2B | In-context | 10,499 | 97.02% | 17.66% | 13.72% | 6.00% | 6.84% | -0.2747 | 18.22% | 12.66% |
| InternVL3.5 1B | In-context | 10,499 | 99.99% | 8.11% | 2.73% | 0.28% | 0.80% | -0.3218 | 10.19% | 5.54% |
| DeepSeek-VL2 | In-context | 10,499 | 68.89% | 5.78% | 3.08% | 0.62% | 1.12% | -0.5805 | 6.79% | 3.87% |
| Cosmos Reason2 2B | In-context | 10,499 | 81.75% | 9.86% | 5.36% | 1.53% | 2.18% | -0.5119 | 11.20% | 6.33% |
| Florence-2 Large | In-context | 10,499 | 29.06% | 3.13% | 2.96% | 2.85% | 2.24% | -0.7197 | 4.29% | 3.25% |
| Florence-2 Base | In-context | 10,499 | 27.52% | 4.16% | 3.94% | 3.64% | 2.87% | -0.7447 | 4.97% | 3.93% |
| DeepSeek-VL2 Tiny | In-context | 10,499 | 93.15% | 7.19% | 1.89% | 0.14% | 0.52% | -0.2161 | 10.72% | 5.41% |

## Metric definitions

- `BBox valid`: parsed, finite, ordered inclusive-XYXY box wholly inside the target image.
- `Acc@.25`, `Acc@.50`, and `Acc@.75`: fraction of all rows reaching the stated IoU threshold.
- `Mean 50:95`: mean single-box success over IoU thresholds 0.50 through 0.95; it is not detection mAP.
- `Mean GIoU`: all-row generalized IoU; invalid or missing boxes receive -1.0.
- `Center in GT`: predicted-box center lies inside the ground-truth box; invalid or missing boxes are misses.
- `Mean IoU`: all-row mean IoU; invalid or missing boxes receive zero.

## Machine-readable files

- `nine_model_metrics.json`: complete merged metrics, breakdowns, provenance and source hashes.
- `overall_metrics.csv`: headline metrics.
- `phase_ego_metrics.csv`: MOS phases 0/1/2 and EGO.
- `context_metrics.csv`: regular and in-context.
- `difficulty_metrics.csv`: empirical easy/medium/hard aggregates.
- `difficulty_assignment.csv`: the exact task-to-tier assignment.
- `task_type_metrics.csv`: every task type for every model.
- `provenance.csv`: checkpoints, revisions, backends, coverage and run paths.
# wsp-dual-arm
