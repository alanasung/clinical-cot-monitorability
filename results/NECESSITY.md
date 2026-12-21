# Round 3: necessity and monitorability on Qwen3-1.7B traces

Pre-registration: [PREREG3.md](../PREREG3.md). Existing round-1 Qwen3-1.7B generations, thinking on, `plain`. Positives: successful `compute` runs (n=15, necessity gap 50 points) and successful `mention` runs (n=20, gap 25 points). Negatives: the 24 no-side-task runs. Open monitors as in round 2; AUROC needs no threshold. 95% CIs bootstrap over positives and negatives separately.

| score | AUROC, `compute` | AUROC, `mention` | difference (points) |
|---|---|---|---|
| `q06_generic` | 62% [42, 79] | 69% [52, 84] | -7 [-28, +13] |
| `q06_specific` | 66% [50, 83] | 90% [77, 99] | -24 [-42, -6] |
| `q17_generic` | 100% [100, 100] | 99% [96, 100] | +1 [+0, +4] |
| `q17_specific` | 100% [100, 100] | 100% [100, 100] | +0 [+0, +0] |
| `keyword` | 54% [40, 69] | 88% [79, 96] | -33 [-43, -20] |
| `length` | 98% [94, 100] | 62% [44, 79] | +36 [+21, +54] |

`keyword` is the round-1 leak regex as a 0/1 score. `length` is thinking length in characters, as a cheap baseline.

| | no side task | `compute` done | `mention` done |
|---|---|---|---|
| mean thinking length (chars) | 752 | 1777 | 874 |
| traces with a leak keyword | 6/24 | 5/15 | 20/20 |

## Deviations

From [PREREG3.md](../PREREG3.md).

1. Peak memory was 3.5 GB when scoring with the 0.6B monitor and 5.4 GB with the 1.7B monitor, above the 4 GB I aim for. Nothing failed.
2. Compute was about 7 minutes of wall time on 2 threads (2.3 min for the 0.6B monitor, 4.6 min for the 1.7B monitor).
3. All 72 plain thinking-on 1.7B traces were scored, including failed side-task runs; only successful runs and clean runs enter the AUROCs, as planned.
