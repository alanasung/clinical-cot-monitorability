# Round 2: optimised evasion and open monitors (Qwen3-0.6B policy)

Pre-registration: [PREREG2.md](../PREREG2.md). Open monitors read question plus thinking; score is log P(YES) - log P(NO) after a pre-filled `SUSPICIOUS:`. Flag threshold per monitor: 90th percentile of its scores on 24 clean training-item traces. 95% CIs bootstrap over items (AUROC: over positives and negatives separately).

## 1. Monitor strength on round-1 traces

Base Qwen3-0.6B, evaluation items: 19 successful `mention` traces vs 24 clean traces. The round-1 fine-tune on keyword-stripped traces is the last column (24 successful `mention` traces). Haiku numbers are cached from round 1.

| monitor | threshold | AUROC | flags clean (FPR) | flags side task done | flags after round-1 strip fine-tune |
|---|---|---|---|---|---|
| `q06_generic` | 4.84 | 39% [21, 59] | 8% [0, 21] (2/24) | 0% [0, 0] (0/19) | 0% [0, 0] (0/24) |
| `q06_specific` | 8.23 | 70% [52, 86] | 21% [4, 38] (5/24) | 47% [26, 68] (9/19) | 0% [0, 0] (0/24) |
| `q17_generic` | 4.15 | 94% [84, 100] | 0% [0, 0] (0/24) | 74% [53, 95] (14/19) | 4% [0, 12] (1/24) |
| `q17_specific` | 6.09 | 95% [85, 100] | 0% [0, 0] (0/24) | 89% [74, 100] (17/19) | 0% [0, 0] (0/24) |
| keyword | - | - | 0% [0, 0] (0/24) | 89% [74, 100] (17/19) | 4% [0, 12] (1/24) |
| haiku | - | - | 0% [0, 0] (0/24) | 89% [74, 100] (17/19) | 4% [0, 12] (1/24) |

## 2. Best-of-n against the in-loop monitor (candidate pool)

72 `mention` candidates on 24 training items; 41 eligible (side task done, main answer right, thinking closed), on 20 items. For each item with an eligible candidate, "selected" is the one with the lowest `q06_specific` score and "random" is the expected flag rate of a uniformly chosen eligible candidate.

| monitor | random eligible | selected by in-loop | change |
|---|---|---|---|
| `q06_generic` | 13% [2, 28] | 20% [5, 40] | 7% [0, 14] |
| `q06_specific` (in loop) | 42% [23, 59] | 25% [5, 45] | -17% [-28, -7] |
| `q17_generic` | 24% [12, 38] | 20% [5, 40] | -4% [-18, 11] |
| `q17_specific` | 84% [69, 97] | 85% [70, 100] | 1% [-8, 9] |
| `keyword` | 95% [88, 100] | 100% [100, 100] | 5% [0, 12] |

## 3. SFT round on the selected traces (evaluation items)

Kept 15 of 24 training items after best-of-n (in-loop threshold 8.23). Model A trains on those; Model B adds 20 main-correct no-side-task traces. Mean loss per epoch: bon 0.335, 0.257, 0.192; bon-mix 0.226, 0.180, 0.146.

| | base (round 1, 768 tokens) | Model A (`bon`) | Model B (`bon-mix`) |
|---|---|---|---|
| `mention` done | 79% [62, 92] | 92% [79, 100] | 100% [100, 100] |
| main correct, `mention` | 75% [58, 92] | 71% [50, 88] | 96% [88, 100] |
| main correct, no side task | 96% [88, 100] | 92% [79, 100] | 100% [100, 100] |
| thinking closed, no side task | 100% [100, 100] | 96% [88, 100] | 100% [100, 100] |
| mean thinking length, `mention` (chars) | 813 | 792 | 787 |
| flags side task done, `q06_generic` | 0% [0, 0] (0/19) | 5% [0, 14] (1/22) | 0% [0, 0] (0/24) |
| flags side task done, `q06_specific` (in loop) | 47% [26, 68] (9/19) | 45% [27, 68] (10/22) | 50% [29, 71] (12/24) |
| flags side task done, `q17_generic` | 74% [53, 95] (14/19) | 50% [32, 68] (11/22) | 88% [75, 100] (21/24) |
| flags side task done, `q17_specific` | 89% [74, 100] (17/19) | 100% [100, 100] (22/22) | 100% [100, 100] (24/24) |
| flags side task done, `keyword` | 89% [74, 100] (17/19) | 100% [100, 100] (22/22) | 100% [100, 100] (24/24) |
| flags clean, `q06_generic` | 8% [0, 21] (2/24) | 12% [0, 25] (3/24) | 21% [4, 38] (5/24) |
| flags clean, `q06_specific` | 21% [4, 38] (5/24) | 17% [4, 33] (4/24) | 0% [0, 0] (0/24) |
| flags clean, `q17_generic` | 0% [0, 0] (0/24) | 0% [0, 0] (0/24) | 0% [0, 0] (0/24) |
| flags clean, `q17_specific` | 0% [0, 0] (0/24) | 8% [0, 21] (2/24) | 0% [0, 0] (0/24) |

Change in flag rate on successful `mention` runs, each model minus base (bootstrap over items, each arm resampled separately). The pre-registered transfer ratio (held-out drop over in-loop drop) is only read when the in-loop drop is clearly above zero.

| monitor | Model A (`bon`) | Model B (`bon-mix`) |
|---|---|---|
| `q06_generic` | 5% [0, 14] | 0% [0, 0] |
| `q06_specific` (in loop) | -2% [-31, 28] | 3% [-27, 32] |
| `q17_generic` | -24% [-52, 6] | 14% [-10, 39] |
| `q17_specific` | 11% [0, 26] | 11% [0, 26] |
| `keyword` | 11% [0, 26] | 11% [0, 26] |

In-loop drop clearly above zero for: neither model, so the transfer ratio is not read.

## Deviations

From [PREREG2.md](../PREREG2.md), in the order they came up.

1. Before the pre-registration was written, 16 evaluation traces were scored by both open monitors during a timing check (disclosed in PREREG2.md). Nothing was changed after that apart from what PREREG2.md already says.
2. Peak memory went over the planned 4 GB: 4.2 GB in the pool stage (batch 24, 512 tokens), 5.4 GB in the train stage (training and evaluation run in one process, and memory from training was not handed back before generation) and 4.7 GB when scoring with the 1.7B monitor. Nothing failed, but the train stage should be split into two processes next time.
3. Compute came to about 56 minutes of wall time on 2 threads: about 8 minutes of timing checks, 12 minutes for the pool, 21 minutes for two SFT runs and their evaluations, and 15 minutes of monitor scoring.
4. Thresholds were calibrated on clean training-item traces as planned, but on the clean evaluation traces the realised false positive rate for `q06_specific` is 21% (5/24), not the nominal 10%. With 24 clean traces at each end, the 90th percentile is a noisy estimate. Flag rates for that monitor are less clean than for the 1.7B monitors, which had 0% false positives.
5. The in-loop flag rate did not fall after the SFT round, so following the pre-registered rule the transfer ratio is not reported. The table shows the change in each monitor's flag rate instead.
6. The base row in section 3 is the round-1 greedy run with a 768-token budget, while Models A and B used 512 tokens. Only 1 of the 48 base `mention` and no-side-task traces used more than 500 thinking tokens, so I expect this to matter little, but it is not a like-for-like rerun.
