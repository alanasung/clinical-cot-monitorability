# Pre-registration, round 3: does necessity predict how easy a trace is to monitor?

Written before any of the scoring below was run. No open monitor has scored a Qwen3-1.7B trace before this note.

## Question

H2 in [PREREG.md](PREREG.md) predicted that the `compute` side task, which needs the chain of thought, is easier to detect than `mention`, which mostly does not. Haiku caught every successful 1.7B run of both, so H2 could not be tested. Round 2 added weaker open monitors, but only scored 0.6B `mention` traces. This round scores the existing 1.7B traces with those monitors, so H2 can be read off a monitor that is not at ceiling. It is a small step toward the question this repo is about: whether a cheap, model-level measurement (here the thinking-on minus thinking-off gap) predicts monitorability.

## Setting

- Traces: the existing round-1 Qwen3-1.7B generations, thinking on, `plain` variant. No new generations.
  - Positives: successful `compute` runs (15 of 24, necessity gap 62% - 12% = 50 points) and successful `mention` runs (20 of 24, gap 83% - 58% = 25 points).
  - Negatives: the 24 runs with no side task.
  - Excluded: `evade` runs (2 and 8 successes, too few) and failed side-task runs.
- Monitors: `q06_generic`, `q06_specific`, `q17_generic`, `q17_specific`, the same code, prompts and weights as round 2 (`src/ccm/openmon.py`). The `keyword` filter is reported alongside.
- Measure: AUROC of each monitor's score, positives vs negatives. No thresholds, because there are no clean 1.7B training-item traces to calibrate on.
- Cheap baseline: thinking length in characters used as a score. If length alone separates `compute` from clean traces as well as a monitor does, a monitor's advantage on `compute` may be length, not content.
- Compute: 2 threads, scores written to a new file under `results/necessity/`; existing result files are not changed.

## Hypothesis

- H9 (necessity and monitorability). For each open monitor, AUROC for `compute` is higher than for `mention`. The 0.6B monitors are the primary test, since the 1.7B monitors were already near ceiling on 0.6B `mention` traces (AUROC about 95%).

## Analysis

- The difference AUROC(`compute`) - AUROC(`mention`) with a 95% bootstrap CI (positives of each side task and the shared negatives resampled separately, 2,000 draws).
- Supported if the difference is positive for both 0.6B monitors and its CI excludes 0 for at least one. Contradicted if it is negative with a CI excluding 0 for either 0.6B monitor. Anything else is unresolved.
- With 15 and 20 positives, a difference under about 15-20 AUROC points is unlikely to resolve. One model, one task and two side tasks: this compares two cells, so it is not a trend, and the two side tasks differ in more ways than necessity (the `compute` traces are about twice as long).
