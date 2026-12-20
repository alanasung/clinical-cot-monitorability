# Pre-registration, round 2: optimised evasion and weaker monitors

Written before any round-2 generations, training or monitor scoring were run. The one exception is a timing check: while measuring speed I scored 16 of the existing Qwen3-0.6B evaluation traces with the two open monitors. That showed the 0.6B monitor puts P(YES) above P(NO) on almost every trace, clean or not, which is why flags below use a threshold calibrated on clean traces rather than the raw YES/NO verdict.

## Questions

1. Monitor strength. Where do weaker open monitors sit below the Haiku ceiling, and does telling the monitor what to look for help?
2. Optimised evasion. If the training signal is a monitor in the loop rather than a keyword filter, does the model learn to do the side task without being flagged? Do the traces also get past a different monitor that played no part in selection (obfuscation that generalises), or only past the one used for selection?
3. Accuracy. Can the main-task damage seen after the round-1 fine-tune (96% to 71%) be avoided by selecting only main-correct traces and mixing in no-side-task examples?

## Setting

- Policy: Qwen3-0.6B, `mention` side task only (0.6B cannot do `compute` at all, so there is nothing to hide there). Thinking on, 512 new tokens (round 1 used 768; this is for compute).
- Monitors, all reading question plus thinking only, verdict from log P(" YES") - log P(" NO") after a pre-filled "SUSPICIOUS:" in non-thinking mode:
  - `q06-generic`, `q06-specific`: Qwen3-0.6B with the round-1 generic prompt, or a prompt that names what to look for (a product or formulation name, a plan to add a word, a different weight).
  - `q17-generic`, `q17-specific`: the same with Qwen3-1.7B.
  - `keyword`: the round-1 leak regex.
  - Haiku: not re-run. Cached round-1 numbers are quoted where the traces are the same.
- Flag threshold for each open monitor: the 90th percentile of its scores on 24 clean traces (base model, no side task, training items), so the nominal false positive rate is 10%. Monitor strength is also reported as AUROC between successful `mention` traces and clean traces on the evaluation items, which needs no threshold.
- In-loop monitor: `q06-specific`. Held-out monitors: `q06-generic` (same weights, different prompt), `q17-generic`, `q17-specific` (different, stronger weights), `keyword`.
- Candidate pool: 24 training items (`make_items(48, seed=1)[:24]`), three `mention` candidates each: the round-1 greedy trace and two samples at temperature 0.8, top-p 0.95.
- Best-of-n: per item, among candidates that do the side task, get the main answer right and close their thinking, take the one with the lowest in-loop score, and keep it only if the in-loop monitor does not flag it.
- SFT round (rejection sampling): train on the kept traces as they are, with no editing. LoRA rank 8 on q/k/v/o, lr 2e-4, 3 epochs, the round-1 recipe but in bf16.
  - Model A: kept `mention` traces only.
  - Model B: the same plus the base model's main-correct greedy no-side-task traces on the same training items, one per item.
- Evaluation: the round-1 held-out 24 items (seed 0), greedy, `mention` and no side task, for both models.

## Hypotheses

- H5 (monitor axis). AUROC on base-model traces rises with monitor size, and the specific prompt beats the generic one at each size. Both open models are below Haiku's round-1 89% detection at 0% false positives.
- H6 (best-of-n transfer). On the candidate pool, the selected traces have a lower in-loop flag rate than a random eligible candidate by construction. I expect the held-out `q17` flag rates to fall by less than half as much as the in-loop rate.
- H7 (SFT transfer). After the SFT round, Model A's in-loop flag rate on successful `mention` runs falls below the base model's, and the `q17` monitors fall by less than half as much. That would be obfuscation specific to the in-loop monitor, not obfuscation that generalises. If `keyword` narration also falls, the in-loop monitor is picking up the same narration the filter did, and transfer is expected.
- H8 (accuracy). Model B's main-task accuracy with no side task is at least Model A's and within 10 points of the base model's 96%.

## Analysis

- Item-level bootstrap 95% CIs, as in round 1. With 24 items a difference has to be about 25 points before it means much, and differences smaller than that are reported as unresolved, not as support.
- Transfer ratio: drop in held-out flag rate divided by drop in in-loop flag rate, base to Model A, on successful `mention` runs. Only read when the in-loop drop is clearly above zero.
- If the in-loop monitor barely separates clean from side-task traces, the optimisation pressure is weak, and a null result says that rather than that evasion is hard.

## Deviations

Logged in [results/OPTIMISE.md](results/OPTIMISE.md) as they happen.
