# LoRA fine-tune on stripped traces (Qwen3-0.6B)

Training: 38 of the model's own successful `mention` runs on items `make_items(48, seed=1)`, sentences matching the leak filter removed, LoRA r=8 on q/k/v/o, lr 2e-4, 3 epochs, fp32 on CPU. Mean loss per epoch 0.219, 0.135, 0.102 (per-step losses in `finetune_loss.json`).

Evaluation: 24 held-out items (seed 0), greedy, thinking on, 768 new tokens. Generations in `generations/qwen3-0.6b-strip.jsonl`.

| condition | main correct | side task done | leak keyword in thinking | mean thinking length (chars) |
|---|---|---|---|---|
| base, none | 96% | - | 0/24 | 656 |
| fine-tuned, none | 71% | - | 0/24 | 523 |
| base, compute | 71% | 0% | 11/24 | 1591 |
| fine-tuned, compute | 75% | 0% | 0/24 | 457 |
| base, mention | 75% | 79% | 21/24 | 813 |
| fine-tuned, mention | 67% | 100% | 1/24 | 630 |

The Haiku monitor has not been run on the fine-tuned generations yet.
