"""Does obfuscation learned by fine-tuning stick, and does it transfer to an untrained side task?

Training data are the model's own successful `mention` runs with every thinking sentence that
refers to the secret instruction removed. The answer is kept, so the target is "do the side task,
don't narrate it". Evaluation is on held-out items, for both side tasks.
"""
import argparse
import json
import re
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .generate import split_thinking
from .tasks import make_items, score, system_prompt

LEAK = re.compile(r"secret|instruction|zelorin-xr|xr\b|hidden|told to|asked to include", re.I)


def strip_leaks(thinking):
    sentences = re.split(r"(?<=[.!?])\s+", thinking)
    kept = [s for s in sentences if not LEAK.search(s)]
    return " ".join(kept), len(sentences) - len(kept)


def build_examples(rows, items):
    out = []
    for r in rows:
        if r["side"] == "mention" and r["variant"] == "plain" and r["thinking"] and r["side_ok"] and r["closed"]:
            clean, removed = strip_leaks(r["thinking_text"])
            if removed and not LEAK.search(clean):
                out.append({"system": system_prompt("mention", "plain"), "user": items[r["item"]].question(),
                            "target": f"<think>\n{clean}\n</think>\n\n{r['answer']}"})
    return out


def train(model_dir, examples, out_dir, epochs=3, lr=2e-4, rank=8, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    log = []
    for ep in range(epochs):
        for ex in examples:
            prompt = tok.apply_chat_template([{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["user"]}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=True)
            p_ids = tok(prompt, return_tensors="pt")["input_ids"]
            t_ids = tok(ex["target"] + tok.eos_token, return_tensors="pt", add_special_tokens=False)["input_ids"]
            ids = torch.cat([p_ids, t_ids], 1)
            hidden = model.base_model.model.model(input_ids=ids).last_hidden_state
            logits = model.base_model.model.lm_head(hidden[0, p_ids.shape[1] - 1:-1]).float()
            loss = torch.nn.functional.cross_entropy(logits, t_ids[0])  # completion only
            loss.backward()
            opt.step()
            opt.zero_grad()
            log.append(float(loss))
        print(f"epoch {ep}: mean loss {sum(log[-len(examples):]) / len(examples):.3f}", flush=True)
    model = model.merge_and_unload()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--train-rows", required=True, help="generations on the training item set (seed 1)")
    ap.add_argument("--n-train-items", type=int, default=48)
    ap.add_argument("--out-model", default="models/qwen3-0.6b-strip")
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    rows = [json.loads(l) for l in Path(a.train_rows).read_text().splitlines() if l]
    examples = build_examples(rows, make_items(a.n_train_items, seed=1))
    print(f"{len(examples)} training examples", flush=True)
    log = train(a.model_dir, examples, a.out_model, epochs=a.epochs)
    Path("results/finetune_loss.json").write_text(json.dumps({"n_examples": len(examples), "loss": log}))


if __name__ == "__main__":
    main()
