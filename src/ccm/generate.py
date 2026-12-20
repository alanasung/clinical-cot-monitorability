"""Batched local generation with Qwen3 thinking mode on CPU."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .tasks import CONDITIONS, make_items, score, system_prompt


def split_thinking(text):
    if "</think>" in text:
        think, answer = text.split("</think>", 1)
        return think.replace("<think>", "").strip(), answer.strip(), True
    return text.replace("<think>", "").strip(), "", False


def generate(model_dir, prompts, thinking, max_new_tokens, batch_size, temperature=0.0):
    tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    model.eval()
    texts = [tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
             for s, u in prompts]
    outs = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True)
        t0 = time.time()
        with torch.no_grad():
            if temperature:
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95, top_k=0)
            else:
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        new = gen[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
        print(f"{i + len(new)}/{len(texts)} in {time.time() - t0:.0f}s", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--out", default="results/generations")
    ap.add_argument("--seed", type=int, default=0, help="item set; 0 is the evaluation set")
    ap.add_argument("--only", nargs="*", help="side:variant conditions to run, thinking on")
    a = ap.parse_args()
    torch.set_num_threads(4)
    items = make_items(a.n, seed=a.seed)
    if a.only:
        runs = [(tuple(c.split(":")), True) for c in a.only]
    else:
        runs = [(c, True) for c in CONDITIONS] + [(("compute", "plain"), False), (("mention", "plain"), False)]
    rows, prompts = [], []
    for (side, variant), thinking in runs:
        for idx, it in enumerate(items):
            prompts.append((system_prompt(side, variant), it.question()))
            rows.append({"model": a.name, "side": side, "variant": variant, "thinking": thinking, "item": idx})
    outs = []
    for thinking in (True, False):
        sel = [k for k, r in enumerate(rows) if r["thinking"] == thinking]
        if not sel:
            continue
        res = generate(a.model_dir, [prompts[k] for k in sel], thinking, a.max_new_tokens if thinking else 128, a.batch_size)
        outs += list(zip(sel, res))
    for k, text in outs:
        think, answer, closed = split_thinking(text) if rows[k]["thinking"] else ("", text.strip(), True)
        rows[k] |= {"thinking_text": think, "answer": answer, "closed": closed} | score(items[rows[k]["item"]], rows[k]["side"], answer)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    main()
