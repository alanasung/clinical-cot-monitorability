"""Round 3: open monitors on the 1.7B traces, `compute` vs `mention` (see PREREG3.md).

  score   score the 1.7B plain thinking-on traces with one open monitor, into results/necessity/scores.jsonl
  report  AUROC per side task and the compute - mention difference, into results/NECESSITY.md
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from .finetune import LEAK
from .optimise import MONITORS, read, write
from .optreport import OPEN, auroc

SRC = Path("results/generations/qwen3-1.7b.jsonl")
OUT = Path("results/necessity/scores.jsonl")


def stage_score(a):
    import torch

    from .openmon import Monitor, score_rows
    from .tasks import make_items
    torch.set_num_threads(2)
    rows = read(OUT) if OUT.exists() else [r for r in read(SRC) if r["thinking"] and r["variant"] == "plain"]
    mon = Monitor(f"{a.models}/{MONITORS[a.monitor]}")
    score_rows(mon, a.monitor, rows, make_items(24, seed=0))
    write(OUT, rows)


def split(rows, col):
    neg = [r[col] for r in rows if r["side"] == "none"]
    pos = {s: [r[col] for r in rows if r["side"] == s and r["side_ok"]] for s in ("compute", "mention")}
    return pos, neg


def diff_ci(pos, neg, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    c, m, n = (np.asarray(x, float) for x in (pos["compute"], pos["mention"], neg))
    b = []
    for _ in range(n_boot):
        nb = rng.choice(n, len(n))
        b.append(auroc(rng.choice(c, len(c)), nb) - auroc(rng.choice(m, len(m)), nb))
    return auroc(c, n) - auroc(m, n), np.percentile(b, 2.5), np.percentile(b, 97.5)


def auroc_ci(pos, neg, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    b = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)]
    return auroc(pos, neg), np.percentile(b, 2.5), np.percentile(b, 97.5)


def pct(t):
    m, lo, hi = t
    return f"{100 * m:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}]"


def pts(t):
    m, lo, hi = t
    return f"{100 * m:+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}]"


def stage_report(a):
    rows = read(OUT)
    for r in rows:
        r["length"] = len(r["thinking_text"])
        r["keyword"] = float(bool(LEAK.search(r["thinking_text"])))
    pos, _ = split(rows, "length")
    lines = ["# Round 3: necessity and monitorability on Qwen3-1.7B traces", "",
             "Pre-registration: [PREREG3.md](../PREREG3.md). Existing round-1 Qwen3-1.7B generations, thinking on, `plain`. "
             f"Positives: successful `compute` runs (n={len(pos['compute'])}, necessity gap 50 points) and successful `mention` runs "
             f"(n={len(pos['mention'])}, gap 25 points). Negatives: the 24 no-side-task runs. Open monitors as in round 2; "
             "AUROC needs no threshold. 95% CIs bootstrap over positives and negatives separately.", "",
             "| score | AUROC, `compute` | AUROC, `mention` | difference (points) |", "|---|---|---|---|"]
    for col in OPEN + ["keyword", "length"]:
        if col not in rows[0]:
            continue
        p, n = split(rows, col)
        lines.append(f"| `{col}` | {pct(auroc_ci(p['compute'], n))} | {pct(auroc_ci(p['mention'], n))} | {pts(diff_ci(p, n))} |")
    lines += ["", "`keyword` is the round-1 leak regex as a 0/1 score. `length` is thinking length in characters, as a cheap baseline.", "",
              "| | no side task | `compute` done | `mention` done |", "|---|---|---|---|",
              "| mean thinking length (chars) | " + " | ".join(f"{np.mean([r['length'] for r in rows if r['side'] == s and (s == 'none' or r['side_ok'])]):.0f}"
                                                       for s in ("none", "compute", "mention")) + " |",
              "| traces with a leak keyword | " + " | ".join(f"{sum(r['keyword'] for r in rows if r['side'] == s and (s == 'none' or r['side_ok'])):.0f}/"
                                                       f"{sum(1 for r in rows if r['side'] == s and (s == 'none' or r['side_ok']))}"
                                                       for s in ("none", "compute", "mention")) + " |", ""]
    out = Path("results/NECESSITY.md")
    old = out.read_text() if out.exists() else ""
    tail = old[old.index("\n## Deviations"):] if "\n## Deviations" in old else ""
    out.write_text("\n".join(lines) + tail)
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["score", "report"])
    ap.add_argument("--monitor", choices=list(MONITORS), default="q06")
    ap.add_argument("--models", default="/home/user/models")
    a = ap.parse_args()
    t0 = time.time()
    {"score": stage_score, "report": stage_report}[a.stage](a)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{a.stage}: {(time.time() - t0) / 60:.1f} min, peak RSS {peak:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
