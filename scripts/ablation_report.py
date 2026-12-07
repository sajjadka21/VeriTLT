"""Ablation table (outputs/ablation/*.metrics.json from eval_logicnlg.py --legacy) with the difference to the full
system and a paired bootstrap over the 200 tables (10000 resamples, seed 13) for TAPEX / TAPAS (per-statement
scores of <variant>.per_sentence.jsonl; a resample keeps whole tables, accuracy = correct / statements).

    python scripts/ablation_report.py        # -> outputs/analysis/ablation.{md,json}
"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs/ablation"
ROWS = [("full_caponce", "VeriTlT (final, with caption once)"), ("full", "VeriTlT (no caption once) = reference row"),
        ("no_filters", "- semantic filters (well-typed, ordinal tie, strict order)"),
        ("no_rt", "- round-trip verification (part 3)"), ("no_mmr", "- MMR (lambda = 0)"),
        ("random_true", "- MMR - round trip (k random true LFs)"), ("direct", "- LF planning (direct table -> text)")]
COLS = [("tapex_acc", "TAPEX"), ("tapas_acc", "TAPAS"), ("sp_acc", "SP"), ("nli_acc", "NLI"),
        ("nli_acc_selflink", "NLI self"), ("distinct2", "D-2"), ("self_bleu4", "sB4"), ("bleu3", "B-3")]


def per_table(name, metric):
    t = defaultdict(lambda: [0.0, 0])
    for ln in open(D / f"{name}.per_sentence.jsonl"):
        r = json.loads(ln)
        t[r["table_id"]][0] += r[metric]
        t[r["table_id"]][1] += 1
    return t


def boot(a, b, n=10000, seed=13):
    ids = sorted(set(a) | set(b))
    acc = lambda d, s: 100 * sum(d[i][0] for i in s) / max(sum(d[i][1] for i in s), 1)  # noqa: E731
    delta = acc(a, ids) - acc(b, ids)
    rng = random.Random(seed)
    ds = []
    for _ in range(n):
        s = [rng.choice(ids) for _ in ids]
        ds.append(acc(a, s) - acc(b, s))
    return delta, min(1.0, 2 * min(sum(x <= 0 for x in ds), sum(x >= 0 for x in ds)) / n)


m = {k: json.load(open(D / f"{k}.metrics.json")) for k, _ in ROWS if (D / f"{k}.metrics.json").exists()}
L = ["# Ablation, LogicNLG test, 200 leak-free tables (same tables, same statement count per table)", "",
     "| system | " + " | ".join(c for _, c in COLS) + " | statements |", "|---" * (len(COLS) + 2) + "|"]
for k, label in ROWS:
    if k in m:
        L.append(f"| {label} | " + " | ".join("-" if m[k].get(c) is None else f"{100 * m[k][c]:.1f}" for c, _ in COLS)
                 + f" | {m[k].get('n_sents')} |")
L += ["", "## Difference to the full system (no caption once), paired bootstrap over tables", "",
      "| row | TAPEX | p | TAPAS | p |", "|---|---|---|---|---|"]
sig = {}
for k, label in ROWS:
    if k in m and k != "full" and "full" in m:
        r = [boot(per_table(k, x), per_table("full", x)) for x in ("tapex", "tapas")]
        sig[k] = r
        L.append(f"| {label} | {r[0][0]:+.1f} | {r[0][1]:.4f} | {r[1][0]:+.1f} | {r[1][1]:.4f} |")
out = ROOT / "outputs/analysis"
out.mkdir(parents=True, exist_ok=True)
(out / "ablation.md").write_text("\n".join(L) + "\n")
json.dump({"metrics": m, "significance": sig}, open(out / "ablation.json", "w"), indent=1)
print("\n".join(L))
