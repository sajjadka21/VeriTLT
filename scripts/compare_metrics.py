"""Side-by-side table of eval_logicnlg metrics files.

    python scripts/compare_metrics.py "VeriTlT v5=outputs/auto_cs/logicnlg_valid_first50.metrics.json" \
        "caption once=outputs/auto_cs/logicnlg_valid_first50.caponce.metrics.json" --out outputs/analysis/x.md
Missing files are listed as such (the table is still written).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

COLS = [("tapex_acc", "TAPEX"), ("tapas_acc", "TAPAS"), ("sp_acc", "SP"), ("nli_acc", "NLI"),
        ("nli_acc_selflink", "NLI self"), ("distinct2", "D-2 (up)"), ("self_bleu4", "sB4 (down)"),
        ("bleu1", "B-1"), ("bleu2", "B-2"), ("bleu3", "B-3"), ("n_sents", "statements")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="label=path/to/metrics.json")
    ap.add_argument("--out")
    args = ap.parse_args()
    L = ["| system | " + " | ".join(c for _, c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for item in args.runs:
        label, path = item.split("=", 1)
        if not Path(path).exists():
            L.append(f"| {label} | missing: {path} |")
            continue
        m = json.load(open(path))
        cells = []
        for k, _ in COLS:
            v = m.get(k)
            cells.append("-" if v is None else (str(v) if k == "n_sents" else f"{100 * v:.1f}"))
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    txt = "\n".join(L) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
