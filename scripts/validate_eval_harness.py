"""Check the LogicNLG harness against numbers published for released outputs (PLOG, EMNLP 2022, Table 2).

    python scripts/validate_eval_harness.py --no-model     # BLEU + diversity only (CPU, ~1 min)
    python scripts/validate_eval_harness.py                # + TAPEX-Acc, TAPAS-Acc (GPU, ~30 min)

A metric passes if |ours - published| <= tolerance (BLEU 0.15 = rounding; model accuracies 1.5,
because library versions differ from 2022). Writes outputs/eval_validation/{report.md,results.json}.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

from veritlt.eval.logicnlg_eval import Verifier, evaluate_file  # noqa: E402

EXT = ROOT / "external"
REFS = EXT / "LogicNLG/data/test_lm.json"
CSV = ROOT / "data/raw/tabfact/all_csv"
# file -> published (BLEU-1, BLEU-2, BLEU-3, TAPEX-Acc, TAPAS-Acc), PLOG Table 2
PUBLISHED = {
    "LogicNLG/outputs/GPT_gpt2_12.65.json":     ("GPT-TabGen (sm)", 48.8, 27.1, 12.6, 46.0, 45.5),
    "LogicNLG/outputs/GPT_gpt2_C2F_13.35.json": ("GPT-Coarse-to-Fine (sm)", 46.6, 26.8, 13.3, 44.6, 45.6),
    "PLOG/model_outputs/logicnlg/t5-base.json":          ("T5-base", 52.6, 32.6, 19.3, 52.4, 56.2),
    "PLOG/model_outputs/logicnlg/plog-t5-base.json":     ("PLoG (T5-base)", 51.7, 32.3, 18.9, 61.7, 62.3),
    "PLOG/model_outputs/logicnlg/t5-large.json":         ("T5-large", 53.4, 34.1, 20.4, 65.5, 66.2),
    "PLOG/model_outputs/logicnlg/plog-t5-large.json":    ("PLoG (T5-large)", 53.7, 34.1, 20.4, 75.9, 76.0),
    "PLOG/model_outputs/logicnlg/bart-large.json":       ("BART-large", 54.5, 34.6, 20.6, 63.3, 67.1),
    "PLOG/model_outputs/logicnlg/plog-bart-large.json":  ("PLoG (BART-large)", 54.9, 35.0, 21.0, 73.7, 74.4),
}
# Distinct-2 / Self-BLEU-4 published by LoFT (EACL 2023, Table 1) for the same released files
PUBLISHED_DIV = {"GPT-TabGen (sm)": (59.0, 55.3), "GPT-Coarse-to-Fine (sm)": (60.3, 52.8)}
# Released file differs from the paper's table by the same offset on BLEU-1/2/3 (+0.4/+0.7/+0.7)
# while the 7 other files match exactly with the same code: the release is not the paper's run.
KNOWN_FILE_MISMATCH = {"PLoG (T5-large)"}
# Model accuracies: two papers report different TAPEX-Acc for the same GPT files
# (PLOG 46.0 / 44.6, LoFT 45.0 / 44.1), so implementations differ by ~1 point.
TOL = {"bleu": 0.15, "model": 1.5, "div": 0.15}

ap = argparse.ArgumentParser()
ap.add_argument("--no-model", action="store_true")
args = ap.parse_args()
models = () if args.no_model else ("tapex", "tapas")
verifiers = {m: Verifier(m) for m in models}

out_dir = ROOT / "outputs/eval_validation"
out_dir.mkdir(parents=True, exist_ok=True)
keys = [("bleu1", 1, "bleu"), ("bleu2", 2, "bleu"), ("bleu3", 3, "bleu")] + \
       [("tapex_acc", 4, "model"), ("tapas_acc", 5, "model")][:len(models)]
rows, results, n_fail = [], [], 0
for rel, pub in PUBLISHED.items():
    name = pub[0]
    r = evaluate_file(EXT / rel, REFS, CSV, models=models, verifiers=verifiers,
                      per_sentence_out=out_dir / f"{Path(rel).stem}.per_sentence.jsonl")
    r["name"] = name
    results.append(r)
    cells = []
    for k, i, kind in keys:
        ours, p = 100 * r[k], pub[i]
        ok = abs(ours - p) <= TOL[kind]
        if not ok and kind == "bleu" and name in KNOWN_FILE_MISMATCH:
            cells.append(f"{ours:.1f} / {p:.1f} file≠paper")
            continue
        n_fail += not ok
        cells.append(f"{ours:.1f} / {p:.1f} {'ok' if ok else 'FAIL'}")
    for j, k in enumerate(["distinct2", "self_bleu4"]):
        ours = 100 * r[k]
        if name in PUBLISHED_DIV:
            p = PUBLISHED_DIV[name][j]
            ok = abs(ours - p) <= TOL["div"]
            n_fail += not ok
            cells.append(f"{ours:.1f} / {p:.1f} {'ok' if ok else 'FAIL'}")
        else:
            cells.append(f"{ours:.1f}")
    rows.append(f"| {name} | " + " | ".join(cells) + " |")
    print(rows[-1], flush=True)

head = "| model | " + " | ".join(f"{k} (ours / paper)" for k, _, _ in keys) + " | Distinct-2 (ours / LoFT) | Self-BLEU-4 (ours / LoFT) |"
lines = ["# LogicNLG harness validation (test set, released outputs)", "", head,
         "|---" * (len(keys) + 3) + "|", *rows, "",
         f"**{'PASS' if n_fail == 0 else f'{n_fail} metric(s) outside tolerance'}** "
         f"(tolerance: BLEU {TOL['bleu']}, diversity {TOL['div']}, model accuracies {TOL['model']})",
         "", "BLEU = mean sentence-level BLEU (what LogicNLG/PLOG/LoFT publish), not corpus BLEU.",
         "file≠paper: the released PLoG (T5-large) file is offset on all three BLEUs while the other 7 "
         "files match exactly, so that release is not the run in the paper's table."]
(out_dir / "report.md").write_text("\n".join(lines) + "\n")
json.dump(results, open(out_dir / "results.json", "w"), indent=2)
print("\n".join(lines))
