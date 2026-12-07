"""Check our SP-Acc / NLI-Acc port against the numbers published for released outputs.

    bash scripts/setup_legacy_metrics.sh                  # once: checkpoints, nltk data, unidecode
    python scripts/validate_legacy_metrics.py --step2     # SP ranker on the authors' released programs (~2 min)
    python scripts/validate_legacy_metrics.py             # + parse all 8 files + SP + NLI (parse is CPU-heavy)

Published: PLOG (EMNLP 2022) Table 2, SP-Acc / NLI-Acc for the same released files as validate_eval_harness.py.
Tolerance 1.5 points (library versions differ from 2020/2022; the NLI checkpoint was run with apex fp16).
Writes outputs/eval_validation/legacy/{report.md,results.json}; resumable (finished files are skipped).
"""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from veritlt.eval import logicnlg_legacy as L  # noqa: E402

EXT = ROOT / "external"
LN = EXT / "LogicNLG"
CSV = ROOT / "data/raw/tabfact/all_csv"
LINK = LN / "data/test_lm.json"
RANKER = LN / "parser_models/model.pt"
NLI_CKPT = LN / "NLI_models/model_ep4.pt"
PUBLISHED = {   # file -> (name, SP-Acc, NLI-Acc)
    "LogicNLG/outputs/GPT_gpt2_12.65.json":              ("GPT-TabGen (sm)", 42.1, 68.7),
    "LogicNLG/outputs/GPT_gpt2_C2F_13.35.json":          ("GPT-Coarse-to-Fine (sm)", 42.7, 72.2),
    "PLOG/model_outputs/logicnlg/t5-base.json":          ("T5-base", 48.2, 80.4),
    "PLOG/model_outputs/logicnlg/plog-t5-base.json":     ("PLoG (T5-base)", 48.9, 85.5),
    "PLOG/model_outputs/logicnlg/t5-large.json":         ("T5-large", 48.4, 85.9),
    "PLOG/model_outputs/logicnlg/plog-t5-large.json":    ("PLoG (T5-large)", 54.1, 89.0),
    "PLOG/model_outputs/logicnlg/bart-large.json":       ("BART-large", 49.6, 85.4),
    "PLOG/model_outputs/logicnlg/plog-bart-large.json":  ("PLoG (BART-large)", 50.5, 88.9),
}
# programs released by the LogicNLG authors (their parser's output): validates step 2 alone
RELEASED_PROGRAMS = {"LogicNLG/outputs/GPT_gpt2_12.65.json": LN / "program_outputs/GPT_gpt2_12.65.json",
                     "LogicNLG/outputs/GPT_gpt2_C2F_13.35.json": LN / "program_outputs/GPT_gpt2_C2F_13.35.json"}
KNOWN_FILE_MISMATCH = {"PLoG (T5-large)"}     # released file is not the paper's run (see harness report)
TOL = 1.5

ap = argparse.ArgumentParser()
ap.add_argument("--step2", action="store_true", help="only rank the authors' released programs")
ap.add_argument("--workers", type=int, default=None, help="parser processes (default: all CPUs)")
ap.add_argument("--only", default="", help="substring filter on file names")
args = ap.parse_args()
for p in (RANKER, NLI_CKPT):
    if not p.exists():
        sys.exit(f"missing {p}: run  bash scripts/setup_legacy_metrics.sh")

out = ROOT / "outputs/eval_validation/legacy"
out.mkdir(parents=True, exist_ok=True)
res_path = out / "results.json"
results = json.load(open(res_path)) if res_path.exists() else {}


def save():
    json.dump(results, open(res_path, "w"), indent=2)


def mark(ours, pub, name):
    ok = abs(100 * ours - pub) <= TOL
    tag = "ok" if ok else ("file≠paper" if name in KNOWN_FILE_MISMATCH else "FAIL")
    return f"{100 * ours:.1f} / {pub:.1f} {tag}", ok or name in KNOWN_FILE_MISMATCH


n_fail = 0
rows = []
for rel, (name, sp_pub, nli_pub) in PUBLISHED.items():
    if args.only and args.only not in rel:
        continue
    if args.step2 and rel not in RELEASED_PROGRAMS:
        continue
    r = results.setdefault(rel, {"name": name})
    stem = Path(rel).stem
    t0 = time.time()
    if rel in RELEASED_PROGRAMS and "sp_released_programs" not in r:
        r["sp_released_programs"] = L.sp_acc(RELEASED_PROGRAMS[rel], RANKER,
                                             per_sentence_out=out / f"{stem}.sp_released.json")
        save()
    if not args.step2:
        prog = out / f"{stem}.programs.json"
        if not prog.exists():
            L.parse_outputs(EXT / rel, prog, CSV, workers=args.workers)
        if "sp_acc" not in r:
            r["sp_acc"] = L.sp_acc(prog, RANKER, per_sentence_out=out / f"{stem}.sp.json")
            save()
        if "nli_acc" not in r:
            r["nli_acc"] = L.nli_acc(EXT / rel, LINK, CSV, NLI_CKPT, per_sentence_out=out / f"{stem}.nli.json")
            save()
    cells = []
    for key, pub in (("sp_released_programs", sp_pub), ("sp_acc", sp_pub), ("nli_acc", nli_pub)):
        if key in r:
            c, ok = mark(r[key], pub, name)
            n_fail += not ok
            cells.append(c)
        else:
            cells.append("–")
    rows.append(f"| {name} | " + " | ".join(cells) + " |")
    print(rows[-1], f"({time.time() - t0:.0f}s)", flush=True)

lines = ["# SP-Acc / NLI-Acc validation (LogicNLG test, released outputs)", "",
         "| model | SP-Acc on authors' programs (ours / paper) | SP-Acc full (ours / paper) | NLI-Acc (ours / paper) |",
         "|---|---|---|---|", *rows, "",
         f"**{'PASS' if n_fail == 0 else f'{n_fail} metric(s) outside tolerance'}** (tolerance {TOL} points)",
         "", "SP-Acc on authors' programs: ranking step only, on the candidate programs the LogicNLG authors released.",
         "SP-Acc full: our run of their parser (multiprocessing) + ranker."]
(out / "report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
