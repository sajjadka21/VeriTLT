"""Evaluate one LogicNLG output file with the validated harness.

    python scripts/eval_logicnlg.py --input outputs/our_system/test.json [--no-model] [--legacy] [--split test]

Input: {"<table_id>.html.csv": [sentence, ...]}. Writes <input>.metrics.json and <input>.per_sentence.jsonl.
BLEU is the mean sentence-level BLEU that published LogicNLG numbers use (see logicnlg_eval.py).
--legacy adds SP-Acc and NLI-Acc (original LogicNLG checkpoints; scripts/setup_legacy_metrics.sh once):
the parse step of SP-Acc is CPU-heavy (~7 s per sentence per core).
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

from veritlt.eval.logicnlg_eval import evaluate_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--split", default="test", choices=["val", "test"])
ap.add_argument("--no-model", action="store_true", help="skip TAPEX/TAPAS (CPU only)")
ap.add_argument("--legacy", action="store_true", help="also SP-Acc and NLI-Acc")
ap.add_argument("--workers", type=int, default=None, help="parser processes for SP-Acc (default: all CPUs)")
args = ap.parse_args()

from veritlt.utils.gpu import limit_gpu  # noqa: E402
limit_gpu()                                    # TAPEX / TAPAS / NLI need far less; never take the whole card
inp = Path(args.input).resolve()      # absolute: the SP/NLI code runs inside external/LogicNLG
refs, csv = ROOT / f"external/LogicNLG/data/{args.split}_lm.json", ROOT / "data/raw/tabfact/all_csv"
res = evaluate_file(inp, refs, csv,
                    models=() if args.no_model else ("tapex", "tapas"),
                    per_sentence_out=inp.with_suffix(".per_sentence.jsonl"))
if args.legacy:
    from veritlt.eval import logicnlg_legacy as L
    lnlg = ROOT / "external/LogicNLG"
    prog = inp.with_suffix(".programs.json")
    if not prog.exists():
        L.parse_outputs(inp, prog, csv, workers=args.workers)
    res["sp_acc"] = L.sp_acc(prog, lnlg / "parser_models/model.pt", per_sentence_out=inp.with_suffix(".sp.json"))
    res["nli_acc"] = L.nli_acc(inp, refs, csv, lnlg / "NLI_models/model_ep4.pt",
                               per_sentence_out=inp.with_suffix(".nli.json"))
    # same NLI model, each sentence linked to its own columns by the authors' linker (official number stays above)
    links = L.link_outputs(inp, csv, workers=args.workers)
    res["nli_acc_selflink"] = L.nli_acc(inp, refs, csv, lnlg / "NLI_models/model_ep4.pt", self_links=links,
                                        per_sentence_out=inp.with_suffix(".nli_selflink.json"))
json.dump(res, open(inp.with_suffix(".metrics.json"), "w"), indent=2)
print(" | ".join(f"{k} {100 * v:.1f}" for k, v in res.items()
                 if isinstance(v, float)))
