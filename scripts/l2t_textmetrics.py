"""TlT's Table 2 metrics for our Logic2Text outputs, computed the way TlT's own evaluation does
(external/tlt/Table2Logic/src/logic2text/evaluation/automatic_eval.py):

  B-4     HF 'sacrebleu' metric      = sacrebleu.corpus_bleu, default settings, one reference
  R-1/2/L HF 'rouge' metric          = rouge_score RougeScorer(use_stemmer=False) + BootstrapAggregator, mid F1
  BERTs   evaluate 'bertscore', lang="en" = bert_score.score(lang="en") (roberta-large, defaults), mean F1
  BARTs   their BARTScorer(checkpoint='facebook/bart-large-cnn').score(hyp, refs), mean  (their own file, imported)

All are reported x100 except BARTScore, as in their table. Every example is scored (TlT's script drops examples
without a hypothesis; ours has none). Settings whose outputs exist: gold_lf, gold_cs (l2t_compare.hyps_of).

    python scripts/l2t_textmetrics.py           # outputs/l2t/textmetrics_test.{json,md}; GPU (VERITLT_GPU_GB cap)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

TLT = {  # their Table 2 (test): B-4, R-1, R-2, R-L, BERTs, BARTs
    "gold_lf": ("TlT_gold", [31.7, 62.4, 38.7, 52.8, 93.1, -2.65]),
    "gold_cs": ("TlT", [27.2, 56.0, 33.1, 47.7, 92.0, -2.99]),
    "table_only": ("TlT_noCS", [15.6, 39.0, 18.9, 32.2, 87.9, -4.03]),
}
COLS = ["bleu4", "rouge1", "rouge2", "rougeL", "bertscore_f1", "bartscore"]


def need(mod, pip):
    try:
        return __import__(mod)
    except ImportError:
        sys.exit(f"missing {mod}: {sys.executable} -m pip install {pip}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    sacrebleu = need("sacrebleu", "sacrebleu==2.4.3")
    need("rouge_score", "rouge-score==0.1.2")
    need("bert_score", "bert-score==0.3.13")
    from rouge_score import rouge_scorer, scoring
    import bert_score
    from l2t_compare import OUT, hyps_of
    from veritlt.data.logic2text import load_split
    from veritlt.utils.gpu import limit_gpu
    limit_gpu()
    spec = importlib.util.spec_from_file_location(
        "tlt_bart_score", ROOT / "external/tlt/Table2Logic/src/logic2text/evaluation/utils/bart_score.py")
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    bart = bs.BARTScorer(device="cuda", checkpoint="facebook/bart-large-cnn")

    exs = load_split(ROOT / "data/processed/logic2text", args.split)
    ref_of = {e.id: e.sent for e in exs}
    res = {}
    for s in ("gold_lf", "gold_cs", "table_only"):
        h = hyps_of(s, exs, args.split)
        if not h:
            continue
        ids = [e.id for e in exs if e.id in h]
        hyp, ref = [h[i] for i in ids], [ref_of[i] for i in ids]
        r = {"examples": len(ids), "bleu4": sacrebleu.corpus_bleu(hyp, [ref]).score}
        sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
        agg = scoring.BootstrapAggregator()
        for a, b in zip(ref, hyp):
            agg.add_scores(sc.score(a, b))
        out = agg.aggregate()
        for k in ("rouge1", "rouge2", "rougeL"):
            r[k] = 100 * out[k].mid.fmeasure
        _, _, f1 = bert_score.score(hyp, ref, lang="en", verbose=False)
        r["bertscore_f1"] = 100 * f1.mean().item()
        b = bart.score(hyp, ref)
        r["bartscore"] = sum(b) / len(b)
        res[s] = r
        print(s, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}))
    json.dump(res, open(OUT / f"textmetrics_{args.split}.json", "w"), indent=1)
    L = [f"# TlT's automatic metrics on Logic2Text {args.split} (their evaluation code)", "",
         "| system | B-4 | R-1 | R-2 | R-L | BERTs | BARTs |", "|---|---|---|---|---|---|---|"]
    for s, r in res.items():
        name, t = TLT[s]
        L.append(f"| VeriTlT {s} | " + " | ".join(f"{r[c]:.2f}" if c == "bartscore" else f"{r[c]:.1f}" for c in COLS) + " |")
        L.append(f"| {name} (paper) | " + " | ".join(str(x) for x in t) + " |")
    (OUT / f"textmetrics_{args.split}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
