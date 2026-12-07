"""LF accuracy against the gold LF, as in TlT's Table 1 (dev set, human content selection, no logic type).

TlT: Table2Logic generates the LF; with FCR (the first beam candidate that executes true) "Full" accuracy 46.5,
"Sketch" 56.0 (dev). Ours: M2 with the human content selection and NO logic type (infer_m2_notype.py: all 7
types, candidates ranked by confidence), then the same FCR as the pipeline (run_pipeline.plans_of: first true,
non-degenerate filled LF). Reported:
  full     the chosen filled LF equals the gold LF (string; round_eq's value masked: the annotator rounds it)
  sketch   equal once every leaf (column, value, number) is masked: the function structure only
  equiv    test-suite equivalent to the gold LF on the table and its perturbed copies (extra; TlT has no such row)
for the top-1 candidate and for FCR. A gold LF that cannot be read counts as a miss.

    python scripts/infer_m2_notype.py --split valid       # outputs/l2t/m2_notype_valid.jsonl (GPU, ~7.5 h)
    python scripts/l2t_lfacc.py --split valid             # CPU, minutes -> outputs/l2t/lfacc_valid.{json,md}
"""
from __future__ import annotations

import argparse
import os
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from tqdm import tqdm  # noqa: E402

from veritlt.data.logic2text import load_split  # noqa: E402
from veritlt.lf.executor import Node, parse_lf  # noqa: E402
from veritlt.parser.m2 import check, normalize  # noqa: E402
from veritlt.verifier.equivalence import equivalent  # noqa: E402

TLT = {"sketch": 56.0, "full": 46.5}


def full(lf: str) -> str:
    """the LF for exact comparison: the value of round_eq (an approximate equality, true for both LFs) is masked,
    since the annotator writes a rounded number ("13004") where execution fills the exact mean ("13003.57")."""
    def m(n):
        if isinstance(n, Node):
            args = [m(a) for a in n.args]
            if n.func == "round_eq" and len(args) == 2:
                args[1] = "~"
            return f"{n.func} {{ " + " ; ".join(args) + " }"
        return n
    try:
        return m(parse_lf(normalize(lf)))
    except Exception:
        return normalize(lf)


def sketch(lf: str):
    def m(n):
        if isinstance(n, Node):
            return f"{n.func} {{ " + " ; ".join(m(a) for a in n.args) + " }"
        return n if n == "all_rows" else "_"
    try:
        return m(parse_lf(normalize(lf)))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid")
    args = ap.parse_args()
    out = ROOT / os.environ.get("VERITLT_L2T_OUT", "outputs/l2t")   # see l2t_compare.py
    exs = {e.id: e for e in load_split(ROOT / "data/processed/logic2text", args.split)}
    preds = [json.loads(ln) for ln in open(out / f"m2_notype_{args.split}.jsonl")]
    n = len(preds)
    hits = {f"{p}_{k}": 0 for p in ("top1", "fcr") for k in ("full", "sketch", "equiv")}
    no_fcr = 0
    for pr in tqdm(preds, desc=f"lf accuracy {args.split}"):
        e = exs[pr["id"]]
        gold = normalize(e.lf)
        gsk, gfull = sketch(gold), full(gold)
        top = check(pr["candidates"][0], e.header, e.rows) if pr["candidates"] else None
        top1 = top.filled if top and top.filled else None
        fcr = None
        for c in pr["candidates"]:
            ch = check(c, e.header, e.rows)
            if ch.ok and ch.filled and "?" not in ch.filled:
                fcr = ch.filled
                break
        no_fcr += fcr is None
        for name, lf in (("top1", top1), ("fcr", fcr)):
            if not lf:
                continue
            hits[f"{name}_full"] += full(lf) == gfull
            hits[f"{name}_sketch"] += gsk is not None and sketch(lf) == gsk
            try:
                hits[f"{name}_equiv"] += bool(equivalent(lf, gold, e.header, e.rows))
            except Exception:
                pass
    acc = {k: 100 * v / n for k, v in hits.items()}
    acc.update(examples=n, no_fcr=no_fcr)
    json.dump(acc, open(out / f"lfacc_{args.split}.json", "w"), indent=1)
    L = [f"# LF accuracy on Logic2Text {args.split} ({n} examples; human CS, no logic type)", "",
         "| system | Sketch | Full | Equivalent |", "|---|---|---|---|",
         f"| VeriTlT M2, top-1 | {acc['top1_sketch']:.1f} | {acc['top1_full']:.1f} | {acc['top1_equiv']:.1f} |",
         f"| VeriTlT M2 + FCR | {acc['fcr_sketch']:.1f} | {acc['fcr_full']:.1f} | {acc['fcr_equiv']:.1f} |",
         f"| TlT (paper, dev) + FCR | {TLT['sketch']} | {TLT['full']} | - |", "",
         f"No true candidate (FCR empty): {no_fcr} of {n}."]
    (out / f"lfacc_{args.split}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
