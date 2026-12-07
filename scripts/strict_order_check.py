"""Independent re-check of superlative / ordinal claims (CPU, seconds).

The official Logic2Text executor (lf/apis.py nth_maxmin) has two known ranking quirks that our pipeline inherits:
  * if ANY cell of the column contains a month name, the whole column is ranked as dates: plain numbers then get
    the default date 2260-01-01, so e.g. one "postponed (rain) ... april 24" cell outranks every attendance;
  * dates before 1677 overflow pandas and the column silently falls back to "first number in the cell" (the day).
It also ranks summary rows ("total", "average") like data rows and breaks ties arbitrarily.

This script re-ranks every `hop { (nth_)arg{max,min} { all_rows ; col (; n) } ; target } = value` claim with a
strict, independent reading (whole-cell numbers or full dates, summary rows dropped, ties at ranks 1..n flagged)
and labels each claim:
    ok           the claim holds under the strict reading
    wrong        it does not (an executor artefact made it "true")
    tie          ranks 1..n contain a tie, so "the n-th" is ambiguous
    ill_typed    fewer than 80% of the cells are numbers or full dates
    unchecked    other LF shapes
and reports TAPEX / TAPAS / NLI per label, so judge errors can be separated from real errors.

    python scripts/strict_order_check.py                    # outputs/auto_cs/logicnlg_test.jsonl
Output: outputs/analysis/strict_order.{json,md}
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from veritlt.lf.strict_order import check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--run", default="outputs/auto_cs")
    ap.add_argument("--out", default="outputs/analysis")
    args = ap.parse_args()
    tag = f"logicnlg_{args.split}"
    tables = {json.loads(ln)["id"]: json.loads(ln) for ln in open(ROOT / f"data/processed/logicnlg/{args.split}.jsonl")}
    recs = [json.loads(ln) for ln in open(ROOT / args.run / f"{tag}.jsonl")]
    hyp = json.load(open(ROOT / args.run / f"{tag}.json"))
    ps = [json.loads(ln) for ln in open(ROOT / args.run / f"{tag}.per_sentence.jsonl")]
    nli = json.load(open(ROOT / args.run / f"{tag}.nli.json"))
    nls = json.load(open(ROOT / args.run / f"{tag}.nli_selflink.json"))
    sp = json.load(open(ROOT / args.run / f"{tag}.sp.json"))
    flat = [(k, i) for k, v in hyp.items() for i in range(len(v))]
    judge = {f: dict(tapex=p["tapex"], tapas=p["tapas"], nli=nli[k][i], nli_self=nls[k][i], sp=s)
             for f, p, s, (k, i) in zip(flat, ps, sp, flat)}

    rows, agg = [], defaultdict(lambda: defaultdict(list))
    for r in recs:
        t = tables[r["id"]]
        for i, c in enumerate(r["chosen"]):
            if c["type"] not in ("ordinal", "superlative"):
                continue
            label, got = check(c["lf"], t["header"], t["rows"])
            j = judge[(r["id"], i)]
            rows.append(dict(id=r["id"], i=i, type=c["type"], label=label, got=got, lf=c["lf"],
                             sentence=c["sentence"], **j))
            for key in (c["type"], "all"):
                for mm, v in j.items():
                    agg[(key, label)][mm].append(v)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "strict_order.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    summ = {f"{k}|{lab}": {"n": len(v["tapex"]), **{m: sum(x) / len(x) for m, x in v.items()}}
            for (k, lab), v in agg.items()}
    json.dump(summ, open(out / "strict_order.json", "w"), indent=1)
    L = ["# Strict re-check of superlative / ordinal claims", "",
         "| type | label | n | TAPEX | TAPAS | NLI | NLI-self | SP |", "|---|---|---|---|---|---|---|---|"]
    order = ["ok", "wrong", "tie", "ill_typed", "unchecked"]
    for key in ("ordinal", "superlative", "all"):
        for lab in order:
            v = summ.get(f"{key}|{lab}")
            if v:
                L.append(f"| {key} | {lab} | {v['n']} | " + " | ".join(
                    f"{100 * v[m]:.1f}" for m in ("tapex", "tapas", "nli", "nli_self", "sp")) + " |")
    (out / "strict_order.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(Counter((x["type"], x["label"]) for x in rows))


if __name__ == "__main__":
    main()
