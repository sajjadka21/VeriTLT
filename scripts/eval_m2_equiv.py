"""M2 accuracy beyond exact match: is the picked LF EQUIVALENT to the gold LF (same claim on the table and on
perturbed copies, src/veritlt/verifier/equivalence.py)?

    python scripts/eval_m2_equiv.py --pred outputs/m2/qwen7b_qlora/epoch2/pred_valid.jsonl --split valid

CPU only (~1 min). Writes <pred>.equiv.md / .equiv.json next to the predictions.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from veritlt.data.logic2text import LOGIC_TYPES, load_split  # noqa: E402
from veritlt.lf.executor import build_table, fill_placeholders, parse_lf, to_str  # noqa: E402
from veritlt.parser.m2 import check, normalize  # noqa: E402
from veritlt.verifier.equivalence import equivalent  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--split", default="valid")
args = ap.parse_args()

exs = {e.id: e for e in load_split(ROOT / "data/processed/logic2text", args.split)}
rows = [json.loads(ln) for ln in open(args.pred)]
t0 = time.time()
res = []
for r in rows:
    e = exs[r["id"]]
    gold = to_str(fill_placeholders(parse_lf(normalize(e.lf_valuefree)), build_table(e.header, e.rows)))
    fcr_eq = r["pick"] >= 0 and equivalent(r["filled"], gold, e.header, e.rows)
    oracle_eq = fcr_eq
    if not oracle_eq:
        for c in r["candidates"]:
            ch = check(c, e.header, e.rows)
            if ch.ok and equivalent(ch.filled, gold, e.header, e.rows):
                oracle_eq = True
                break
    res.append({"id": r["id"], "logic_type": r["logic_type"], "fcr_exact": r["fcr_exact"],
                "fcr_equiv": fcr_eq, "oracle_exact": r["oracle_exact"], "oracle_equiv": oracle_eq})

keys = ["fcr_exact", "fcr_equiv", "oracle_exact", "oracle_equiv"]
per = defaultdict(dict)
agg = {k: sum(x[k] for x in res) / len(res) for k in keys}
for t in LOGIC_TYPES:
    rt = [x for x in res if x["logic_type"] == t]
    for k in keys:
        per[t][k] = sum(x[k] for x in rt) / max(len(rt), 1)
lines = [f"# M2 equivalence to gold ({len(res)} examples, {args.split}; {time.time() - t0:.0f}s)", "",
         "| | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|",
         "| all | " + " | ".join(f"{100 * agg[k]:.1f}" for k in keys) + " |"]
lines += [f"| {t} | " + " | ".join(f"{100 * per[t][k]:.1f}" for k in keys) + " |" for t in LOGIC_TYPES]
lines += ["", "equiv = same result as the gold LF on the table and on perturbed tables "
          "(column shuffles, single-column redraws and extreme values)."]
p = Path(args.pred)
p.with_suffix(".equiv.md").write_text("\n".join(lines) + "\n")
json.dump({"overall": agg, "per_type": per, "rows": res}, open(p.with_suffix(".equiv.json"), "w"), indent=1)
print("\n".join(lines))
