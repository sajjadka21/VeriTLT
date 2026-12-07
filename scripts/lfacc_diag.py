"""Why is the LF accuracy of the BART M2 (no logic type) so low? (11-10: FCR Sketch 24.7 vs Qwen 48.4, while its
dev exact match WITH the type was 0.46.) Prints only, CPU, seconds. For each backbone's m2_notype_valid.jsonl:
  * how often the top-ranked candidate has the gold logic type (the ranking across types)
  * Sketch accuracy if the type were known: best candidate OF THE GOLD TYPE (the parser itself)
  * oracle: some candidate (any type) has the gold sketch
  * which types win the ranking, and the mean score of each type's best beam (a length / type bias)

    python scripts/lfacc_diag.py
"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from l2t_lfacc import sketch  # noqa: E402
from veritlt.data.logic2text import load_split  # noqa: E402
from veritlt.parser.m2 import normalize  # noqa: E402

exs = {e.id: e for e in load_split(ROOT / "data/processed/logic2text", "valid")}
for name, d in (("Qwen-7B", "outputs/l2t"), ("BART-large", "outputs/l2t_bart"), ("T5-large", "outputs/l2t_t5")):
    p = ROOT / d / "m2_notype_valid.jsonl"
    if not p.exists():
        continue
    preds = [json.loads(ln) for ln in open(p)]
    n = len(preds)
    top_type = gold_type_sk = oracle = 0
    wins, gold_types = collections.Counter(), collections.Counter()
    best = collections.defaultdict(list)
    lens = collections.defaultdict(list)
    for pr in preds:
        e = exs[pr["id"]]
        gsk = sketch(normalize(e.lf))
        gt = pr["logic_type_gold"]
        gold_types[gt] += 1
        c, t, s = pr["candidates"], pr["types"], pr["scores"]
        if not c:
            continue
        wins[t[0]] += 1
        top_type += t[0] == gt
        own = [x for x, y in zip(c, t) if y == gt]            # candidates are sorted by score
        gold_type_sk += bool(own) and sketch(own[0]) == gsk
        oracle += any(sketch(x) == gsk for x in c)
        seen = set()
        for x, y, z in zip(c, t, s):
            if y not in seen:
                seen.add(y)
                best[y].append(z)
                lens[y].append(len(x.split()))
    print(f"== {name} ({n} dev examples)")
    print(f"  top-1 candidate has the gold logic type: {100 * top_type / n:.1f}%")
    print(f"  Sketch if the type were given (best candidate of the gold type): {100 * gold_type_sk / n:.1f}%")
    print(f"  oracle (any candidate has the gold sketch): {100 * oracle / n:.1f}%")
    print("  type: gold share | top-1 share | mean best-beam score | mean LF length (tokens)")
    for ty in sorted(gold_types):
        print(f"    {ty:12s} {100 * gold_types[ty] / n:5.1f}% | {100 * wins[ty] / n:5.1f}% | "
              f"{sum(best[ty]) / max(len(best[ty]), 1):7.3f} | {sum(lens[ty]) / max(len(lens[ty]), 1):5.1f}")
