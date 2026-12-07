"""Build VeriTlT's processed Logic2Text splits (one JSON object per line).

Each record holds everything the four modules train on:
  id, caption, header, rows                -> the table
  logic_type                                -> M1 target (7 classes)
  cs_cells  [[row, col_name], ...]          -> M1 target (cells the gold LF touches)
  lf        gold LF (fixed grammar)         -> M2 target, M3 input
  lf_valuefree  LF with '?' in equalities   -> M2 target (value-free variant)
  sent      gold sentence                   -> M3 target, M4 input

Only examples whose gold LF parses and executes to True are kept.

Usage: python scripts/prepare_logic2text.py <fixed_dir> <out_dir>
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e
from veritlt.lf.executor import (LFExecutionError, build_table, execute, from_logic_json,  # noqa: E402
                                 mask_values, parse_lf, to_str)

fixed_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

for split in ["train", "valid", "test"]:
    data = json.load(open(fixed_dir / f"{split}.json"))
    kept, drop = [], Counter()
    for ex in data:
        try:
            tree = parse_lf(ex["logic_str"])
        except Exception:
            tree = from_logic_json(ex["logic"])  # fallback for values containing { } ;
            drop["parse_fallback"] += 1
        table = build_table(ex["table_header"], ex["table_cont"])
        cells = set()
        try:
            ok = execute(tree, table, cells) == True  # noqa: E712
        except LFExecutionError:
            ok = False
        if not ok:
            drop["not_true"] += 1
            continue
        kept.append({
            "id": ex["sha1"],
            "caption": ex["topic"],
            "header": ex["table_header"],
            "rows": ex["table_cont"],
            "logic_type": ex["action"],
            "cs_cells": sorted([r, c] for r, c in cells),
            "lf": to_str(tree),
            "lf_valuefree": to_str(mask_values(tree)),
            "sent": ex["sent"],
        })
    with open(out_dir / f"{split}.jsonl", "w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    types = Counter(r["logic_type"] for r in kept)
    n_cells = sum(len(r["cs_cells"]) for r in kept) / max(len(kept), 1)
    n_table = sum(len(r["rows"]) * len(r["header"]) for r in kept) / max(len(kept), 1)
    print(f"{split}: kept {len(kept)}/{len(data)}  dropped={dict(drop)}")
    print(f"  avg CS cells {n_cells:.1f} of {n_table:.0f} table cells "
          f"({100 * n_cells / n_table:.1f}%)  types={dict(types)}")
