"""Sanity checks for the LF executor on the fixed Logic2Text data.

Reports, per split:
  * parse ok          : logic_str parses and matches the JSON tree
  * exec True         : gold LF executes to True
  * traced            : execution traced at least one cell (CS label available)
  * masked->filled OK : value-free LF, after filling by execution, still executes True
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without pip install -e
from veritlt.lf.executor import (LFExecutionError, PLACEHOLDER, build_table, execute,  # noqa: E402
                                 fill_placeholders, from_logic_json, iter_nodes, mask_values,
                                 parse_lf, to_str)

data_dir = Path(sys.argv[1])
for split in ["train", "valid", "test"]:
    data = json.load(open(data_dir / f"{split}.json"))
    c = Counter()
    errors = Counter()
    for ex in data:
        c["n"] += 1
        tree_json = from_logic_json(ex["logic"])
        try:
            tree = parse_lf(ex["logic_str"])
        except Exception as e:
            errors[f"parse:{type(e).__name__}"] += 1
            continue
        c["parse ok"] += 1
        if to_str(tree).replace("hop_first", "hop") == to_str(tree_json).replace("hop_first", "hop"):
            c["matches json"] += 1
        table = build_table(ex["table_header"], ex["table_cont"])
        cells = set()
        try:
            res = execute(tree, table, cells)
        except LFExecutionError as e:
            errors[str(e).split(":")[0]] += 1
            continue
        if res is True or res == True:  # noqa: E712  (numpy bools)
            c["exec True"] += 1
        if cells:
            c["traced"] += 1
        masked = mask_values(tree)
        if any(a == PLACEHOLDER for n in iter_nodes(masked) for a in n.args):
            c["has placeholder"] += 1
            try:
                filled = fill_placeholders(masked, table)
                if execute(filled, table) == True:  # noqa: E712
                    c["masked->filled OK"] += 1
            except LFExecutionError:
                errors["fill error"] += 1
    n = c["n"]
    print(f"\n== {split}: {n} examples")
    for k in ["parse ok", "matches json", "exec True", "traced", "has placeholder", "masked->filled OK"]:
        print(f"  {k:20s} {c[k]:6d}  ({100 * c[k] / n:5.1f}%)")
    if errors:
        print("  errors:", dict(errors.most_common(8)))
