"""Write a copy of a LogicNLG output file without some tables (e.g. the 21 test tables that near-duplicate
Logic2Text training tables; data/processed/logicnlg/test_contaminated_ids.json), to evaluate the clean subset.

    python scripts/subset_outputs.py outputs/auto_cs/logicnlg_test.json   # -> logicnlg_test.clean.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = Path(sys.argv[1])
drop = set(json.load(open(sys.argv[2] if len(sys.argv) > 2 else ROOT / "data/processed/logicnlg/test_contaminated_ids.json")))
d = json.load(open(src))
kept = {k: v for k, v in d.items() if k not in drop}
dst = src.with_suffix(".clean.json")
json.dump(kept, open(dst, "w"), indent=1)
print(f"{len(d)} -> {len(kept)} tables -> {dst}")
