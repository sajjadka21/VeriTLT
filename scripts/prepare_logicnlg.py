"""Build processed LogicNLG splits (one table per line, open setting: no LFs, no CS labels).

Record: id (csv name), caption, header, rows, refs (reference sentences), ref_cols
(column indices LogicNLG links to each sentence; used only for analysis, never as input).

Usage: python scripts/prepare_logicnlg.py data/raw/logicnlg data/raw/tabfact/all_csv data/processed/logicnlg
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from veritlt.data.tables import read_tabfact_csv  # noqa: E402
from veritlt.utils.io import write_jsonl  # noqa: E402

raw_dir, csv_dir, out_dir = map(Path, sys.argv[1:4])
for split, fname in [("train", "train_lm.json"), ("valid", "val_lm.json"), ("test", "test_lm.json")]:
    data = json.load(open(raw_dir / fname))
    recs, missing = [], 0
    for table_id, entries in data.items():
        path = csv_dir / table_id
        if not path.exists():
            missing += 1
            continue
        header, rows = read_tabfact_csv(path)
        recs.append({
            "id": table_id,
            "caption": entries[0][2],
            "header": header,
            "rows": rows,
            "refs": [e[0] for e in entries],
            "ref_cols": [e[1] for e in entries],
        })
    write_jsonl(out_dir / f"{split}.jsonl", recs)
    n_refs = sum(len(r["refs"]) for r in recs)
    print(f"{split}: {len(recs)} tables, {n_refs} reference sentences, {missing} tables missing")
