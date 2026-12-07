"""Add CONTLOG highlighted cells to processed Logic2Text records as `cs_cells_contlog`.

Matched by (caption, sentence). Records without a CONTLOG match get an empty list.
Usage: python scripts/add_contlog_labels.py data/raw/contlog data/processed/logic2text
"""
import ast
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from veritlt.utils.io import read_jsonl, write_jsonl  # noqa: E402

contlog_dir, proc_dir = Path(sys.argv[1]), Path(sys.argv[2])
for split, cfile in [("train", "train"), ("valid", "val"), ("test", "test")]:
    cont = {}
    for c in json.load(open(contlog_dir / f"{cfile}.json")):
        hl = c["highlight_cells"]
        hl = ast.literal_eval(hl) if isinstance(hl, str) else hl
        cont[(c["topic"], c["sent"])] = sorted({(int(h[0]), h[1]) for h in hl})
    recs = read_jsonl(proc_dir / f"{split}.jsonl")
    hit = 0
    for r in recs:
        cells = cont.get((r["caption"], r["sent"]))
        hit += cells is not None
        r["cs_cells_contlog"] = [list(x) for x in (cells or [])]
    write_jsonl(proc_dir / f"{split}.jsonl", recs)
    print(f"{split}: CONTLOG labels for {hit}/{len(recs)}")
