"""Logic2Text and LogicNLG share tables (both are built on TabFact): 209 LogicNLG TEST tables (428 examples) and
230 LogicNLG VALID tables (476 examples) appear in Logic2Text train. Adapters used for LogicNLG runs must not be
trained on them. Tables are matched by content (header + first 3 rows), since the two datasets use different ids."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def table_key(header, rows) -> tuple:
    return (tuple(h.strip().lower() for h in header), tuple(tuple(c.strip().lower() for c in r) for r in rows[:3]))


@lru_cache(maxsize=1)
def logicnlg_eval_keys() -> frozenset:
    keys = set()
    for sp in ("valid", "test"):
        for ln in open(ROOT / f"data/processed/logicnlg/{sp}.jsonl"):
            r = json.loads(ln)
            keys.add(table_key(r["header"], r["rows"]))
    return frozenset(keys)


# Audit 2026-10-29: the content key misses near-duplicates -- the same table with rows added, dropped or reordered
# (e.g. "1948 ashes series": 6 train rows, all 6 among the 7 rows of a LogicNLG test table). With the same header and
# >= 50% of rows identical: 108 Logic2Text train examples on 54 eval tables (21 test, 33 valid); >= 80%: 56 examples,
# 30 tables (15 test). The adapters trained before this audit (m2auto, m3_clean, backparse_v, backparse_va) excluded
# only the content key: test results are therefore ALSO reported on the test tables outside contaminated_eval_ids().
def _norm(s) -> str:
    return " ".join(str(s).lower().split())


@lru_cache(maxsize=1)
def _eval_rowsets() -> dict:
    out = {}
    for sp in ("valid", "test"):
        for ln in open(ROOT / f"data/processed/logicnlg/{sp}.jsonl"):
            r = json.loads(ln)
            h = tuple(_norm(x) for x in r["header"])
            out.setdefault(h, []).append((r["id"], {tuple(_norm(c) for c in row) for row in r["rows"]}))
    return out


def near_duplicate_ids(header, rows, min_overlap: float = 0.5) -> list[str]:
    """LogicNLG valid/test table ids with the same header and >= min_overlap of rows identical."""
    h = tuple(_norm(x) for x in header)
    rs = {tuple(_norm(c) for c in row) for row in rows}
    return [tid for tid, s in _eval_rowsets().get(h, [])
            if len(rs & s) / max(min(len(rs), len(s)), 1) >= min_overlap]


def is_eval_table(header, rows) -> bool:
    """Strict rule for every adapter trained from now on: content key OR near-duplicate."""
    return table_key(header, rows) in logicnlg_eval_keys() or bool(near_duplicate_ids(header, rows))


def contaminated_eval_ids(train_examples, min_overlap: float = 0.5) -> set:
    """Eval table ids that a training set touches only through near-duplicates (missed by the content key)."""
    keys = logicnlg_eval_keys()
    return {tid for e in train_examples if table_key(e.header, e.rows) not in keys
            for tid in near_duplicate_ids(e.header, e.rows, min_overlap)}
