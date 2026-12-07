"""Load processed Logic2Text records (built by scripts/prepare_logic2text.py)."""
from dataclasses import dataclass, field
from pathlib import Path

from veritlt.utils.io import read_jsonl

LOGIC_TYPES = ["count", "unique", "comparative", "superlative", "ordinal", "aggregation", "majority"]


@dataclass
class Example:
    id: str
    caption: str
    header: list[str]
    rows: list[list[str]]
    logic_type: str
    cs_cells: list[tuple[int, str]]     # (row index, column name)
    lf: str
    lf_valuefree: str
    sent: str
    cs_cells_contlog: list = field(default_factory=list)   # CONTLOG view of the same labels

    @property
    def cs_cell_ids(self) -> set[tuple[int, int]]:
        """Gold CS cells as (row, column index) pairs."""
        col_idx = {h: i for i, h in enumerate(self.header)}
        return {(r, col_idx[c]) for r, c in self.cs_cells if c in col_idx}

    @property
    def cs_cell_ids_contlog(self) -> set[tuple[int, int]]:
        col_idx = {h: i for i, h in enumerate(self.header)}
        return {(r, col_idx[c]) for r, c in self.cs_cells_contlog if c in col_idx}

    def gold_cells(self, view: str = "traced") -> set[tuple[int, int]]:
        """view: 'traced' (executor), 'contlog' (CONTLOG highlights) or 'union'."""
        if view == "traced":
            return self.cs_cell_ids
        if view == "contlog":
            return self.cs_cell_ids_contlog
        if view == "union":
            return self.cs_cell_ids | self.cs_cell_ids_contlog
        raise ValueError(view)


def load_split(processed_dir: str | Path, split: str) -> list[Example]:
    recs = read_jsonl(Path(processed_dir) / f"{split}.jsonl")
    return [Example(**{**r, "cs_cells": [tuple(c) for c in r["cs_cells"]],
                       "cs_cells_contlog": [tuple(c) for c in r.get("cs_cells_contlog", [])]})
            for r in recs]
