"""Logical-form (LF) parsing, execution and cell tracing for VeriTlT.

An LF is a tree such as
    eq { avg { filter_str_eq { all_rows ; result ; w } ; attendance } ; 52500 } = true

This module provides:
  * parse_lf / to_str  : string <-> tree
  * build_table        : Logic2Text table -> pandas DataFrame (with a hidden row id)
  * execute            : run an LF on a table, optionally tracing the cells it touches
  * fill_placeholders  : replace "?" values in equality comparisons by executing
                         the other side (the "value-free LF" idea, G3 in the review)

Cell tracing gives the content-selection labels (highlighted cells) we train M1 on,
following the CONTLOG definition: the cells the gold LF uses when executed.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from veritlt.lf.apis import APIs, ExeError

ROW_ID = "__row__"          # hidden column carrying the original row index
PLACEHOLDER = "?"           # value slot to be filled by execution


# --------------------------------------------------------------------------- tree

@dataclass
class Node:
    func: str
    args: list = field(default_factory=list)   # each item: Node or str (leaf)

    def __repr__(self) -> str:  # compact, for debugging
        return to_str(self)


def _tokenize(s: str) -> list[str]:
    out, buf = [], []
    for ch in s:
        if ch in "{};":
            tok = "".join(buf).strip()
            if tok:
                out.append(tok)
            out.append(ch)
            buf = []
        else:
            buf.append(ch)
    tok = "".join(buf).strip()
    if tok:
        out.append(tok)
    return out


def parse_lf(s: str) -> Node:
    """Parse a linearized LF. A trailing '= true' is ignored."""
    s = s.strip()
    if s.endswith("= true"):
        s = s[: -len("= true")].strip()
    toks = _tokenize(s)
    pos = 0

    def parse_expr():
        nonlocal pos
        name = toks[pos]
        pos += 1
        if pos < len(toks) and toks[pos] == "{":
            pos += 1
            args = []
            while True:
                args.append(parse_expr())
                sep = toks[pos]
                pos += 1
                if sep == "}":
                    break
                if sep != ";":
                    raise ValueError(f"expected ';' or '}}', got {sep!r}")
            return Node(name, args)
        return name  # leaf

    root = parse_expr()
    if pos != len(toks):
        raise ValueError(f"trailing tokens: {toks[pos:]}")
    if not isinstance(root, Node):
        raise ValueError("LF root must be a function")
    return root


def to_str(node: Node | str) -> str:
    if isinstance(node, str):
        return node
    return f"{node.func} {{ " + " ; ".join(to_str(a) for a in node.args) + " }"


def from_logic_json(d: dict) -> Node:
    """Build a tree from the dataset's nested 'logic' JSON object."""
    return Node(d["func"], [a if isinstance(a, str) else from_logic_json(a) for a in d["args"]])


def iter_nodes(node: Node):
    yield node
    for a in node.args:
        if isinstance(a, Node):
            yield from iter_nodes(a)


# --------------------------------------------------------------------------- table

def build_table(header: list[str], rows: list[list[str]]) -> pd.DataFrame:
    """Same rules as Logic2Text (drops a trailing 'total' row), plus a row-id column."""
    cols = defaultdict(list)
    kept = []
    for r_i, row in enumerate(rows):
        if r_i == len(rows) - 1 and any(k in row[0] for k in
                                         ("all", "total", "sum", "a l l", "t o t a l", "s u m")):
            continue
        kept.append(r_i)
        for c_i, h in enumerate(header):
            cols[h].append(row[c_i])
    df = pd.DataFrame(cols)
    df[ROW_ID] = kept
    return df


# --------------------------------------------------------------------------- execution

class LFExecutionError(Exception):
    pass


_VIEW_COL_FUNCS_RESULT_ROWS = {  # cells = rows of the *result* x column
    "filter_eq", "filter_str_eq", "filter_not_eq", "filter_str_not_eq", "filter_less",
    "filter_greater", "filter_greater_eq", "filter_less_eq",
    "argmax", "argmin", "nth_argmax", "nth_argmin",
}
_VIEW_COL_FUNCS_INPUT_ROWS = {   # cells = rows of the *input* view x column
    "avg", "sum", "max", "min", "nth_max", "nth_min", "filter_all",
    "all_eq", "all_str_eq", "all_not_eq", "all_str_not_eq", "all_less", "all_less_eq",
    "all_greater", "all_greater_eq", "most_eq", "most_str_eq", "most_not_eq",
    "most_str_not_eq", "most_less", "most_less_eq", "most_greater", "most_greater_eq",
}
_HOP_FUNCS = {"str_hop", "num_hop", "str_hop_first", "num_hop_first"}


def _rows_of(df) -> list[int]:
    if isinstance(df, pd.DataFrame) and ROW_ID in df.columns:
        return [int(x) for x in df[ROW_ID].tolist()]
    if isinstance(df, pd.Series) and ROW_ID in df.index:
        return [int(df[ROW_ID])]
    return []


def execute(node: Node | str, table: pd.DataFrame, trace: set | None = None) -> Any:
    """Execute an LF tree on a table. If `trace` is a set, (row, column) cells used are added.

    Raises LFExecutionError on unknown functions, wrong arity, or runtime errors.
    """
    if isinstance(node, str):
        return table if node == "all_rows" else node
    if node.func not in APIs:
        raise LFExecutionError(f"unknown function {node.func!r}")
    spec = APIs[node.func]
    if len(spec["argument"]) != len(node.args):
        raise LFExecutionError(f"{node.func} expects {len(spec['argument'])} args, got {len(node.args)}")

    vals = []
    for a_type, a in zip(spec["argument"], node.args):
        if isinstance(a, str):
            if a == PLACEHOLDER:
                raise LFExecutionError("unfilled placeholder; call fill_placeholders first")
            if a_type == "header" and a not in table.columns:
                raise LFExecutionError(f"unknown column {a!r}")
            vals.append(table if a == "all_rows" else a)
        else:
            v = execute(a, table, trace)
            if isinstance(v, ExeError):
                raise LFExecutionError(f"sub-execution error in {a.func}")
            if a_type == "row" and not isinstance(v, (pd.DataFrame, pd.Series)):
                raise LFExecutionError(f"{node.func}: arg must be a view, got {type(v).__name__}")
            vals.append(v)

    try:
        res = spec["function"](*vals)
    except Exception as e:  # pandas / conversion errors inside the APIs
        raise LFExecutionError(f"{node.func}: {type(e).__name__}: {e}") from e
    if isinstance(res, ExeError):
        raise LFExecutionError(f"{node.func}: execution error")

    if trace is not None:
        f = node.func
        if f in _VIEW_COL_FUNCS_RESULT_ROWS:
            trace.update((r, vals[1]) for r in _rows_of(res))
        elif f in _VIEW_COL_FUNCS_INPUT_ROWS:
            trace.update((r, vals[1]) for r in _rows_of(vals[0]))
        elif f in _HOP_FUNCS:
            rows = _rows_of(vals[0])
            if rows:
                trace.add((rows[0], vals[1]))
    return res


def run(lf: Node | str, header: list[str], rows: list[list[str]]) -> tuple[bool, set]:
    """Convenience: parse (if needed), execute, and return (is_true, traced_cells)."""
    node = parse_lf(lf) if isinstance(lf, str) else lf
    table = build_table(header, rows)
    cells: set = set()
    try:
        res = execute(node, table, cells)
    except LFExecutionError:
        return False, cells
    return bool(res is True or (isinstance(res, (bool,)) and res)), cells


# --------------------------------------------------------------------------- value-free LFs

_EQUALITY = {"eq", "round_eq", "str_eq"}


def format_value(v: Any) -> str:
    """Format an executed value the way Logic2Text writes values in LFs."""
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def mask_values(node: Node, which: str = "equality") -> Node:
    """Replace the literal value of every equality comparison by PLACEHOLDER.

    Used to build training targets for the value-free parser: the model learns to
    write `eq { avg { ... } ; ? }` and execution fills the number.
    """
    args = []
    for a in node.args:
        args.append(mask_values(a, which) if isinstance(a, Node) else a)
    if node.func in _EQUALITY and len(args) == 2:
        if isinstance(args[1], str) and isinstance(args[0], Node):
            args[1] = PLACEHOLDER
        elif isinstance(args[0], str) and isinstance(args[1], Node):
            args[0] = PLACEHOLDER
    return Node(node.func, args)


def fill_placeholders(node: Node, table: pd.DataFrame) -> Node:
    """Fill PLACEHOLDER slots of equality comparisons by executing the other side."""
    args = [fill_placeholders(a, table) if isinstance(a, Node) else a for a in node.args]
    if node.func in _EQUALITY and len(args) == 2:
        for i, j in ((0, 1), (1, 0)):
            if args[i] == PLACEHOLDER and isinstance(args[j], Node):
                args[i] = format_value(execute(args[j], table))
    return Node(node.func, args)
