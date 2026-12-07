"""Do two filled LFs say the same thing about a table? Execution on the table AND on perturbed copies of it.

Exact string match is too strict: "eq { count { filter_eq { all_rows ; year ; 2004 } } ; 3 }" and the same filter on
another spelling of the column are the same claim, and argmax-then-hop vs the 1st nth_argmax are the same claim.
Agreeing on the one real table is too weak: on that table both are simply True. So, like test-suite accuracy for
text-to-SQL (Zhong et al., EMNLP 2020), both LFs are also run on k perturbed tables -- each column's values shuffled
across rows, a few cells swapped with other values of their column, and one column at a time redrawn -- and must give the
same result on every one.
What is compared is what each LF computes (see _sig), not only True/False.
Different claims almost always come apart on some perturbation ("most points" vs "most goals" stop naming the
same team once the columns are shuffled independently); the same claim cannot.

Used for: M2 accuracy beyond exact match (execution-equivalent to the gold LF), and M4's round trip (the LF parsed
back from M3's sentence must be equivalent to the planned LF).
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from veritlt.lf.executor import ROW_ID, build_table, execute, parse_lf
from veritlt.parser.m2 import normalize


def _result(node, table):
    try:
        v = execute(node, table)
    except Exception:            # noqa: BLE001 - a crash is a result too ("undefined on this table")
        return "ERR"
    if isinstance(v, pd.DataFrame):
        return ("rows", tuple(sorted(v[ROW_ID].tolist())) if ROW_ID in v else len(v))
    if isinstance(v, pd.Series):
        return ("series", tuple(map(str, v.tolist())))
    # plain Python values only: a numpy scalar compared with a tuple makes numpy build an array from the tuple
    # and raise ValueError on ragged ones (np.float64(3.0) == ("rows", (1, 2))); found by automatic CS
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    return v if isinstance(v, str) else str(v)


def _sig(node, table):
    """What the LF computes, not just whether it holds: on a perturbed table two different true claims are
    usually both False, so the truth value alone cannot separate them. For a comparison, the values of its
    computed arguments are compared too ("the team with the most points" vs "... most goals" -> the two hops
    name different teams); `and` is order-free."""
    if not hasattr(node, "func"):
        return node
    if node.func == "and":
        return ("and", tuple(sorted(repr(_sig(a, table)) for a in node.args)))
    return (_result(node, table),) + tuple(_result(a, table) for a in node.args if hasattr(a, "func"))


def perturbed_tables(table: pd.DataFrame, k: int = 8, seed: int = 0) -> list[pd.DataFrame]:
    """k copies: odd ones shuffle every column independently, even ones swap ~1/4 of the cells with other
    values of the same column (keeps most row structure, so row-level claims are tested too)."""
    rng = random.Random(seed)
    cols = [c for c in table.columns if c != ROW_ID]
    out = []
    for i in range(k):
        t = table.copy()
        for c in cols:
            vals = t[c].tolist()
            if i % 2 == 0:
                rng.shuffle(vals)
            else:
                pool = sorted(set(vals))
                for r in range(len(vals)):
                    if len(pool) > 1 and rng.random() < 0.25:
                        vals[r] = rng.choice(pool)
            t[c] = vals
        out.append(t)
    return out


def _columns(node, cols: set) -> set:
    found = set()
    for a in getattr(node, "args", []):
        if hasattr(a, "func"):
            found |= _columns(a, cols)
        elif isinstance(a, str) and a in cols:
            found.add(a)
    return found


def _constants(node) -> set:
    out = set()
    for a in getattr(node, "args", []):
        if hasattr(a, "func"):
            out |= _constants(a)
        elif isinstance(a, str) and a != "all_rows":
            out.add(a)
    return out


def column_probes(table: pd.DataFrame, columns, constants=(), per_col: int = 4, seed: int = 1) -> list[pd.DataFrame]:
    """Tables where ONE column is changed and the rest is untouched. An LF that reads the column can change, one
    that does not read it cannot, so two claims that are both true but about different columns come apart
    ("all closed after 2005" / "all launched after 2005"). Each cell is replaced with probability 1/2 by a value
    of its column, by a constant of the LFs (so filters start or stop matching), by a value below or above the
    column's range, or by an unseen string (so 'all', 'most', counts and averages move); and the whole column
    is set once to each of those extreme values."""
    rng = random.Random(seed)
    out = []
    for c in sorted(columns):
        vals = table[c].tolist()
        nums = []
        for v in vals:
            try:
                nums.append(float(str(v).replace(",", "")))
            except ValueError:
                pass
        pool = list(vals) + sorted(constants) + ["zz unseen value"]
        if nums:
            lo, hi = min(nums), max(nums)
            span = (hi - lo) or abs(hi) or 1.0
            pool += [f"{lo - span:g}", f"{hi + span:g}"]
        for i in range(per_col):
            t = table.copy()
            p = 0.5 if i % 2 == 0 else 0.9
            t[c] = [rng.choice(pool) if rng.random() < p else v for v in vals]
            out.append(t)
        extremes = pool[len(vals):]                    # constants, unseen string, below / above the range
        for x in extremes:                             # whole column set to one value: flips all / most / avg
            t = table.copy()
            t[c] = [x] * len(vals)
            out.append(t)
    return out


def equivalent(lf_a: str, lf_b: str, header, rows, k: int = 8, seed: int = 0) -> bool:
    """True if the two FILLED LFs give the same result on the table and on k perturbed copies."""
    if normalize(lf_a) == normalize(lf_b):
        return True
    try:
        a, b = parse_lf(normalize(lf_a)), parse_lf(normalize(lf_b))
    except Exception:            # noqa: BLE001
        return False
    table = build_table(header, rows)
    if _result(a, table) != _result(b, table):
        return False
    cols = set(table.columns) - {ROW_ID}
    probes = perturbed_tables(table, k, seed) + column_probes(table, _columns(a, cols) | _columns(b, cols),
                                                       (_constants(a) | _constants(b)) - cols, seed=seed + 1)
    return all(_sig(a, t) == _sig(b, t) for t in probes)
