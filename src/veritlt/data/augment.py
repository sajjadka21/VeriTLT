"""Training augmentation for the back-parser: sentences that state a WRONG value, with the LF that states it too.

Why: every Logic2Text sentence is true, so a back-parser trained only on them learns to copy values from the TABLE
("jimmy kelly is the only player with 409 matches" -> parsed as 410, the table's value) and the round trip misses
the error. Measured: number swaps caught 69.6%, and the misses were exactly this copy-from-table behaviour.
Each augmented example changes ONE value that the sentence and the gold LF both state verbatim, in both places:

    sentence:  jimmy kelly is the only player with 410 matches .        LF: ... filter_eq { all_rows ; matches ; 410 } ...
    augmented: jimmy kelly is the only player with 397 matches .        LF: ... filter_eq { all_rows ; matches ; 397 } ...

Replacement: another value of the same column (entities), or another number (numbers). The augmented LF is usually
false on the table, which is the point: the parser must write what the sentence says.
Caveat for the paper: the evaluation corruptions are also value swaps, so the detection rates after augmentation
must be backed by natural errors (human-labelled M3 outputs), not only by injected ones.
"""
from __future__ import annotations

import re
from dataclasses import replace

from veritlt.lf.executor import iter_nodes, parse_lf
from veritlt.parser.m2 import normalize

_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")


def _word(s: str, v: str):
    return re.search(rf"(?<![\w.]){re.escape(v)}(?![\w.])", s)


def _value_slots(lf: str, header) -> list[str]:
    """String constants of the LF that are values (not columns, not all_rows)."""
    try:
        node = parse_lf(normalize(lf))
    except Exception:  # noqa: BLE001
        return []
    cols = {h.strip().lower() for h in header}
    out = []
    for n in iter_nodes(node):
        for a in getattr(n, "args", []):
            if isinstance(a, str) and a != "all_rows" and a.strip().lower() not in cols and a not in out:
                out.append(a)
    return out


def value_swap(ex, rng):
    """A copy of ex with one value changed in both the sentence and the LF, or None if no value is stated verbatim."""
    sent = ex.sent.lower()
    slots = [v for v in _value_slots(ex.lf, ex.header) if len(v) >= 1 and _word(sent, v.lower())]
    rng.shuffle(slots)
    for v in slots:
        if _NUM.match(v):
            x = float(v)
            if x == int(x):
                new = str(int(x) + rng.choice([-3, -2, -1, 1, 2, 3, 10]))
            else:
                new = f"{x + rng.choice([-1.5, -0.5, 0.5, 1.5]):g}"
        else:
            col = next((j for j, h in enumerate(ex.header) if any(r[j].strip().lower() == v.lower() for r in ex.rows)),
                       None)
            if col is None:
                continue
            pool = sorted({r[col].strip().lower() for r in ex.rows} - {v.lower()})
            pool = [p for p in pool if p and not _word(sent, p)]
            if not pool:
                continue
            new = rng.choice(pool)
        m = _word(sent, v.lower())
        new_sent = sent[:m.start()] + new + sent[m.end():]
        lf = normalize(ex.lf)
        pat = re.compile(rf"(?<=; ){re.escape(v)}(?= \}})")
        if not pat.search(lf):
            continue
        new_lf = pat.sub(new, lf)          # every occurrence: the same value can sit in two filters
        try:
            parse_lf(new_lf)
        except Exception:  # noqa: BLE001
            continue
        return replace(ex, id=ex.id + "_vswap", sent=new_sent, lf=new_lf)
    return None
