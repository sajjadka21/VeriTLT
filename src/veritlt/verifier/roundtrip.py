"""M4's round trip: does the sentence say what was planned?

The back-parser reads the sentence (without the plan) and writes an LF with the values the SENTENCE states
(task backparse_v). The sentence passes if that LF is equivalent to the planned LF (verifier/equivalence.py):
same result on the table and on perturbed tables. A wrong value ("eleven" for 12, "mannar" for "chilawathurai")
makes the parsed LF false on the table, so it cannot be equivalent to the (true) plan.

No tie repair and no degeneracy rules here: those decide what may be PLANNED; the verifier only compares.
'?' left by the parser (old value-free adapter) is filled by execution, as before.
"""
from __future__ import annotations

from veritlt.parser.m2 import check, normalize
from veritlt.verifier.equivalence import equivalent


def rt_verify(parsed: str, plan: str, header, rows) -> dict:
    ch = check(parsed, header, rows, strict=False, repair=False)
    lf = ch.filled or normalize(parsed)
    ok = ch.filled is not None and equivalent(ch.filled, plan, header, rows)
    return {"parsed": lf, "parsed_true": ch.ok, "rt_pass": ok}
