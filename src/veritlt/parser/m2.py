"""M2: table (+ selected cells + logic type) -> value-free logical form.

The model writes the LF with "?" where a computed value goes (eq { count { ... } ; ? }); execution fills
it. Candidates from beam search are filled, executed, and the first one that holds on the table is kept
(False Candidate Rejection, as in TlT, but on value-free LFs).

Setting E1 (Logic2Text, same as TlT / LogToP): the selected cells are the gold CS cells, marked [[...]].
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from veritlt.data.tables import linearize
import pandas as pd

from veritlt.lf.apis import APIs
from veritlt.lf.executor import (PLACEHOLDER, LFExecutionError, Node, build_table, execute, fill_placeholders,
                                 format_value, iter_nodes, parse_lf, to_str)

SYSTEM = ("You translate a table and a plan into a logical form (LF) that is TRUE on the table. "
          "Cells marked [[...]] are the ones to use. Write '?' for a value that must be computed "
          "(it is filled by executing the LF). Answer with the LF only.")


def build_user(ex, highlight: bool = True, max_rows: int | None = None, with_type: bool = True) -> str:
    cells = ex.gold_cells("traced") if highlight else None
    parts = []
    if with_type:
        parts.append(f"logic type: {ex.logic_type}")
    parts.append(linearize(ex.header, ex.rows, caption=ex.caption, max_rows=max_rows, highlight=cells))
    return "\n".join(parts)


def render(tok, user: str, target: str | None = None, system: str = SYSTEM, out_tag: str = "LF") -> tuple[str, str]:
    """(prompt, full) strings. Chat template when the tokenizer has one, else a plain format.
    `system` / `out_tag` let M3 and the back-parser reuse this; M2's prompt is unchanged by the defaults."""
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"{system}\n### Input\n{user}\n### {out_tag}\n"
    full = None if target is None else prompt + target + (tok.eos_token or "")
    return prompt, full


def fit_rows(tok, ex, max_tokens: int, build=None, system: str = SYSTEM, **kw) -> str:
    """User text whose prompt fits max_tokens: drop rows from the end, keeping rows with marked cells.
    `build(ex, **kw)` makes the user text (default: M2's build_user); `system` is the prompt it is rendered with."""
    build = build or build_user
    user = build(ex, **kw)
    if len(tok(render(tok, user, system=system)[0])["input_ids"]) <= max_tokens:
        return user
    keep_rows = sorted({r for r, _ in ex.gold_cells("traced")})
    # pass 1 keeps the rows with marked cells; pass 2 (11-08) may drop them too: an LF that filters a whole column
    # ("only", "majority") marks EVERY row, so pass 1 could not shorten the prompt, and an encoder limited to 1024
    # tokens then lost the END of the prompt (the output tag) and wrote nothing (445 empty BART statements)
    for keep in (keep_rows, []):
        n = len(ex.rows)
        while n > 1:
            n = max(1, int(n * 0.8))
            rows_idx = sorted(set(range(n)) | set(keep))
            sub = type(ex)(**{**ex.__dict__, "rows": [ex.rows[i] for i in rows_idx]})
            # gold cells are re-indexed only for highlighting; the LF refers to values, not row numbers
            remap = {old: new for new, old in enumerate(rows_idx)}
            sub.cs_cells = [(remap[r], c) for r, c in ex.cs_cells if r in remap]
            user = build(sub, **kw)
            if len(tok(render(tok, user, system=system)[0])["input_ids"]) <= max_tokens:
                return user
    return user


# ------------------------------------------------------------------ execution / FCR
@dataclass
class Checked:
    lf: str              # as generated
    filled: str | None   # after filling '?' by execution
    ok: bool             # parses, fills, executes to True
    error: str = ""


def normalize(lf: str) -> str:
    return re.sub(r"\s+", " ", lf.strip())


def degenerate(node: Node, table) -> str:
    """Why a TRUE LF is still unusable, or "".

    With '?' filled by execution an equality is true by construction, so truth alone cannot reject a
    meaningless LF. Two rules (both found in the dataset analysis):
      empty_filter : a filter keeps no row ("the number of games in March is 0" on a table with no March)
      tie          : argmax/argmin over a tied column ("X has the most points" when two rows share the top)
    """
    for n in iter_nodes(node):
        if not isinstance(n, Node):
            continue
        if n.func.startswith("filter_"):
            v = execute(n, table)
            if isinstance(v, pd.DataFrame) and len(v) == 0:
                return "empty_filter"
        if n.func in ("argmax", "argmin") and _tie(n, table) and not _tie_agrees(node, n, table):
            return "tie"
    return ""


def _cell(v) -> str:
    return re.sub(r"\s+", " ", str(v).strip().lower())


def _tie(n: Node, table):
    """(top value, number of rows sharing it) if argmax/argmin `n` is over a tied top, else None.

    A tie = the 1st and 2nd ranked rows have the SAME cell text. Comparing the executor's own numeric
    reading is not enough: it reads "1983 - 02 - 15" as 1983 and the first number of a score string,
    so different cells look equal (found on gold LFs). Same text = a tie under any reading.
    """
    from veritlt.lf.apis import nth_maxmin
    view = execute(n.args[0], table) if isinstance(n.args[0], Node) else table
    col, mm = n.args[1], "max" if n.func == "argmax" else "min"
    if not isinstance(view, pd.DataFrame) or len(view) < 2:
        return None
    r1, r2 = nth_maxmin(view, col, 1, mm, arg=True), nth_maxmin(view, col, 2, mm, arg=True)
    if not (isinstance(r1, pd.DataFrame) and isinstance(r2, pd.DataFrame)):
        return None
    top = _cell(r1[col].values[0])
    if top != _cell(r2[col].values[0]):
        return None
    return r1[col].values[0], int(sum(_cell(v) == top for v in view[col]))


_HOPS = {"hop", "str_hop", "num_hop", "str_hop_first", "num_hop_first"}


def _tie_agrees(root: Node, n: Node, table) -> bool:
    """A tie is harmless when every tied row gives the same answer to the hop that reads it.

    Found on Logic2Text: "the venue with the highest capacity was minsk at 41040" -- two rows tie at
    41040 but both are the same stadium ("dinamo , minsk", used by two teams). Any tied row answers
    "minsk", so the statement is true. Only ties that change the answer are errors.
    """
    from veritlt.lf.apis import nth_maxmin
    parents = [p for p in iter_nodes(root) if isinstance(p, Node) and p.func in _HOPS and p.args and p.args[0] is n]
    if not parents:
        return False
    view = execute(n.args[0], table) if isinstance(n.args[0], Node) else table
    top = _cell(nth_maxmin(view, n.args[1], 1, "max" if n.func == "argmax" else "min", arg=True)[n.args[1]].values[0])
    tied = view[[_cell(v) == top for v in view[n.args[1]]]]
    return all(len({_cell(v) for v in tied[p.args[1]]}) == 1 for p in parents)


def find_tie(node: Node, table):
    """First argmax/argmin node over a tied top: (node, top cell text, number of tied rows) or None."""
    for n in iter_nodes(node):
        if isinstance(n, Node) and n.func in ("argmax", "argmin"):
            t = _tie(n, table)
            if t and not _tie_agrees(node, n, table):
                return n, str(t[0]), t[1]
    return None


def _claimed(root: Node, hop: Node, table):
    """The entity the LF claims for `hop`: the literal it is compared with, else the hop's own value."""
    for n in iter_nodes(root):
        if isinstance(n, Node) and n.func in ("eq", "str_eq", "round_eq") and len(n.args) == 2:
            a, b = n.args
            if a is hop and isinstance(b, str):
                return b
            if b is hop and isinstance(a, str):
                return a
    v = execute(hop, table)
    return format_value(v) if not isinstance(v, (pd.DataFrame, pd.Series)) else None


def repair_tie(node: Node, table) -> Node | None:
    """Rewrite a superlative over a tied top value as the smallest TRUE statement.

    With a hop (the LF names an entity) -> keep the entity, add that the top is shared:
        "gary hallberg ranks the highest"  (three players at t1) ->
        and { eq { count { filter_eq { all_rows ; place ; t1 } } ; 3 } ;
              eq { count { filter_str_eq { filter_eq { all_rows ; place ; t1 } ; player ; gary hallberg } } ; 1 } }
        "gary hallberg is one of 3 players tied for first place"
      The claimed entity must be one of the tied rows; otherwise the claim was simply wrong (no repair).
    Without a hop -> "the top value is v, shared by k rows":
        and { eq { max { V ; c } ; v } ; eq { count { filter_eq { V ; c ; v } } ; k } }
    Returned only if it executes true and is not degenerate.
    """
    found = find_tie(node, table)
    if not found:
        return None
    n, top, k = found
    view, col = n.args[0], n.args[1]
    tied = Node("filter_eq", [view, col, top])
    shared = Node("eq", [Node("count", [tied]), str(k)])
    hops = [p for p in iter_nodes(node) if isinstance(p, Node) and p.func in _HOPS and p.args and p.args[0] is n]
    if hops:
        hop = hops[0]
        who = _claimed(node, hop, table)
        if who is None:
            return None
        new = Node("and", [shared, Node("eq", [Node("count", [Node("filter_str_eq", [tied, hop.args[1], who])]), "1"])])
    else:
        agg = "max" if n.func == "argmax" else "min"
        new = Node("and", [Node("eq", [Node(agg, [view, col]), top]), shared])
    try:
        return new if execute(new, table) is True and not degenerate(new, table) else None
    except Exception:
        return None


def check(lf: str, header, rows, strict: bool = True, repair: bool = True) -> Checked:
    try:
        node = parse_lf(normalize(lf))
        table = build_table(header, rows)
        filled = fill_placeholders(node, table)
        res = execute(filled, table)
        if res is not True:
            # "mike harwood ranks the highest" is false only because the hop read another tied row:
            # a tie the claim belongs to is repaired, any other false LF is rejected
            fixed = repair_tie(filled, table) if repair else None
            if fixed is not None:
                return Checked(lf, to_str(fixed), True, "repaired_tie")
            return Checked(lf, to_str(filled), False, "false")
        why = degenerate(filled, table) if strict else ""
        if why == "tie" and repair:
            fixed = repair_tie(filled, table)
            if fixed is not None:
                return Checked(lf, to_str(fixed), True, "repaired_tie")
        return Checked(lf, to_str(filled), not why, why)
    except (LFExecutionError, Exception) as e:   # malformed LF from the model: any error = rejected
        return Checked(lf, None, False, type(e).__name__)


def fcr(candidates: list[str], header, rows, strict: bool = True, repair: bool = True) -> tuple[int, list[Checked]]:
    """Index of the first candidate that holds and is not degenerate (or -1), and every check.
    A tied superlative counts as holding when repair_tie() can rewrite it ("repaired_tie")."""
    checks = [check(c, header, rows, strict, repair) for c in candidates]
    for i, c in enumerate(checks):
        if c.ok and PLACEHOLDER not in (c.filled or ""):
            return i, checks
    return -1, checks
