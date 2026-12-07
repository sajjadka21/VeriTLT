"""Strict, independent re-ranking of superlative / ordinal claims (v6 filter; analysis in strict_order_check.py).

The official Logic2Text executor (lf/apis.py nth_maxmin), which decides whether a proposed LF is true, has ranking
quirks: one cell with a month name ("postponed due to weather (september 7)") switches the whole column to date
ranking (plain numbers become 2260-01-01); times like "1:00.107" lose their minutes; dates before 1677 overflow
pandas and fall back to the first number in the cell; summary rows ("total", "season aggregates") are ranked like
data rows. check() re-ranks `hop { (nth_)arg{max,min} { all_rows ; col (; n) } ; target } = value` with whole-cell
numbers / times / season start years or full dates, summary rows dropped, and returns
    ok | wrong | tie (ranks 1..n tied, "the n-th" ambiguous) | ill_typed (< 80% parseable) | unchecked (other shape)
auto_cs drops `wrong` and `tie` LFs (v6); `ill_typed` and `unchecked` keep the executor's verdict.
"""
from __future__ import annotations

import re

SHAPE = re.compile(r"^(?:str_eq|eq|round_eq) \{ (?:str_hop|num_hop) \{ (nth_argmax|nth_argmin|argmax|argmin) "
                   r"\{ all_rows ; (.+?)(?: ; (\d+))? \} ; (.+?) \} ; (.+) \}$")
SUMMARY = {"total", "totals", "average", "sum", "overall", "all", "season aggregates", "aggregates"}
MONTHS = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
NUM = re.compile(r"^[-+]?\$?\s?\d[\d,]*(?:\.\d+)?\s?%?$")


TIME = re.compile(r"^(\d+):(\d{1,2}(?:\.\d+)?)$")            # race / lap times: 1:00.107
SEASON = re.compile(r"^(\d{4})\s?[-\u2013]\s?(\d{2}|\d{4})$")     # seasons: 1979 - 80 (ranked by start year)


def as_num(c: str):
    c = c.strip()
    if NUM.match(c):
        return float(re.sub(r"[,$%\s]", "", c))
    m = TIME.match(c)
    if m:
        return 60 * int(m.group(1)) + float(m.group(2))
    m = SEASON.match(c)
    if m:
        return float(m.group(1))
    return None


def as_date(c: str):
    """(year, month, day) for cells like 'march 16 , 1185', '13 may 1996', 'september 1173'; else None."""
    toks = re.findall(r"[a-z]+|\d+", c.lower())
    month = next((MONTHS[t[:3]] for t in toks if t[:3] in MONTHS and t.isalpha()), None)
    nums = [int(t) for t in toks if t.isdigit()]
    years = [n for n in nums if 1000 <= n <= 2100]
    days = [n for n in nums if 1 <= n <= 31]
    if month is None or len(years) != 1:
        return None
    rest = [t for t in toks if t.isalpha() and t[:3] not in MONTHS and t not in {"st", "nd", "rd", "th", "of"}]
    if rest:                                        # 'postponed (rain) ... april 24' is not a date
        return None
    return (years[0], month, days[0] if days else 1)


def norm(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.lower()))


def check(lf: str, header, rows):
    m = SHAPE.match(lf.strip())
    if not m:
        return "unchecked", ""
    fn, col, n, tgt, val = m.groups()
    n = int(n or 1)
    if col not in header or tgt not in header:
        return "unchecked", "column"
    ci, ti = header.index(col), header.index(tgt)
    data = [r for r in rows if not any(norm(x) in SUMMARY for x in r)]
    cells = [r[ci] for r in data]
    nums, dates = [as_num(c) for c in cells], [as_date(c) for c in cells]
    k_num, k_date = sum(v is not None for v in nums), sum(v is not None for v in dates)
    if k_num >= 0.8 * len(cells) and k_num >= k_date:
        keys = nums
    elif k_date >= 0.8 * len(cells):
        keys = dates
    else:
        return "ill_typed", f"{k_num}/{k_date}/{len(cells)}"
    ranked = sorted(((k, r) for k, r in zip(keys, data) if k is not None), key=lambda x: x[0],
                    reverse=fn.endswith("max"))
    if len(ranked) < n:
        return "wrong", "too few rows"
    top = [k for k, _ in ranked[:n]]
    nth_key = ranked[n - 1][0]
    tied = [r for k, r in ranked if k == nth_key]
    if len(set(top)) < n or len(tied) > 1:
        targets = {norm(r[ti]) for r in tied}
        if len(set(top)) < n or len(targets) > 1:
            return "tie", ""
    got = ranked[n - 1][1][ti]
    ok = norm(got) == norm(val) or (as_num(got) is not None and as_num(got) == as_num(val))
    return ("ok" if ok else "wrong"), got
