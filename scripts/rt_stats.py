"""Round-trip verification rates of the final LogicNLG test run, from the stored records (CPU, seconds, no model).

outputs/auto_cs_v6/logicnlg_test.jsonl: per table, `chosen` (output order; `unverified_fill` = no passing sentence),
`rejected` (MMR picks whose sentences all failed the round trip), each verified candidate with `tried` = the writer's
sentences in beam order with their round-trip result.

  1. first sentence:   share of verified MMR picks whose FIRST (top-beam) sentence passes
  2. any sentence:     share of verified MMR picks with at least one passing sentence (= accepted / picks examined)
  3. output verified:  share of output statements that passed (the rest = unverified fill)
  + how often the output sentence is not the first one (another beam passed, or phrase MMR chose another passing one)

    python scripts/rt_stats.py        # -> outputs/analysis/rt_stats.{md,json}
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "outputs/auto_cs_v6/logicnlg_test.jsonl"


def main():
    n_tab = picks = first_ok = any_ok = out = out_ok = fill = not_first = no_tried = 0
    sents_tried = 0
    for ln in open(REC):
        r = json.loads(ln)
        n_tab += 1
        examined = [c for c in r["chosen"] if not c.get("unverified_fill")] + list(r.get("rejected", []))
        for c in examined:
            t = c.get("tried") or []
            if not t:
                no_tried += 1
                continue
            picks += 1
            sents_tried += len(t)
            first_ok += bool(t[0]["rt_pass"])
            any_ok += bool(c.get("rt_pass"))
        for c in r["chosen"]:
            out += 1
            if c.get("unverified_fill"):
                fill += 1
                continue
            out_ok += bool(c.get("rt_pass"))
            t = c.get("tried") or []
            if t and c["sentence"] != t[0]["sentence"]:
                not_first += 1
    pct = lambda a, b: round(100 * a / max(b, 1), 2)  # noqa: E731
    res = {"records": str(REC.relative_to(ROOT)), "md5": hashlib.md5(REC.read_bytes()).hexdigest(), "tables": n_tab,
           "picks_examined": picks, "picks_without_tried": no_tried, "sentences_per_pick": round(sents_tried / max(picks, 1), 2),
           "first_sentence_pass_pct": pct(first_ok, picks), "any_sentence_pass_pct": pct(any_ok, picks),
           "picks_rejected": picks - any_ok, "output_statements": out, "output_verified_pct": pct(out_ok, out),
           "unverified_fill": fill, "unverified_fill_pct": pct(fill, out),
           "output_not_first_sentence": not_first, "output_not_first_sentence_pct": pct(not_first, out_ok)}
    out_dir = ROOT / "outputs/analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out_dir / "rt_stats.json", "w"), indent=1)
    L = ["# Round-trip verification rates, final LogicNLG test run (before caption once)", "",
         f"records `{res['records']}` (md5 {res['md5']}), {n_tab} tables", "", "| quantity | value |", "|---|---|",
         f"| MMR picks verified | {picks} ({res['sentences_per_pick']} sentences each) |",
         f"| first (top-beam) sentence passes | {res['first_sentence_pass_pct']}% |",
         f"| at least one sentence passes (pick accepted) | {res['any_sentence_pass_pct']}% ({res['picks_rejected']} picks rejected -> next candidate) |",
         f"| output statements verified | {res['output_verified_pct']}% of {out} |",
         f"| unverified fill | {fill} ({res['unverified_fill_pct']}%) |",
         f"| output sentence is not the first one | {not_first} ({res['output_not_first_sentence_pct']}% of verified) |"]
    if no_tried:
        L.append(f"\nnote: {no_tried} examined picks carry no `tried` list (not counted).")
    (out_dir / "rt_stats.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
