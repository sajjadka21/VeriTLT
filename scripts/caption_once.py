"""Caption once: the writer (M3, trained on Logic2Text) repeats the table caption in most sentences
("in the world golf championships , ..."): 61% of VeriTlT test sentences vs 13% of the references and 12-27% of
the released systems. That repetition is the main reason for the lower diversity (Distinct-2 / Self-BLEU).

From the second caption mention of a table on, the caption is removed when it is only a prepositional adjunct:
    "in|at|during|for the <caption> , X"   ->  "X"
    "X in|at|during|of|for the <caption> ." ->  "X ."
A caption used as the subject ("olivier rochus had ...") is never touched. Every edited sentence goes through the
same round trip as in auto_cs (back-parse with backparse_va + equivalence with the planned LF on the table and on
perturbed tables); an edit that does not pass is discarded and the original sentence is kept. All phrasings that
passed in auto_cs (`passing`) are edited and verified; the least-overlapping verified one is kept (phrase MMR).
Sentences that were never verified (unverified fill) are left as they are.

    python scripts/caption_once.py --split valid --limit 50       # outputs/auto_cs/logicnlg_valid_first50.jsonl
    python scripts/caption_once.py --split test
Output: <run>/<tag>.caponce.{jsonl,json,md}. Resumable per table. GPU: base + backparse adapter (VERITLT_GPU_GB cap).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from tqdm import tqdm  # noqa: E402

PREP_START = "in|at|during|for"
PREP_END = "in|at|during|of|for"


def _forms(cap: str) -> list[str]:
    """the caption as written and as tokenized like M3 output ("forbes' list" -> "forbes ' list")"""
    tok = " ".join(re.sub(r"([^\w\s])", r" \1 ", cap).split())
    return [c for c in dict.fromkeys([cap, tok]) if len(c) > 5]


def has_caption(sent: str, cap: str) -> bool:
    return any(c in sent for c in _forms(cap))


def strip_caption(sent: str, cap: str) -> str | None:
    """sentence without the caption adjunct, or None when no safe edit applies."""
    for c in _forms(cap):
        out = _strip(sent, c)
        if out:
            return out
    return None


def _strip(sent: str, cap: str) -> str | None:
    if cap not in sent:
        return None
    c = re.escape(cap)
    m = re.match(rf"^(?:{PREP_START}) (?:the )?{c} , (.+)$", sent)
    if m:
        out = m.group(1)
    else:
        m = re.match(rf"^(.+?) (?:{PREP_END}) (?:the )?{c} \.$", sent)
        if not m:
            return None
        out = m.group(1) + " ."
    out = " ".join(out.split())
    return out if len(out.split()) >= 4 else None


def ngrams(s: str) -> set:
    w = s.lower().split()
    return {tuple(w[i:i + n]) for n in (2, 3, 4) for i in range(len(w) - n + 1)}


def least_overlap(options, accepted):
    if not accepted or len(options) < 2:
        return options[0]
    seen = set().union(*(ngrams(a) for a in accepted))
    return min(options, key=lambda o: len(ngrams(o) & seen) / max(len(ngrams(o)), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--run", default="outputs/auto_cs")
    ap.add_argument("--tag", help="default logicnlg_<split>[_first<limit>]")
    ap.add_argument("--backparse", default="outputs/backparse_va/qwen7b_qlora/epoch2")
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--max-prompt", type=int, default=1800)
    ap.add_argument("--chunk", type=int, default=8)
    args = ap.parse_args()
    tag = args.tag or f"logicnlg_{args.split}{'_first' + str(args.limit) if args.limit else ''}"
    run = ROOT / args.run
    src = run / f"{tag}.jsonl"
    if not src.exists():
        sys.exit(f"missing {src}: run auto_cs.py for this split first")
    recs = [json.loads(ln) for ln in open(src)]
    if args.limit:
        recs = recs[: args.limit]
    if not all("passing" in c or not c.get("rt_pass") for r in recs for c in r["chosen"]):
        sys.exit(f"{src} has no `passing` lists (older than v5): rerun auto_cs first")

    from auto_cs import tables
    ex = dict(tables("logicnlg", args.split))
    order = {k: i for i, k in enumerate(ex)}
    recs.sort(key=lambda r: order[r["id"]])          # split order, also when a run was resumed / patched (v6)
    out_path = run / f"{tag}.caponce.jsonl"
    done = {json.loads(ln)["id"]: json.loads(ln) for ln in open(out_path)} if out_path.exists() else {}
    todo = [r for r in recs if r["id"] not in done]
    print(f"{len(recs)} tables, {len(done)} done, {len(todo)} to run")

    if todo:
        from run_pipeline import generate, load
        from veritlt.tasks import TASKS, prompt_for, with_sent
        from veritlt.verifier.roundtrip import rt_verify
        tok, model = load(args.base, {"backparse": args.backparse})
        model.set_adapter("backparse")
        tb = TASKS["backparse_v"]
        with open(out_path, "a") as f:
            for r in tqdm(todo, desc=f"{tag}.caponce"):
                e = ex[r["id"]]
                cap = " ".join(e.caption.lower().split())
                # 1. which sentences come after the first caption mention, and their edited phrasings
                jobs, seen_cap = [], False
                for i, c in enumerate(r["chosen"]):
                    if seen_cap and c.get("rt_pass"):
                        opts = c.get("passing") or [c["sentence"]]
                        for o in dict.fromkeys(opts):
                            s = strip_caption(o, cap)
                            if s:
                                jobs.append((i, o, s))
                    seen_cap = seen_cap or has_caption(c["sentence"], cap)
                # 2. round trip on every edit (one batch per table)
                ok = {}
                if jobs:
                    prompts = [prompt_for(tok, tb, with_sent(e, s), args.max_prompt) for _, _, s in jobs]
                    parsed = generate(tok, model, prompts, 1, 1, tb.max_new, args.chunk)
                    for (i, o, s), (p,) in zip(jobs, parsed):
                        v = rt_verify(p, r["chosen"][i]["lf"], e.header, e.rows)
                        ok.setdefault(i, []).append({"from": o, "to": s, "rt_pass": v["rt_pass"], "parsed": v["parsed"]})
                # 3. keep the least-overlapping verified edit, else the original sentence
                final, edits = [], []
                for i, c in enumerate(r["chosen"]):
                    good = [x["to"] for x in ok.get(i, []) if x["rt_pass"]]
                    s = least_overlap(good, final) if good else c["sentence"]
                    final.append(s)
                    if i in ok:
                        edits.append({"i": i, "before": c["sentence"], "after": s, "tried": ok[i]})
                rec = {"id": r["id"], "sents": final, "edits": edits}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done[r["id"]] = rec

    hyps = {r["id"]: done[r["id"]]["sents"] for r in recs}
    json.dump(hyps, open(run / f"{tag}.caponce.json", "w"), indent=1)
    n = sum(map(len, hyps.values()))
    caps = {r["id"]: " ".join(ex[r["id"]].caption.lower().split()) for r in recs}
    before = sum(has_caption(c["sentence"], caps[r["id"]]) for r in recs for c in r["chosen"])
    after = sum(has_caption(s, caps[k]) for k, v in hyps.items() for s in v)
    tried = sum(1 for r in recs for x in done[r["id"]]["edits"])
    changed = sum(1 for r in recs for x in done[r["id"]]["edits"] if x["after"] != x["before"])
    md = [f"# Caption once: {tag}", "",
          f"- statements: {n}",
          f"- sentences with the caption: {100 * before / n:.1f}% -> {100 * after / n:.1f}%",
          f"- sentences with an applicable edit: {tried}; edited (round trip passed): {changed} "
          f"({100 * changed / max(tried, 1):.1f}%)", "",
          f"Statements: {run / (tag + '.caponce.json')}"]
    (run / f"{tag}.caponce.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
