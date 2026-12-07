"""Same-backbone baseline, inference: Qwen2.5-Coder-7B + the `direct` QLoRA adapter (table -> statements, no LFs,
trained on LogicNLG train) writes as many statements per table as the table has references (LogicNLG protocol).

    python scripts/infer_direct.py --split valid --limit 50
    python scripts/infer_direct.py --split test
    python scripts/eval_logicnlg.py --input outputs/direct/logicnlg_test.json --split test --legacy
    python scripts/infer_direct.py --split valid --limit 50 --ref-cols   # LogicNLG-baseline input setting

--ref-cols reproduces the input of the original LogicNLG baselines (DataLoader.get_data, PLoG "relevant columns"):
the i-th statement is written from the table restricted to the columns linked to the i-th REFERENCE (all rows,
caption kept), one statement per reference. Same adapter, no retraining (quick version of the controlled
experiment: how much does reference content selection alone move NLI-Acc / BLEU?).

Greedy decoding; the statements are the output lines. Missing lines (rare) are filled by repeating the last one,
which only lowers that system's own diversity. Resumable (outputs/direct/<tag>.jsonl).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from tqdm import tqdm  # noqa: E402

from veritlt.data.logic2text import Example  # noqa: E402
from veritlt.tasks import TASKS, prompt_for  # noqa: E402


def _example(r, n, cols=None):
    header, rows = r["header"], r["rows"]
    if cols:
        cols = [c for c in cols if 0 <= c < len(header)]
    if cols:
        header = [header[c] for c in cols]
        rows = [[row[c] for c in cols] for row in rows]
    return Example(id=r["id"], caption=r["caption"], header=header, rows=rows, logic_type=str(n), cs_cells=[],
                   lf="", lf_valuefree="", sent="")


def _lines(t, n, fallback):
    lines = [" ".join(s.split()) for s in t.split("\n") if s.strip()]
    short = max(0, n - len(lines))
    return (lines + [lines[-1] if lines else fallback] * n)[:n], short


def run_table(tok, model, task, todo, refs, args, f, done, tag):
    """official setting of our baseline: whole table in, all statements of the table out"""
    from run_pipeline import generate
    for i in tqdm(range(0, len(todo), args.chunk), desc=tag):
        batch = todo[i:i + args.chunk]
        exs = [_example(r, 1) for r in batch]
        prompts = [prompt_for(tok, task, x, args.max_prompt) for x in exs]
        texts = generate(tok, model, prompts, 1, 1, task.max_new, args.chunk)
        for r, x, (t,) in zip(batch, exs, texts):
            lines = [" ".join(s.split()) for s in t.splitlines() if s.strip()][:1]
            short = int(not lines)
            rec = {"id": r["id"], "sents": lines, "raw": t, "short": short}
            f.write(json.dumps(rec) + "\n")
            done[r["id"]] = rec
        f.flush()


def run_refcols(tok, model, task, todo, args, f, done):
    """LogicNLG-baseline setting: statement i from the columns linked to reference i (one statement each)"""
    from run_pipeline import generate
    for r in tqdm(todo, desc="refcols"):
        exs = [_example(r, 1, cols) for cols in r["ref_cols"]]
        prompts = [prompt_for(tok, task, x, args.max_prompt) for x in exs]
        texts = generate(tok, model, prompts, 1, 1, task.max_new, args.chunk)
        sents, short = [], 0
        for (t,) in texts:
            (s,), sh = _lines(t, 1, r["caption"])
            sents.append(s)
            short += sh
        rec = {"id": r["id"], "sents": sents, "ref_cols": r["ref_cols"], "short": short}
        f.write(json.dumps(rec) + "\n")
        f.flush()
        done[r["id"]] = rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--adapter", default="outputs/direct/qwen7b_qlora/epoch2")
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--max-prompt", type=int, default=1800)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="outputs/direct")
    ap.add_argument("--ref-cols", action="store_true", help="input = columns linked to each reference (see above)")
    args = ap.parse_args()
    if args.ref_cols:
        ap.error("One-sentence mode requires the full table.")

    refs = json.load(open(ROOT / f"external/LogicNLG/data/{'val' if args.split == 'valid' else 'test'}_lm.json"))
    items = [json.loads(ln) for ln in open(ROOT / f"data/processed/logicnlg/{args.split}.jsonl")]
    if args.limit:
        items = items[: args.limit]
    tag = f"logicnlg_{args.split}{'_first' + str(args.limit) if args.limit else ''}{'_refcols' if args.ref_cols else ''}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / f"{tag}.jsonl"
    done = {json.loads(ln)["id"]: json.loads(ln) for ln in open(rec_path)} if rec_path.exists() else {}
    todo = [r for r in items if r["id"] not in done]
    print(f"{len(items)} tables, {len(done)} done, {len(todo)} to run")
    if todo:
        from run_pipeline import load
        tok, model = load(args.base, {"direct": args.adapter})
        task = TASKS["direct"]
        with open(rec_path, "a") as f:
            if args.ref_cols:
                run_refcols(tok, model, task, todo, args, f, done)
            else:
                run_table(tok, model, task, todo, refs, args, f, done, tag)
    hyps = {r["id"]: done[r["id"]]["sents"] for r in items}
    json.dump(hyps, open(out / f"{tag}.json", "w"), indent=1)
    short = sum(done[r["id"]]["short"] > 0 for r in items)
    print(f"{len(hyps)} tables, {sum(map(len, hyps.values()))} statements; tables with missing lines: {short}")
    print(f"-> python scripts/eval_logicnlg.py --input {out / (tag + '.json')} "
          f"--split {'val' if args.split == 'valid' else 'test'} --legacy")


if __name__ == "__main__":
    main()
