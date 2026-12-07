"""VeriTlT vs TlT (Alonso & Agirre 2024) on THEIR data: Logic2Text test, three input settings, compared with the
numbers of their paper (no TlT code is run).

  setting      our system                                                          TlT paper (Table 2 / 3)
  gold_lf      M3 writes the sentence from the GOLD LF (+ gold marked cells)       TlT_gold   B-4 31.7, 82.4% faithful
  gold_cs      human content selection (marked cells), NO logic type: M2 tries     TlT        B-4 27.2, 75.0% faithful
               all 7 types (infer_m2_notype.py) -> FCR -> M3 -> round trip
  table_only   the table alone -> automatic content selection (scripts/auto_cs.py  TlT_noCS   B-4 15.6
               --dataset logic2text --k 1): ONE statement per table, used for       (T2T_noCS 20.2% faithful)
               every test example of that table (same input -> same output, as
               for any table-only system)

    python scripts/l2t_compare.py goldlf        # M3 on the gold LFs (resumable)
    python scripts/l2t_compare.py eval          # BLEU + TAPEX / TAPAS for every setting whose outputs exist

BLEU-4 exactly as TlT computes it (their Table2Logic/src/logic2text/evaluation/automatic_eval.py: HF 'sacrebleu'
metric = sacrebleu.corpus_bleu, default settings, one reference). gold_cs always answers (fallback mode), as TlT.
Test: 1092 of TlT's 1095 examples (3 gold LFs are false on their own table and were dropped when the data was
built; <= 0.3% of the corpus). BLEU = their own script (see below).
Faithfulness in TlT is human-judged; TAPEX / TAPAS here are automatic and not comparable to those %s: the human
evaluation uses the same protocol (true / false / nonsense) later.
Output: outputs/l2t/compare_test.{json,md}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from tqdm import tqdm  # noqa: E402

from veritlt.data.logic2text import load_split  # noqa: E402
from veritlt.data.overlap import table_key  # noqa: E402

# output folder: outputs/l2t (Qwen-7B); VERITLT_L2T_OUT=outputs/l2t_bart / outputs/l2t_t5 for the encoder-decoder backbones
OUT = ROOT / os.environ.get("VERITLT_L2T_OUT", "outputs/l2t")
TLT = {"gold_lf": ("TlT_gold", 31.7, "82.4"), "gold_cs": ("TlT", 27.2, "75.0"),
       "table_only": ("TlT_noCS", 15.6, "- (T2T_noCS 20.2)")}


def goldlf(args, exs):
    from run_pipeline import generate, load
    from veritlt.tasks import TASKS, prompt_for, with_lf
    path = OUT / f"goldlf_{args.split}.jsonl"
    done = {json.loads(ln)["id"] for ln in open(path)} if path.exists() else set()
    todo = [e for e in exs if e.id not in done]
    print(f"gold LF -> M3: {len(exs)} examples, {len(done)} done, {len(todo)} to run")
    if not todo:
        return
    tok, model = load(args.base, {"m3": args.m3})
    model.set_adapter("m3")
    t3 = TASKS["m3"]
    with open(path, "a") as f:
        for i in tqdm(range(0, len(todo), 8), desc="gold_lf"):
            batch = todo[i:i + 8]
            prompts = [prompt_for(tok, t3, with_lf(e, e.lf), args.max_prompt) for e in batch]
            outs = generate(tok, model, prompts, 3, 1, t3.max_new, 8)
            for e, (s,) in zip(batch, outs):
                f.write(json.dumps({"id": e.id, "sent": " ".join(s.split())}) + "\n")
            f.flush()


def fallback(args, exs):
    """Always answer, as TlT does: for the gold_cs examples where no M2 candidate gave a true, non-degenerate LF
    (so the pipeline wrote nothing), verbalise anyway: the first candidate (confidence order) that can be filled,
    true or not; else the top candidate as it is. Marked fallback; judged like every other sentence."""
    from run_pipeline import generate, load, select
    from veritlt.parser.m2 import check
    from veritlt.tasks import TASKS, prompt_for, with_lf
    byid = {e.id: e for e in exs}
    preds = {json.loads(ln)["id"]: json.loads(ln) for ln in open(OUT / f"m2_notype_{args.split}.jsonl")}
    recs = [json.loads(ln) for ln in open(OUT / f"pipeline_{args.split}.jsonl")]
    empty = [r["id"] for r in recs if select(r)["rt"] is None]
    path = OUT / f"goldcs_fallback_{args.split}.jsonl"
    done = {json.loads(ln)["id"] for ln in open(path)} if path.exists() else set()
    todo = [i for i in empty if i not in done]
    print(f"gold_cs: {len(recs)} examples, {len(empty)} without a verified sentence, {len(todo)} to run")
    if not todo:
        return
    plans = []
    for i in todo:
        e, cands = byid[i], preds[i]["candidates"]
        lf, how = (cands[0] if cands else "eq { count { all_rows } ; ? }"), "raw_top"
        for c in cands:
            ch = check(c, e.header, e.rows)
            if ch.filled and "?" not in ch.filled:
                lf, how = ch.filled, ("filled_true" if ch.ok else f"filled_{ch.error or 'false'}")   # Checked: ok / error
                break
        plans.append((e, lf, how))
    tok, model = load(args.base, {"m3": args.m3})
    model.set_adapter("m3")
    t3 = TASKS["m3"]
    prompts = [prompt_for(tok, t3, with_lf(e, lf), args.max_prompt) for e, lf, _ in plans]
    outs = generate(tok, model, prompts, 3, 1, t3.max_new, 8)
    with open(path, "a") as f:
        for (e, lf, how), (sent,) in zip(plans, outs):
            f.write(json.dumps({"id": e.id, "lf": lf, "how": how, "sent": " ".join(sent.split())}) + "\n")


def hyps_of(setting, exs, split):
    """example id -> sentence ('' when the setting produced nothing for it); None when the run is missing."""
    if setting == "gold_lf":
        p = OUT / f"goldlf_{split}.jsonl"
        if not p.exists():
            return None
        h = {json.loads(ln)["id"]: json.loads(ln)["sent"] for ln in open(p)}
    elif setting == "gold_cs":
        p = OUT / f"pipeline_{split}.jsonl"
        if not p.exists():
            return None
        from run_pipeline import select
        h = {}
        for ln in open(p):
            r = json.loads(ln)
            ij = select(r)["rt"]
            h[r["id"]] = r["plans"][ij[0]]["sentences"][ij[1]]["text"] if ij else ""
        fb = OUT / f"goldcs_fallback_{split}.jsonl"
        if fb.exists():                     # always answer (TlT always outputs a sentence)
            for ln in open(fb):
                x = json.loads(ln)
                if not h.get(x["id"]):
                    h[x["id"]] = x["sent"]
    else:
        p = OUT / f"logic2text_{split}.json"
        if not p.exists():
            return None
        per_table = {}
        first = {}
        for e in exs:
            first.setdefault(table_key(e.header, e.rows), e.id)
        out = json.load(open(p))
        for k, eid in first.items():
            per_table[k] = (out.get(eid) or [""])[0]
        h = {e.id: per_table[table_key(e.header, e.rows)] for e in exs}
    if len(h) < len(exs):
        print(f"  {setting}: {len(h)} of {len(exs)} examples done (partial)")
    return h


def evaluate(args, exs):
    try:
        import sacrebleu
    except ImportError:
        sys.exit("BLEU as in TlT needs sacrebleu: pip install sacrebleu==2.4.3  (into .sajjad_venv)")
    from eval_pipeline import frame
    from veritlt.eval.logicnlg_eval import Verifier
    from veritlt.utils.gpu import limit_gpu
    limit_gpu()
    settings = {s: hyps_of(s, exs, args.split) for s in ("gold_lf", "gold_cs", "table_only")}
    settings = {s: h for s, h in settings.items() if h}
    res = {}
    judges = {k: Verifier(k) for k in ("tapex", "tapas")}
    rows = {}
    byid = {e.id: e for e in exs}
    for s, h in list(settings.items()) + [("reference", {e.id: e.sent for e in exs})]:
        ids = [e.id for e in exs if e.id in h]
        r = {"examples": len(ids), "empty": sum(not h[i] for i in ids)}
        if s != "reference":
            # TlT's evaluation: sacrebleu corpus BLEU (default 13a tokenizer, case-sensitive), one reference
            r["bleu4_sacre"] = sacrebleu.corpus_bleu([h[i] for i in ids], [[byid[i].sent for i in ids]]).score
        # fidelity: each distinct (table, sentence) once (table_only repeats one sentence per table)
        uniq = {}
        for i in ids:
            if h[i]:
                uniq.setdefault((table_key(byid[i].header, byid[i].rows), h[i]), byid[i])
        items = list(uniq.items())
        r["judged_sentences"] = len(items)
        for k, v in judges.items():
            sc = v.score_frames([frame(e) for _, e in items], [s_ for (_, s_), _ in items], progress=False)
            r[f"{k}_acc"] = 100 * sum(sc) / max(len(sc), 1)
        res[s] = r
        rows[s] = r
        print(s, json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}))
    json.dump(res, open(OUT / f"compare_{args.split}.json", "w"), indent=1)
    L = [f"# VeriTlT vs TlT on Logic2Text {args.split} ({len(exs)} examples)", "",
         "| setting | ours: BLEU-4 (TlT's sacrebleu) | TAPEX | TAPAS | judged | empty | TlT row | TlT B-4 | "
         "TlT faithful (human) |", "|---|---|---|---|---|---|---|---|---|"]
    for s in ("gold_lf", "gold_cs", "table_only"):
        if s in rows:
            r = rows[s]
            name, b4, fh = TLT[s]
            L.append(f"| {s} | {r['bleu4_sacre']:.1f} | {r['tapex_acc']:.1f} | {r['tapas_acc']:.1f} | "
                     f"{r['judged_sentences']} | {r['empty']} | {name} | {b4} | {fh} |")
    r = rows["reference"]
    L.append(f"| references | - | {r['tapex_acc']:.1f} | {r['tapas_acc']:.1f} | {r['judged_sentences']} | 0 | | | |")
    L += ["", "Faithfulness: TAPEX / TAPAS (ours, automatic) are not comparable to TlT's human %; the human "
          "evaluation (true / false / nonsense, TlT's protocol) is the comparable number."]
    (OUT / f"compare_{args.split}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["goldlf", "fallback", "eval"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--m3", default="outputs/m3/qwen7b_qlora/epoch2")
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--max-prompt", type=int, default=1800)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    exs = load_split(ROOT / "data/processed/logic2text", args.split)
    {"goldlf": goldlf, "fallback": fallback, "eval": evaluate}[args.mode](args, exs)


if __name__ == "__main__":
    main()
