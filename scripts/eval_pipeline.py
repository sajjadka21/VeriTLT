"""Evaluate the VeriTlT pipeline output and validate M4's round trip as a faithfulness detector.

    python scripts/eval_pipeline.py --records outputs/pipeline/pipeline_valid_first200.jsonl --split valid

Part A (table fidelity of what each policy outputs): TAPEX-Acc / TAPAS-Acc of the sentence chosen by `fcr` and by
`rt`, and of the Logic2Text reference sentence (ceiling of the verifiers on this data).

Part B (does the round trip catch unfaithful sentences?): sentences that passed the round trip are corrupted the
way generators go wrong, then parsed back with the same adapter:
  entity_swap   a table value in the sentence -> another value of the same column   ("... the 2nd lowest ... was
                chilawathurai" -> "... was mannar")
  number_swap   a number in the sentence -> another number                           ("twelve occasions" -> "eleven")
  logic_flip    a comparison word -> its opposite                                    ("highest" -> "lowest")
Reported per type: % caught by the round trip (parsed LF no longer equivalent to the plan), % caught by TAPEX
and TAPAS (judged refuted), and the false-alarm rate of each on the uncorrupted sentences.
Writes <records>.eval.md / .eval.json.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from veritlt.data.logic2text import load_split  # noqa: E402

NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
             "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
FLIPS = [("most of", "few of"), ("the most", "the least"), ("all of", "none of"), ("all the", "none of the"),
         ("highest", "lowest"), ("higher", "lower"), ("more often", "less often"), ("more than", "less than"),
         ("more", "fewer"), ("largest", "smallest"),
         ("larger", "smaller"), ("greatest", "least"), ("greater", "less"), ("first", "last"), ("before", "after"),
         ("earliest", "latest"), ("earlier", "later"), ("longest", "shortest"), ("longer", "shorter"),
         ("best", "worst"), ("better", "worse"), ("above", "below"), ("over", "under")]
# v1 had ("most", "least") and ("all", "none of"): they wrote "least of the players ..." and "none of of ...",
# sentences no generator writes (139 of 558 logic flips on valid); phrase pairs keep the corruption grammatical


def _sub_word(s, old, new):
    return re.sub(rf"(?<![\w]){re.escape(old)}(?![\w])", new, s, count=1)


def corrupt(sent: str, e, rng, plan: str = "") -> dict:
    """{type: corrupted sentence} for every corruption type that applies to this sentence. Numbers that only
    come from the caption ("the 2008 election") are not touched: they are context, not the claim; a number that
    is a constant of the plan is preferred."""
    out = {}
    low = sent.lower()
    # entity_swap: longest table value found in the sentence -> another value of its column
    best = None
    for c, h in enumerate(e.header):
        vals = sorted({r[c].strip().lower() for r in e.rows if r[c].strip()})
        for v in vals:
            if len(v) >= 2 and not v.replace(".", "").isdigit() and re.search(rf"(?<![\w]){re.escape(v)}(?![\w])", low):
                others = [o for o in vals if o != v and o not in low]
                if others and (best is None or len(v) > len(best[0])):
                    best = (v, others)
    if best:
        out["entity_swap"] = _sub_word(low, best[0], rng.choice(best[1]))
    # number_swap: a digit number or a number word
    cap = set(re.findall(r"\d+", e.caption.lower()))
    cap |= set(re.findall(r"\d+", " ".join(e.header).lower()))     # "top - 5" is a column name, not a claim
    nums = [m for m in re.finditer(r"(?<![\w.])(\d+)(?![\w.])", low) if m.group(1) not in cap]
    in_plan = [m for m in nums if re.search(rf"(?<![\w.]){m.group(1)}(?![\w.])", plan)]
    m = (in_plan or nums or [None])[0]
    if m:
        n = int(m.group(1))
        out["number_swap"] = low[:m.start()] + str(n + rng.choice([-1, 1]) if n > 0 else 1) + low[m.end():]
    else:
        for i, w in enumerate(NUM_WORDS):
            if re.search(rf"(?<![\w]){w}(?![\w])", low):
                j = i + 1 if i + 1 < len(NUM_WORDS) and (i == 0 or rng.random() < 0.5) else i - 1
                out["number_swap"] = _sub_word(low, w, NUM_WORDS[j])
                break
    # logic_flip
    for a, b in FLIPS:
        for x, y in ((a, b), (b, a)):
            if re.search(rf"(?<![\w]){x}(?![\w])", low):
                out["logic_flip"] = _sub_word(low, x, y)
                break
        if "logic_flip" in out:
            break
    return {k: v for k, v in out.items() if v != low}


def frame(e):
    from veritlt.xai.tapas_attribution import _unique_header
    return pd.DataFrame(e.rows, columns=_unique_header(e.header)).astype(str).astype(object)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--backparse", default="outputs/backparse_v/qwen7b_qlora/epoch2")
    ap.add_argument("--bp-task", default="backparse_v", choices=["backparse_v", "backparse"])
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--max-prompt", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from run_pipeline import generate, load, select
    from veritlt.parser.m2 import check, normalize
    from veritlt.tasks import TASKS, prompt_for, with_sent
    from veritlt.verifier.roundtrip import rt_verify

    exs = {e.id: e for e in load_split(ROOT / "data/processed/logic2text", args.split)}
    recs = [json.loads(ln) for ln in open(args.records)]
    rng = random.Random(args.seed)

    # ---- choose sentences
    chosen = {"fcr": [], "rt": []}          # (example, plan lf, sentence, rt_pass)
    for r in recs:
        for pol, ij in select(r).items():
            if ij:
                p = r["plans"][ij[0]]
                s = p["sentences"][ij[1]]
                chosen[pol].append((exs[r["id"]], p["lf"], s["text"], s["rt_pass"]))
    clean = [c for c in chosen["fcr"] if c[3]]                    # passed the round trip: the uncorrupted set
    corrupted = []                                                # (type, example, plan, sentence)
    for e, lf, s, _ in clean:
        for t, cs in corrupt(s, e, rng, lf).items():
            corrupted.append((t, e, lf, cs))
    print(f"{len(clean)} clean sentences, {len(corrupted)} corrupted "
          f"({', '.join(f'{t} {sum(c[0] == t for c in corrupted)}' for t in ('entity_swap', 'number_swap', 'logic_flip'))})")

    # ---- B1: round trip on the corrupted sentences
    tok, model = load(args.base, {"backparse": args.backparse})
    model.set_adapter("backparse")
    tb = TASKS[args.bp_task]
    # B0: false alarms of the round trip on sentences KNOWN to be faithful: the Logic2Text reference sentence vs
    # its gold LF (written by annotators from that LF)
    from veritlt.lf.executor import build_table, fill_placeholders, parse_lf, to_str
    refs = [exs[r["id"]] for r in recs]
    gold = [to_str(fill_placeholders(parse_lf(normalize(e.lf_valuefree)), build_table(e.header, e.rows))) for e in refs]
    prompts = [prompt_for(tok, tb, e, args.max_prompt) for e in refs]
    ref_parsed = []
    from tqdm import tqdm
    for i in tqdm(range(0, len(prompts), 8), desc="back-parse references"):
        ref_parsed += generate(tok, model, prompts[i:i + 8], 1, 1, tb.max_new, 8)
    ref_alarm = []
    for e, g, (p,) in zip(refs, gold, ref_parsed):
        ref_alarm.append(int(not rt_verify(p, g, e.header, e.rows)["rt_pass"]))

    prompts = [prompt_for(tok, tb, with_sent(e, s), args.max_prompt) for _, e, _, s in corrupted]
    parsed = []
    for i in tqdm(range(0, len(prompts), 8), desc="back-parse corrupted"):
        parsed += generate(tok, model, prompts[i:i + 8], 1, 1, tb.max_new, 8)
    rt_caught = []
    for (t, e, lf, s), (p,) in zip(corrupted, parsed):
        rt_caught.append(not rt_verify(p, lf, e.header, e.rows)["rt_pass"])
    del model
    import torch
    torch.cuda.empty_cache()

    # ---- A + B2: TAPEX / TAPAS
    from veritlt.eval.logicnlg_eval import Verifier
    res = {"n_examples": len(recs)}
    table_acc = defaultdict(dict)
    det = defaultdict(lambda: defaultdict(list))
    for kind in ("tapex", "tapas"):
        v = Verifier(kind)
        for pol in ("fcr", "rt"):
            sc = v.score_frames([frame(e) for e, *_ in chosen[pol]], [s for _, _, s, _ in chosen[pol]], progress=False)
            table_acc[pol][kind] = 100 * sum(sc) / max(len(sc), 1)
        ref = list(recs)
        sc = v.score_frames([frame(exs[r["id"]]) for r in ref], [exs[r["id"]].sent for r in ref], progress=False)
        table_acc["reference"][kind] = 100 * sum(sc) / max(len(sc), 1)
        det["references"][kind] = [1 - x for x in sc]
        sc_clean = v.score_frames([frame(e) for e, *_ in clean], [s for _, _, s, _ in clean], progress=False)
        det["clean"][kind] = [1 - x for x in sc_clean]                  # false alarm = judged refuted
        sc_cor = v.score_frames([frame(e) for _, e, _, _ in corrupted], [s for *_, s in corrupted], progress=False)
        for (t, *_), x in zip(corrupted, sc_cor):
            det[t][kind].append(1 - x)
        del v
        torch.cuda.empty_cache()
    for (t, *_), c in zip(corrupted, rt_caught):
        det[t]["round_trip"].append(int(c))
    det["clean"]["round_trip"] = [0] * len(clean)                        # by construction (they passed)
    det["references"]["round_trip"] = ref_alarm
    for t in list(det):                                                  # combined detectors (flag if either flags)
        for k in ("tapex", "tapas"):
            if det[t][k] and len(det[t][k]) == len(det[t]["round_trip"]):
                det[t][f"rt_or_{k}"] = [int(a or b) for a, b in zip(det[t]["round_trip"], det[t][k])]

    mean = lambda v: 100 * sum(v) / max(len(v), 1)  # noqa: E731
    lines = [f"# Pipeline evaluation ({args.split}, {len(recs)} examples)", "",
             "## A. Table fidelity of the output sentence", "",
             "| output | TAPEX-Acc | TAPAS-Acc |", "|---|---|---|"]
    for k in ("fcr", "rt", "reference"):
        lines.append(f"| {k} | {table_acc[k]['tapex']:.1f} | {table_acc[k]['tapas']:.1f} |")
    cols = ["round_trip", "tapex", "tapas", "rt_or_tapex", "rt_or_tapas"]
    lines += ["", "## B. Corruption detection (% flagged; higher is better) and false alarms (lower is better)", "",
              "| sentences | n | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
    kinds = ("entity_swap", "number_swap", "logic_flip")
    det["all corrupted"] = {k: sum((det[t].get(k, []) for t in kinds), []) for k in cols}
    for t in (*kinds, "all corrupted", "references", "clean"):
        if det[t].get("tapex"):
            lines.append(f"| {t} | {len(det[t]['tapex'])} | " + " | ".join(
                f"{mean(det[t][k]):.1f}" if det[t].get(k) else "–" for k in cols) + " |")
    lines += ["", "References = Logic2Text reference sentences vs their gold LF (faithful by construction): the honest "
              "false-alarm rate (all columns are false alarms there). Clean = FCR sentences that passed the round trip "
              "(round-trip false alarm 0 by construction). rt_or_X flags a sentence if either detector does. "
              "A corrupted sentence can occasionally still be true"
              " (e.g. a swap to a tied value); the round trip flags it anyway when it no longer says what was planned."]
    p = Path(args.records)
    p.with_suffix(".eval.md").write_text("\n".join(lines) + "\n")
    json.dump({"ref_false_alarm_rt": mean(ref_alarm), "table_acc": table_acc, "detection": {t: {k: mean(v) for k, v in d.items()} for t, d in det.items()},
               "examples": [{"type": t, "id": e.id, "plan": lf, "sent": s, "rt_caught": c}
                            for (t, e, lf, s), c in zip(corrupted, rt_caught)]},
              open(p.with_suffix(".eval.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
