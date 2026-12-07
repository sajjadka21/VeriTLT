"""Automatic content selection: propose -> execute -> verbalize -> round trip -> select. No human marks.

    python scripts/auto_cs.py --dataset logicnlg --split valid --limit 50      # quick look
    python scripts/auto_cs.py --dataset logicnlg --split test                  # final (resumable)
    python scripts/eval_logicnlg.py --input outputs/auto_cs/logicnlg_test.json --legacy

Per table:
 1. PROPOSE   m2auto adapter, once per logic type (7 prompts), beam search -> value-free LFs with scores
              (the adapter was trained on what Logic2Text annotators chose to say: its likelihood is a learned
              "worth saying" score; the logic type is the diversity control).
 2. EXECUTE   '?' filled by execution; false or degenerate LFs (empty filter, tie) are dropped; LFs that say the same
              thing (verifier/equivalence.py) are merged, keeping the best score. LFs that are not WELL-TYPED are
              dropped too: an average / sum over a column that is not numeric, or an order (max, 2nd, greater,
              all-greater ...) over a column that is neither numeric nor dates. The executor coerces such cells
              ("4 - 2" -> 4, a name -> 0), so "the average conference player of the year is 0" executes True but
              means nothing (valid-50 analysis: 24 of v1's 250 picks, SP-Acc 25 vs 71 for the rest).
 3. SELECT    greedy, maximal marginal relevance: score - lambda * redundancy with what is already selected
              (same logic type, cells read, columns, shared entity; see redundancy). Lazy: candidates are verbalized
              only when they reach the top. lambda 0.3: offline sweep on valid-50 (docs/EXPERIMENT_LOG.md).
 4. VERBALIZE m3 adapter, beam search, a few sentences per LF.
 5. VERIFY    backparse_v adapter + equivalence to the planned LF (verifier/roundtrip.py); the first sentence that
              passes the round trip qualifies; of those, the one whose n-grams overlap least with the sentences
              already selected is kept (phrasing diversity; --no-phrase-mmr keeps the first). A candidate with no
              passing sentence is skipped and the next one is tried. Verifier: backparse_va (value-swap augmented).
Until k statements are accepted (k = 5 for LogicNLG). If fewer pass, the best remaining true LFs fill the gap with
their top sentence and are flagged (reported as `unverified_fill`).

--policy random_true: LoFT-like ablation (k random true LFs, top sentence, no round trip, no MMR).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from veritlt.data.logic2text import LOGIC_TYPES, Example  # noqa: E402
from veritlt.lf.executor import build_table, iter_nodes, parse_lf  # noqa: E402
from veritlt.lf.strict_order import check as strict_order  # noqa: E402
from veritlt.parser.m2 import check, normalize  # noqa: E402
from veritlt.tasks import TASKS, prompt_for, with_lf_traced, with_sent  # noqa: E402
from veritlt.verifier.equivalence import equivalent  # noqa: E402
from veritlt.verifier.roundtrip import rt_verify  # noqa: E402


def tables(dataset: str, split: str):
    if dataset == "logicnlg":
        for ln in open(ROOT / f"data/processed/logicnlg/{split}.jsonl"):
            r = json.loads(ln)
            yield r["id"], Example(id=r["id"], caption=r["caption"], header=r["header"], rows=r["rows"],
                                   logic_type="", cs_cells=[], lf="", lf_valuefree="", sent="")
    else:                                   # logic2text: one entry per distinct table
        from veritlt.data.logic2text import load_split
        from veritlt.data.overlap import table_key
        seen = set()
        for e in load_split(ROOT / "data/processed/logic2text", split):
            k = table_key(e.header, e.rows)
            if k not in seen:
                seen.add(k)
                yield e.id, Example(id=e.id, caption=e.caption, header=e.header, rows=e.rows, logic_type="",
                                    cs_cells=[], lf="", lf_valuefree="", sent="")


@torch.no_grad()
def generate_scored(tok, model, prompts, beams, n_return, max_new, chunk):
    """[(text, length-normalised log-prob)] * n_return per prompt. A chunk that hits CUDA OOM is split (gpu.oom_safe)."""
    from veritlt.utils.gpu import oom_safe

    s2s = getattr(model, "is_seq2seq", False)

    def run(ps):
        enc = tok(ps, return_tensors="pt", padding=True, add_special_tokens=s2s,
                  truncation=s2s, max_length=1024 if s2s else None).to("cuda")
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, num_beams=beams,
                           num_return_sequences=n_return, early_stopping=True, pad_token_id=tok.pad_token_id,
                           return_dict_in_generate=True, output_scores=True)
        start = 0 if s2s else enc["input_ids"].shape[1]          # an encoder-decoder returns the output only
        texts = tok.batch_decode(g.sequences[:, start:], skip_special_tokens=True)
        if s2s:
            from veritlt.seq2seq import canonical_lf_spacing
            texts = [canonical_lf_spacing(t) for t in texts]
        scores = g.sequences_scores.tolist() if g.sequences_scores is not None else [0.0] * len(texts)
        flat = list(zip((t.strip() for t in texts), scores))
        return [flat[j * n_return:(j + 1) * n_return] for j in range(len(ps))]

    out = []
    for i in range(0, len(prompts), chunk):
        out += oom_safe(run, prompts[i:i + chunk])
    return out


def columns_of(lf: str, header) -> set:
    try:
        node = parse_lf(lf)
    except Exception:  # noqa: BLE001
        return set()
    cols = set(header)
    return {a for n in iter_nodes(node) if hasattr(n, "args") for a in n.args if isinstance(a, str) and a in cols}


def facts_of(lf: str, header, rows) -> tuple[set, set]:
    """(cells the LF reads, its non-numeric constants). Two statements that read the same cells or name the same
    entity say overlapping things ("the only game in the nehru cup was on 28 january 1985" and "goal 3 was the
    only goal in the nehru cup"), even when their logic types differ."""
    from veritlt.lf.executor import run
    try:
        _, cells = run(lf, header, rows)
        node = parse_lf(lf)
    except Exception:  # noqa: BLE001
        return set(), set()
    cols = {h.strip().lower() for h in header}
    consts = {a.strip().lower() for n in iter_nodes(node) if hasattr(n, "args") for a in n.args
              if isinstance(a, str) and a != "all_rows" and a.strip().lower() not in cols
              and not a.replace(".", "").replace("-", "").isdigit()}
    return {tuple(x) for x in cells}, consts


_NUM = re.compile(r"^\s*[-+]?\$?[\d,]*\.?\d+\s*%?\s*$")
_DATE = re.compile(r"\d{4}|january|february|march|april|may|june|july|august|september|october|november|december")
_AGG = {"avg", "sum"}
_ORDER = {"max", "min", "argmax", "argmin", "nth_argmax", "nth_argmin", "nth_max", "nth_min", "greater", "less", "diff",
          "filter_greater", "filter_less", "filter_greater_eq", "filter_less_eq", "all_greater", "all_less",
          "all_greater_eq", "all_less_eq", "most_greater", "most_less", "most_greater_eq", "most_less_eq",
          "num_hop", "num_hop_first"}
_HOPS = {"str_hop_first", "str_hop", "num_hop_first", "num_hop"}


def well_typed(lf: str, header, rows, min_frac: float = 0.8) -> bool:
    """Numeric functions only on columns whose cells are (>= min_frac) plain numbers; order functions also accept
    date columns. Columns are those passed directly, or through a hop, to the function."""
    try:
        node = parse_lf(lf)
    except Exception:  # noqa: BLE001
        return False
    idx = {h: j for j, h in enumerate(header)}
    for n in iter_nodes(node):
        f = getattr(n, "func", None)
        if f not in _AGG and f not in _ORDER:
            continue
        cs = [a for a in n.args if isinstance(a, str) and a in idx]
        cs += [b for a in n.args if hasattr(a, "func") and a.func in _HOPS for b in a.args
               if isinstance(b, str) and b in idx]
        for c in cs:
            vals = [r[idx[c]] for r in rows] or [""]
            num = sum(bool(_NUM.match(v)) for v in vals) / len(vals)
            date = sum(bool(_DATE.search(v.lower())) for v in vals) / len(vals)
            if num < min_frac and (f in _AGG or date < min_frac):
                return False
    return True


_NTH = {"nth_argmax": "max", "nth_argmin": "min", "nth_max": "max", "nth_min": "min"}


def ordinal_tie(lf: str, header, rows) -> bool:
    """True if an ordinal ("the 2nd highest ...") is over tied values, so its rank is ill-defined: e.g. "barrichello
    completed the 2nd highest number of laps" when several drivers share the top 78 laps. The tie rule of
    parser.m2 covers argmax / argmin only (found in the 2026-11-01 audit: 6 of 39 ordinal picks in valid-50).
    Ranks 1..k+1 are compared by cell TEXT, like m2._tie."""
    from veritlt.lf.apis import nth_maxmin
    from veritlt.lf.executor import execute
    from veritlt.parser.m2 import _cell
    try:
        node = parse_lf(lf)
        table = build_table(header, rows)
        for n in iter_nodes(node):
            if getattr(n, "func", None) not in _NTH:
                continue
            view = execute(n.args[0], table) if hasattr(n.args[0], "func") else table
            col, k, mm = n.args[1], int(float(n.args[2])), _NTH[n.func]
            texts = []
            for i in range(1, k + 2):
                if i > len(view):
                    break
                r = nth_maxmin(view, col, i, mm, arg=True)
                if not hasattr(r, "columns"):
                    break
                texts.append(_cell(r[col].values[0]))
            if len(texts) >= k and (len(set(texts[:k])) < k or (len(texts) > k and texts[k] == texts[k - 1])):
                return True
    except Exception:  # noqa: BLE001 - an LF the check cannot read is left to the other filters
        return False
    return False


def redundancy(c, chosen) -> float:
    """0 = new information, ~1 = says what a chosen statement already says. v1 used logic type + column overlap
    only, and picked pairs like "13 of his goals were in friendlies" / "most of his goals were in friendlies"
    (different types, same fact); cells read and entities named now dominate."""
    if not chosen:
        return 0.0
    r = 0.0
    for s in chosen:
        same_type = float(c["type"] == s["type"])
        cells = len(c["cells"] & s["cells"]) / max(len(c["cells"] | s["cells"]), 1)
        cols = len(c["cols"] & s["cols"]) / max(len(c["cols"] | s["cols"]), 1)
        ent = float(bool(c["consts"] & s["consts"]))
        r = max(r, 0.2 * same_type + 0.4 * cells + 0.2 * cols + 0.4 * ent)
    return r


def propose(tok, model, e, args):
    t = TASKS["m2auto"]
    model.set_adapter("m2auto")
    exs = [Example(**{**e.__dict__, "logic_type": lt}) for lt in LOGIC_TYPES]
    prompts = [prompt_for(tok, t, x, args.max_prompt) for x in exs]
    outs = generate_scored(tok, model, prompts, args.beams, args.beams, t.max_new, args.chunk)
    cands = []
    for lt, beams in zip(LOGIC_TYPES, outs):
        for txt, sc in beams:
            ch = check(txt, e.header, e.rows)
            if not ch.ok or "?" in (ch.filled or "?"):
                continue
            if args.type_check and not well_typed(ch.filled, e.header, e.rows):
                continue
            if ordinal_tie(ch.filled, e.header, e.rows):        # rank over tied values: ill-defined claim
                continue
            if args.strict_order and strict_order(ch.filled, e.header, e.rows)[0] in ("wrong", "tie"):
                continue                                         # v6: executor ranking artefact (lf/strict_order.py)
            dup = next((c for c in cands if equivalent(c["lf"], ch.filled, e.header, e.rows)), None)
            if dup:
                dup["score"] = max(dup["score"], sc)
                continue
            cands.append({"type": lt, "lf": ch.filled, "score": sc, "repaired": ch.error == "repaired_tie",
                          "cols": columns_of(ch.filled, e.header)})
            cands[-1]["cells"], cands[-1]["consts"] = facts_of(ch.filled, e.header, e.rows)
    return cands


def verbalize_verify(tok, model, e, cands, args, verify=True):
    """Sentences for each candidate + round trip; sets c['sentence'], c['rt_pass']."""
    if not cands:
        return
    model.set_adapter("m3")
    t3 = TASKS["m3"]
    prompts = [prompt_for(tok, t3, with_lf_traced(e, c["lf"]), args.max_prompt) for c in cands]
    sents = generate_scored(tok, model, prompts, args.m3_beams, args.sents, t3.max_new, args.chunk)
    pairs = [(c, s) for c, ss in zip(cands, sents)
             for s in dict.fromkeys(" ".join(x.split()) for x, _ in ss if x.strip())]
    for c, ss in zip(cands, sents):
        c["sentence"] = " ".join(ss[0][0].split()) if ss else ""
        c["rt_pass"] = False
        c["tried"] = []
    if not verify:
        return
    model.set_adapter("backparse")
    tb = TASKS["backparse_v"]
    from run_pipeline import generate
    prompts = [prompt_for(tok, tb, with_sent(e, s), args.max_prompt) for _, s in pairs]
    parsed = generate(tok, model, prompts, 1, 1, tb.max_new, args.chunk * 2) if prompts else []
    for (c, s), (p,) in zip(pairs, parsed):
        v = rt_verify(p, c["lf"], e.header, e.rows)
        c["tried"].append({"sentence": s, **v})
        if v["rt_pass"] and not c["rt_pass"]:
            c["rt_pass"], c["sentence"] = True, s
    for c in cands:
        c["passing"] = [t["sentence"] for t in c["tried"] if t["rt_pass"]]


def _ngrams(s: str) -> set:
    w = s.lower().split()
    return {tuple(w[i:i + n]) for n in (2, 3, 4) for i in range(len(w) - n + 1)}


def least_overlap(options: list[str], accepted: list[str]) -> str:
    """Among sentences that all passed the round trip (so all say the planned fact), the one whose 2-4-grams overlap
    least with the sentences already selected: M3 tends to repeat the caption ("in the 1998 - 99 ncaa division i
    men 's basketball season , ...") and the same frames in every sentence of a table. Ties -> beam order."""
    if not accepted or len(options) < 2:
        return options[0]
    seen = set().union(*(_ngrams(a) for a in accepted))
    return min(options, key=lambda o: len(_ngrams(o) & seen) / max(len(_ngrams(o)), 1))


def select(tok, model, e, cands, args, rng, k=None):
    k = k or args.k
    if args.policy == "random_true":
        pick = rng.sample(cands, min(k, len(cands)))
        verbalize_verify(tok, model, e, pick, args, verify=False)
        return pick, []
    accepted, rejected = [], []
    pool = list(cands)
    mmr = lambda c: c["score"] - args.lam * redundancy(c, accepted)  # noqa: E731
    # Greedy MMR, ONE pick at a time, re-ranked after every pick. Verification is lazy: when the current best is
    # not verified yet, it is verified together with the next unverified ones by the CURRENT ranking (one GPU batch).
    # Bug in v1/v2 (found because v2's output was byte-identical to v1's): a whole batch of k+1 was ranked once
    # with nothing accepted, so redundancy was always 0 and the picks were simply the top-k by score.
    while len(accepted) < k and pool:
        ranked = sorted(pool, key=mmr, reverse=True)
        best = ranked[0]
        if "rt_pass" not in best:
            todo = [c for c in ranked if "rt_pass" not in c][: k - len(accepted) + 1]
            verbalize_verify(tok, model, e, todo, args)
            continue                                        # re-rank; verification does not change mmr
        pool.remove(best)
        if best["rt_pass"] and args.phrase_mmr and best.get("passing"):
            best["sentence"] = least_overlap(best["passing"], [c["sentence"] for c in accepted])
        (accepted if best["rt_pass"] else rejected).append(best)
    fill = []
    if len(accepted) < k:                  # fill with the best true LFs whose sentence did not pass (flagged)
        rest = sorted(rejected, key=lambda c: c["score"], reverse=True)[: k - len(accepted)]
        for c in rest:
            c["unverified_fill"] = True
        fill = rest
    return accepted + fill, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="logicnlg", choices=["logicnlg", "logic2text"])
    ap.add_argument("--split", default="valid")
    ap.add_argument("--m2auto", default="outputs/m2auto/qwen7b_qlora/epoch2")
    ap.add_argument("--m3", default="outputs/m3_clean/qwen7b_qlora/epoch2")
    ap.add_argument("--backparse", default="outputs/backparse_va/qwen7b_qlora/epoch2")
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--k", type=int, default=5, help="statements per table when the reference count is not used")
    ap.add_argument("--fixed-k", action="store_true", help="LogicNLG: always --k instead of the reference count")
    ap.add_argument("--beams", type=int, default=3, help="proposals per logic type")
    ap.add_argument("--m3-beams", type=int, default=4)
    ap.add_argument("--sents", type=int, default=3, help="sentences tried per LF")
    ap.add_argument("--no-phrase-mmr", dest="phrase_mmr", action="store_false",
                    help="ablation: keep the first passing sentence instead of the least overlapping")
    ap.add_argument("--lam", type=float, default=0.3, help="MMR redundancy weight (scores are mean log-probs)")
    ap.add_argument("--no-type-check", dest="type_check", action="store_false", help="ablation: keep ill-typed LFs")
    ap.add_argument("--no-strict-order", dest="strict_order", action="store_false",
                    help="ablation (= v5): keep superlative / ordinal LFs that only the executor's ranking makes true")
    ap.add_argument("--policy", default="mmr_rt", choices=["mmr_rt", "random_true"])
    ap.add_argument("--max-prompt", type=int, default=1800)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/auto_cs")
    args = ap.parse_args()

    tag = f"{args.dataset}_{args.split}{'_' + args.policy if args.policy != 'mmr_rt' else ''}" \
          f"{'_first' + str(args.limit) if args.limit else ''}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / f"{tag}.jsonl"
    done = {}
    if rec_path.exists():
        for ln in open(rec_path):
            r = json.loads(ln)
            done[r["id"]] = r
    items = list(tables(args.dataset, args.split))
    if args.limit:
        items = items[: args.limit]
    todo = [(i, e) for i, e in items if i not in done]
    print(f"{len(items)} tables, {len(done)} done, {len(todo)} to run ({args.policy})")
    if todo:
        from run_pipeline import load
        tok, model = load(args.base, {"m2auto": args.m2auto, "m3": args.m3, "backparse": args.backparse})
        rng = random.Random(args.seed)
        with open(rec_path, "a") as f:
            # LogicNLG protocol: as many statements as the table has references (4305 for the 862 test tables;
            # every released system output and LLM-T2T follow it). --k is the fallback (Logic2Text, missing ids).
            k_of = {}
            if args.dataset == "logicnlg" and not args.fixed_k:
                rf = ROOT / f"external/LogicNLG/data/{'val' if args.split == 'valid' else args.split}_lm.json"
                k_of = {t: len(v) for t, v in json.load(open(rf)).items()}
            for tid, e in tqdm(todo, desc=tag):
                # a very long table can still hit CUDA OOM for ONE prompt under the shared-card cap (11-01: table 32
                # of the test run, 594 MiB short): retry it with less parallel work, then with a shorter prompt, and
                # record that the table ran degraded instead of stopping the whole run
                degraded = None
                for level, over in enumerate(({}, dict(chunk=1, m3_beams=3, sents=2, max_prompt=1400),
                                              dict(chunk=1, beams=2, m3_beams=2, sents=1, max_prompt=1000))):
                    a = argparse.Namespace(**{**vars(args), **over})
                    a.max_prompt = min(a.max_prompt, args.max_prompt)   # never longer than asked (seq2seq: 1000)
                    try:
                        cands = propose(tok, model, e, a)
                        chosen, rejected = select(tok, model, e, cands, a, rng, k=k_of.get(tid, args.k))
                        degraded = over or None
                        break
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        tqdm.write(f"  OOM on {tid} at level {level}: retrying with less memory")
                        if level == 2:
                            raise
                strip = lambda c: {k: (sorted(v) if isinstance(v, set) else v) for k, v in c.items()}  # noqa: E731
                r = {"id": tid, "n_proposed": len(LOGIC_TYPES) * args.beams, "n_true": len(cands),
                     "chosen": [strip(c) for c in chosen], "rejected": [strip(c) for c in rejected],
                     "candidates": [strip(c) for c in cands],      # all true LFs: lambda can be re-tuned offline
                     "degraded": degraded}
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[tid] = r
    recs = [done[i] for i, _ in items]
    hyps = {r["id"]: [c["sentence"] for c in r["chosen"]] for r in recs}
    json.dump(hyps, open(out / f"{tag}.json", "w"), indent=1)
    n = sum(len(r["chosen"]) for r in recs)
    stats = {
        "tables": len(recs),
        "true LFs per table (of proposed)": f"{sum(r['n_true'] for r in recs) / len(recs):.1f} / {recs[0]['n_proposed']}",
        "statements per table": f"{n / len(recs):.2f}",
        "round-trip verified": f"{100 * sum(c.get('rt_pass', False) for r in recs for c in r['chosen']) / max(n, 1):.1f}%",
        "unverified fill": f"{100 * sum(c.get('unverified_fill', False) for r in recs for c in r['chosen']) / max(n, 1):.1f}%",
        "logic types per table": f"{sum(len({c['type'] for c in r['chosen']}) for r in recs) / len(recs):.2f}",
        "tables run with reduced settings (OOM)": f"{sum(bool(r.get('degraded')) for r in recs)}",
        "tie-repaired LFs": f"{100 * sum(c.get('repaired', False) for r in recs for c in r['chosen']) / max(n, 1):.1f}%",
    }
    md = [f"# Automatic content selection: {tag}", ""] + [f"- {k}: {v}" for k, v in stats.items()]
    md += ["", f"Statements: {out / (tag + '.json')}  ->  scripts/eval_logicnlg.py --input ... --legacy"]
    (out / f"{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
