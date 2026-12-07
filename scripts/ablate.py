"""Ablation of VeriTlT on LogicNLG test: what each component contributes. Same 200 leak-free test tables
(seed 13) for every row, same models (Qwen final configuration), same number of statements per table (= references),
no caption-once post-edit in any row (it is a separate row of the final system).

  full          the final run itself (outputs/auto_cs_v6/logicnlg_test.json): nothing is re-run
  no_rt         - part 3: MMR picks, each LF's top sentence, no round-trip verification
  no_mmr        - MMR: candidates by score only (lambda 0), with round trip
  no_filters    - the semantic filters of part 1 (well-typed, ordinal tie, strict order): proposals re-run
  random_true   - MMR and - part 3: k random true LFs, top sentence (LoFT-like)
  direct        - LF planning altogether: same backbone trained table -> sentence (outputs/direct, nothing re-run)
  full + caption once   the final system (outputs/auto_cs_v6/logicnlg_test.caponce.json)

no_rt / no_mmr / random_true start from the candidates the final run stored (all true LFs after part 1:
`candidates` in outputs/auto_cs_v6/logicnlg_test.jsonl), so they differ from `full` ONLY in the ablated step;
no_filters needs new proposals (the stored ones are already filtered). One model load; resumable per
(variant, table): outputs/ablation/<variant>.jsonl, then <variant>.json for eval_logicnlg.py.

    python scripts/ablate.py --n 200          # GPU; ~2 min / table for all variants
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import auto_cs as A  # noqa: E402

OUT = ROOT / "outputs/ablation"
RUN = ROOT / "outputs/auto_cs_v6"
VARIANTS = ["random_true", "no_rt", "no_mmr", "no_filters"]
LAMS = ["lam0.1", "lam0.5", "lam1.0"]        # lambda sweep (lambda 0 = no_mmr, 0.3 = full): same stored candidates
_VERIF = ("rt_pass", "sentence", "tried", "passing", "unverified_fill")


def subset(n, seed):
    bad = set(json.load(open(ROOT / "data/processed/logicnlg/test_contaminated_ids.json")))
    ids = sorted(json.load(open(ROOT / "external/LogicNLG/data/test_lm.json")))
    ids = [i for i in ids if i not in bad]
    return sorted(random.Random(seed).sample(ids, n))


def restore(c):
    """a stored candidate as auto_cs.propose made it (sets back, verification removed)."""
    c = {k: v for k, v in c.items() if k not in _VERIF}
    c["cols"], c["consts"] = set(c.get("cols", [])), set(c.get("consts", []))
    c["cells"] = {tuple(x) for x in c.get("cells", [])}
    return c


def propose_nofilters(tok, model, e, args):
    """auto_cs.propose without the semantic filters (well-typed, ordinal tie, strict order); parse / fill / true /
    empty filter / tie repair (check) and the equivalence merge are kept."""
    t = A.TASKS["m2auto"]
    model.set_adapter("m2auto")
    exs = [A.Example(**{**e.__dict__, "logic_type": lt}) for lt in A.LOGIC_TYPES]
    prompts = [A.prompt_for(tok, t, x, args.max_prompt) for x in exs]
    outs = A.generate_scored(tok, model, prompts, args.beams, args.beams, t.max_new, args.chunk)
    cands = []
    for lt, beams in zip(A.LOGIC_TYPES, outs):
        for txt, sc in beams:
            ch = A.check(txt, e.header, e.rows)
            if not ch.ok or "?" in (ch.filled or "?"):
                continue
            dup = next((c for c in cands if A.equivalent(c["lf"], ch.filled, e.header, e.rows)), None)
            if dup:
                dup["score"] = max(dup["score"], sc)
                continue
            cands.append({"type": lt, "lf": ch.filled, "score": sc, "repaired": ch.error == "repaired_tie",
                          "cols": A.columns_of(ch.filled, e.header)})
            cands[-1]["cells"], cands[-1]["consts"] = A.facts_of(ch.filled, e.header, e.rows)
    return cands


def select_no_rt(tok, model, e, cands, args, k):
    """greedy MMR exactly as auto_cs.select, but every pick is accepted with its top sentence (no part 3)."""
    accepted, pool = [], list(cands)
    while len(accepted) < k and pool:
        best = max(pool, key=lambda c: c["score"] - args.lam * A.redundancy(c, accepted))
        pool.remove(best)
        accepted.append(best)
    A.verbalize_verify(tok, model, e, accepted, args, verify=False)
    return accepted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS + LAMS)
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--m2auto", default="outputs/m2auto/qwen7b_qlora/epoch2")
    ap.add_argument("--m3", default="outputs/m3_clean/qwen7b_qlora/epoch2")
    ap.add_argument("--backparse", default="outputs/backparse_va/qwen7b_qlora/epoch2")
    args = ap.parse_args()
    # the final run's settings (auto_cs defaults)
    cfg = argparse.Namespace(beams=3, m3_beams=4, sents=3, phrase_mmr=True, lam=0.3, max_prompt=1800, chunk=4,
                             type_check=True, strict_order=True, policy="mmr_rt", k=5)
    OUT.mkdir(parents=True, exist_ok=True)
    ids = subset(args.n, args.seed)
    json.dump(ids, open(OUT / "tables.json", "w"), indent=1)
    recs = {}
    for ln in open(RUN / "logicnlg_test.jsonl"):
        r = json.loads(ln)
        if r["id"] in ids:
            recs[r["id"]] = r
    assert len(recs) == len(ids), f"final run records missing for {len(ids) - len(recs)} tables"
    k_of = {t: len(v) for t, v in json.load(open(ROOT / "external/LogicNLG/data/test_lm.json")).items()}
    tabs = {i: e for i, e in A.tables("logicnlg", "test") if i in recs}

    done = {v: {} for v in args.variants}
    for v in args.variants:
        p = OUT / f"{v}.jsonl"
        if p.exists():
            for ln in open(p):
                r = json.loads(ln)
                done[v][r["id"]] = r
    todo = [i for i in ids if any(i not in done[v] for v in args.variants)]
    print(f"{len(ids)} tables; to run: " + ", ".join(f"{v} {sum(i not in done[v] for i in ids)}" for v in args.variants))
    if todo:
        import torch
        from tqdm import tqdm
        from run_pipeline import load
        tok, model = load(args.base, {"m2auto": args.m2auto, "m3": args.m3, "backparse": args.backparse})
        files = {v: open(OUT / f"{v}.jsonl", "a") for v in args.variants}
        strip = lambda c: {a: (sorted(b) if isinstance(b, set) else b) for a, b in c.items()}  # noqa: E731
        for tid in tqdm(todo, desc="ablation"):
            e, k = tabs[tid], k_of[tid]
            for v in args.variants:
                if tid in done[v]:
                    continue
                rng = random.Random(f"{args.seed}-{tid}")
                for level, over in enumerate(({}, dict(chunk=1, m3_beams=3, sents=2, max_prompt=1400),
                                              dict(chunk=1, beams=2, m3_beams=2, sents=1, max_prompt=1000))):
                    a = argparse.Namespace(**{**vars(cfg), **over})
                    cands = [restore(c) for c in recs[tid]["candidates"]]
                    try:
                        if v == "random_true":
                            chosen = rng.sample(cands, min(k, len(cands)))
                            A.verbalize_verify(tok, model, e, chosen, a, verify=False)
                        elif v == "no_rt":
                            chosen = select_no_rt(tok, model, e, cands, a, k)
                        elif v == "no_mmr" or v.startswith("lam"):
                            a.lam = 0.0 if v == "no_mmr" else float(v[3:])
                            chosen, _ = A.select(tok, model, e, cands, a, rng, k=k)
                        else:                                   # no_filters
                            cands = propose_nofilters(tok, model, e, a)
                            chosen, _ = A.select(tok, model, e, cands, a, rng, k=k)
                        break
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if level == 2:
                            raise
                r = {"id": tid, "n_true": len(cands), "chosen": [strip(c) for c in chosen], "degraded": over or None}
                files[v].write(json.dumps(r) + "\n")
                files[v].flush()
                done[v][tid] = r
    for v in args.variants:
        json.dump({i: [c["sentence"] for c in done[v][i]["chosen"]] for i in ids}, open(OUT / f"{v}.json", "w"),
                  indent=1)
    for name, src in (("full", RUN / "logicnlg_test.json"), ("full_caponce", RUN / "logicnlg_test.caponce.json"),
                      ("direct", ROOT / "outputs/direct/logicnlg_test.json")):
        d = json.load(open(src))
        json.dump({i: d[i] for i in ids}, open(OUT / f"{name}.json", "w"), indent=1)
    for v in args.variants:
        rs = [done[v][i] for i in ids]
        n = sum(len(r["chosen"]) for r in rs)
        print(f"{v}: {n} statements, true LFs / table {sum(r['n_true'] for r in rs) / len(rs):.1f}, "
              f"round trip passed {100 * sum(c.get('rt_pass', False) for r in rs for c in r['chosen']) / max(n, 1):.1f}%, "
              f"unverified fill {100 * sum(c.get('unverified_fill', False) for r in rs for c in r['chosen']) / max(n, 1):.1f}%")


if __name__ == "__main__":
    main()
