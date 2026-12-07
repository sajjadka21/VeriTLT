"""Logic2Text test: VeriTlT vs TlT and vs PLoG (CONTLOG), every system scored by ONE code on the SAME examples,
with paired bootstrap significance. Replaces l2t_contlog_compare.py.

Released outputs used (no other team's code is run):
  * TlT  external/tlt/Table2Logic/inferences/output_logic2text/t2l/<k>/hashed_inferred_texts.csv
         0 refs, 1 T2T noCS, 2 TlT noCS, 3 TlT, 4 TlT gold, 5 T2T. 988 test examples: TlT's paper numbers come
         from exactly these (reproduced with TlT's metric code: TlT 27.2 B-4, TlT gold 31.7, TlT noCS 15.6).
         Matched to our ids by (caption, sentence): 988 / 988.
  * PLoG external/PLOG/model_outputs/contlog/*.txt: CONTLOG = Logic2Text test in PLoG's format (LF replaced by the
         highlighted cells), all 1092 examples in our order (asserted).
  * ours gold_lf / gold_cs of Qwen-7B (outputs/l2t), BART-large (outputs/l2t_bart), T5-large (outputs/l2t_t5);
         a backbone whose runs are incomplete is skipped (rerun later adds it).

Subsets: 'tlt988' (every system; the comparison with TlT) and 'all1092' (all but TlT; the comparison with PLoG).
Metrics, as TlT's automatic_eval.py: sacrebleu corpus BLEU-4, ROUGE-1/2/L (rouge_score, no stemmer, bootstrap mid
F1), BERTScore F1 (lang=en), BARTScore (bart-large-cnn, TlT's bart_score.py, score(hyp, ref)); fidelity: TAPEX /
TAPAS accuracy per example (our LogicNLG harness). Per-example scores are cached (resumable, one model on the GPU
at a time); significance: paired bootstrap over examples (1000 resamples, seed 13), two-sided p.

    python scripts/l2t_benchmark.py        # outputs/l2t/benchmark.{json,md}; cache outputs/l2t/benchmark_cache.json
"""
from __future__ import annotations

import csv
import importlib.util
import json
import logging
import random
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")
logging.getLogger("sacrebleu").setLevel(logging.ERROR)

TLT_DIR = ROOT / "external/tlt/Table2Logic/inferences/output_logic2text/t2l"
TLT = {"TlT_gold": 4, "TlT": 3, "TlT_noCS": 2, "T2T": 5, "T2T_noCS": 1}
TLT_PAPER = {"TlT_gold": 31.7, "TlT": 27.2, "TlT_noCS": 15.6}
PLOG_DIR = ROOT / "external/PLOG/model_outputs/contlog"
PLOG = {"PLoG T5-large": "plog-t5-large.txt", "PLoG BART-large": "plog-bart-large.txt",
        "PLoG T5-base": "plog-t5-base.txt", "T5-large (PLoG baseline)": "t5-large.txt",
        "BART-large (PLoG baseline)": "bart-large.txt"}
PLOG_PAPER = {"PLoG T5-large": (81.9, 76.8), "PLoG BART-large": (85.9, 82.0), "PLoG T5-base": (78.3, 74.0),
              "T5-large (PLoG baseline)": (73.8, 71.3), "BART-large (PLoG baseline)": (70.3, 64.8)}
OURS = {"Qwen-7B": "outputs/l2t", "BART-large": "outputs/l2t_bart", "T5-large": "outputs/l2t_t5"}
TABLE_ONLY = "outputs/l2t_tableonly"
OUT = ROOT / "outputs/l2t"
PER_EX = ["rouge1", "rouge2", "rougeL", "bertscore", "bartscore", "tapex", "tapas"]
COLS = [("B-4", "bleu4"), ("R-1", "rouge1"), ("R-2", "rouge2"), ("R-L", "rougeL"), ("BERTs", "bertscore"),
        ("BARTs", "bartscore"), ("TAPEX", "tapex"), ("TAPAS", "tapas")]
PAIRS = [  # (ours, baseline, subset)
    ("VeriTlT Qwen-7B gold_lf", "TlT_gold", "tlt988"), ("VeriTlT BART-large gold_lf", "TlT_gold", "tlt988"),
    ("VeriTlT T5-large gold_lf", "TlT_gold", "tlt988"),
    ("VeriTlT Qwen-7B gold_cs", "TlT", "tlt988"), ("VeriTlT BART-large gold_cs", "TlT", "tlt988"),
    ("VeriTlT T5-large gold_cs", "TlT", "tlt988"),
    ("VeriTlT Qwen-7B gold_cs", "PLoG BART-large", "all1092"), ("VeriTlT Qwen-7B gold_cs", "PLoG T5-large", "all1092"),
    ("VeriTlT BART-large gold_cs", "PLoG BART-large", "all1092"), ("VeriTlT T5-large gold_cs", "PLoG T5-large", "all1092"),
    ("VeriTlT Qwen-7B table_only", "TlT_noCS", "tlt988"), ("VeriTlT Qwen-7B table_only", "T2T_noCS", "tlt988")]


def clean(s):
    return " ".join(str(s).split())


def load_systems(exs):
    import l2t_compare
    key = {(e.caption, clean(e.sent)): e.id for e in exs}
    sysd, groups = {}, {}
    ref = list(csv.DictReader(open(TLT_DIR / "0/hashed_inferred_texts.csv")))
    ds = json.load(open(TLT_DIR / "0/dataset/test.json"))
    assert len(ref) == len(ds) and all(clean(r["text"]) == clean(x["sent"]) for r, x in zip(ref, ds)), "TlT refs"
    sha2id = {}
    for x in ds:
        k = (x["topic"], clean(x["sent"]))
        assert k in key, f"TlT example not in our test: {k}"
        sha2id[x["sha1"]] = key[k]
    assert len(set(sha2id.values())) == len(sha2id), "TlT examples map to duplicate ids"
    for name, k in TLT.items():
        rows = list(csv.DictReader(open(TLT_DIR / f"{k}/hashed_inferred_texts.csv")))
        assert [r["sha1"] for r in rows] == [r["sha1"] for r in ref], f"TlT {k} order"
        sysd[name] = {sha2id[r["sha1"]]: clean(r["text"]) for r in rows}
        groups[name] = "TlT (released outputs)"
    cont = json.load(open(ROOT / "external/PLOG/data/contlog/test.json"))
    assert [clean(c["sent"]) for c in cont] == [clean(e.sent) for e in exs], "CONTLOG test not aligned"
    for name, f in PLOG.items():
        lines = open(PLOG_DIR / f).read().split("\n")
        lines = lines[:-1] if lines and lines[-1] == "" else lines
        assert len(lines) == len(exs), (f, len(lines))
        sysd[name] = {e.id: clean(s) for e, s in zip(exs, lines)}
        groups[name] = "PLoG on CONTLOG (released outputs)"
    for bb, d in OURS.items():
        l2t_compare.OUT = ROOT / d
        for setting in ("gold_lf", "gold_cs"):
            h = l2t_compare.hyps_of(setting, exs, "test")
            name = f"VeriTlT {bb} {setting}"
            if h and len(h) == len(exs):
                sysd[name] = {i: clean(s) for i, s in h.items()}
                groups[name] = "VeriTlT"
                print(f"{name}: {len(h)} examples, empty {sum(not v for v in h.values())}")
            else:
                print(f"skip {name}: outputs in {d} missing or incomplete ({0 if not h else len(h)} / {len(exs)})")
    # table only (no help): the full system, automatic content selection, one statement per table (auto_cs --k 1)
    l2t_compare.OUT = ROOT / TABLE_ONLY
    h = l2t_compare.hyps_of("table_only", exs, "test")
    if h and len(h) == len(exs):
        sysd["VeriTlT Qwen-7B table_only"] = {i: clean(s) for i, s in h.items()}
        groups["VeriTlT Qwen-7B table_only"] = "VeriTlT"
        print(f"VeriTlT Qwen-7B table_only: {len(h)} examples, empty {sum(not v for v in h.values())}")
    else:
        print(f"skip VeriTlT Qwen-7B table_only: {TABLE_ONLY}/logic2text_test.json missing")
    return sysd, groups, set(sha2id.values())


def per_example(sysd, exs, cache_path):
    """cache[system][metric] = {id: score}; one model loaded at a time, saved after every (metric, system)."""
    cache = json.load(open(cache_path)) if cache_path.exists() else {}
    byid = {e.id: e for e in exs}
    need = {m: [n for n in sysd if m not in cache.get(n, {}) or len(cache[n][m]) != len(sysd[n])] for m in PER_EX}
    print("to compute:", {m: len(v) for m, v in need.items()}, flush=True)
    if not any(need.values()):
        return cache

    def save(n, m, ids, vals):
        cache.setdefault(n, {})[m] = dict(zip(ids, map(float, vals)))
        json.dump(cache, open(cache_path, "w"))
        print(f"  {m:9s} {n}: {100 * sum(vals) / len(vals) if m not in ('bartscore',) else sum(vals) / len(vals):.2f}",
              flush=True)

    import torch
    from veritlt.utils.gpu import limit_gpu
    limit_gpu()
    if need["rouge1"] or need["rouge2"] or need["rougeL"]:
        from rouge_score import rouge_scorer
        sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
        for n in set(need["rouge1"] + need["rouge2"] + need["rougeL"]):
            ids = list(sysd[n])
            s = [sc.score(byid[i].sent, sysd[n][i]) for i in ids]
            for m in ("rouge1", "rouge2", "rougeL"):
                save(n, m, ids, [x[m].fmeasure for x in s])
    if need["bertscore"]:
        import bert_score
        scorer = bert_score.BERTScorer(lang="en")          # = bert_score.score(lang="en"): roberta-large, layer 17
        for n in need["bertscore"]:
            ids = list(sysd[n])
            f1 = scorer.score([sysd[n][i] for i in ids], [byid[i].sent for i in ids])[2]
            save(n, "bertscore", ids, f1.tolist())
        del scorer
        torch.cuda.empty_cache()
    if need["bartscore"]:
        spec = importlib.util.spec_from_file_location(
            "tlt_bart_score", ROOT / "external/tlt/Table2Logic/src/logic2text/evaluation/utils/bart_score.py")
        bs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bs)
        bart = bs.BARTScorer(device="cuda", checkpoint="facebook/bart-large-cnn")
        for n in need["bartscore"]:
            ids = list(sysd[n])
            save(n, "bartscore", ids, bart.score([sysd[n][i] for i in ids], [byid[i].sent for i in ids]))
        del bart
        torch.cuda.empty_cache()
    from eval_pipeline import frame
    from veritlt.eval.logicnlg_eval import Verifier
    for m in ("tapex", "tapas"):
        if not need[m]:
            continue
        v = Verifier(m)
        for n in need[m]:
            ids = [i for i in sysd[n] if sysd[n][i]]               # an empty output is simply not true: 0
            sc = dict(zip(ids, v.score_frames([frame(byid[i]) for i in ids], [sysd[n][i] for i in ids], progress=False)))
            ids = list(sysd[n])
            save(n, m, ids, [sc.get(i, 0) for i in ids])
        del v
        torch.cuda.empty_cache()
    return cache


def aggregate(sysd, cache, exs, ids):
    """Corpus-level numbers on `ids`, exactly as TlT: corpus BLEU, bootstrap-mid ROUGE F1, means of the rest."""
    import numpy as np
    import sacrebleu
    from rouge_score import scoring
    byid = {e.id: e for e in exs}
    out = {}
    for n in sysd:
        if not all(i in sysd[n] for i in ids):
            continue
        r = {"examples": len(ids),
             "bleu4": sacrebleu.corpus_bleu([sysd[n][i] for i in ids], [[byid[i].sent for i in ids]]).score}
        np.random.seed(13)                                   # TlT's bootstrap-mid ROUGE, made repeatable
        agg = scoring.BootstrapAggregator()
        for i in ids:
            agg.add_scores({m: scoring.Score(0, 0, cache[n][m][i]) for m in ("rouge1", "rouge2", "rougeL")})
        o = agg.aggregate()
        for m in ("rouge1", "rouge2", "rougeL"):
            r[m] = 100 * o[m].mid.fmeasure
        for m in ("bertscore", "tapex", "tapas"):
            r[m] = 100 * sum(cache[n][m][i] for i in ids) / len(ids)
        r["bartscore"] = sum(cache[n]["bartscore"][i] for i in ids) / len(ids)
        out[n] = r
    return out


def paired_bootstrap(a, b, sysd, cache, exs, ids, n_boot=1000, seed=13):
    """delta (a - b) per metric and two-sided p of the paired bootstrap over examples."""
    import sacrebleu
    byid = {e.id: e for e in exs}
    rng = random.Random(seed)
    res = {}
    samples = [[rng.choice(ids) for _ in ids] for _ in range(n_boot)]
    for label, m in COLS:
        if m == "bleu4":
            def f(n, s):
                return sacrebleu.corpus_bleu([sysd[n][i] for i in s], [[byid[i].sent for i in s]]).score
        else:
            scale = 1 if m == "bartscore" else 100

            def f(n, s, m=m, scale=scale):
                return scale * sum(cache[n][m][i] for i in s) / len(s)
        delta = f(a, ids) - f(b, ids)
        ds = [f(a, s) - f(b, s) for s in samples]
        p = 2 * min(sum(d <= 0 for d in ds), sum(d >= 0 for d in ds)) / n_boot
        res[label] = (delta, min(p, 1.0))
    return res


def table(title, rows, res, note=""):
    L = [f"### {title}", "", "| system | " + " | ".join(c for c, _ in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for n in rows:
        if n in res:
            r = res[n]
            L.append(f"| {n} | " + " | ".join(f"{r[m]:.2f}" if m == "bartscore" else f"{r[m]:.1f}" for _, m in COLS)
                     + " |")
    return L + ([note] if note else []) + [""]


def main():
    from veritlt.data.logic2text import load_split
    exs = load_split(ROOT / "data/processed/logic2text", "test")
    sysd, groups, tlt_ids = load_systems(exs)
    print(f"{len(sysd)} systems; TlT subset {len(tlt_ids)} examples, all {len(exs)}")
    cache = per_example(sysd, exs, OUT / "benchmark_cache.json")
    sub = {"tlt988": [e.id for e in exs if e.id in tlt_ids], "all1092": [e.id for e in exs]}
    res = {s: aggregate(sysd, cache, exs, ids) for s, ids in sub.items()}
    sig = []
    for a, b, s in PAIRS:
        if a in res[s] and b in res[s]:
            sig.append((a, b, s, paired_bootstrap(a, b, sysd, cache, exs, sub[s])))
    json.dump({"results": res, "significance": [[a, b, s, d] for a, b, s, d in sig]},
              open(OUT / "benchmark.json", "w"), indent=1)

    ours = [n for n in sysd if groups[n] == "VeriTlT"]
    L = ["# Logic2Text test: VeriTlT vs TlT and PLoG (released outputs), one scoring code", "",
         "Sanity: TlT B-4 reproduced from its released outputs vs its paper: " +
         ", ".join(f"{n} {res['tlt988'][n]['bleu4']:.1f} (paper {p})" for n, p in TLT_PAPER.items()) + ".",
         "PLoG TAPEX / TAPAS here vs its paper (its own verifier): " +
         ", ".join(f"{n} {res['all1092'][n]['tapex']:.1f}/{res['all1092'][n]['tapas']:.1f} (paper {p[0]}/{p[1]})"
                   for n, p in PLOG_PAPER.items()) + ".", ""]
    L += table("A. Gold LF -> text, TlT's 988 examples", [n for n in ours if n.endswith("gold_lf")] + ["TlT_gold"],
               res["tlt988"])
    L += table("B. Gold content selection, no LF, no logic type, TlT's 988 examples",
               [n for n in ours if n.endswith("gold_cs")] + ["TlT", "T2T"], res["tlt988"])
    L += table("C. Gold content selection, all 1092 examples (PLoG = CONTLOG, highlighted cells only)",
               [n for n in ours if n.endswith("gold_cs")] + list(PLOG), res["all1092"],
               "PLoG sees only the highlighted cells (9.0 / example); VeriTlT the whole table with the marked cells "
               "(5.2 / example). B-4 = sacrebleu (PLoG's paper used multi-bleu.perl). TAPEX / TAPAS: mean over examples.")
    L += table("D. No help (table only), TlT's 988 examples", ["VeriTlT Qwen-7B table_only", "TlT_noCS", "T2T_noCS"],
               res["tlt988"], "Each system decides what to say, so BLEU / ROUGE / BERTScore against ONE reference "
               "fact penalise true statements about other facts; TAPEX / TAPAS (is it true?) are the main columns. "
               "VeriTlT writes one statement per table (no statement = empty output, scored 0).")
    L += ["### Significance: paired bootstrap (1000, seed 13), delta = ours - baseline (p two-sided)", "",
          "| ours | baseline | subset | " + " | ".join(c for c, _ in COLS) + " |", "|---" * (len(COLS) + 3) + "|"]
    for a, b, s, d in sig:
        L.append(f"| {a} | {b} | {s} | " + " | ".join(
            (f"{d[c][0]:+.2f}" if c == "BARTs" else f"{d[c][0]:+.1f}") + f" (p {d[c][1]:.3f})" for c, _ in COLS) + " |")
    (OUT / "benchmark.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
