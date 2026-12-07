"""VeriTlT vs LogToP (Lin et al., Findings EACL 2026) on LogToP's own test and metrics: CONTLOG test (= Logic2Text
test, 1092 examples, PLoG's format), LogToP's evaluation code (external/LogToP/_code/code/evaluation/Metric):
  * BLEU-1/2/3: nltk sentence_bleu per statement, no smoothing, weights (1), (.5,.5), (.33,.33,.33); mean
  * ROUGE-L:    rouge_score, use_stemmer=True, F per statement; mean
  * SP-Acc:     LogToP's Parser_contlog (the LogicNLG parser on the example's own table, title = topic) + the
                original LogicNLG ranker; their preprocessing ('#' removed, ';' -> full-width)
  * NLI-Acc:    the original LogicNLG NLI model, the example's table (40 rows), ALL columns, title = topic
                (logicnlg_legacy.nli_acc_contlog)
LogToP's own output clean-up (keep the text after 'Answer' / ':') is for chatty LLM answers and is not applied:
our statements are plain sentences, and times such as '1:00.107' contain ':'.
LogToP's paper (Table 2, Logic2Text): best LogicTableLLaMA-3.1-8B 5-shot LogicToP 56.5 / 43.5 / 34.4 / 55.5,
SP 51.8, NLI 87.1; its input = table + title + LOGIC TYPE + highlighted cells.

Systems: VeriTlT gold_cs without the logic type (outputs/l2t, l2t_bart, l2t_t5), VeriTlT with the logic type
(outputs/l2t_typed, LogToP's input), PLoG's released CONTLOG outputs, the references (sanity). Resumable per system.

    python scripts/logtop_eval.py --workers 12     # outputs/l2t/logtop.{json,md}
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

LOGTOP_SP = ROOT / "external/LogToP/_code/code/evaluation/Metric/SP-acc"
CONTLOG = ROOT / "external/PLOG/data/contlog/test.json"
OUT = ROOT / "outputs/l2t"
PAPER = {"LogToP: LogicTableLLaMA-3.1-8B, 5-shot LogicToP (paper)": [56.5, 43.5, 34.4, 55.5, 51.8, 87.1],
         "LogToP: LogicTableLLaMA-3.1-8B, 5-shot ICL (paper)": [49.3, 35.5, 26.9, 49.8, 47.1, 84.1],
         "LogToP: GPT-4o mini, 5-shot LogicToP (paper)": [35.1, 23.0, 16.0, 41.5, 54.8, 89.3],
         "LogicMoE (paper, via LogToP)": [51.4, 36.8, 26.4, None, 48.9, 75.9]}
OURS = [("VeriTlT Qwen-7B + logic type (LogToP's input)", "outputs/l2t_typed"),
        ("VeriTlT Qwen-7B, no logic type", "outputs/l2t"), ("VeriTlT BART-large, no logic type", "outputs/l2t_bart"),
        ("VeriTlT T5-large, no logic type", "outputs/l2t_t5")]
PLOG = {"PLoG BART-large (released)": "plog-bart-large.txt", "PLoG T5-large (released)": "plog-t5-large.txt"}
COLS = ["bleu1", "bleu2", "bleu3", "rougeL", "sp_acc", "nli_acc"]

_P = None


def _init(saved_folder):
    """LogToP's Parser_contlog, loaded from ITS file under a unique module name: a plain 'import parser' can return
    LogicNLG's parser.py (11-10: ImportError in every pool worker, which Pool then re-spawns forever)."""
    global _P
    import importlib.util
    os.chdir(LOGTOP_SP)                     # their parser reads data/freq_list.json etc. relative to its folder
    if str(LOGTOP_SP) not in sys.path:
        sys.path.insert(0, str(LOGTOP_SP))  # its APIs.py / Model.py (identical to LogicNLG's)
    spec = importlib.util.spec_from_file_location("logtop_contlog_parser", LOGTOP_SP / "parser.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _P = mod.Parser_contlog(str(CONTLOG), saved_folder)


def _parse(item):
    try:
        return _P.distribute_parse(item)
    except Exception:                        # unparsable statement: no program -> 0, as in their code
        return item[1], [], _P.title_mapping.get(item[0], "")


def text_metrics(hyps, refs):
    from nltk.translate.bleu_score import sentence_bleu
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    acc = {k: 0.0 for k in ("bleu1", "bleu2", "bleu3", "rougeL")}
    for h, r in zip(hyps, refs):
        ref, hyp = [r.split()], h.split()
        acc["bleu1"] += sentence_bleu(ref, hyp, weights=(1, 0, 0, 0))
        acc["bleu2"] += sentence_bleu(ref, hyp, weights=(0.5, 0.5, 0, 0))
        acc["bleu3"] += sentence_bleu(ref, hyp, weights=(0.33, 0.33, 0.33, 0))
        acc["rougeL"] += sc.score(r, h)["rougeL"].fmeasure
    return {k: 100 * v / len(hyps) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    import l2t_compare
    from veritlt.data.logic2text import load_split
    from veritlt.eval import logicnlg_legacy as L
    exs = load_split(ROOT / "data/processed/logic2text", "test")
    cont = json.load(open(CONTLOG))
    assert [" ".join(c["sent"].split()) for c in cont] == [" ".join(e.sent.split()) for e in exs], "CONTLOG order"
    systems = {}
    for name, d in OURS:
        l2t_compare.OUT = ROOT / d
        h = l2t_compare.hyps_of("gold_cs", exs, "test")
        if h and len(h) == len(exs):
            systems[name] = [" ".join(h[e.id].split()) for e in exs]
        else:
            print(f"skip {name}: {d} missing or incomplete")
    for name, f in PLOG.items():
        lines = open(ROOT / "external/PLOG/model_outputs/contlog" / f).read().split("\n")
        systems[name] = [" ".join(x.split()) for x in (lines[:-1] if lines[-1] == "" else lines)]
        assert len(systems[name]) == len(exs)
    systems["references"] = [" ".join(e.sent.split()) for e in exs]
    refs = systems["references"]

    path = OUT / "logtop.json"
    res = json.load(open(path)) if path.exists() else {}
    for name, hyps in systems.items():
        if name in res:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60]
        r = text_metrics(hyps, refs) if name != "references" else {}
        prog = OUT / f"logtop_programs_{slug}.json"
        if not prog.exists():
            sents = [h.replace("#", "").replace(";", "；") for h in hyps]
            cwd = os.getcwd()
            _init(f"veritlt_{slug}")              # fail HERE, not in the workers (a failing initializer loops)
            os.chdir(cwd)
            with Pool(args.workers, initializer=_init, initargs=(f"veritlt_{slug}",)) as pool:
                out = pool.map(_parse, list(enumerate(sents)), chunksize=4)
            json.dump(out, open(prog, "w"))
        r["sp_acc"] = 100 * L.sp_acc(prog, ROOT / "external/LogicNLG/parser_models/model.pt")
        r["nli_acc"] = 100 * L.nli_acc_contlog(hyps, cont, ROOT / "external/LogicNLG/NLI_models/model_ep4.pt")
        r["with_colon"] = sum(":" in h for h in hyps)
        r["empty"] = sum(not h for h in hyps)
        res[name] = r
        json.dump(res, open(path, "w"), indent=1)
        print(name, json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}), flush=True)

    Lines = ["# Logic2Text (CONTLOG test, 1092): VeriTlT vs LogToP with LogToP's metrics and evaluation code", "",
             "| system | input | BLEU-1 | BLEU-2 | BLEU-3 | ROUGE-L | SP-Acc | NLI-Acc |", "|---|---|---|---|---|---|---|---|"]
    inp = {"VeriTlT Qwen-7B + logic type (LogToP's input)": "table + title + type + marked cells"}
    for name, r in res.items():
        if name == "references":
            continue
        cells = " | ".join(f"{r[c]:.1f}" for c in COLS)
        Lines.append(f"| {name} | {inp.get(name, 'table + title + marked / highlighted cells')} | {cells} |")
    for name, v in PAPER.items():
        Lines.append(f"| {name} | table + title + type + highlighted cells | " +
                     " | ".join("-" if x is None else f"{x:.1f}" for x in v) + " |")
    if "references" in res:
        Lines += ["", f"References (sanity): SP-Acc {res['references']['sp_acc']:.1f}, "
                      f"NLI-Acc {res['references']['nli_acc']:.1f}."]
    Lines += ["", "Ours and PLoG computed here with LogToP's code; LogToP / LogicMoE rows copied from LogToP's paper "
                  "(their outputs are not released). Our output clean-up: none (LogToP's ':' split is for LLM answers)."]
    (OUT / "logtop.md").write_text("\n".join(Lines) + "\n")
    print("\n".join(Lines))


if __name__ == "__main__":
    main()
