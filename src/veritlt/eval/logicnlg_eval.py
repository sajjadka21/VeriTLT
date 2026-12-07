"""LogicNLG evaluation harness: one place for every metric, matching the reference implementations.

Input format (same as LogicNLG / PLOG / LoFT releases): {"<table_id>.html.csv": [sent, sent, ...], ...}

Metric            reference implementation                         notes
BLEU-1/2/3        LogicNLG evaluate.py --option sentence            mean of sentence BLEU, lowercase, whitespace
                                                                    split, refs = all reference sentences of the
                                                                    table. NOTE: the numbers published by LogicNLG,
                                                                    PLOG, LoFT... are this SENTENCE-level mean, not
                                                                    corpus BLEU (checked: GPT-C2F 46.64/26.76/13.35
                                                                    = paper 46.6/26.8/13.3). Corpus BLEU is ~6 points
                                                                    higher on BLEU-3 and is reported separately.
Distinct-2        LoFT diversity_metrics.py                         per table, then averaged
Self-BLEU-4       LoFT diversity_metrics.py                         lower = more diverse
TAPEX-Acc         PLOG scripts/eval_logicnlg_with_tapex.py          microsoft/tapex-large-finetuned-tabfact,
                                                                    max 1024 tokens, label 1 = entailed
TAPAS-Acc         PLOG scripts/eval_logicnlg_with_tapas.py          google/tapas-large-finetuned-tabfact,
                                                                    max 512 tokens (drop rows), label 1
Tables are read exactly as PLOG does: pd.read_csv(sep="#").astype(str).
SP-Acc / NLI-Acc (original LogicNLG 2020 models) are added separately (eval/logicnlg_legacy.py).
"""
from __future__ import annotations

import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ io
def load_outputs(path) -> dict[str, list[str]]:
    data = json.load(open(path, encoding="utf-8"))
    for tid, sents in data.items():
        assert isinstance(sents, list) and all(isinstance(s, str) for s in sents), tid
    return data


def load_references(path) -> dict[str, list[str]]:
    """LogicNLG test_lm.json: {table_id: [[sent, cols, title, template], ...]} -> {table_id: [sent]}."""
    data = json.load(open(path, encoding="utf-8"))
    return {tid: [e[0] for e in entries] for tid, entries in data.items()}


def read_table(csv_dir, table_id) -> pd.DataFrame:
    return pd.read_csv(os.path.join(csv_dir, table_id), sep="#").astype(str)


# ------------------------------------------------------------------ BLEU (LogicNLG)
W123 = [(1.0, 0, 0), (0.5, 0.5, 0), (0.33, 0.33, 0.33)]


def sentence_bleu_123(hyps: dict, refs: dict) -> dict:
    """The published LogicNLG BLEU: mean sentence-level BLEU-1/2/3 (no smoothing)."""
    import warnings
    from nltk.translate.bleu_score import sentence_bleu
    vals = [[], [], []]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tid, sents in hyps.items():
            ref = [r.lower().split(" ") for r in refs[tid]]
            for h in sents:
                hy = h.lower().split()
                for k, w in enumerate(W123):
                    vals[k].append(sentence_bleu(ref, hy, weights=w))
    return {f"bleu{k + 1}": sum(v) / max(len(v), 1) for k, v in enumerate(vals)}


def corpus_bleu_123(hyps: dict, refs: dict) -> dict:
    from nltk.translate.bleu_score import corpus_bleu
    full_hyps, references = [], []
    for tid, sents in hyps.items():
        ref = [r.lower().split(" ") for r in refs[tid]]
        for h in sents:
            full_hyps.append(h.lower().split())
            references.append(ref)
    return {f"corpus_bleu{k + 1}": corpus_bleu(references, full_hyps, weights=w) for k, w in enumerate(W123)}


# ------------------------------------------------------------------ diversity (LoFT)
def _seqs(hyps):
    return [[s.lower().split(" ") for s in sents] for sents in hyps.values()]


def distinct2(hyps) -> float:
    vals = []
    for seqs in _seqs(hyps):
        bigrams = Counter()
        for seq in seqs:
            bigrams.update(Counter(zip(seq, seq[1:])))
        vals.append((len(bigrams) + 1e-12) / (sum(bigrams.values()) + 1e-5))
    return float(np.average(vals))


def _sbleu(args):
    import warnings
    from nltk.translate.bleu_score import sentence_bleu
    sent, others = args
    if not others or not sent:               # a table with a single (or an empty) statement has no Self-BLEU
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # "0 counts of n-gram overlaps": expected, score is 0
        return sentence_bleu(others, sent, weights=(0.25, 0.25, 0.25, 0.25))


def self_bleu4(hyps, workers=None) -> float:
    jobs = []
    for seqs in _seqs(hyps):
        for i, s in enumerate(seqs):
            jobs.append((s, seqs[:i] + seqs[i + 1:]))
    with Pool(workers or min(32, os.cpu_count() or 1)) as pool:
        vals = [v for v in pool.map(_sbleu, jobs, chunksize=64) if v is not None]
    return float(np.average(vals)) if vals else 0.0


# ------------------------------------------------------------------ model-based fidelity (PLOG)
class Verifier:
    """TAPEX or TAPAS TabFact classifier; score() returns 1 (entailed) / 0 per (table_id, sentence)."""

    def __init__(self, kind: str, device=None, batch_size=None):
        import torch
        torch.backends.cuda.matmul.allow_tf32 = True     # fp32 weights, TF32 matmuls: same argmax, ~2x faster
        self.torch = torch
        self.kind = kind
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if kind == "tapex":
            from transformers import BartForSequenceClassification, TapexTokenizer
            name = "microsoft/tapex-large-finetuned-tabfact"
            self.tok = TapexTokenizer.from_pretrained(name, add_prefix_space=True)
            self.model = BartForSequenceClassification.from_pretrained(name)
            self.bs = batch_size or 8
        elif kind == "tapas":
            from transformers import TapasForSequenceClassification, TapasTokenizer
            from veritlt.xai.tapas_attribution import _resolve_local
            local = _resolve_local("google/tapas-large-finetuned-tabfact")
            self.tok = TapasTokenizer.from_pretrained(local, vocab_file=os.path.join(local, "vocab.txt"))
            has_st = any(f.endswith(".safetensors") for f in os.listdir(local))
            self.model = TapasForSequenceClassification.from_pretrained(local, use_safetensors=has_st)
            self.bs = batch_size or 16
        else:
            raise ValueError(kind)
        self.model.to(self.device).eval()

    def _encode(self, tables, sents):
        if self.kind == "tapex":
            return self.tok(table=tables, query=sents, max_length=1024, truncation=True,
                            padding=True, return_tensors="pt")
        # TapasTokenizer takes one table per call
        encs = [self.tok(table=t, queries=s, truncation=True, padding="max_length", return_tensors="pt")
                for t, s in zip(tables, sents)]
        return {k: self.torch.cat([e[k] for e in encs]) for k in encs[0]}

    def score_frames(self, tables, sents, progress=True) -> list[int]:
        """Same as score() for in-memory tables (Logic2Text examples): tables[i] is a DataFrame of strings."""
        from tqdm import tqdm
        out = []
        rng = range(0, len(sents), self.bs)
        for b in (tqdm(rng, desc=self.kind) if progress else rng):
            enc = self._encode(tables[b:b + self.bs], sents[b:b + self.bs])
            with self.torch.no_grad():
                logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
            out += [int(p == 1) for p in logits.argmax(-1).tolist()]
        return out

    def score(self, items, csv_dir, progress=True) -> list[int]:
        """items: list of (table_id, sentence). Sorted by table so each csv is read once per batch."""
        from tqdm import tqdm
        cache: dict = {}
        out = [0] * len(items)
        order = sorted(range(len(items)), key=lambda i: items[i][0])
        rng = range(0, len(order), self.bs)
        for b in (tqdm(rng, desc=self.kind) if progress else rng):
            idx = order[b:b + self.bs]
            tables = []
            for i in idx:
                tid = items[i][0]
                if tid not in cache:
                    cache = {tid: read_table(csv_dir, tid)}     # keep only the current table
                tables.append(cache[tid])
            from veritlt.utils.gpu import oom_safe
            sents = [items[i][1] for i in idx]

            def pred(rows):                       # OOM on a shared card -> smaller batches (gpu.oom_safe)
                enc = self._encode([tables[r] for r in rows], [sents[r] for r in rows])
                with self.torch.no_grad():
                    logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
                return logits.argmax(-1).tolist()
            preds = oom_safe(pred, list(range(len(idx)))) if self.device == "cuda" else pred(list(range(len(idx))))
            for i, p in zip(idx, preds):
                out[i] = int(p == 1)
        return out


# ------------------------------------------------------------------ all together
def evaluate_file(path, refs_path, csv_dir, models=("tapex", "tapas"), verifiers=None,
                  per_sentence_out=None) -> dict:
    hyps = load_outputs(path)
    refs = load_references(refs_path)
    missing = set(refs) - set(hyps)
    res = {"file": str(path), "n_tables": len(hyps), "n_sents": sum(len(v) for v in hyps.values()),
           "missing_tables": len(missing)}
    res.update(sentence_bleu_123(hyps, refs))
    res.update(corpus_bleu_123(hyps, refs))
    res["distinct2"] = distinct2(hyps)
    res["self_bleu4"] = self_bleu4(hyps)
    items = [(tid, s) for tid, sents in hyps.items() for s in sents]
    per = {}
    for m in models:
        v = (verifiers or {}).get(m) or Verifier(m)
        preds = v.score(items, csv_dir)
        res[f"{m}_acc"] = sum(preds) / max(len(preds), 1)
        per[m] = preds
    if per_sentence_out:
        Path(per_sentence_out).parent.mkdir(parents=True, exist_ok=True)
        with open(per_sentence_out, "w", encoding="utf-8") as f:
            for j, (tid, s) in enumerate(items):
                f.write(json.dumps({"table_id": tid, "sent": s, **{m: per[m][j] for m in per}}) + "\n")
    return res
