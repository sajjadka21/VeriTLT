"""Model-agnostic cell attributions: change the TABLE, re-score the statement, measure the effect.

Every method works for any table-entailment model that takes (DataFrame, sentence): TAPAS and TAPEX.

  deletion      cell text -> "" ; score = drop in the target          (occlusion at the table level)
  substitution  cell -> another value of the same column (k values, chosen to change rankings:
                the column's extreme on the other side, then a random other value); score = mean drop.
                Counterfactual: "if Atletico had 90 goals, is 'Barcelona scored the most' still true?"
  lime          n random subsets of cells deleted; ridge regression of the target on the keep-mask;
                score = coefficient (Ribeiro et al., 2016)
  shapley       permutation sampling of the deletion game: remove cells one by one in random order,
                credit each cell with the drop it causes; averaged over P permutations
                (Shapley values with deletion as removal; occlusion is its first-order term)

target: "entailed" logit, or "margin" = entailed - refuted logit.
Cost is the number of re-scored tables: deletion n, substitution k*n, lime n_samples, shapley P*(n+1).
"""
from __future__ import annotations

import os
import random
import re

import numpy as np
import pandas as pd
import torch

from veritlt.xai.tapas_attribution import ENTAILED, _resolve_local, _unique_header

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _num(v: str):
    m = _NUM.search(str(v).replace(",", ""))
    return float(m.group()) if m else None


class TableScorer:
    """Batched target scores for many variants of one table and one sentence."""

    def __init__(self, kind: str, device=None, batch_size: int | None = None, fp16: bool = True):
        self.kind = kind
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16 and self.device.startswith("cuda")
        if kind == "tapas":
            from transformers import TapasForSequenceClassification, TapasTokenizer
            local = _resolve_local("google/tapas-large-finetuned-tabfact")
            self.tok = TapasTokenizer.from_pretrained(local, vocab_file=os.path.join(local, "vocab.txt"))
            has_st = any(f.endswith(".safetensors") for f in os.listdir(local))
            self.model = TapasForSequenceClassification.from_pretrained(local, use_safetensors=has_st)
            self.bs = batch_size or 32
        elif kind == "tapex":
            from transformers import BartForSequenceClassification, TapexTokenizer
            name = "microsoft/tapex-large-finetuned-tabfact"
            self.tok = TapexTokenizer.from_pretrained(name, add_prefix_space=True)
            self.model = BartForSequenceClassification.from_pretrained(name)
            self.bs = batch_size or 16
        else:
            raise ValueError(kind)
        self.model.to(self.device).eval()
        self.calls = 0

    def _encode(self, dfs, sentence):
        if self.kind == "tapex":
            return self.tok(table=dfs, query=[sentence] * len(dfs), max_length=1024, truncation=True,
                            padding=True, return_tensors="pt")
        encs = [self.tok(table=d, queries=sentence, truncation="drop_rows_to_fit", padding="max_length",
                         max_length=512, return_tensors="pt") for d in dfs]
        return {k: torch.cat([e[k] for e in encs]) for k in encs[0]}

    @torch.no_grad()
    def score(self, dfs: list[pd.DataFrame], sentence: str, target: str = "entailed") -> np.ndarray:
        out = []
        for i in range(0, len(dfs), self.bs):
            enc = {k: v.to(self.device) for k, v in self._encode(dfs[i:i + self.bs], sentence).items()}
            ctx = torch.autocast("cuda", dtype=torch.float16) if self.fp16 else torch.autocast("cpu", enabled=False)
            with ctx:
                lg = self.model(**enc).logits.float()
            t = lg[:, ENTAILED] if target == "entailed" else lg[:, ENTAILED] - lg[:, 1 - ENTAILED]
            out.append(t.cpu().numpy())
            self.calls += len(dfs[i:i + self.bs])
        return np.concatenate(out)


def _frame(header, rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=_unique_header(header)).astype(str).astype(object)


def _with(df, changes: dict) -> pd.DataFrame:
    d = df.copy()
    for (r, c), v in changes.items():
        d.iat[r, c] = v
    return d


def _substitutes(rows, r, c, k, rng) -> list[str]:
    """Up to k other values of column c: first the extreme on the other side of the cell (for numbers),
    then random distinct others."""
    cur = rows[r][c]
    others = sorted({row[c] for i, row in enumerate(rows) if i != r and row[c] != cur})
    if not others:
        return []
    picks = []
    x = _num(cur)
    nums = [(n, v) for v in others if (n := _num(v)) is not None]
    if x is not None and nums:
        lo, hi = min(nums)[1], max(nums)[1]
        picks.append(lo if x >= np.median([n for n, _ in nums]) else hi)
    rest = [v for v in others if v not in picks]
    rng.shuffle(rest)
    picks += rest[: max(0, k - len(picks))]
    return picks[:k]


def attribute(scorer: TableScorer, header, rows, sentence, method: str, target: str = "entailed",
              k: int = 2, n_samples: int = 256, permutations: int = 4, max_evals: int = 600,
              seed: int = 0) -> dict:
    """{(row, col): score} for every cell of the table."""
    rng = random.Random(seed)
    df = _frame(header, rows)
    cells = [(r, c) for r in range(len(rows)) for c in range(len(header))]
    base = scorer.score([df], sentence, target)[0]

    if method == "deletion":
        vals = scorer.score([_with(df, {cell: ""}) for cell in cells], sentence, target)
        return {cell: float(base - v) for cell, v in zip(cells, vals)}

    if method == "substitution":
        variants, owner = [], []
        for (r, c) in cells:
            for v in _substitutes(rows, r, c, k, rng):
                variants.append(_with(df, {(r, c): v}))
                owner.append((r, c))
        vals = scorer.score(variants, sentence, target) if variants else []
        acc: dict = {}
        for cell, v in zip(owner, vals):
            acc.setdefault(cell, []).append(base - v)
        return {cell: float(np.mean(acc[cell])) if cell in acc else 0.0 for cell in cells}

    if method == "lime":
        n = len(cells)
        masks = np.array([[rng.random() < 0.5 for _ in range(n)] for _ in range(n_samples)], dtype=float)
        dfs = [_with(df, {cell: "" for cell, keep in zip(cells, m) if not keep}) for m in masks]
        y = scorer.score(dfs, sentence, target)
        X = np.hstack([masks, np.ones((n_samples, 1))])
        lam = 1.0
        coef = np.linalg.solve(X.T @ X + lam * np.eye(n + 1), X.T @ y)[:n]   # ridge, closed form
        return {cell: float(w) for cell, w in zip(cells, coef)}

    if method == "shapley":
        n = len(cells)
        P = max(1, min(permutations, max_evals // max(n, 1)))
        phi = np.zeros(n)
        for _ in range(P):
            order = list(range(n))
            rng.shuffle(order)
            removed, dfs = {}, []
            for idx in order:
                removed[cells[idx]] = ""
                dfs.append(_with(df, dict(removed)))
            vals = np.concatenate([[base], scorer.score(dfs, sentence, target)])
            for pos, idx in enumerate(order):
                phi[idx] += vals[pos] - vals[pos + 1]      # drop caused by removing this cell
        return {cell: float(v / P) for cell, v in zip(cells, phi)}

    raise ValueError(f"unknown method {method!r}")
