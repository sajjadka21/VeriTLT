"""Metrics for content selection: how well a cell ranking recovers the gold CS cells.

A predictor scores every table cell; we compare its ranking with the gold set.

  precision@k / recall@k with k = |gold|  (R-precision: one number, size-independent)
  average precision (AP)                  (whole ranking)
  column hit                              (is the top-1 column a gold column?)
"""
from __future__ import annotations

from collections.abc import Mapping


def rank_cells(scores: Mapping[tuple[int, int], float]) -> list[tuple[int, int]]:
    # ties broken by position so results are deterministic
    return [c for c, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def r_precision(ranking: list, gold: set) -> float:
    if not gold:
        return 0.0
    k = len(gold)
    return len(set(ranking[:k]) & gold) / k


def average_precision(ranking: list, gold: set) -> float:
    if not gold:
        return 0.0
    hits, total = 0, 0.0
    for i, c in enumerate(ranking, 1):
        if c in gold:
            hits += 1
            total += hits / i
    return total / len(gold)


def top_column_hit(ranking: list, gold: set) -> float:
    if not ranking or not gold:
        return 0.0
    return float(ranking[0][1] in {c for _, c in gold})


def evaluate_ranking(scores: Mapping[tuple[int, int], float], gold: set) -> dict[str, float]:
    ranking = rank_cells(scores)
    return {
        "r_precision": r_precision(ranking, gold),
        "ap": average_precision(ranking, gold),
        "top_col_hit": top_column_hit(ranking, gold),
    }
