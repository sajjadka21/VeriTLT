"""Cheap, model-free cell scorers. The XAI method must beat these to be worth using."""
from __future__ import annotations

import random
import re

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set[str]:
    return set(_TOKEN.findall(s.lower()))


def random_scores(header: list[str], rows: list[list[str]], seed: int = 0) -> dict:
    rng = random.Random(seed)
    return {(r, c): rng.random() for r in range(len(rows)) for c in range(len(header))}


def string_match_scores(header: list[str], rows: list[list[str]], sentence: str) -> dict:
    """Score cells by lexical overlap with the sentence.

    cell text found in the sentence      -> +1.0 (scaled by the share of its tokens found)
    column header overlaps the sentence  -> +0.5 for every cell of that column
    This is a strong baseline for values written in the sentence (TAB values) and
    a weak one for cells only used inside a computation (e.g. an average).
    """
    sent_tok = _tokens(sentence)
    col_bonus = []
    for h in header:
        ht = _tokens(h)
        col_bonus.append(0.5 if ht and len(ht & sent_tok) / len(ht) >= 0.5 else 0.0)
    scores = {}
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            ct = _tokens(cell)
            match = len(ct & sent_tok) / len(ct) if ct else 0.0
            scores[(r, c)] = match + col_bonus[c]
    return scores
