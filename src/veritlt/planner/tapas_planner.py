"""M1 content planner: which table cells should the next statement use?

Input : table + caption + logic type (the type is given, or sampled from the type head later).
Output: a probability for every cell.

Model: TAPAS cell selection (TapasForQuestionAnswering without aggregation). The "question"
is "<logic type> . <caption>", the answer cells are the gold CS cells (execution-traced,
CONTLOG or union). TAPAS was pre-trained to pick answer cells, so this is the natural fit.
Encoder initialised from google/tapas-large-finetuned-tabfact (already downloaded for the XAI test).

The sentence is NOT an input: at generation time it does not exist yet.
"""
from __future__ import annotations

import os
import warnings

import pandas as pd
import torch
from transformers import TapasConfig, TapasForQuestionAnswering, TapasTokenizer

from veritlt.xai.tapas_attribution import _resolve_local, _unique_header

warnings.filterwarnings("ignore", category=FutureWarning)   # pandas warning inside TapasTokenizer

TYPE_TEXT = {  # short natural-language hint per logic type, prepended to the caption
    "count": "count rows that satisfy a condition",
    "unique": "the only row that satisfies a condition",
    "comparative": "compare two rows",
    "superlative": "the highest or lowest value in a column",
    "ordinal": "the n-th highest or lowest value",
    "aggregation": "sum or average of a column",
    "majority": "most or all rows satisfy a condition",
}


def make_query(caption: str, logic_type: str | None, use_type: bool = True) -> str:
    if use_type and logic_type:
        return f"{logic_type} : {TYPE_TEXT.get(logic_type, '')} . {caption}"
    return caption


def load_planner(model_name: str, tiny: bool = False):
    """Tokenizer + TapasForQuestionAnswering set up for free multi-column cell selection."""
    if tiny:   # random mini model for CPU tests; vocab from the downloaded model or a test file
        vocab = model_name
        tok = TapasTokenizer(vocab_file=vocab)
        cfg = TapasConfig(vocab_size=len(tok.vocab), hidden_size=32, num_hidden_layers=2,
                          num_attention_heads=2, intermediate_size=64)
    else:
        local = _resolve_local(model_name)
        tok = TapasTokenizer.from_pretrained(local, vocab_file=os.path.join(local, "vocab.txt"))
        cfg = TapasConfig.from_pretrained(local)
    # cell selection only: no aggregation head, cells may come from several columns
    cfg.num_aggregation_labels = 0
    cfg.use_answer_as_supervision = False
    cfg.select_one_column = False
    cfg.allow_empty_column_selection = False
    cfg.disable_per_token_loss = False
    cfg.positive_label_weight = getattr(cfg, "positive_label_weight", 10.0) or 10.0
    if tiny:
        model = TapasForQuestionAnswering(cfg)
    else:
        has_st = any(f.endswith(".safetensors") for f in os.listdir(local))
        model = TapasForQuestionAnswering.from_pretrained(local, config=cfg, use_safetensors=has_st)
        # The cell-selection head is new (not in the TabFact checkpoint). from_pretrained leaves
        # these raw nn.Parameters as uninitialised memory (_init_weights skips them) -> NaN logits.
        with torch.no_grad():
            for name in ("output_weights", "column_output_weights"):
                getattr(model, name).normal_(0.0, cfg.initializer_range)
            for name in ("output_bias", "column_output_bias"):
                getattr(model, name).zero_()
    return tok, model


def encode(tok, header, rows, query, cells=None, max_length=512):
    """Tokenize one example. cells: gold (row, col) pairs -> token-level labels."""
    df = pd.DataFrame(rows, columns=_unique_header(header)).astype(str).astype(object)  # object dtype: TAPAS writes Cell objects into it (pandas 3)
    enc = tok(table=df, queries=[query], truncation="drop_rows_to_fit", padding="max_length",
              max_length=max_length, return_tensors="pt")
    out = {k: enc[k][0] for k in ("input_ids", "attention_mask", "token_type_ids")}
    if cells is not None:
        # Labels built from TAPAS's own row/column ids, not with answer_coordinates: the
        # tokenizer raises "Couldn't find all answers" when a gold cell has no tokens left
        # (its row was dropped to fit max_length). Such cells are simply unlabelled here.
        gold = {(r, c) for r, c in cells}
        col = out["token_type_ids"][:, 1].tolist()
        row = out["token_type_ids"][:, 2].tolist()
        out["labels"] = torch.tensor([int(c > 0 and r > 0 and (r - 1, c - 1) in gold)
                                      for c, r in zip(col, row)], dtype=torch.long)
    return out


def cell_scores(logits, token_type_ids, attention_mask) -> dict:
    """Mean token logit per cell -> {(row, col): score}, for one example (1-D tensors)."""
    col = token_type_ids[:, 1].tolist()
    row = token_type_ids[:, 2].tolist()
    lg = logits.float().tolist()
    m = attention_mask.tolist()
    acc: dict = {}
    for t in range(len(lg)):
        if m[t] and col[t] > 0 and row[t] > 0:
            s, n = acc.get((row[t] - 1, col[t] - 1), (0.0, 0))
            acc[(row[t] - 1, col[t] - 1)] = (s + lg[t], n + 1)
    return {k: s / n for k, (s, n) in acc.items()}


def token_logits(model, input_ids, attention_mask, token_type_ids, amp_dtype=None):
    """Cell-selection logit per token. Encoder under autocast, head in fp32.

    The head must be fp32: bf16 keeps ~3 significant digits, so near a logit of -6 it can only
    step by 0.03 and most cells tie, which wrecks the ranking (seen in the first M1 run).
    Doing the head ourselves also avoids transformers' single-column path when labels=None.
    """
    ctx = torch.autocast("cuda", dtype=amp_dtype) if amp_dtype else torch.autocast("cpu", enabled=False)
    with ctx:
        h = model.tapas(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids).last_hidden_state
    h = h.float()
    return (h @ model.output_weights.float() + model.output_bias.float()) / model.config.temperature


def selection_loss(logits, labels, attention_mask, pos_weight):
    """Weighted per-token binary cross-entropy, averaged over real tokens (same as TAPAS)."""
    labels = labels.float()
    w = torch.where(labels > 0, torch.full_like(labels, pos_weight), torch.ones_like(labels))
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none") * w
    m = attention_mask.float()
    return ((bce * m).sum(1) / m.sum(1).clamp(min=1)).mean()


@torch.no_grad()
def predict(model, batch, device, amp_dtype=None):
    """Return a list of {cell: score} for a collated batch."""
    logits = token_logits(model, batch["input_ids"].to(device), batch["attention_mask"].to(device),
                          batch["token_type_ids"].to(device), amp_dtype).cpu()
    return [cell_scores(logits[i], batch["token_type_ids"][i], batch["attention_mask"][i])
            for i in range(logits.shape[0])]
