"""Encoder-decoder backbones (BART-large, T5-large: the backbones of PLoG and the LogicNLG baselines) for the three
VeriTlT modules, so the system can be compared at equal model size.

The modules keep their prompts (tasks.py renders a plain-text prompt when the tokenizer has no chat template):
the prompt is the ENCODER input and the target the DECODER output. Each module is a fully fine-tuned model in its
own directory (scripts/train_seq2seq.py); at inference the three are held together by Seq2SeqBundle, which offers
the `set_adapter(name)` / `generate(...)` interface of the QLoRA model, so auto_cs / run_pipeline run unchanged.

T5's SentencePiece vocabulary has no '{', '}', '<', ... (they become <unk>): those characters are added as tokens.
T5 also drops spaces around added tokens when decoding, so LF outputs are re-spaced (canonical_lf_spacing).
"""
from __future__ import annotations

import re

MARKER_CHARS = "{}<>~^\\`|"


def is_seq2seq(name: str) -> bool:
    n = str(name).lower()
    return "bart" in n or "t5" in n


def load_tokenizer(name: str, texts=None):
    """Tokenizer of `name`; for T5, characters of `texts` (or MARKER_CHARS) that map to <unk> become new tokens.
    Returns (tok, added)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    added = []
    if tok.unk_token_id is not None and "t5" in str(name).lower():
        chars = set(MARKER_CHARS)
        if texts is not None:
            for t in texts:
                chars.update(t)
        for ch in sorted(chars):
            if ch.isspace():
                continue
            ids = tok(ch, add_special_tokens=False)["input_ids"]
            if tok.unk_token_id in ids:
                added.append(ch)
        if added:
            tok.add_tokens(added)
    return tok, added


def canonical_lf_spacing(text: str) -> str:
    """'eq{count{all_rows};?}' -> 'eq { count { all_rows } ; ? }' (only for texts that look like an LF)."""
    if "{" not in text:
        return text.strip()
    t = re.sub(r"\s*([{};])\s*", r" \1 ", text)
    return re.sub(r"\s+", " ", t).strip()


def fix_generation_config(model):
    """BART checkpoints ship summarization defaults (no_repeat_ngram_size=3, min_length, length_penalty 2) that
    would forbid the repeated '} ;' of an LF: reset to plain beam search."""
    gc = model.generation_config
    gc.no_repeat_ngram_size = 0
    gc.min_length = 0
    gc.length_penalty = 1.0
    # early_stopping is passed with beam search at call time; in the saved config it must be False, or
    # save_pretrained refuses a T5 config (num_beams 1) -- the 11-08 T5 run crashed saving its first epoch
    gc.early_stopping = False
    # beam search + length normalisation can prefer the EMPTY hypothesis "<s></s>" (11-08: 445 of 4047 BART
    # statements were empty; greedy dev decoding never was): at least 3 new tokens before </s>
    gc.min_new_tokens = 3
    if hasattr(gc, "forced_eos_token_id"):
        gc.forced_eos_token_id = None
    return model


def generate(model, bos_fix: bool = True, **kw):
    """model.generate with the BART <s>-loop fix (11-08, scripts/s2s_debug.py / s2s_debug2.py).

    Fine-tuned BART-large decodes [</s>, <s>] and then predicts <s> AGAIN (p = 0.76-0.95 on the claims that came
    out empty, 0.31-0.56 even on good ones) and loops on it: 445 of 4047 test statements were empty. <s> occurs
    exactly once, at the start, in every training target, so the decoder is given the prefix [decoder_start, <s>]
    and <s> is banned afterwards (bad_words_ids); otherwise decoding is unchanged. Models without a forced <s>
    (T5) are untouched."""
    gc = model.generation_config
    bos = getattr(gc, "forced_bos_token_id", None)
    if bos_fix and bos is not None and "decoder_input_ids" not in kw:
        n = kw["input_ids"].shape[0]
        import torch
        kw["decoder_input_ids"] = torch.tensor([[gc.decoder_start_token_id, bos]] * n,
                                               device=kw["input_ids"].device)
        kw["bad_words_ids"] = [[bos]]
        kw["forced_bos_token_id"] = None
    return model.generate(**kw)


class Seq2SeqBundle:
    """Several fine-tuned encoder-decoder models behind one `set_adapter` / `generate` interface."""

    is_seq2seq = True

    def __init__(self, models: dict):
        self.models = models
        self.active = next(iter(models))
        self.bos_fix = True

    def set_adapter(self, name: str):
        self.active = name

    def generate(self, **kw):
        return generate(self.models[self.active], bos_fix=self.bos_fix, **kw)

    def eval(self):
        for m in self.models.values():
            m.eval()
        return self


def load_bundle(adapters: dict, dtype="bfloat16"):
    """(tokenizer, Seq2SeqBundle) from {name: fine-tuned model dir}; the tokenizer is the first dir's."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    names = list(adapters)
    tok = AutoTokenizer.from_pretrained(adapters[names[0]])
    tok.padding_side = "right"
    models = {}
    for n in names:
        m = AutoModelForSeq2SeqLM.from_pretrained(adapters[n], dtype=getattr(torch, dtype)).to("cuda")
        models[n] = fix_generation_config(m).eval()
    return tok, Seq2SeqBundle(models)
