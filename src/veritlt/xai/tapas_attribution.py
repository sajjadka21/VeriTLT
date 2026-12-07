"""Cell-level attributions from a TAPAS table fact-verification model.

Given a table and a TRUE statement, we ask: which cells made the model say "entailed"?
Token attributions are summed per cell using TAPAS's own row/column ids, so no string
alignment is needed.

Methods (implemented directly in torch, no captum dependency):
  ig            Integrated Gradients on the word embeddings, [PAD] baseline
  grad_x_input  gradient x input on the word embeddings (one backward pass)

Default model: google/tapas-large-finetuned-tabfact (about 340M parameters).
Memory: fits on an 8 GB GPU with internal_batch_size <= 8 (fp16 autocast on by default).
Works with transformers 4.40+ and 5.x.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from transformers import TapasForSequenceClassification, TapasTokenizer

ENTAILED = 1  # TabFact label id for "entailed"

_MODEL_FILES = ["config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json",
                "*.safetensors", "pytorch_model.bin"]


def _resolve_local(model_name: str) -> str:
    """Return a local folder holding the model files, downloading them if needed.

    Accepts a local path or a Hub id. Files are fetched explicitly (not lazily by
    from_pretrained) so a broken connection gives a clear error instead of a missing
    vocab path. Respects HTTPS_PROXY and HF_ENDPOINT.
    """
    if os.path.isdir(model_name):
        return model_name
    # offline copy made by scripts/download_models.py --local (used on the server)
    local = Path(__file__).resolve().parents[3] / "models" / model_name.replace("/", "__")
    if (local / "vocab.txt").is_file():
        return str(local)
    from huggingface_hub import snapshot_download
    print(f"Fetching {model_name} (1.4 GB the first time, cached afterwards) ...")
    path = snapshot_download(repo_id=model_name, allow_patterns=_MODEL_FILES)
    have_weights = any(f.endswith((".safetensors", ".bin")) for f in os.listdir(path))
    if not have_weights:
        raise FileNotFoundError(f"no model weights downloaded into {path}; check the connection and retry")
    return path


def _unique_header(header: list[str]) -> list[str]:
    seen, out = {}, []
    for h in header:
        h = h if h.strip() else "column"
        if h in seen:
            seen[h] += 1
            out.append(f"{h} ({seen[h]})")
        else:
            seen[h] = 0
            out.append(h)
    return out


@dataclass
class CellAttribution:
    scores: dict            # (row, col) -> score; only cells TAPAS kept after truncation
    p_entailed: float       # model's probability that the statement is entailed
    n_rows_kept: int        # rows left after truncation to max_length


class TapasCellAttributor:
    def __init__(self, model_name: str = "google/tapas-large-finetuned-tabfact",
                 device: str | None = None, max_length: int = 512, fp16: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # fp16 autocast: weights stay fp32, activations fp16 -> about 2x faster, half the memory
        self.fp16 = fp16 and self.device.startswith("cuda")
        local = _resolve_local(model_name)
        vocab = os.path.join(local, "vocab.txt")
        if not os.path.isfile(vocab):
            raise FileNotFoundError(f"vocab.txt missing in {local}; delete that folder and download again")
        self.tokenizer = TapasTokenizer.from_pretrained(local, vocab_file=vocab)
        has_st = any(f.endswith(".safetensors") for f in os.listdir(local))
        # use_safetensors=False when only a .bin exists stops transformers from starting a
        # background download of a converted model.safetensors (it crashed on Windows).
        self.model = TapasForSequenceClassification.from_pretrained(
            local, use_safetensors=has_st).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.max_length = max_length
        self.word_emb = self.model.get_input_embeddings()

    # ------------------------------------------------------------------ helpers
    def _encode(self, header, rows, sentence):
        df = pd.DataFrame(rows, columns=_unique_header(header)).astype(str).astype(object)  # object dtype: TAPAS writes Cell objects into it (pandas 3)
        enc = self.tokenizer(table=df, queries=[sentence], truncation="drop_rows_to_fit",
                             max_length=self.max_length, return_tensors="pt")
        return {k: v.to(self.device) for k, v in enc.items()}

    def _amp(self):
        if self.fp16:
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _logits_from_embeds(self, embeds, mask, ttype):
        with self._amp():
            out = self.model(inputs_embeds=embeds, attention_mask=mask, token_type_ids=ttype).logits
        return out.float()

    def _logits_from_ids(self, ids, mask, ttype):
        with self._amp():
            out = self.model(input_ids=ids, attention_mask=mask, token_type_ids=ttype).logits
        return out.float()

    def _baseline_ids(self, input_ids):
        """Reference input: every token replaced by [PAD] except [CLS] and [SEP]."""
        tok = self.tokenizer
        base = torch.full_like(input_ids, tok.pad_token_id)
        keep = (input_ids == tok.cls_token_id) | (input_ids == tok.sep_token_id)
        base[keep] = input_ids[keep]
        return base

    @torch.no_grad()
    def p_entailed(self, header, rows, sentence) -> float:
        enc = self._encode(header, rows, sentence)
        logits = self.model(**enc).logits
        return torch.softmax(logits, -1)[0, ENTAILED].item()

    # ------------------------------------------------------------------ attribution
    @staticmethod
    def _target(logits, target):
        """Scalar per batch item that the attribution explains."""
        if target == "entailed":
            return logits[:, ENTAILED]
        if target == "margin":                       # entailed minus refuted logit
            return logits[:, ENTAILED] - logits[:, 1 - ENTAILED]
        raise ValueError(f"unknown target {target!r}")

    def _integrated_gradients(self, ids, mask, ttype, n_steps, batch, target):
        x = self.word_emb(ids).detach()                      # (1, L, d)
        x0 = self.word_emb(self._baseline_ids(ids)).detach()
        diff = x - x0
        # Riemann midpoint rule over alpha in (0, 1)
        alphas = (torch.arange(n_steps, device=self.device, dtype=x.dtype) + 0.5) / n_steps
        total = torch.zeros_like(x)
        for i in range(0, n_steps, batch):
            a = alphas[i:i + batch].view(-1, 1, 1)
            emb = (x0 + a * diff).requires_grad_(True)       # (b, L, d)
            k = emb.shape[0]
            logits = self._logits_from_embeds(emb, mask.expand(k, -1), ttype.expand(k, -1, -1))
            grad, = torch.autograd.grad(self._target(logits, target).sum(), emb)
            total += grad.sum(0, keepdim=True)
        return diff * total / n_steps                        # (1, L, d)

    def _grad_x_input(self, ids, mask, ttype, target):
        emb = self.word_emb(ids).detach().requires_grad_(True)
        logits = self._logits_from_embeds(emb, mask, ttype)
        grad, = torch.autograd.grad(self._target(logits, target)[0], emb)
        return grad * emb

    @torch.no_grad()
    def _occlusion(self, ids, mask, ttype, cell_tokens, batch, target):
        """Score of a cell = drop in the target when the cell's tokens are masked out.

        The cell's word pieces become [MASK] and its rank / numeric-relation features
        (token types 4-6) are zeroed, so the model cannot read the value another way.
        """
        base = self._target(self._logits_from_ids(ids, mask, ttype), target)[0].item()
        cells = list(cell_tokens)
        scores = {}
        mask_id = self.tokenizer.mask_token_id
        for i in range(0, len(cells), batch):
            chunk = cells[i:i + batch]
            k = len(chunk)
            b_ids, b_tt = ids.repeat(k, 1), ttype.repeat(k, 1, 1)
            for j, cell in enumerate(chunk):
                pos = torch.tensor(cell_tokens[cell], device=self.device)
                b_ids[j, pos] = mask_id
                b_tt[j, pos, 4:] = 0
            out = self._target(self._logits_from_ids(b_ids, mask.expand(k, -1), b_tt), target)
            for j, cell in enumerate(chunk):
                scores[cell] = base - out[j].item()
        return scores

    @torch.no_grad()
    def _attention(self, ids, mask, ttype, rollout: bool):
        """Attention from [CLS] (the classifier's input) to every token.

        attention : last layer, averaged over heads.
        rollout   : Abnar & Zuidema (2020): per layer A' = 0.5 A + 0.5 I (residual), rows renormalised,
                    multiplied through the layers; row 0 = how much [CLS] draws on each input token.
        Returns a (seq_len,) cpu tensor. No target: attention does not depend on the label explained.
        """
        out = self.model.tapas(input_ids=ids, attention_mask=mask, token_type_ids=ttype, output_attentions=True)
        atts = [a[0].float().mean(0) for a in out.attentions]          # each (L, L), heads averaged
        if not rollout:
            return atts[-1][0].cpu()
        L = atts[0].shape[0]
        eye = torch.eye(L, device=atts[0].device)
        joint = eye
        for a in atts:
            a = 0.5 * a + 0.5 * eye
            a = a / a.sum(-1, keepdim=True)
            joint = a @ joint
        return joint[0].cpu()

    def attribute(self, header, rows, sentence, method: str = "ig", n_steps: int = 32,
                  internal_batch_size: int = 8, aggregate: str = "pos_sum",
                  target: str = "entailed") -> CellAttribution:
        enc = self._encode(header, rows, sentence)
        ids, mask, ttype = enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]

        col_ids = ttype[0, :, 1].cpu()   # 1-based column id, 0 = not a table cell
        row_ids = ttype[0, :, 2].cpu()   # 1-based data row id, 0 = header / question
        cell_tokens: dict = {}
        for t in range(ids.shape[1]):
            c, r = int(col_ids[t]), int(row_ids[t])
            if c > 0 and r > 0 and mask[0, t]:
                cell_tokens.setdefault((r - 1, c - 1), []).append(t)
        n_rows_kept = int(row_ids.max()) if row_ids.numel() else 0

        if method == "occlusion":
            scores = self._occlusion(ids, mask, ttype, cell_tokens, internal_batch_size, target)
        elif method in ("attention", "rollout"):
            tok = self._attention(ids, mask, ttype, rollout=method == "rollout")
            agg = (lambda pos: float(tok[pos].mean())) if aggregate == "mean" else (lambda pos: float(tok[pos].sum()))
            scores = {cell: agg(pos) for cell, pos in cell_tokens.items()}
        else:
            if method == "ig":
                attr = self._integrated_gradients(ids, mask, ttype, n_steps, internal_batch_size, target)
            elif method == "grad_x_input":
                attr = self._grad_x_input(ids, mask, ttype, target)
            else:
                raise ValueError(f"unknown method {method!r}")
            tok_scores = attr.sum(-1)[0].detach().float().cpu()        # (seq_len,)
            if aggregate == "pos_sum":
                tok_scores = tok_scores.clamp(min=0)
            elif aggregate == "abs_sum":
                tok_scores = tok_scores.abs()
            elif aggregate != "sum":
                raise ValueError(f"unknown aggregate {aggregate!r}")
            scores = {cell: float(tok_scores[pos].sum()) for cell, pos in cell_tokens.items()}

        with torch.no_grad():
            p = torch.softmax(self._logits_from_ids(ids, mask, ttype), -1)[0, ENTAILED].item()
        return CellAttribution(scores=scores, p_entailed=p, n_rows_kept=n_rows_kept)
