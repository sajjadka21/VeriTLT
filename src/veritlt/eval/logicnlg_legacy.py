"""SP-Acc and NLI-Acc: the two original LogicNLG (Chen et al., ACL 2020) fidelity metrics.

Needed to compare with systems that report only these (LoFT, R2D2, HistAlign, RKT, RKF). The ORIGINAL code in
external/LogicNLG is run as is; only what newer libraries broke is patched at import time, never the logic:
  * pandas 2 removed positional `sep` in read_csv          -> a read_csv wrapper for NLI.py
  * transformers removed AdamW, allennlp is not installed  -> stubs (training-only / one tiny helper)
  * transformers' BertModel returns an output object       -> pooled output taken by name in the ranker
Known quirks of the original code are KEPT, because the published numbers were produced with them:
  * SP-Acc: ParseNLIDataset.convert returns (ids, masks, types) but compute_score unpacks (ids, types, masks):
    the ranker receives the attention mask as token types and vice versa.
  * SP-Acc: more than 8 candidate programs -> correct if any of the top-3 ranked programs is True.
  * NLI-Acc: the i-th sentence of a table is linked to the COLUMNS of the i-th reference of that table
    (--verify_linking data/test_lm.json); tables are cut to their first 40 rows. A system that talks about other
    columns than the references is therefore judged on the wrong columns. nli_acc(self_links=link_outputs(...))
    is the same model with each sentence linked to its own columns by the authors' own linker (Parser.preprocess);
    reported next to the official number, never instead of it.

Models (2020, from the authors' S3 bucket, see scripts/setup_legacy_metrics.sh):
  NLI_models/model_ep4.pt   GNN over bert-base-multilingual-uncased
  parser_models/model.pt    BERT ranker over bert-base-uncased
SP-Acc runs in two steps: parse (CPU search for candidate programs, cached per sentence) then rank (GPU).
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import types
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LNLG = ROOT / "external/LogicNLG"


@contextlib.contextmanager
def _in_logicnlg():
    """The original code opens data/... and tmp/... relative to its own folder and imports by bare name."""
    old = os.getcwd()
    os.chdir(LNLG)
    sys.path.insert(0, str(LNLG))
    try:
        yield
    finally:
        os.chdir(old)
        if sys.path and sys.path[0] == str(LNLG):
            sys.path.pop(0)


def _install_shims():
    import torch
    import transformers
    try:                                                       # NLI.py imports it (training only); removed
        from transformers import AdamW  # noqa: F401            # from transformers 4.x -> provide torch's
    except ImportError:
        setattr(sys.modules["transformers"], "AdamW", torch.optim.AdamW)
    if "allennlp.nn.util" not in sys.modules:                  # NLI_models.py uses one helper
        def replace_masked_values(tensor, mask, replace_with):
            return tensor.masked_fill(~mask.bool(), replace_with)
        util = types.ModuleType("allennlp.nn.util")
        util.replace_masked_values = replace_masked_values
        nn_mod = types.ModuleType("allennlp.nn")
        nn_mod.util = util
        top = types.ModuleType("allennlp")
        top.nn = nn_mod
        sys.modules.update({"allennlp": top, "allennlp.nn": nn_mod, "allennlp.nn.util": util})
    if "tensorboardX" not in sys.modules:                      # NLI.py imports SummaryWriter (training only)
        tb = types.ModuleType("tensorboardX")
        tb.SummaryWriter = object
        sys.modules["tensorboardX"] = tb


class _PandasCompat:
    """pandas proxy whose read_csv accepts the positional separator the 2020 code passes."""
    def __init__(self):
        import pandas
        self._pd = pandas

    def read_csv(self, path, sep=",", *args, **kw):
        kw.setdefault("sep", sep)
        return self._pd.read_csv(path, *args, **kw)

    def __getattr__(self, name):
        return getattr(self._pd, name)


# ------------------------------------------------------------------ SP-Acc, step 1: candidate programs
_PARSER = None


def _parse_one(item):
    # the original parser asserts on an empty / unparsable sentence (merge_strings: [] and ['']): no program -> the
    # sentence scores 0 in SP-Acc, as a sentence without programs does in the original code
    try:
        return _PARSER.distribute_parse(item)
    except Exception:
        return item[1], [], _PARSER.title_mapping.get(item[0], "")


def _init_worker(csv_dir):
    global _PARSER
    os.chdir(LNLG)
    sys.path.insert(0, str(LNLG))
    from parser import Parser                                 # the original LogicNLG parser
    _PARSER = Parser(str(csv_dir))


def _link_one(item):
    try:
        return _PARSER.preprocess(item)[0]
    except Exception:                                         # empty sentence: no linked column
        return []


def link_outputs(hyp_path, csv_dir, workers: int | None = None) -> dict:
    """Columns of every generated sentence by the authors' own entity linker (Parser.preprocess, the procedure in
    LINKING.md that produced the column links of test_lm.json): {table: [[col idx, ...], ...]} in file order."""
    hyp_path, csv_dir = Path(hyp_path).resolve(), Path(csv_dir).resolve()
    hyps = json.load(open(hyp_path))
    items = [(t, s) for t, sents in hyps.items() for s in sents]
    from tqdm import tqdm
    with Pool(workers or os.cpu_count(), initializer=_init_worker, initargs=(str(csv_dir),)) as pool:
        cols = list(tqdm(pool.imap(_link_one, items, chunksize=8), total=len(items), desc="link"))
    out, i = {}, 0
    for t, sents in hyps.items():
        out[t] = cols[i:i + len(sents)]
        i += len(sents)
    return out


def parse_outputs(hyp_path, out_path, csv_dir, workers: int | None = None):
    """Candidate programs for every generated sentence (original parser, multiprocessing, cached per sentence in
    external/LogicNLG/tmp/results). Writes [[sentence, [programs], title], ...] in file order."""
    hyp_path, out_path, csv_dir = Path(hyp_path).resolve(), Path(out_path).resolve(), Path(csv_dir).resolve()
    hyps = json.load(open(hyp_path))
    items = [(t, s) for t, sents in hyps.items() for s in sents]
    (LNLG / "tmp/results").mkdir(parents=True, exist_ok=True)
    from tqdm import tqdm
    with Pool(workers or os.cpu_count(), initializer=_init_worker, initargs=(str(csv_dir),)) as pool:
        res = list(tqdm(pool.imap(_parse_one, items, chunksize=4), total=len(items), desc="parse"))
    json.dump(res, open(out_path, "w"))
    return res


# ------------------------------------------------------------------ SP-Acc, step 2: rank and score
def sp_acc(programs_path, ranker_ckpt, bert="bert-base-uncased", device=None, per_sentence_out=None) -> float:
    """parse_programs.py --compute_score, faithfully (incl. the swapped mask / type inputs and the top-3 rule)."""
    import torch
    from transformers import BertConfig, BertModel, BertTokenizer
    _install_shims()
    # the original code runs with cwd = external/LogicNLG: every path the caller gives must be absolute
    programs_path, ranker_ckpt = Path(programs_path).resolve(), Path(ranker_ckpt).resolve()
    per_sentence_out = Path(per_sentence_out).resolve() if per_sentence_out else None
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with _in_logicnlg():
        from APIs import all_funcs
        from parser import split_prog                          # parse_programs.py itself imports names that
                                                               # transformers 4.x removed: its two input
        class ParseNLIDataset:                                 # functions are copied here VERBATIM
            @classmethod
            def convert(cls, sent, prog, title, tokenizer, max_len):
                title = '[CLS] title : {} [SEP]'.format(title)
                title_ids = tokenizer.encode(title, add_special_tokens=False)
                types = [1] * len(title_ids)
                sent = '{} [SEP]'.format(sent)
                sent_ids = tokenizer.encode(sent, add_special_tokens=False)
                types += [0] * len(sent_ids)
                prog = '{} [SEP]'.format(prog)
                prog_ids = tokenizer.encode(prog, add_special_tokens=False)
                types += [1] * len(prog_ids)
                token_ids = title_ids + sent_ids + prog_ids
                if len(types) > max_len:
                    token_ids = token_ids[:max_len]
                    masks = [1] * max_len
                    types = types[:max_len]
                else:
                    token_ids = token_ids + [tokenizer.pad_token_id] * (max_len - len(types))
                    masks = [1] * len(types) + [0] * (max_len - len(types))
                    types = types + [0] * (max_len - len(types))
                return token_ids, masks, types

        def convert_program(program):
            arrays, _ = split_prog(program, True)
            for i in range(len(arrays) - 1):
                if arrays[i + 1] == '{':
                    arrays[i] = '[{}]'.format(arrays[i])
            return " ".join(arrays)

        tok = BertTokenizer.from_pretrained(bert, do_lower_case=True)
        tok.add_tokens(["[{}]".format(f) for f in all_funcs])
        tok.add_tokens(["all_rows"])

        class Ranker(torch.nn.Module):                         # Model.BERTRanker, pooled output by name
            def __init__(self):
                super().__init__()
                self.base = BertModel.from_pretrained(bert, config=BertConfig.from_pretrained(bert),
                                                      attn_implementation="eager")
                self.proj = torch.nn.Linear(768, 2)

            def prob(self, ids, types_, masks):
                pooled = self.base(input_ids=ids, token_type_ids=types_, attention_mask=masks).pooler_output
                return torch.softmax(self.proj(pooled), -1)[:, 1]

        model = Ranker()
        model.base.resize_token_embeddings(len(tok))
        state = torch.load(ranker_ckpt, map_location="cpu", weights_only=True)   # tensors only: no pickled code
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing + unexpected if not k.endswith("position_ids")]
        assert not bad, f"ranker checkpoint does not fit: {bad[:5]}"
        model.to(device).eval()

        results = json.load(open(programs_path))
        succ, preds = 0, []
        with torch.no_grad():
            for sent, programs, title in results:
                labels, ids, typ, msk = [], [], [], []
                if programs:
                    for prog in programs[:36]:
                        token_id, type_, mask = ParseNLIDataset.convert(sent, convert_program(prog), title, tok, 120)
                        ids.append(token_id); typ.append(type_); msk.append(mask)   # noqa: E702 (original order)
                        labels.append(1 if "=True" in prog else 0)
                    probs = model.prob(torch.LongTensor(ids).to(device), torch.LongTensor(typ).to(device),
                                       torch.LongTensor(msk).to(device))
                    if len(labels) > 8:
                        pred = int(sum(labels[i] for i in probs.topk(3)[1].tolist()) > 0)
                    else:
                        pred = labels[torch.argmax(probs, 0).item()]
                else:
                    pred = 0
                succ += pred
                preds.append(pred)
    if per_sentence_out:
        json.dump(preds, open(per_sentence_out, "w"))
    return succ / max(len(results), 1)


# ------------------------------------------------------------------ NLI-Acc
def nli_acc(hyp_path, linking_path, csv_dir, nli_ckpt, bert="bert-base-multilingual-uncased", device=None,
            per_sentence_out=None, self_links: dict | None = None) -> float:
    """NLI.py --do_verify --encoding gnn --load_from NLI_models/model_ep4.pt, running the original forward_pass."""
    import torch
    _install_shims()
    hyp_path, linking_path, csv_dir, nli_ckpt = (Path(x).resolve() for x in (hyp_path, linking_path, csv_dir, nli_ckpt))
    per_sentence_out = Path(per_sentence_out).resolve() if per_sentence_out else None
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with _in_logicnlg():
        try:
            import NLI                                         # original module; its __main__ block does not run
        except ImportError as err:                             # 11-01 server: AdamW shim not visible on the first
            import transformers                                # import in a fresh process -> re-shim and retry
            print(f"NLI import retry ({err}); transformers {transformers.__version__}", flush=True)
            _install_shims()
            import NLI
        from transformers import BertConfig, BertTokenizer
        NLI.pandas = _PandasCompat()
        NLI.args = types.SimpleNamespace(dim=768, head=4, layers=3, encoding="gnn", attention="cross",
                                         max_length=512, max_batch_size=12, model=bert, csv_path=str(csv_dir))
        NLI.tokenizer = BertTokenizer.from_pretrained(bert)
        NLI.device = torch.device(device)
        config = BertConfig.from_pretrained(bert)
        nli_models = sys.modules["NLI_models"]
        base_cls = nli_models.BertModel

        class _EagerBert:                                      # the GNN passes a 3-D attention mask: eager only
            @staticmethod
            def from_pretrained(name, **kw):
                kw.pop("from_tf", None)
                kw.pop("cache_dir", None)
                return base_cls.from_pretrained(name, attn_implementation="eager", **kw)

        nli_models.BertModel = _EagerBert
        try:
            model = NLI.GNN(768, 4, bert, config, 2, layers=3, attention="cross")
        finally:
            nli_models.BertModel = base_cls
        state = torch.load(nli_ckpt, map_location="cpu", weights_only=True)      # tensors only: no pickled code
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing + unexpected if not k.endswith("position_ids")]
        assert not bad, f"NLI checkpoint does not fit: {bad[:5]}"
        model.to(device).eval()

        examples = json.load(open(hyp_path))
        linking = json.load(open(linking_path))
        succ = total = 0
        per = {}
        from tqdm import tqdm
        with torch.no_grad():
            for f in tqdm(list(examples), desc="NLI"):
                title = linking[f][0][2]
                sents, cols = [], []
                if self_links is not None:          # each sentence with ITS OWN columns (see module docstring)
                    sents, cols = list(examples[f]), [c for c in self_links[f]]
                for inst, link in ([] if self_links is not None else zip(examples[f], linking[f])):
                    sents.append(inst)
                    cols.append(link[1])
                if not sents:                       # a table the system wrote nothing for: nothing to score
                    per[f] = []
                    continue
                logits, _ = NLI.forward_pass(f, [sents, cols, [-1] * len(sents), title], model, "test")
                p = torch.argmax(logits, -1)
                succ += int(p.sum().item())
                total += p.shape[0]
                per[f] = p.tolist()
    if per_sentence_out:
        json.dump(per, open(per_sentence_out, "w"))
    return succ / max(total, 1)


# ------------------------------------------------------------------ NLI-Acc as LogToP computes it on CONTLOG
class _ContlogPandas(_PandasCompat):
    """read_csv('<dir>/contlog::<index>') -> the CONTLOG example's own table (table_cont / table_header, strings),
    as LogToP's forward_pass_contlog builds it; any other path -> pandas."""
    def __init__(self, contlog):
        super().__init__()
        self.contlog = contlog

    def read_csv(self, path, sep=",", *args, **kw):
        name = str(path).rsplit("/", 1)[-1]
        if name.startswith("contlog::"):
            f = self.contlog[int(name.split("::")[1])]
            return self._pd.DataFrame(f["table_cont"], columns=f["table_header"])
        return super().read_csv(path, sep, *args, **kw)


def nli_acc_contlog(sents: list, contlog: list, nli_ckpt, bert="bert-base-multilingual-uncased", device=None,
                    per_sentence_out=None) -> float:
    """LogToP's NLI-Acc on CONTLOG (external/LogToP/_code/code/evaluation/Metric/NLI-acc/evaluate.py, --contlog):
    the original LogicNLG NLI model, one statement per example, the example's table (first 40 rows), ALL its
    columns (forward_pass_contlog overrides the annotated columns with all of them) and title = topic.
    `sents[i]` is the statement for contlog[i]."""
    import torch
    _install_shims()
    nli_ckpt = Path(nli_ckpt).resolve()
    per_sentence_out = Path(per_sentence_out).resolve() if per_sentence_out else None
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    assert len(sents) == len(contlog)
    with _in_logicnlg():
        try:
            import NLI
        except ImportError:
            _install_shims()
            import NLI
        from transformers import BertConfig, BertTokenizer
        NLI.pandas = _ContlogPandas(contlog)
        NLI.args = types.SimpleNamespace(dim=768, head=4, layers=3, encoding="gnn", attention="cross",
                                         max_length=512, max_batch_size=12, model=bert, csv_path="contlog_tables")
        NLI.tokenizer = BertTokenizer.from_pretrained(bert)
        NLI.device = torch.device(device)
        config = BertConfig.from_pretrained(bert)
        nli_models = sys.modules["NLI_models"]
        base_cls = nli_models.BertModel

        class _EagerBert:
            @staticmethod
            def from_pretrained(name, **kw):
                kw.pop("from_tf", None)
                kw.pop("cache_dir", None)
                return base_cls.from_pretrained(name, attn_implementation="eager", **kw)

        nli_models.BertModel = _EagerBert
        try:
            model = NLI.GNN(768, 4, bert, config, 2, layers=3, attention="cross")
        finally:
            nli_models.BertModel = base_cls
        state = torch.load(nli_ckpt, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing + unexpected if not k.endswith("position_ids")]
        assert not bad, f"NLI checkpoint does not fit: {bad[:5]}"
        model.to(device).eval()
        succ = total = 0
        per = []
        from tqdm import tqdm
        with torch.no_grad():
            for i, (stat, f) in enumerate(tqdm(list(zip(sents, contlog)), desc="NLI contlog")):
                ncol = len(f["table_header"])
                logits, _ = NLI.forward_pass(f"contlog::{i}", [[stat], [list(range(ncol))], [-1], f["topic"]],
                                             model, "test")
                p = int(torch.argmax(logits, -1).sum().item())
                succ += p
                total += 1
                per.append(p)
    if per_sentence_out:
        json.dump(per, open(per_sentence_out, "w"))
    return succ / max(total, 1)
