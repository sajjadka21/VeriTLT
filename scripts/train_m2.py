"""Train one VeriTlT adapter with QLoRA on Logic2Text: config `task:` m2 (default) | m2auto | m3 | backparse | backparse_v
(see src/veritlt/tasks.py: plan->LF, LF->text, text->LF).

    pip install peft bitsandbytes            # once, on the server
    python scripts/train_m2.py --config configs/m2.yaml
    python scripts/train_m2.py --config configs/m2.yaml --tiny     # CPU code check, random mini model

Resumable: every `checkpoint_every` optimizer steps the adapter, optimizer, scheduler and the exact
position in the epoch are saved to <output_dir>/last; rerunning the same command continues from there.

Loss only on the LF tokens. Training data = Logic2Text train examples whose gold value-free LF passes
check() (true, not degenerate). At the end of each epoch: valid loss + greedy decoding on a fixed valid
subset (exact match, executes-true rate); the LoRA adapter is saved per epoch.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from veritlt.data.logic2text import load_split  # noqa: E402
from veritlt.parser.m2 import check, normalize  # noqa: E402
from veritlt.tasks import TASKS, full_for  # noqa: E402
from veritlt.utils.io import load_config, set_seed  # noqa: E402


# ------------------------------------------------------------------ model
def tiny_model_and_tokenizer(work: Path):
    """Random 2-layer Qwen2 + a BPE tokenizer trained on Logic2Text text: exercises the whole pipeline."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    texts = []
    for e in load_split(ROOT / "data/processed/logic2text", "train")[:400]:
        texts += [e.lf_valuefree, e.lf, e.sent, e.caption, " ".join(e.header), " ".join(" ".join(r) for r in e.rows)]
    t = Tokenizer(models.BPE(unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel()
    t.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=2000, special_tokens=["<unk>", "<pad>", "<eos>"],
                                                     initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    from tokenizers import decoders
    t.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                         max_position_embeddings=4096, pad_token_id=tok.pad_token_id,
                                         eos_token_id=tok.eos_token_id))
    return model, tok


def load_model(mc: dict, tiny: bool, work: Path):
    if tiny:
        model, tok = tiny_model_and_tokenizer(work)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(mc["name"])
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16) if mc.get("load_in_4bit", True) else None
        model = AutoModelForCausalLM.from_pretrained(mc["name"], quantization_config=q, torch_dtype=torch.bfloat16,
                                                     device_map="cuda", attn_implementation=mc.get("attn", "sdpa"))
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    from peft import LoraConfig, get_peft_model
    lc = mc["lora"]
    targets = lc["target_modules"] if not tiny else ["q_proj", "k_proj", "v_proj", "o_proj"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=targets, task_type="CAUSAL_LM"))
    return model, tok


# ------------------------------------------------------------------ data
def load_logicnlg(pdir: Path, split: str):
    """LogicNLG tables for the `direct` baseline: one example per table, target = its references one per line,
    logic_type = how many (the official train split, as every published LogicNLG system uses)."""
    from veritlt.data.logic2text import Example
    out = []
    for ln in open(pdir / f"{split}.jsonl"):
        r = json.loads(ln)
        refs = [" ".join(x.split()) for x in r["refs"]]
        out.append(Example(id=r["id"], caption=r["caption"], header=r["header"], rows=r["rows"],
                           logic_type=str(len(refs)), cs_cells=[], lf="", lf_valuefree="", sent="\n".join(refs)))
    return out


def encode(tok, ex, max_prompt: int, task):
    prompt, full = full_for(tok, task, ex, max_prompt)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels, "prompt_ids": p_ids}


def batches(feats, max_tokens, rng, max_bs=8):
    """Token-budget batches: (padded length x batch size) <= max_tokens, so long tables go alone.

    Sorted by length inside chunks of ~400 examples (little padding), then the batches are shuffled.
    The output layer (152k vocabulary) costs ~0.6 MB per token in fp32, so the budget, not the number
    of examples, is what keeps a 24 GB card from running out (a batch of 4 x 2264 tokens did).
    """
    idx = list(range(len(feats)))
    rng.shuffle(idx)
    out = []
    for i in range(0, len(idx), 400):
        part = sorted(idx[i:i + 400], key=lambda j: len(feats[j]["input_ids"]))
        cur = []
        for j in part:
            L = len(feats[j]["input_ids"])
            if cur and (len(cur) + 1) * max(L, max(len(feats[k]["input_ids"]) for k in cur)) > max_tokens \
                    or len(cur) == max_bs:
                out.append(cur)
                cur = []
            cur.append(j)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


def step_safe(model, feats, ids, pad_id, device, scale):
    """Forward + backward one micro-batch; on CUDA OOM split it in halves (down to 1 example, then skip).
    Returns (summed loss value, number of examples skipped)."""
    try:
        x, y, m = collate(feats, ids, pad_id, device)
        loss = model(input_ids=x, attention_mask=m, labels=y).loss
        (loss * scale).backward()
        return loss.item(), 0
    except torch.OutOfMemoryError:
        # shared, capped card: free the cached blocks before retrying smaller (fragmentation, not size, is the
        # usual cause: 2026-11-01 one 369-token example failed with 4.25 GiB reserved-but-unallocated)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        if len(ids) == 1:
            tqdm.write(f"  OOM on one example of {len(feats[ids[0]]['input_ids'])} tokens: skipped")
            return 0.0, 1
        h = len(ids) // 2
        a, sa = step_safe(model, feats, ids[:h], pad_id, device, scale * h / len(ids))
        b, sb = step_safe(model, feats, ids[h:], pad_id, device, scale * (len(ids) - h) / len(ids))
        return (a * h + b * (len(ids) - h)) / len(ids), sa + sb


def opt_step_safe(opt):
    """optimizer.step() on a shared card: on OOM free the cache and retry once; then skip this update (logged)."""
    for attempt in range(2):
        try:
            opt.step()
            return True
        except torch.OutOfMemoryError:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
    tqdm.write("  OOM in optimizer step twice: this update skipped")
    return False


def collate(feats, ids, pad_id, device):
    n = max(len(feats[i]["input_ids"]) for i in ids)
    x = torch.full((len(ids), n), pad_id)
    y = torch.full((len(ids), n), -100)
    m = torch.zeros((len(ids), n), dtype=torch.long)
    for b, i in enumerate(ids):
        L = len(feats[i]["input_ids"])
        x[b, :L] = torch.tensor(feats[i]["input_ids"])
        y[b, :L] = torch.tensor(feats[i]["labels"])
        m[b, :L] = 1
    return x.to(device), y.to(device), m.to(device)


@torch.no_grad()
def greedy_eval(model, tok, exs, feats, device, task, bs=8):
    """m2 / backparse: (exact match, executes true). m3: (BLEU-3 = mean sentence BLEU vs the reference, BLEU-1)."""
    from nltk.translate.bleu_score import sentence_bleu
    model.eval()
    max_new = task.max_new
    em = ok = 0
    tok.padding_side = "left"
    for i in range(0, len(exs), bs):
        chunk = list(range(i, min(i + bs, len(exs))))
        n = max(len(feats[j]["prompt_ids"]) for j in chunk)
        x = torch.full((len(chunk), n), tok.pad_token_id)
        m = torch.zeros((len(chunk), n), dtype=torch.long)
        for b, j in enumerate(chunk):
            p = feats[j]["prompt_ids"]
            x[b, n - len(p):] = torch.tensor(p)
            m[b, n - len(p):] = 1
        def gen(rows):                                # rows of the padded batch; OOM -> halves (gpu.oom_safe)
            g = model.generate(input_ids=x[rows].to(device), attention_mask=m[rows].to(device), max_new_tokens=max_new,
                               do_sample=False, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            return [tok.decode(r[n:], skip_special_tokens=True).strip() for r in g]
        from veritlt.utils.gpu import oom_safe
        texts = oom_safe(gen, list(range(len(chunk)))) if device == "cuda" else gen(list(range(len(chunk))))
        for b, j in enumerate(chunk):
            txt = texts[b]
            if task.name in ("m3", "direct"):
                ref, hyp = [task.target(exs[j]).lower().split()], txt.lower().split()
                em += sentence_bleu(ref, hyp, weights=(1 / 3, 1 / 3, 1 / 3))
                ok += sentence_bleu(ref, hyp, weights=(1, 0, 0))
            else:
                em += normalize(txt) == task.target(exs[j])
                ok += check(txt, exs[j].header, exs[j].rows).ok
    model.train()
    return em / len(exs), ok / len(exs)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="ignore the checkpoint in <output_dir>/last")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc, mc = cfg["train"], cfg["model"]
    task = TASKS[cfg.get("task", "m2")]
    print(f"task: {task.name}")
    set_seed(tc["seed"])
    out = Path(cfg["output_dir"] + ("_tiny" if args.tiny else ""))
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() and not args.tiny else "cpu"

    if not args.tiny:
        from veritlt.utils.gpu import limit_gpu
        limit_gpu()                                   # leave room for the other users of the card
    model, tok = load_model(mc, args.tiny, out)
    if not args.tiny:
        model.print_trainable_parameters()
    pdir = ROOT / cfg["data"]["processed_dir"]
    if cfg["data"].get("dataset") == "logicnlg":
        train, valid = load_logicnlg(pdir, "train"), load_logicnlg(pdir, "valid")
    else:
        # gold LFs that make a false tie claim are not trained on (repair is for generation only)
        train = [e for e in load_split(pdir, "train") if check(e.lf_valuefree, e.header, e.rows, repair=False).ok]
        valid = load_split(pdir, "valid")
        if task.name == "direct" and cfg["data"].get("dataset") == "logic2text":
            from dataclasses import replace

            train = [replace(e, logic_type="1") for e in train]
            valid = [replace(e, logic_type="1") for e in valid]
    if cfg["data"].get("exclude_logicnlg_tables"):
        # tables that are also LogicNLG valid/test tables are never trained on (adapters used in the LogicNLG runs)
        from veritlt.data.overlap import is_eval_table
        n0 = len(train)
        train = [e for e in train if not is_eval_table(e.header, e.rows)]   # content key OR near-duplicate (audit)
        print(f"excluded {n0 - len(train)} train examples on LogicNLG valid/test tables")
    p_aug = cfg["data"].get("augment_value_swap", 0.0)
    if p_aug:
        # back-parser only: add sentences that state a wrong value, with the LF that states it (data/augment.py)
        from veritlt.data.augment import value_swap
        arng = random.Random(tc["seed"] + 1)
        extra = [a for e in train if arng.random() < p_aug for a in [value_swap(e, arng)] if a is not None]
        train = train + extra
        print(f"augmented: +{len(extra)} value-swap examples")
    if args.tiny:
        train, valid = train[:48], valid[:8]
    rng = random.Random(tc["seed"])
    dev_ids = sorted(rng.sample(range(len(valid)), min(tc.get("eval_examples", 120), len(valid))))
    dev = [valid[i] for i in dev_ids]
    mp = mc["max_prompt_tokens"]
    print(f"train {len(train)} (gold LF passes check), dev {len(dev)}; tokenizing ...")
    tr_feats = [encode(tok, e, mp, task) for e in tqdm(train, desc="tokenize train")]
    dv_feats = [encode(tok, e, mp, task) for e in dev]
    lens = sorted(len(f["input_ids"]) for f in tr_feats)
    print(f"sequence length: median {lens[len(lens) // 2]}, p95 {lens[int(0.95 * len(lens))]}, max {lens[-1]}")

    budget, accum, epochs = tc["max_batch_tokens"], tc["grad_accum"], tc["epochs"]
    n_batches = len(batches(tr_feats, budget, random.Random(0)))
    steps = math.ceil(n_batches / accum) * epochs
    print(f"{n_batches} micro-batches per epoch (<= {budget} padded tokens each), {steps} optimizer steps")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=0.0)
    warm = max(1, int(tc.get("warmup", 0.03) * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    log = open(out / "train_log.jsonl", "a")
    step, t0 = 0, time.time()
    every = tc.get("checkpoint_every", 150)
    ck = out / "last"
    start_ep, skip_to, saved_bl, run = 0, -1, None, 0.0
    if (ck / "state.pt").exists() and not args.fresh:
        # resume: adapter weights + optimizer + scheduler + exact position in the epoch's batch order
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        st = torch.load(ck / "state.pt", weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, start_ep, skip_to, saved_bl, run = st["step"], st["epoch"], st["batch"], st["batches"], st["run"]
        rng.setstate(st["rng"])
        print(f"resumed from {ck}: epoch {start_ep + 1}, micro-batch {skip_to + 1}, optimizer step {step}")

    def save_ckpt(ep, bi, bl):
        ck.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ck)
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "epoch": ep, "batch": bi,
                    "batches": bl, "run": run, "rng": rng.getstate()}, ck / "state.pt.tmp")
        (ck / "state.pt.tmp").replace(ck / "state.pt")       # atomic: a crash never leaves half a state

    model.train()
    for ep in range(start_ep, epochs):
        bl = saved_bl if (ep == start_ep and saved_bl is not None) else batches(tr_feats, budget, rng)
        pbar = tqdm(bl, desc=f"epoch {ep + 1}/{epochs}", initial=max(0, skip_to + 1) if ep == start_ep else 0)
        skipped = 0
        for bi, ids in enumerate(bl):
            if ep == start_ep and bi <= skip_to:
                continue
            lv, sk = step_safe(model, tr_feats, ids, tok.pad_token_id, device, 1.0 / accum)
            skipped += sk
            run = 0.98 * run + 0.02 * lv if run else lv
            pbar.update(1)
            if (bi + 1) % accum == 0 or bi == len(bl) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt_step_safe(opt)
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    pbar.set_postfix(loss=f"{run:.4f}", lr=f"{sched.get_last_lr()[0]:.1e}")
                if step % every == 0:
                    save_ckpt(ep, bi, bl)
        pbar.close()
        em, ok = greedy_eval(model, tok, dev, dv_feats, device, task)
        rec = {"task": task.name, "epoch": ep + 1, "step": step, "minutes": round((time.time() - t0) / 60, 1),
               "train_loss": round(run, 4), "dev_exact_match": round(em, 4), "dev_exec_true": round(ok, 4),
               "skipped_examples_this_run": skipped}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        names = ("dev BLEU-3", "dev BLEU-1") if task.name in ("m3", "direct") else ("dev exact match", "dev executes true")
        tqdm.write(f"epoch {ep + 1}: loss {run:.4f} | {names[0]} {em:.3f} | {names[1]} {ok:.3f} | "
                   f"examples skipped by OOM: {skipped}")
        model.save_pretrained(out / f"epoch{ep + 1}")
        save_ckpt(ep + 1, -1, None)                             # next run starts the next epoch fresh
    tok.save_pretrained(out / f"epoch{epochs}")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
