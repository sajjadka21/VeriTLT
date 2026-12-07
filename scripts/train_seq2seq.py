"""Train one VeriTlT module on an encoder-decoder backbone (BART-large / T5-large, as PLoG and the LogicNLG
baselines), full fine-tuning, same data and prompts as the QLoRA modules (train_m2.py):

  configs/seq2seq/<backbone>_m2auto.yaml       table + logic type -> value-free LF   (proposer)
  configs/seq2seq/<backbone>_m3.yaml           LF + marked cells -> sentence          (writer, = m3_clean data)
  configs/seq2seq/<backbone>_backparse_va.yaml sentence -> LF with its values          (verifier, value-swap aug.)

    python scripts/train_seq2seq.py --config configs/seq2seq/bart_m2auto.yaml

Encoder input = the module's prompt (plain text, tables cut to max_prompt_tokens by dropping rows); decoder
target = the module's target; cross-entropy on the target. Up to `epochs` epochs; after each, greedy decoding of a
fixed valid subset (m2auto / backparse: exact match + executes true; m3: sentence BLEU-3); the best epoch by the
first number is kept in <output_dir>/best (that is the module used at inference); stops after `patience` epochs
without improvement. Resumable: <output_dir>/last holds model + optimizer + position, every `checkpoint_every`
steps; rerun the same command. GPU capped by VERITLT_GPU_GB.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from veritlt.data.logic2text import load_split  # noqa: E402
from veritlt.parser.m2 import check, normalize  # noqa: E402
from veritlt.seq2seq import canonical_lf_spacing, fix_generation_config, load_tokenizer  # noqa: E402
from veritlt.seq2seq import generate as s2s_generate  # noqa: E402
from veritlt.tasks import TASKS, prompt_for  # noqa: E402
from veritlt.utils.io import load_config, set_seed  # noqa: E402

MAX_LEN = 1024


def train_data(cfg, seed):
    pdir = ROOT / cfg["data"]["processed_dir"]
    train = [e for e in load_split(pdir, "train") if check(e.lf_valuefree, e.header, e.rows, repair=False).ok]
    valid = load_split(pdir, "valid")
    if cfg["data"].get("exclude_logicnlg_tables"):
        from veritlt.data.overlap import is_eval_table
        n0 = len(train)
        train = [e for e in train if not is_eval_table(e.header, e.rows)]
        print(f"excluded {n0 - len(train)} train examples on LogicNLG valid/test tables")
    p_aug = cfg["data"].get("augment_value_swap", 0.0)
    if p_aug:
        from veritlt.data.augment import value_swap
        arng = random.Random(seed + 1)
        extra = [a for e in train if arng.random() < p_aug for a in [value_swap(e, arng)] if a is not None]
        train = train + extra
        print(f"augmented: +{len(extra)} value-swap examples")
    return train, valid


def encode(tok, task, e, max_prompt):
    src = prompt_for(tok, task, e, max_prompt)
    x = tok(src, truncation=True, max_length=MAX_LEN)["input_ids"]
    y = tok(text_target=task.target(e), truncation=True, max_length=task.max_new + 8)["input_ids"]
    return {"x": x, "y": y}


def batches(feats, budget, rng, max_bs=16):
    """(longest input + longest target) x batch size <= budget; sorted inside chunks, batch order shuffled."""
    idx = list(range(len(feats)))
    rng.shuffle(idx)
    out = []
    L = lambda j: len(feats[j]["x"]) + len(feats[j]["y"])  # noqa: E731
    for i in range(0, len(idx), 400):
        cur = []
        for j in sorted(idx[i:i + 400], key=L):
            if cur and ((len(cur) + 1) * max(L(j), max(L(k) for k in cur)) > budget or len(cur) == max_bs):
                out.append(cur)
                cur = []
            cur.append(j)
        if cur:
            out.append(cur)
    rng.shuffle(out)
    return out


def collate(tok, feats, ids):
    xs, ys = [feats[j]["x"] for j in ids], [feats[j]["y"] for j in ids]
    nx, ny = max(map(len, xs)), max(map(len, ys))
    pad = tok.pad_token_id
    x = torch.tensor([s + [pad] * (nx - len(s)) for s in xs])
    m = (torch.arange(nx)[None, :] < torch.tensor([len(s) for s in xs])[:, None]).long()
    y = torch.tensor([s + [-100] * (ny - len(s)) for s in ys])
    return x.cuda(), m.cuda(), y.cuda()


@torch.no_grad()
def evaluate(model, tok, task, dev, feats, bs=16):
    from nltk.translate.bleu_score import sentence_bleu
    model.eval()
    a = b = 0.0
    for i in range(0, len(dev), bs):
        ids = list(range(i, min(i + bs, len(dev))))
        xs = [feats[j]["x"] for j in ids]
        n = max(map(len, xs))
        x = torch.tensor([s + [tok.pad_token_id] * (n - len(s)) for s in xs]).cuda()
        m = (x != tok.pad_token_id).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = s2s_generate(model, input_ids=x, attention_mask=m, max_new_tokens=task.max_new, num_beams=1,
                             do_sample=False)
        for j, t in zip(ids, tok.batch_decode(g, skip_special_tokens=True)):
            e, t = dev[j], canonical_lf_spacing(t)
            if task.name == "m3":
                ref, hyp = [task.target(e).lower().split()], t.lower().split()
                a += sentence_bleu(ref, hyp, weights=(1 / 3,) * 3)
                b += sentence_bleu(ref, hyp, weights=(1,))
            else:
                a += normalize(t) == task.target(e)
                b += check(t, e.header, e.rows).ok
    model.train()
    return a / len(dev), b / len(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="code check on the GPU: 20 batches + dev decoding of 16, "
                    "nothing saved")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tc, mc = cfg["train"], cfg["model"]
    task = TASKS[cfg["task"]]
    set_seed(tc["seed"])
    out = ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        out = out.parent / (out.name + "_smoke")
        out.mkdir(parents=True, exist_ok=True)
        args.fresh = True
    if (out / "best" / "DONE").exists() and not args.fresh:
        print(f"{out}/best is complete; nothing to do")
        return
    from transformers import AutoModelForSeq2SeqLM
    from veritlt.utils.gpu import limit_gpu
    limit_gpu()

    train, valid = train_data(cfg, tc["seed"])
    if args.smoke:
        train, valid = train[:320], valid[:16]
    texts = None
    if "t5" in mc["name"].lower():   # characters T5 cannot spell (+ LF syntax) become tokens
        tmp = TASKS[cfg["task"]]
        texts = [tmp.target(e) for e in train[:3000]] + [e.lf for e in train[:3000]] + \
                [" ".join(map(str, e.header)) for e in train[:3000]]
    ck = out / "last"
    src = ck if (ck / "state.pt").exists() and not args.fresh else mc["name"]
    if src == ck:                                     # resume: the tokenizer saved with the checkpoint
        from transformers import AutoTokenizer
        tok, added = AutoTokenizer.from_pretrained(ck), []
    else:
        tok, added = load_tokenizer(mc["name"], texts)
    print(f"backbone {mc['name']}; tokens added: {added}")
    model = AutoModelForSeq2SeqLM.from_pretrained(src)
    if added and src == mc["name"]:
        model.resize_token_embeddings(len(tok))
    model = fix_generation_config(model).cuda()
    model.config.use_cache = False
    if mc.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()

    rng = random.Random(tc["seed"])
    dev = [valid[i] for i in sorted(rng.sample(range(len(valid)), min(tc.get("eval_examples", 200), len(valid))))]
    mp = mc.get("max_prompt_tokens", 1000)
    tr = [encode(tok, task, e, mp) for e in tqdm(train, desc="tokenize train")]
    dv = [encode(tok, task, e, mp) for e in dev]
    lens = sorted(len(f["x"]) for f in tr)
    print(f"train {len(tr)}, dev {len(dv)}; input tokens median {lens[len(lens) // 2]}, max {lens[-1]}")

    budget, accum, epochs = tc["max_batch_tokens"], tc.get("grad_accum", 1), tc["epochs"]
    nb = len(batches(tr, budget, random.Random(0)))
    steps = math.ceil(nb / accum) * epochs
    if tc.get("optimizer", "adamw") == "adafactor":
        from transformers.optimization import Adafactor
        opt = Adafactor(model.parameters(), lr=tc["lr"], scale_parameter=False, relative_step=False,
                        warmup_init=False, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.01))
    warm = max(1, int(tc.get("warmup", 0.05) * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, 1 - s / steps))
    state = {"step": 0, "epoch": 0, "batch": -1, "order": None, "best": -1.0, "bad": 0, "hist": [],
             "rng": rng.getstate(), "run": 0.0}
    if src == ck:
        st = torch.load(ck / "state.pt", weights_only=False)
        opt.load_state_dict(st.pop("opt"))
        sched.load_state_dict(st.pop("sched"))
        state.update(st)
        rng.setstate(state["rng"])
        print(f"resumed: epoch {state['epoch'] + 1}, batch {state['batch'] + 1}, step {state['step']}")

    def save_last():
        tmp = out / "last.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        model.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        torch.save({**state, "rng": rng.getstate(), "opt": opt.state_dict(), "sched": sched.state_dict()},
                   tmp / "state.pt")
        if ck.exists():
            shutil.rmtree(ck)
        tmp.rename(ck)                                  # a crash never leaves half a checkpoint

    log = open(out / "train_log.jsonl", "a")
    every, t0 = tc.get("checkpoint_every", 400), time.time()
    model.train()
    for ep in range(state["epoch"], epochs):
        order = state["order"] if state["order"] is not None else batches(tr, budget, rng)
        state["order"] = order
        skipped = 0
        pbar = tqdm(total=len(order), initial=state["batch"] + 1, desc=f"epoch {ep + 1}/{epochs}")
        for bi, ids in enumerate(order):
            if bi <= state["batch"]:
                continue
            try:
                x, m, y = collate(tok, tr, ids)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=x, attention_mask=m, labels=y).loss / accum
                loss.backward()
                lv = loss.item() * accum
                state["run"] = 0.98 * state["run"] + 0.02 * lv if state["run"] else lv
            except torch.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                skipped += len(ids)
            pbar.update(1)
            if (bi + 1) % accum == 0 or bi == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                state["step"] += 1
                if state["step"] % 20 == 0:
                    pbar.set_postfix(loss=f"{state['run']:.4f}")
            state["batch"] = bi
            if state["step"] and state["step"] % every == 0 and (bi + 1) % accum == 0:
                save_last()
            if args.smoke and bi >= 19:
                break
        pbar.close()
        a, b = evaluate(model, tok, task, dev, dv)
        if args.smoke:
            ex = tok.batch_decode(s2s_generate(model, input_ids=torch.tensor([dv[0]["x"]]).cuda(),
                                               max_new_tokens=task.max_new), skip_special_tokens=True)[0]
            print(f"SMOKE OK {task.name}: loss {state['run']:.3f}, dev {a:.3f}/{b:.3f}, peak GPU "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB\n  input : {tok.decode(dv[0]['x'])[-300:]}\n"
                  f"  target: {task.target(dev[0])}\n  output: {canonical_lf_spacing(ex)}")
            model.save_pretrained(out / "save_check")      # the smoke run must also prove that saving works
            tok.save_pretrained(out / "save_check")
            print("SMOKE save OK")
            shutil.rmtree(out, ignore_errors=True)
            return
        rec = {"epoch": ep + 1, "step": state["step"], "loss": round(state["run"], 4), "dev_main": round(a, 4),
               "dev_second": round(b, 4), "skipped": skipped, "minutes": round((time.time() - t0) / 60, 1)}
        state["hist"].append(rec)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        names = ("BLEU-3", "BLEU-1") if task.name == "m3" else ("exact match", "executes true")
        tqdm.write(f"epoch {ep + 1}: loss {state['run']:.4f} | dev {names[0]} {a:.3f} | {names[1]} {b:.3f} | "
                   f"OOM-skipped examples {skipped}")
        if a > state["best"]:
            state["best"], state["bad"] = a, 0
            best = out / "best"
            if best.exists():
                shutil.rmtree(best)
            model.save_pretrained(best)
            tok.save_pretrained(best)
            json.dump(rec, open(best / "epoch.json", "w"))
        else:
            state["bad"] += 1
        state.update(epoch=ep + 1, batch=-1, order=None)
        save_last()
        if state["bad"] >= tc.get("patience", 2):
            print(f"no improvement for {state['bad']} epochs: stop")
            break
    (out / "best" / "DONE").write_text(json.dumps(state["hist"]))
    shutil.rmtree(ck, ignore_errors=True)            # optimizer state is large; best/ is what is used
    print(f"done: best dev {state['best']:.4f} -> {out / 'best'}")


if __name__ == "__main__":
    main()
