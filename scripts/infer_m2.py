"""Run M2 on Logic2Text with beam search + FCR, and score it.

    python scripts/infer_m2.py --adapter outputs/m2/qwen7b_qlora/epoch2 --split valid
    python scripts/infer_m2.py --adapter outputs/m2/qwen7b_qlora/epoch2 --split test    # once, at the end

For each example: k beams -> fill '?' by execution -> first candidate that is true and not degenerate.
Metrics (overall and per logic type):
  top1_exact      greedy-best beam == gold value-free LF (whitespace-normalised)
  top1_valid      greedy-best beam passes check()
  fcr_valid       some beam passes check() (the system then always outputs a true, non-degenerate LF)
  fcr_exact       the FCR-chosen beam == gold
  oracle_exact    gold among the k beams
Resumable: one line per example in <out>/pred_<split>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from veritlt.data.logic2text import LOGIC_TYPES, load_split  # noqa: E402
from veritlt.parser.m2 import fcr, fit_rows, normalize, render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-prompt", type=int, default=1800)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from veritlt.utils.gpu import limit_gpu
    limit_gpu()                                   # shared card: VERITLT_GPU_GB cap
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=q, torch_dtype=torch.bfloat16,
                                                 device_map="cuda")
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    exs = load_split(ROOT / "data/processed/logic2text", args.split)
    if args.limit:
        exs = exs[: args.limit]
    out_dir = Path(args.adapter)
    pred_path = out_dir / f"pred_{args.split}{'_first' + str(args.limit) if args.limit else ''}.jsonl"
    done = {}
    if pred_path.exists():
        for ln in open(pred_path):
            r = json.loads(ln)
            done[r["id"]] = r
    todo = [e for e in exs if e.id not in done]
    print(f"{len(exs)} examples, {len(done)} done, {len(todo)} to run")

    with open(pred_path, "a") as f:
        for i in tqdm(range(0, len(todo), args.batch_size), desc=args.split):
            batch = todo[i:i + args.batch_size]
            prompts = [render(tok, fit_rows(tok, e, args.max_prompt))[0] for e in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=192, num_beams=args.beams,
                                     num_return_sequences=args.beams, do_sample=False, early_stopping=True,
                                     pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for b, e in enumerate(batch):
                cands = [normalize(t) for t in texts[b * args.beams:(b + 1) * args.beams]]
                pick, checks = fcr(cands, e.header, e.rows)
                gold = normalize(e.lf_valuefree)
                r = {"id": e.id, "logic_type": e.logic_type, "gold": gold, "candidates": cands,
                     "errors": [c.error for c in checks], "pick": pick,
                     "filled": checks[pick].filled if pick >= 0 else None,
                     "top1_exact": cands[0] == gold, "top1_valid": checks[0].ok,
                     "fcr_valid": pick >= 0, "fcr_exact": pick >= 0 and cands[pick] == gold,
                     "oracle_exact": gold in cands}
                f.write(json.dumps(r) + "\n")
                done[e.id] = r
            f.flush()

    keys = ["top1_exact", "top1_valid", "fcr_valid", "fcr_exact", "oracle_exact"]
    rows = [done[e.id] for e in exs]
    agg, per = {}, defaultdict(dict)
    for k in keys:
        agg[k] = sum(r[k] for r in rows) / len(rows)
        for t in LOGIC_TYPES:
            rt = [r for r in rows if r["logic_type"] == t]
            per[t][k] = sum(r[k] for r in rt) / max(len(rt), 1)
    lines = [f"# M2 on Logic2Text {args.split} ({len(rows)} examples, {args.beams} beams, adapter {args.adapter})", "",
             "| | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|",
             "| all | " + " | ".join(f"{100 * agg[k]:.1f}" for k in keys) + " |"]
    lines += [f"| {t} | " + " | ".join(f"{100 * per[t][k]:.1f}" for k in keys) + " |" for t in LOGIC_TYPES]
    errs = defaultdict(int)
    for r in rows:
        errs[r["errors"][0] or "ok"] += 1
    lines += ["", "top-1 beam outcome: " + ", ".join(f"{k} {v}" for k, v in sorted(errs.items(), key=lambda x: -x[1]))]
    md = "\n".join(lines) + "\n"
    (out_dir / f"eval_{args.split}.md").write_text(md)
    json.dump({"overall": agg, "per_type": per}, open(out_dir / f"eval_{args.split}.json", "w"), indent=2)
    print(md)


if __name__ == "__main__":
    main()
