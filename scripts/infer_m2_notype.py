"""M2 with the human content selection but WITHOUT the logic type (TlT's gold-CS input: caption + table + content
selection; TlT's grammar decoder infers the logic itself).

M2 was trained with the logic type in the prompt. Here the type is not given: M2 is asked once per logic type
(7 types x --beams beams, like the proposer of automatic CS), and the candidates of all types are ranked by the
model's own confidence (length-normalised log-prob). run_pipeline.py then takes the first true, non-degenerate
ones (FCR) in that order, so the logic is chosen by the system, not given. Output has infer_m2.py's format.

    python scripts/infer_m2_notype.py --split test            # outputs/l2t/m2_notype_test.jsonl (resumable)
    python scripts/run_pipeline.py --split test --m2-pred outputs/l2t/m2_notype_test.jsonl --out outputs/l2t ...
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from tqdm import tqdm  # noqa: E402

from veritlt.data.logic2text import LOGIC_TYPES, load_split  # noqa: E402
from veritlt.parser.m2 import normalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="outputs/m2/qwen7b_qlora/epoch2")
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--split", default="test")
    ap.add_argument("--beams", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=7)
    ap.add_argument("--max-prompt", type=int, default=1800)
    ap.add_argument("--out", default="outputs/l2t")
    args = ap.parse_args()
    exs = load_split(ROOT / "data/processed/logic2text", args.split)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"m2_notype_{args.split}.jsonl"
    done = {json.loads(ln)["id"] for ln in open(path)} if path.exists() else set()
    todo = [e for e in exs if e.id not in done]
    print(f"{len(exs)} examples, {len(done)} done, {len(todo)} to run")
    if not todo:
        return
    from auto_cs import generate_scored
    from run_pipeline import load
    from veritlt.tasks import TASKS, prompt_for
    tok, model = load(args.base, {"m2": args.adapter})
    model.set_adapter("m2")
    t2 = TASKS["m2"]
    with open(path, "a") as f:
        for e in tqdm(todo, desc=f"m2 no type {args.split}"):
            prompts = [prompt_for(tok, t2, replace(e, logic_type=lt), args.max_prompt) for lt in LOGIC_TYPES]
            outs = generate_scored(tok, model, prompts, args.beams, args.beams, t2.max_new, args.chunk)
            cands = sorted(((sc, normalize(t), lt) for lt, beams in zip(LOGIC_TYPES, outs) for t, sc in beams),
                           key=lambda x: -x[0])
            seen, uniq = set(), []
            for sc, lf, lt in cands:
                if lf not in seen:
                    seen.add(lf)
                    uniq.append((sc, lf, lt))
            f.write(json.dumps({"id": e.id, "logic_type_gold": e.logic_type, "gold": normalize(e.lf_valuefree),
                                "candidates": [lf for _, lf, _ in uniq], "types": [lt for *_, lt in uniq],
                                "scores": [sc for sc, *_ in uniq]}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
