"""v6 = v5 + strict-order filter (lf/strict_order.py; auto_cs drops superlative / ordinal LFs that are true only
because of the Logic2Text executor's ranking quirks, or whose n-th rank is tied).

The filter only REMOVES proposals. A table none of whose v5 candidates (all true LFs, stored in the record) is
removed by the filter gets exactly the same proposals in v6, hence the same selection, sentences and caption-once
edits; recomputing it would reproduce the v5 record. So v6 is built by copying those records and re-running
auto_cs + caption_once (both resumable) only on the tables where the filter removes at least one candidate
(test: 28 of 862, 65 candidates). The filter itself is applied to every table; nothing is tuned on test.

    python scripts/v6_rerun.py seed   --split test      # copy unaffected records to outputs/auto_cs_v6
    python scripts/auto_cs.py --split test --out outputs/auto_cs_v6       # runs the affected tables only
    python scripts/caption_once.py --split test --run outputs/auto_cs_v6  # idem
    python scripts/v6_rerun.py verify --split test      # 0 chosen LFs may fail the strict check
(scripts/queue_v6.sh runs all of it.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from veritlt.lf.strict_order import check  # noqa: E402

BAD = ("wrong", "tie")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["seed", "verify"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--src", default="outputs/auto_cs")
    ap.add_argument("--dst", default="outputs/auto_cs_v6")
    args = ap.parse_args()
    tag = f"logicnlg_{args.split}"
    tables = {json.loads(ln)["id"]: json.loads(ln) for ln in open(ROOT / f"data/processed/logicnlg/{args.split}.jsonl")}
    src, dst = ROOT / args.src, ROOT / args.dst
    dst.mkdir(parents=True, exist_ok=True)

    def bad_lfs(r):
        t = tables[r["id"]]
        return {c["lf"] for c in r["candidates"] if check(c["lf"], t["header"], t["rows"])[0] in BAD}

    if args.mode == "seed":
        recs = [json.loads(ln) for ln in open(src / f"{tag}.jsonl")]
        cap = {json.loads(ln)["id"]: ln for ln in open(src / f"{tag}.caponce.jsonl")}
        affected = [r["id"] for r in recs if bad_lfs(r)]
        aff = set(affected)
        for name, lines in ((f"{tag}.jsonl", {r["id"]: json.dumps(r) + "\n" for r in recs}),
                            (f"{tag}.caponce.jsonl", cap)):
            path = dst / name
            have = {json.loads(ln)["id"] for ln in open(path)} if path.exists() else set()
            with open(path, "a") as f:
                n = 0
                for k, ln in lines.items():
                    if k not in aff and k not in have:
                        f.write(ln if ln.endswith("\n") else ln + "\n")
                        n += 1
            print(f"{path}: {len(have)} present, {n} copied")
        json.dump(affected, open(dst / f"{tag}.affected.json", "w"), indent=1)
        n_rem = sum(len(bad_lfs(r)) for r in recs)
        print(f"{len(affected)} of {len(recs)} tables re-run ({n_rem} candidates removed by the filter)")
    else:
        recs = [json.loads(ln) for ln in open(dst / f"{tag}.jsonl")]
        n = sum(len(r["chosen"]) for r in recs)
        bad = [(r["id"], c["lf"]) for r in recs for c in r["chosen"]
               if check(c["lf"], tables[r["id"]]["header"], tables[r["id"]]["rows"])[0] in BAD]
        print(f"v6: {len(recs)} tables, {n} statements, chosen LFs failing the strict check: {len(bad)}")
        for x in bad[:10]:
            print("  ", x)


if __name__ == "__main__":
    main()
