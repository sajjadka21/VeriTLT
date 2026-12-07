"""Significance of the FINAL system on the full LogicNLG test (CPU only, no model, ~1 min).

Paired bootstrap over TABLES (LogicNLG's sampling unit; 862 tables), on the per-sentence scores that
eval_logicnlg.py stored when the outputs were scored (nothing is generated or re-judged here):
  <tag>.json (statements), <tag>.per_sentence.jsonl (TAPEX, TAPAS), <tag>.sp.json, <tag>.nli.json,
  <tag>.nli_selflink.json

Pairs (A - B):
  final      outputs/auto_cs_v6/logicnlg_test.caponce   (v6 + caption once = the final system)
  vs direct  outputs/direct/logicnlg_test               (same backbone trained table -> sentence)
  and, if its score files exist, final vs v6 without caption once (outputs/auto_cs_v6/logicnlg_test).

Per metric: point values of A and B, 95% percentile intervals, difference with its 95% interval, two-sided
p = 2 * min(share of resamples with diff <= 0, share with diff >= 0) (capped at 1), and the one-sided p.
A resample's score is the micro-average over its sentences (same as the reported metric).

    python scripts/bootstrap_final.py                   # 10000 resamples, seed 13
    -> outputs/analysis/bootstrap_final.{csv,md,json}  (json: inputs with md5, seed, reps, time)
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_test import METRICS, NAMES, load_system, table_sums  # noqa: E402

SUFFIXES = (".json", ".per_sentence.jsonl", ".sp.json", ".nli.json", ".nli_selflink.json")
SYSTEMS = {"final (v6 + caption once)": ("outputs/auto_cs_v6", "logicnlg_test.caponce"),
           "direct (same backbone)": ("outputs/direct", "logicnlg_test"),
           "v6 without caption once": ("outputs/auto_cs_v6", "logicnlg_test")}
PAIRS = [("final (v6 + caption once)", "direct (same backbone)"),
         ("final (v6 + caption once)", "v6 without caption once")]


def files_of(name):
    d, tag = SYSTEMS[name]
    return [ROOT / d / f"{tag}{s}" for s in SUFFIXES]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def boot(a, b, n, reps, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    out = {}
    for m in METRICS:
        (sa, ca), (sb, cb) = a[m], b[m]
        pa, pb = sa[idx].sum(1) / ca[idx].sum(1), sb[idx].sum(1) / cb[idx].sum(1)
        d = pa - pb
        A, B = sa.sum() / ca.sum(), sb.sum() / cb.sum()
        out[m] = {"score_A": A, "A_lo": np.percentile(pa, 2.5), "A_hi": np.percentile(pa, 97.5),
                  "score_B": B, "B_lo": np.percentile(pb, 2.5), "B_hi": np.percentile(pb, 97.5),
                  "diff": A - B, "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5),
                  "p_two_sided": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())),
                  "p_one_sided": (d <= 0).mean()}
        out[m] = {k: float(v) for k, v in out[m].items()}
    return out


def fp(p):
    return "< 0.0001" if p == 0 else f"{p:.4f}"   # 0 of 10000 resamples: p < 1 / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    out = ROOT / "outputs/analysis"
    out.mkdir(parents=True, exist_ok=True)

    loaded, inputs = {}, {}
    for name in SYSTEMS:
        fs = files_of(name)
        missing = [str(f.relative_to(ROOT)) for f in fs if not f.exists()]
        if missing:
            print(f"skip '{name}': missing {', '.join(missing)}")
            continue
        d, tag = SYSTEMS[name]
        ids, per, flat = load_system(ROOT / d, tag)       # asserts statements and scores are aligned
        loaded[name] = (ids, per, len(flat))
        inputs[name] = {str(f.relative_to(ROOT)): md5(f) for f in fs}
        print(f"{name}: {len(ids)} tables, {len(flat)} statements")
    if "final (v6 + caption once)" not in loaded or "direct (same backbone)" not in loaded:
        sys.exit("FAILED: the final system or the direct baseline is missing (see above)")

    results, rows = [], []
    for a, b in PAIRS:
        if a not in loaded or b not in loaded:
            continue
        ids_a, per_a, n_a = loaded[a]
        ids_b, per_b, n_b = loaded[b]
        if set(ids_a) != set(ids_b):
            sys.exit(f"FAILED: '{a}' and '{b}' cover different tables ({len(ids_a)} vs {len(ids_b)})")
        ids = sorted(ids_a)
        r = boot(table_sums(ids, per_a), table_sums(ids, per_b), len(ids), args.reps, args.seed)
        results.append({"A": a, "B": b, "tables": len(ids), "statements_A": n_a, "statements_B": n_b, "metrics": r})
        for m in METRICS:
            rows.append({"A": a, "B": b, "metric": NAMES[m], "tables": len(ids), **{k: round(100 * v, 2) if
                         not k.startswith("p_") else round(v, 5) for k, v in r[m].items()}})

    with open(out / "bootstrap_final.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meta = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "reps": args.reps, "seed": args.seed,
            "unit": "table", "inputs_md5": inputs, "script_md5": md5(Path(__file__)), "results": results}
    json.dump(meta, open(out / "bootstrap_final.json", "w"), indent=1)

    L = ["# LogicNLG test: significance of the final system (paired bootstrap over tables)", "",
         f"{args.reps} resamples over tables, seed {args.seed}; 95% percentile intervals; p two-sided "
         "(one-sided in brackets; < 0.0001 = no resample crossed 0). Scores = the stored per-sentence scores of the reported metrics.", ""]
    for r in results:
        L += [f"## {r['A']}  vs  {r['B']}", "",
              f"{r['tables']} tables; statements {r['statements_A']} vs {r['statements_B']}", "",
              f"| metric | {r['A']} | {r['B']} | difference [95% CI] | p |", "|---|---|---|---|---|"]
        for m in METRICS:
            x = r["metrics"][m]
            L.append(f"| {NAMES[m]} | {100 * x['score_A']:.1f} [{100 * x['A_lo']:.1f}, {100 * x['A_hi']:.1f}] | "
                     f"{100 * x['score_B']:.1f} [{100 * x['B_lo']:.1f}, {100 * x['B_hi']:.1f}] | "
                     f"{100 * x['diff']:+.1f} [{100 * x['diff_lo']:+.1f}, {100 * x['diff_hi']:+.1f}] | "
                     f"{fp(x['p_two_sided'])} ({fp(x['p_one_sided'])}) |")
        L.append("")
    L += ["Inputs (md5):", ""] + [f"- `{p}` {h}" for v in inputs.values() for p, h in v.items()]
    (out / "bootstrap_final.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
