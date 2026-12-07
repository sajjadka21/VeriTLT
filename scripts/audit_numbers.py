"""Numbers of HANDOFF.md that no output file holds yet, read from stored files (CPU, seconds, no model).

  1. true LFs per table after part 1: final run (v6 records) and the ablation without the semantic filters
  2. leak-free test subset: how many tables are excluded, and the FINAL system's fidelity metrics on the rest
     (stored per-sentence scores of v6 + caption once; micro-average, as the reported metrics)
  3. statements per table and tables with no statement in the final output

    python scripts/audit_numbers.py        # -> outputs/analysis/audit_numbers.{md,json}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_test import METRICS, NAMES, load_system  # noqa: E402


def mean_true(path):
    n = [json.loads(ln).get("n_true", None) for ln in open(path)]
    if any(x is None for x in n):                    # auto_cs records: count the stored candidates
        n = [len(json.loads(ln)["candidates"]) for ln in open(path)]
    return round(sum(n) / len(n), 2), len(n)


def main():
    res, L = {}, ["# Audit of HANDOFF numbers (stored files only)", ""]
    for name, p in (("final run (v6 records)", ROOT / "outputs/auto_cs_v6/logicnlg_test.jsonl"),
                    ("ablation: - semantic filters", ROOT / "outputs/ablation/no_filters.jsonl"),
                    ("ablation: full (stored candidates, 200 tables)", ROOT / "outputs/ablation/no_mmr.jsonl")):
        if p.exists():
            m, n = mean_true(p)
            res[name] = {"true_lfs_per_table": m, "tables": n}
            L.append(f"- {name}: {m} true LFs / table over {n} tables (`{p.relative_to(ROOT)}`)")
        else:
            L.append(f"- {name}: missing {p.relative_to(ROOT)}")

    bad = set(json.load(open(ROOT / "data/processed/logicnlg/test_contaminated_ids.json")))
    ids, per, flat = load_system(ROOT / "outputs/auto_cs_v6", "logicnlg_test.caponce")
    clean = [k for k in ids if k not in bad]
    sub = {}
    for m in METRICS:
        allv = [x for k in ids for x in per[m][k]]
        cv = [x for k in clean for x in per[m][k]]
        sub[m] = {"all": round(100 * sum(allv) / len(allv), 2), "leak_free": round(100 * sum(cv) / len(cv), 2)}
    res["leak_free"] = {"excluded_tables": len(bad & set(ids)), "tables": len(clean), "metrics": sub}
    L += ["", f"## Final system (v6 + caption once): full test vs leak-free subset ({len(clean)} of {len(ids)} "
              f"tables; {len(bad & set(ids))} excluded)", "", "| metric | all 862 | leak-free | difference |",
          "|---|---|---|---|"]
    for m in METRICS:
        a, c = sub[m]["all"], sub[m]["leak_free"]
        L.append(f"| {NAMES[m]} | {a:.1f} | {c:.1f} | {c - a:+.2f} |")

    hyp = json.load(open(ROOT / "outputs/auto_cs_v6/logicnlg_test.caponce.json"))
    counts = [len([s for s in v if s.strip()]) for v in hyp.values()]
    res["coverage"] = {"tables": len(counts), "statements": sum(counts), "empty_tables": sum(c == 0 for c in counts),
                       "per_table": round(sum(counts) / len(counts), 2)}
    L += ["", f"Coverage: {sum(counts)} statements over {len(counts)} tables ({res['coverage']['per_table']} / table), "
              f"{res['coverage']['empty_tables']} tables with no statement."]
    out = ROOT / "outputs/analysis"
    json.dump(res, open(out / "audit_numbers.json", "w"), indent=1)
    (out / "audit_numbers.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
