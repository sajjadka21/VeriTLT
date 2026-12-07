"""Effect of lambda (MMR redundancy weight) on fidelity and diversity, LogicNLG test, the 200 ablation tables.
lambda 0 = outputs/ablation/no_mmr, 0.3 = full (the final system before caption once), 0.1 / 0.5 / 1.0 = lam*.
All rows start from the same stored candidates and keep the round trip; only lambda changes.

    python scripts/lambda_report.py     # -> outputs/analysis/lambda.{md,json}, figures/fig_lambda.{pdf,png}
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
D = ROOT / "outputs/ablation"
ROWS = [(0.0, "no_mmr"), (0.1, "lam0.1"), (0.3, "full"), (0.5, "lam0.5"), (1.0, "lam1.0")]
COLS = [("tapex_acc", "TAPEX"), ("tapas_acc", "TAPAS"), ("sp_acc", "SP"), ("nli_acc_selflink", "NLI self"),
        ("distinct2", "D-2"), ("self_bleu4", "Self-BLEU-4"), ("bleu3", "B-3")]


def main():
    from ablation_report import boot, per_table
    m = {k: json.load(open(D / f"{k}.metrics.json")) for _, k in ROWS if (D / f"{k}.metrics.json").exists()}
    L = ["# Effect of lambda (LogicNLG test, 200 tables; same candidates, round trip on, no caption once)", "",
         "| lambda | " + " | ".join(c for _, c in COLS) + " | TAPEX vs 0.3 (p) | TAPAS vs 0.3 (p) |",
         "|---" * (len(COLS) + 3) + "|"]
    sig = {}
    for lam, k in ROWS:
        if k not in m:
            continue
        cells = " | ".join(f"{100 * m[k][c]:.1f}" for c, _ in COLS)
        if k != "full" and "full" in m:
            r = [boot(per_table(k, x), per_table("full", x)) for x in ("tapex", "tapas")]
            sig[k] = r
            extra = f" | {r[0][0]:+.1f} ({r[0][1]:.3f}) | {r[1][0]:+.1f} ({r[1][1]:.3f})"
        else:
            extra = " | - | -"
        L.append(f"| {lam}{' (used)' if k == 'full' else ''} | {cells}{extra} |")
    out = ROOT / "outputs/analysis"
    out.mkdir(parents=True, exist_ok=True)
    (out / "lambda.md").write_text("\n".join(L) + "\n")
    json.dump({"metrics": m, "significance": sig}, open(out / "lambda.json", "w"), indent=1)
    print("\n".join(L))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing: no figure")
        return
    pts = [(lam, m[k]) for lam, k in ROWS if k in m]
    x = [100 * r["distinct2"] for _, r in pts]
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=200)
    for key, name, color, marker in (("tapex_acc", "TAPEX-Acc", "#2b6cb0", "o"), ("tapas_acc", "TAPAS-Acc", "#c05621", "s")):
        y = [100 * r[key] for _, r in pts]
        ax.plot(x, y, color=color, marker=marker, lw=1.6, ms=4.5, label=name)
        if key != "tapex_acc":
            continue                                  # lambda labels once (both lines share x)
        for (lam, _), xi, yi in zip(pts, x, y):
            ax.annotate(f"$\\lambda$={lam:g}", (xi, yi), textcoords="offset points", xytext=(4, 5),
                        fontsize=6.5, color="#333333", fontweight="bold" if lam == 0.3 else "normal")
    ax.set_xlabel("Distinct-2 (diversity) $\\rightarrow$", fontsize=8)
    ax.set_ylabel("Fidelity (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"figures/fig_lambda.{ext}", bbox_inches="tight")
    print("figure: figures/fig_lambda.{pdf,png}")


if __name__ == "__main__":
    main()
