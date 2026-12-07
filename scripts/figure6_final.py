from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    NullFormatter
)

from training_report import read_curve, read_log

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# ==========================================================
# Model configuration
# ==========================================================

MODELS = [
    {
        "title": "(a) Logical-form proposer (M2auto)",
        "train_dir": "outputs/m2auto/qwen7b_qlora",
        "console": "outputs/logs/m2auto_train.log",
        "metric": "Exact match",
        "selected": 2
    },
    {
        "title": "(b) Sentence realizer (M3_clean)",
        "train_dir": "outputs/m3_clean/qwen7b_qlora",
        "console": "outputs/logs/m3_clean_train.log",
        "metric": "BLEU-3",
        "selected": 2
    },
    {
        "title": "(c) Value-aware back-parser",
        "train_dir": "outputs/backparse_va/qwen7b_qlora",
        "console": "outputs/logs/backparse_va_train.log",
        "metric": "Exact match",
        "selected": 2
    },
    {
        "title": "(d) Direct 1 (LogicNLG)",
        "train_dir": "outputs/direct/qwen7b_qlora",
        "console": "outputs/logs/q1101_direct_train.log",
        "metric": "BLEU-3",
        "selected": 2
    },
    {
        "title": "(e) Direct 2 (Logic2Text)",
        "train_dir":
            "outputs/direct2_logic2text_one_sentence_23gb/qwen7b_qlora",
        "console":
            "outputs/direct2_logic2text_one_sentence_23gb/train.log",
        "metric": "BLEU-3",
        "selected": 1
    }
]

# ==========================================================
# Read and validate actual training records
# ==========================================================

records = []

for m in MODELS:

    train_path = ROOT / m["train_dir"] / "train_log.jsonl"
    console_path = ROOT / m["console"]

    if not train_path.is_file():
        raise FileNotFoundError(train_path)

    if not console_path.is_file():
        raise FileNotFoundError(console_path)

    dev = read_log(train_path)
    curve = read_curve(console_path)

    if [r["epoch"] for r in dev] != [1, 2]:
        raise RuntimeError(
            f"{m['title']}: unexpected epoch records"
        )

    if len(curve) < 10:
        raise RuntimeError(
            f"{m['title']}: insufficient loss records "
            f"({len(curve)} points). No curve fabricated."
        )

    if any(loss <= 0 for _, loss in curve):
        raise RuntimeError(
            f"{m['title']}: invalid loss values"
        )

    for epoch in (1, 2):
        n = sum(
            epoch - 1 < x <= epoch
            for x, _ in curve
        )
        if n < 5:
            raise RuntimeError(
                f"{m['title']}: insufficient loss "
                f"records for epoch {epoch}"
            )

    if curve[-1][0] < 1.95:
        raise RuntimeError(
            f"{m['title']}: incomplete training curve"
        )

    if m["selected"] not in [r["epoch"] for r in dev]:
        raise RuntimeError("Selected checkpoint is missing")

    if m["selected"] == 1:
        best = max(
            dev,
            key=lambda r: (r["dev_main"], -r["epoch"])
        )["epoch"]

        if best != 1:
            raise RuntimeError(
                "Direct 2: unexpected best epoch"
            )

    records.append({
        **m,
        "dev": dev,
        "curve": curve
    })

    print("\n" + m["title"])
    print("Loss points:", len(curve))
    print("First point:", curve[0])
    print("Last point:", curve[-1])

    for r in dev:
        print(
            f"Epoch {r['epoch']}: "
            f"loss={r['loss']}, "
            f"{m['metric']}={100*r['dev_main']:.2f}%"
        )

    print("Selected epoch:", m["selected"])

# ==========================================================
# Figure style
# ==========================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white"
})

LOSS_COLOR = "#0f6b6e"
DEV_COLOR = "#7a4f9a"
CHECKPOINT_COLOR = "#b3362b"

fig = plt.figure(figsize=(15, 9))

gs = fig.add_gridspec(
    2, 6,
    left=0.065,
    right=0.94,
    bottom=0.08,
    top=0.88,
    wspace=0.95,
    hspace=0.48
)

axes = [
    fig.add_subplot(gs[0, 0:2]),
    fig.add_subplot(gs[0, 2:4]),
    fig.add_subplot(gs[0, 4:6]),
    fig.add_subplot(gs[1, 1:3]),
    fig.add_subplot(gs[1, 3:5])
]

# ==========================================================
# Plot actual loss and validation trajectories
# ==========================================================

for ax, r in zip(axes, records):

    x = [p[0] for p in r["curve"]]
    loss = [p[1] for p in r["curve"]]

    epochs = [d["epoch"] for d in r["dev"]]
    scores = [100*d["dev_main"] for d in r["dev"]]

    ax.plot(
        x, loss,
        color=LOSS_COLOR,
        linewidth=1.25
    )

    ax.set_yscale("log")

    ax.yaxis.set_major_locator(
        LogLocator(base=10, subs=(1.0, 2.0, 5.0))
    )

    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:g}")
    )

    ax.yaxis.set_minor_formatter(NullFormatter())

    ax.set_xlim(-0.04, 2.04)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss (log)")
    ax.set_title(r["title"], pad=10)

    ax.axvline(
        r["selected"],
        color=CHECKPOINT_COLOR,
        linestyle="--",
        linewidth=1.2
    )

    ax2 = ax.twinx()

    ax2.plot(
        epochs,
        scores,
        "o-",
        color=DEV_COLOR,
        markersize=4.5,
        linewidth=1.2
    )

    mid = (min(scores) + max(scores)) / 2

    half = max(
        5.0,
        (max(scores) - min(scores)) / 2 + 1
    )

    ax2.set_ylim(
        max(0, mid-half),
        min(100, mid+half)
    )

    ax2.set_ylabel(
        f"Dev {r['metric']} (%)",
        color=DEV_COLOR
    )

    ax2.tick_params(
        axis="y",
        colors=DEV_COLOR
    )

fig.suptitle(
    "Training loss (left axis) and validation performance "
    "(right axis)\n"
    "Dashed red lines indicate the retained checkpoints.",
    fontsize=12,
    y=0.97
)

# ==========================================================
# Export publication-quality figure and audit data
# ==========================================================

for ext in ("png", "pdf", "svg"):

    path = OUT / f"Figure_6_final.{ext}"

    fig.savefig(
        path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )

    print("Saved:", path)

audit_path = OUT / "Figure_6_source_data.json"

audit_path.write_text(
    json.dumps(records, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Saved audit data:", audit_path)

plt.close(fig)
