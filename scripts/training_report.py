"""Training report for the paper / thesis appendix (CPU, seconds, reads stored files only):
  1. hyper-parameter table of every module that produced a reported number, read from configs/*.yaml
  2. dev results per epoch (train_log.jsonl) and the epoch actually used
  3. training-loss curves from the console logs (outputs/logs/*.log, tqdm postfix 'loss=' = running average
     0.98 / 0.02 of the micro-batch loss, printed every 10 optimizer steps for QLoRA, every update for seq2seq)

    python scripts/training_report.py
    -> outputs/analysis/training_report.{md,json}, figures/fig_training.{pdf,png}
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "outputs/logs"
# label, backbone, role, config, train_log dir, console log, selection ('last' = fixed epochs, 'best' = best dev)
MODELS = [
    ("m2auto", "Qwen", "part 1: proposer (table only)", "configs/m2auto.yaml", "outputs/m2auto/qwen7b_qlora", "m2auto_train", "last"),
    ("m3_clean", "Qwen", "part 2: writer (LogicNLG runs)", "configs/m3_clean.yaml", "outputs/m3_clean/qwen7b_qlora", "m3_clean_train", "last"),
    ("backparse_va", "Qwen", "part 3: verifier", "configs/backparse_va.yaml", "outputs/backparse_va/qwen7b_qlora", "backparse_va_train", "last"),
    ("m2", "Qwen", "proposer, human CS (Logic2Text)", "configs/m2.yaml", "outputs/m2/qwen7b_qlora", "m2_train", "last"),
    ("m3", "Qwen", "writer (Logic2Text)", "configs/m3.yaml", "outputs/m3/qwen7b_qlora", "m3_train", "last"),
    ("direct", "Qwen", "baseline: table -> statements", "configs/direct.yaml", "outputs/direct/qwen7b_qlora", "q1101_direct_train", "last"),
] + [(m, b.upper() if b == "t5" else "BART", r, f"configs/seq2seq/{b}_{m}.yaml", f"outputs/seq2seq/{b}/{m}", f"seq2seq_{b}_{m}", "best")
     for b in ("bart", "t5") for m, r in (("m2auto", "part 1: proposer"), ("m3", "part 2: writer"),
                                          ("backparse_va", "part 3: verifier"), ("m2", "proposer, human CS"))]
BACKBONE = {"Qwen": "Qwen2.5-Coder-7B-Instruct, 4-bit, QLoRA", "BART": "bart-large, full fine-tuning",
            "T5": "t5-large, full fine-tuning"}
LINE = re.compile(r"epoch (\d+)/(\d+):\s+\d+%\|[^|]*\|\s*(\d+)/(\d+).*?loss=([0-9.]+)")


def dev_names(task):
    return ("BLEU-3", "BLEU-1") if task in ("m3", "direct") else ("exact match", "executes true")


def read_log(path):
    if not path.exists():
        return []
    rows = [json.loads(ln) for ln in open(path) if ln.strip()]
    return [{"epoch": r["epoch"], "step": r["step"], "loss": r.get("train_loss", r.get("loss")),
             "dev_main": r["dev_exact_match"] if "dev_exact_match" in r else r["dev_main"],
             "dev_second": r["dev_exec_true"] if "dev_exec_true" in r else r["dev_second"],
             "minutes": r.get("minutes")} for r in rows]


def read_curve(path):
    """(x in epochs, loss) points of the LAST training run in the console log; a resumed run is appended."""
    if not path.exists():
        return []
    runs, cur, last = [], [], -1.0
    for ln in path.read_text(errors="ignore").replace("\r", "\n").split("\n"):
        m = LINE.search(ln)
        if not m:
            continue
        e, _, b, tot, loss = int(m[1]), int(m[2]), int(m[3]), int(m[4]), float(m[5])
        x = e - 1 + b / max(tot, 1)
        if x < last - 0.05:                       # position went back: a new run (fresh) or a resume
            if x < 0.05:
                runs.append(cur)
                cur = []
            else:
                cur = [p for p in cur if p[0] < x]
        if not cur or x > cur[-1][0]:
            cur.append((round(x, 4), loss))
        last = x
    return cur


def main():
    out, figs = ROOT / "outputs/analysis", ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    rep, H, D = [], [], []
    for name, bb, role, cfg_p, tdir, clog, sel in MODELS:
        cfg = yaml.safe_load(open(ROOT / cfg_p))
        tc, mc, dc = cfg.get("train", {}), cfg.get("model", {}), cfg.get("data", {})
        log = read_log(ROOT / tdir / "train_log.jsonl")
        if sel == "best" and log:
            used = max(log, key=lambda r: (r["dev_main"], -r["epoch"]))["epoch"]   # first best, as train_seq2seq
        else:
            used = log[-1]["epoch"] if log else None
        curve = read_curve(LOGS / f"{clog}.log")
        lora = mc.get("lora")
        rec = {"module": name, "backbone": bb, "role": role, "config": cfg_p,
               "train_data": ("LogicNLG train" if dc.get("dataset") == "logicnlg" else "Logic2Text train")
               + (" minus LogicNLG valid/test tables" if dc.get("exclude_logicnlg_tables") else "")
               + (f" + value-swap {dc['augment_value_swap']}" if dc.get("augment_value_swap") else ""),
               "optimizer": tc.get("optimizer", "adamw"), "lr": tc.get("lr"), "weight_decay": tc.get("weight_decay", 0.0),
               "warmup": tc.get("warmup"), "epochs_max": tc.get("epochs"), "patience": tc.get("patience"),
               "max_batch_tokens": tc.get("max_batch_tokens"), "grad_accum": tc.get("grad_accum"),
               "max_prompt_tokens": mc.get("max_prompt_tokens"), "seed": tc.get("seed"),
               "lora": f"r={lora['r']}, alpha={lora['alpha']}, dropout={lora['dropout']}, all linear" if lora else "-",
               "dev_examples": tc.get("eval_examples"), "dev_metrics": dev_names(cfg.get("task")),
               "epochs_run": len(log), "epoch_used": used, "steps_per_epoch": log[0]["step"] if log else None,
               "minutes_total": log[-1]["minutes"] if log else None, "per_epoch": log, "curve_points": len(curve)}
        rep.append((rec, curve))
        H.append(f"| {bb} | {name} | {role} | {rec['train_data']} | {rec['lora']} | {rec['optimizer']} {rec['lr']:g}"
                 f"{', wd ' + str(rec['weight_decay']) if rec['weight_decay'] else ''} | {rec['warmup']} | "
                 f"{rec['max_batch_tokens']} x {rec['grad_accum']} | {rec['epochs_max']}"
                 f"{' (patience ' + str(rec['patience']) + ')' if rec['patience'] else ''} | {rec['max_prompt_tokens']} | "
                 f"{rec['steps_per_epoch']} | {rec['epochs_run']} / {used} | {rec['minutes_total']} |")
        n1, n2 = rec["dev_metrics"]
        cells = " · ".join(f"{'**' if r['epoch'] == used else ''}{r['epoch']}: {100 * r['dev_main']:.1f} / "
                           f"{100 * r['dev_second']:.1f}{'**' if r['epoch'] == used else ''}" for r in log)
        D.append(f"| {bb} | {name} | {rec['dev_examples']} | {n1} / {n2} | {cells} |")

    L = ["# Training report (stored configs and logs)", "",
         "## Hyper-parameters", "",
         "Qwen = " + BACKBONE["Qwen"] + "; BART = " + BACKBONE["BART"] + "; T5 = " + BACKBONE["T5"] + ". "
         "Batches are token-budgeted: max padded tokens per micro-batch x gradient accumulation. Seed 13 everywhere; "
         "cosine schedule after linear warm-up (fraction of steps). Decoding: proposer 3 beams per logic type, writer "
         "4 beams / 3 sentences, verifier greedy (scripts/auto_cs.py).", "",
         "| backbone | module | role | training data | LoRA | optimizer, lr | warm-up | tokens x accum | epochs | "
         "max prompt | steps / epoch | epochs run / used | minutes |", "|" + "---|" * 13] + H
    L += ["", "## Dev results per epoch (main / second metric, %; the epoch used in bold)", "",
          "Fixed random dev subsets of Logic2Text valid (LogicNLG valid for `direct`), greedy decoding. Qwen modules: "
          "fixed 2 epochs, the last one used. BART / T5: the best epoch on the main metric is used, training stops "
          "after `patience` epochs without gain.", "",
          "| backbone | module | dev examples | metrics | epoch: main / second |", "|---|---|---|---|---|"] + D
    L += ["", "## Figure (figures/fig_training.pdf)", "",
          "One panel per module (rows: Qwen, BART, T5; 14 panels). Teal: training loss from the console log, running "
          "average 0.98 x previous + 0.02 x micro-batch loss, logarithmic left axis, x in epochs. Purple: dev main metric "
          "per epoch (%, right axis; exact match for proposers / verifier, BLEU-3 for writers and direct). Dashed red: "
          "the epoch whose weights were used. Qwen has two writers: m3_clean (LogicNLG runs, LogicNLG valid/test tables "
          "excluded from training) and m3 (Logic2Text runs). `direct` is trained on LogicNLG train, all other modules on "
          "Logic2Text train."]
    (out / "training_report.md").write_text("\n".join(L) + "\n")
    json.dump([r for r, _ in rep], open(out / "training_report.json", "w"), indent=1)
    print("\n".join(L))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    # column = role; Qwen has two writers (m3_clean for the LogicNLG runs, m3 for Logic2Text), BART / T5 one (m3)
    cols = [("m2auto", "proposer (m2auto)"), ("writer", "writer"), ("backparse_va", "verifier (backparse_va)"),
            ("m2", "proposer, human CS (m2)"), ("qwen_m3", "writer, Logic2Text (m3)"), ("direct", "direct baseline")]
    want = {("Qwen", "writer"): "m3_clean", ("BART", "writer"): "m3", ("T5", "writer"): "m3", ("Qwen", "qwen_m3"): "m3"}
    rows_bb = ["Qwen", "BART", "T5"]
    fig, axes = plt.subplots(3, 6, figsize=(21, 9.6), squeeze=False)
    for i, bb in enumerate(rows_bb):
        for j, c in enumerate(cols):
            ax = axes[i][j]
            mod = want.get((bb, c[0]), c[0])
            hits = [(r, cv) for r, cv in rep if r["backbone"] == bb and r["module"] == mod]
            if not hits or not hits[0][1]:
                ax.axis("off")
                continue
            r, cv = hits[0]
            ax.plot([p[0] for p in cv], [p[1] for p in cv], lw=1.1, color="#0f6b6e")
            ax.set_yscale("log")
            if r["epoch_used"]:
                ax.axvline(r["epoch_used"], ls="--", lw=1, color="#b3362b")
            ax2 = ax.twinx()
            ep = r["per_epoch"]
            dv = [100 * e["dev_main"] for e in ep]
            ax2.plot([e["epoch"] for e in ep], dv, "o-", ms=3.5, lw=1, color="#7a4f9a")
            mid, half = (max(dv) + min(dv)) / 2, max(5.0, (max(dv) - min(dv)) / 2 + 1)   # >= 10-point window:
            ax2.set_ylim(max(0.0, mid - half), mid + half)                               # no zoom on noise
            ax2.tick_params(labelsize=7, colors="#7a4f9a")
            ax2.set_ylabel("dev " + r["dev_metrics"][0] + " (%)", fontsize=7.5, color="#7a4f9a")
            ax.tick_params(labelsize=7)
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_title(f"{bb}: {c[1] if c[0] != 'writer' else 'writer (' + r['module'] + ')'}", fontsize=9)
            if j == 0:
                ax.set_ylabel("training loss (log)", fontsize=8)
            ax.set_xlabel("epoch", fontsize=8)
    fig.suptitle("Teal: training loss, running average (0.98 old + 0.02 new micro-batch loss), log scale (left axis). "
                 "Purple: dev main metric per epoch, % (right axis). Dashed red: epoch used.", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"fig_training.{ext}", dpi=200)
    print(f"\nfigure: {figs / 'fig_training.pdf'}; curve points: " +
          ", ".join(f"{r['backbone']} {r['module']} {r['curve_points']}" for r, _ in rep))


if __name__ == "__main__":
    main()
