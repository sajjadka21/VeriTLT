"""Fair NLI-Acc (each sentence linked to its OWN columns by the authors' linker) for the released LogicNLG test
outputs, so the self-linked column of the results table covers the baselines too, plus the test references.

    python scripts/nli_selflink_released.py            # -> outputs/eval_validation/legacy/nli_selflink.md
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from veritlt.eval import logicnlg_legacy as L  # noqa: E402
from veritlt.utils.gpu import limit_gpu  # noqa: E402

limit_gpu()

EXT, LN = ROOT / "external", ROOT / "external/LogicNLG"
CSV, REFS = ROOT / "data/raw/tabfact/all_csv", LN / "data/test_lm.json"
FILES = {
    "GPT-TabGen (sm)": "LogicNLG/outputs/GPT_gpt2_12.65.json",
    "GPT-Coarse-to-Fine (sm)": "LogicNLG/outputs/GPT_gpt2_C2F_13.35.json",
    "T5-base": "PLOG/model_outputs/logicnlg/t5-base.json",
    "PLoG (T5-base)": "PLOG/model_outputs/logicnlg/plog-t5-base.json",
    "T5-large": "PLOG/model_outputs/logicnlg/t5-large.json",
    "PLoG (T5-large, released file)": "PLOG/model_outputs/logicnlg/plog-t5-large.json",
    "BART-large": "PLOG/model_outputs/logicnlg/bart-large.json",
    "PLoG (BART-large)": "PLOG/model_outputs/logicnlg/plog-bart-large.json",
}
out = ROOT / "outputs/eval_validation/legacy"
out.mkdir(parents=True, exist_ok=True)
res_path = out / "nli_selflink.json"
res = json.load(open(res_path)) if res_path.exists() else {}
refs_file = ROOT / "data/processed/logicnlg/test_refs_as_output.json"
items = list(FILES.items()) + [("references (test)", str(refs_file))]
for name, rel in items:
    if name in res:
        continue
    f = Path(rel) if Path(rel).is_absolute() else EXT / rel
    links = L.link_outputs(f, CSV, workers=12)
    official = L.nli_acc(f, REFS, CSV, LN / "NLI_models/model_ep4.pt")
    selfl = L.nli_acc(f, REFS, CSV, LN / "NLI_models/model_ep4.pt", self_links=links)
    res[name] = {"nli_official": official, "nli_selflink": selfl}
    json.dump(res, open(res_path, "w"), indent=1)
    print(f"{name}: official {100 * official:.1f} | self-linked {100 * selfl:.1f}", flush=True)
lines = ["| system (released test output) | NLI-Acc official | NLI-Acc self-linked |", "|---|---|---|"]
lines += [f"| {n} | {100 * v['nli_official']:.1f} | {100 * v['nli_selflink']:.1f} |" for n, v in res.items()]
(out / "nli_selflink.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
