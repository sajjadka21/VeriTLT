"""Download the models listed in configs/models.yaml into models/<name>.

Run on your own machine (Hugging Face is reachable there).
    python scripts/download_models.py --group xai              # only what the RTX 3060 test needs (1.4 GB)
    python scripts/download_models.py --group xai planner verifiers
    python scripts/download_models.py --group llm              # 7B backbone etc., for the RTX 3090 server
"""
import argparse
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load(open(ROOT / "configs/models.yaml"))

ap = argparse.ArgumentParser()
ap.add_argument("--group", nargs="+", default=["xai"], choices=list(cfg))
ap.add_argument("--local", action="store_true",
                help="also copy into models/<org>__<name> (for offline servers); default: Hugging Face cache only")
args = ap.parse_args()

done = set()
for g in args.group:
    for name, repo in cfg[g].items():
        if repo in done:
            continue
        target = ROOT / "models" / repo.replace("/", "__") if args.local else None
        print(f"[{g}] {repo}" + (f" -> {target}" if target else " -> Hugging Face cache"))
        snapshot_download(repo_id=repo, local_dir=str(target) if target else None,
                          allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model", "*.txt", "*.tiktoken", "*.py",
                                          "vocab*", "merges*", "tokenizer*"])
        done.add(repo)
print("Done. Configs use Hub ids, so the cached models are found automatically.")
