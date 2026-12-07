"""Run TlT's dataset fixes 1-3 (grammar disambiguation, hop_first, value cases).

Fix 4 (BERT 512-token filter) is skipped on purpose: our parser is an LLM
with a much longer context, so we keep those samples.

Usage (from repo root):
    python scripts/run_tlt_fixes.py external/tlt/Table2Logic
"""
import os
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "src" / "logic2text" / "utils"))
os.chdir(root)  # the fix scripts use paths relative to Table2Logic/

import add_sha1, fix_ambiguous_grammar, fix_dataset_grammar, fix_dataset_values  # noqa: E402

path = "./data/Logic2Text/original_data/"
print("Add sha1");                 path = add_sha1.run(path)
print("Fix 1: ambiguous grammar"); path = fix_ambiguous_grammar.run(path)
print("Fix 2: hop -> hop_first");  path = fix_dataset_grammar.run(path)
print("Fix 3: value cases");       path = fix_dataset_values.run(path)

out = Path("./data/Logic2Text/fixed")
out.mkdir(parents=True, exist_ok=True)
for f in os.listdir(path):
    if f.endswith(".json"):
        shutil.copy(os.path.join(path, f), out / f)
print("Done ->", out.resolve())
