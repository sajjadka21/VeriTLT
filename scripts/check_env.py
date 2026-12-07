"""Check the current Python for everything VeriTlT needs. Installs nothing.

    python scripts\\check_env.py
"""
import importlib
import platform
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # finds veritlt without pip install

print(f"Python {platform.python_version()}  ({sys.executable})")

need = {  # module -> (pip name, needed for)
    "pandas": ("pandas", "core"), "numpy": ("numpy", "core"), "tqdm": ("tqdm", "core"),
    "yaml": ("pyyaml", "core"),
    "torch": ("torch", "XAI"), "transformers": ("transformers", "XAI"),
    "huggingface_hub": ("huggingface_hub", "model download"),
}
missing = []
for mod, (pip_name, why) in need.items():
    try:
        m = importlib.import_module(mod)
        print(f"  OK       {mod:16s} {getattr(m, '__version__', '')}")
    except Exception:
        print(f"  MISSING  {mod:16s} ({why})")
        missing.append(pip_name)

try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  GPU      {p.name}, {p.total_memory / 2**30:.1f} GB, CUDA {torch.version.cuda}")
    else:
        print("  GPU      NOT visible to torch (CPU build of torch, or driver issue)")
        missing.append("torch-cuda")
except ImportError:
    pass

try:
    import veritlt  # noqa: F401
    print("  OK       veritlt package")
except ImportError:
    print("  MISSING  veritlt source (expected in src/veritlt)")
    missing.append("veritlt")

print("\nAll good." if not missing else "\nMissing: " + ", ".join(missing))
