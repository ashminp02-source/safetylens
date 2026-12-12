"""Phase 5 check: Python version, core packages, optional GPU stack."""
import importlib
import platform
import sys

print(f"Python   : {sys.version.split()[0]} ({platform.system()})")
print(f"Location : {sys.executable}")
ok = sys.version_info >= (3, 10)
print(f"  -> {'OK' if ok else 'NEED Python 3.10 or newer'}")

for pkg in ["pandas", "numpy", "sklearn", "streamlit", "plotly", "pyarrow"]:
    try:
        mod = importlib.import_module(pkg)
        print(f"{pkg:<10}: {getattr(mod, '__version__', '?')}")
    except ImportError as err:
        print(f"{pkg:<10}: FAILED TO IMPORT -> {err}")

print("\nOptional deep-learning stack (Phase 6+):")
try:
    import torch
    print(f"torch     : {torch.__version__}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU       : {p.name}, {p.total_memory / 1024**3:.1f} GB, CUDA {torch.version.cuda}")
    else:
        print("GPU       : not available to PyTorch (CPU build installed, or driver issue)")
except ImportError:
    print("torch     : not installed yet (see requirements-dl.txt)")
for pkg in ["ultralytics", "transformers", "sentence_transformers"]:
    try:
        mod = importlib.import_module(pkg)
        print(f"{pkg:<10}: {getattr(mod, '__version__', '?')}")
    except ImportError:
        print(f"{pkg:<10}: not installed yet")
