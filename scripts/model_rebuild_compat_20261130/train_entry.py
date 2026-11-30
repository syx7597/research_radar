"""Run the frozen SFT module with the installed HF datasets package resolved first."""
import importlib.metadata
import importlib.util
from pathlib import Path
import runpy
import sys


def bind_installed_datasets():
    root = Path(__file__).resolve().parents[2]
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != root]
    import datasets
    expected = Path(importlib.metadata.distribution("datasets").locate_file("datasets/__init__.py")).resolve()
    if Path(datasets.__file__).resolve() != expected or not hasattr(datasets, "Dataset"):
        raise RuntimeError("The installed Hugging Face datasets package did not resolve")
    if importlib.metadata.version("datasets") != "5.2.0":
        raise RuntimeError("datasets version differs from the restored environment")
    sys.path.insert(0, str(root))
    module = "experiments.agent_feedback.train_sft"
    if Path(importlib.util.find_spec(module).origin).resolve() != root / "experiments/agent_feedback/train_sft.py":
        raise RuntimeError("Unexpected training module location")
    return {"module": module, "datasets_file": str(expected), "datasets_version": "5.2.0"}


if __name__ == "__main__":
    bind_installed_datasets()
    runpy.run_module("experiments.agent_feedback.train_sft", run_name="__main__", alter_sys=True)
