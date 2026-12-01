"""Resolve the installed HF datasets package before the unchanged domain trainer.

The explicit CPU check exercises a Trainer data loader with actual packed
training examples; it does not load pretrained weights or execute a model.
"""
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

MODULE = "experiments.radar_domain.table_training"


def bind_installed_datasets():
    root = Path(__file__).resolve().parents[2]
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != root]
    import datasets
    expected = Path(importlib.metadata.distribution("datasets").locate_file("datasets/__init__.py")).resolve()
    if Path(datasets.__file__).resolve() != expected or not hasattr(datasets, "Dataset"):
        raise RuntimeError("Installed HF datasets did not resolve")
    if importlib.metadata.version("datasets") != "5.2.0":
        raise RuntimeError("Use the restored datasets version")
    sys.path.insert(0, str(root))
    if Path(importlib.util.find_spec(MODULE).origin).resolve() != root / "experiments/radar_domain/table_training.py":
        raise RuntimeError("Unexpected domain training implementation")
    return {"module": MODULE, "datasets_file": str(expected), "datasets_version": "5.2.0"}


def cpu_check(destination, identity):
    import tempfile
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, Trainer, TrainingArguments
    from experiments.radar_domain.table_training import verify_preparation, sha
    path = Path("data/radar_domain_recovery_v2/runtime_readiness_20261108/initial_v5/preparation.json")
    prepared, examples = verify_preparation(path)
    rows = examples["I"][:2]

    class Dataset(torch.utils.data.Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, index): return rows[index]

    def collate(batch):
        length = max(len(r["input_ids"]) for r in batch)
        return {"input_ids": torch.tensor([r["input_ids"] + [0] * (length-len(r["input_ids"])) for r in batch]),
                "labels": torch.tensor([r["labels"] + [-100] * (length-len(r["labels"])) for r in batch])}

    # A tiny random architecture only supplies Trainer's model interface.
    # No forward pass is requested, so actual packed token IDs remain intact.
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=16, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=16))
    with tempfile.TemporaryDirectory(prefix="radar_cpu_loader_") as folder:
        args = TrainingArguments(output_dir=folder, use_cpu=True, per_device_train_batch_size=2,
            report_to="none", dataloader_num_workers=0, dataloader_pin_memory=False, remove_unused_columns=False)
        trainer = Trainer(model=model, args=args, train_dataset=Dataset(), data_collator=collate)
        batch = next(iter(trainer.get_train_dataloader()))
        assert batch["input_ids"].device.type == "cpu"
        assert sorted(int(x) for x in batch["labels"].ne(-100).sum(dim=1)) == sorted(r["supervised_tokens"] for r in rows)
    assert not torch.cuda.is_initialized()
    result = {"date": "2026-12-01", "status": "passed", "evidence_kind": "cpu_data_loader_check",
              "identity": identity, "python": sys.version.split()[0], "torch": torch.__version__,
              "preparation_sha256": sha(path), "initial_summary": prepared["arms"]["I"],
              "actual_training_examples_loaded": 2, "pretrained_model_loaded": False,
              "model_forward_calls": 0, "optimizer_steps": 0, "cuda_initialized": False,
              "entry_sha256": sha(__file__), "training_code_sha256": sha("experiments/radar_domain/table_training.py")}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2); stream.write("\n")
    print(json.dumps({"status": "passed", "records_verified": prepared["arms"]["I"]["records"], "cuda_initialized": False}))


if __name__ == "__main__":
    checking = len(sys.argv) > 1 and sys.argv[1] == "--cpu-check"
    if checking:
        if len(sys.argv) != 3: raise ValueError("Use --cpu-check <new report.json>")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    identity = bind_installed_datasets()
    if checking:
        cpu_check(Path(sys.argv[2]), identity)
    else:
        runpy.run_module(MODULE, run_name="__main__", alter_sys=True)
