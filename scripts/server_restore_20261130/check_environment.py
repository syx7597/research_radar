"""Ordinary-account package/CUDA checks, with a tiny random-model gradient probe.

No research data, pretrained checkpoint, optimizer step, or training job is used.
"""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert os.geteuid() != 0 and pwd.getpwuid(os.geteuid()).pw_name == "yxsong"
    assert sys.platform == "linux" and sys.version_info[:2] == (3, 10)
    expected = {"torch": "2.6.0", "transformers": "5.18.0", "tokenizers": "0.23.2",
                "peft": "0.21.2", "accelerate": "1.15.0", "trl": "1.14.1"}
    versions = {name: importlib.metadata.version(name) for name in expected}
    assert all(versions[name].split("+")[0] == value for name, value in expected.items())
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if processes:
        raise RuntimeError("Compute jobs are present; postpone this probe")
    state = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True)
    for row in state.splitlines():
        index, memory, utilization = map(int, row.split(","))
        if memory > 128 or utilization > 5:
            raise RuntimeError("GPU not idle: " + str(index))
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, Trainer
    from peft import LoraConfig, get_peft_model
    from trl import GRPOConfig, GRPOTrainer
    started = time.monotonic()
    assert torch.cuda.is_available() and torch.cuda.device_count() == 4
    devices = []
    for index in range(4):
        value = torch.arange(4096, dtype=torch.float32, device=f"cuda:{index}")
        result = value * 2 + 1
        passed = torch.equal(result.cpu(), torch.arange(4096, dtype=torch.float32) * 2 + 1)
        torch.cuda.synchronize(index)
        assert passed
        with torch.cuda.device(index):
            bf16_supported = torch.cuda.is_bf16_supported()
        devices.append({"index": index, "name": torch.cuda.get_device_name(index),
                        "vector_result_matches": passed,
                        "bf16_supported": bf16_supported})
        del value, result
    torch.manual_seed(20261130)
    config = Qwen2Config(vocab_size=128, hidden_size=64, intermediate_size=128,
                        num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, max_position_embeddings=64)
    base = Qwen2ForCausalLM(config).to(device="cuda:0", dtype=torch.bfloat16)
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, task_type="CAUSAL_LM",
                                          target_modules=["q_proj", "v_proj"]))
    ids = torch.tensor([[4, 8, 12, 16, 20, 24, 28, 32]], device="cuda:0")
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    assert torch.isfinite(loss).item()
    loss.backward()
    grad_nonzero = sum(int(p.grad is not None and p.grad.abs().sum().item() > 0)
                       for p in model.parameters() if p.requires_grad)
    assert grad_nonzero > 0
    torch.cuda.synchronize(0)
    report = {"schema": "restored_environment_smoke_v1",
              "observed_utc": datetime.now(timezone.utc).isoformat(),
              "user": pwd.getpwuid(os.geteuid()).pw_name, "python": sys.version,
              "python_executable": sys.executable, "versions": versions,
              "torch_cuda_runtime": torch.version.cuda, "devices": devices,
              "tiny_random_qwen_lora": {"finite_loss": float(loss.detach()),
                                        "nonzero_gradient_tensors": grad_nonzero,
                                        "optimizer_steps": 0},
              "gpu_probe_wall_seconds": time.monotonic() - started,
              "real_checkpoints_loaded": False, "research_model_runs": 0,
              "training_jobs": 0, "passed": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
