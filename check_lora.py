#!/usr/bin/env python3
"""
检查 LoRA safetensors (.sft/.safetensors) 或 pt/pth 文件中 lora 参数的数值并抽样打印具体值。

用法:
    python check_lora_sft.py /path/to/sft_file.sft --samples 8 --show-all False
"""
import argparse
import torch
import random
import math
import sys

try:
    from safetensors.torch import load_file as load_safetensors
except Exception:
    load_safetensors = None

def load_checkpoint(path):
    path = str(path)
    if path.endswith((".safetensors", ".sft")):
        if load_safetensors is None:
            raise RuntimeError("safetensors not installed. Install with: pip install safetensors")
        return load_safetensors(path, device="cpu")
    else:
        data = torch.load(path, map_location="cpu")
        # common wrappers
        if isinstance(data, dict):
            for k in ("state_dict", "model_state_dict", "state"):
                if k in data and isinstance(data[k], dict):
                    return data[k]
        if isinstance(data, dict):
            return data
        raise ValueError(f"Unsupported checkpoint object type: {type(data)}")

def summarize_tensor(t: torch.Tensor, sample_num=5):
    t_flat = t.flatten()
    numel = t_flat.numel()
    nonzero = int((t_flat != 0).sum().item()) if numel > 0 else 0
    is_all_zero = (nonzero == 0)
    # numeric stats
    try:
        t_f = t_flat.to(dtype=torch.float64)
        t_min = float(t_f.min().item()) if numel>0 else float("nan")
        t_max = float(t_f.max().item()) if numel>0 else float("nan")
        t_mean = float(t_f.mean().item()) if numel>0 else float("nan")
        t_std = float(t_f.std().item()) if numel>1 else 0.0
    except Exception:
        t_min = t_max = t_mean = t_std = float("nan")

    # sample values
    sample_num = min(sample_num, numel)
    samples = []
    if sample_num > 0:
        # deterministic-ish: use random.sample but convert to indices
        idxs = random.sample(range(numel), sample_num)
        for i in idxs:
            samples.append(float(t_flat[i].item()))
    return {
        "numel": numel,
        "nonzero": nonzero,
        "is_all_zero": is_all_zero,
        "min": t_min,
        "max": t_max,
        "mean": t_mean,
        "std": t_std,
        "samples": samples,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="path to sft / safetensors / .pt/.pth file")
    parser.add_argument("--samples", type=int, default=5, help="how many values to sample per tensor")
    parser.add_argument("--show-all", action="store_true", help="show all tensors (default: only those with 'lora' in name)")
    parser.add_argument("--max-items", type=int, default=200, help="max number of tensors to inspect (protects from huge checkpoints)")
    args = parser.parse_args()

    ckpt = load_checkpoint(args.path)
    if not isinstance(ckpt, dict):
        print("Loaded object is not a dict-like mapping.", file=sys.stderr)
        return

    # filter keys
    keys = sorted(ckpt.keys())
    if not args.show_all:
        keys = [k for k in keys if "lora" in k.lower()]
    if len(keys) == 0:
        print("No matching keys found (try --show-all to list everything).")
        return

    print(f"Found {len(keys)} matching tensors (showing up to {args.max_items})")
    total_zero = 0
    total_tensors = 0

    for i, key in enumerate(keys):
        if i >= args.max_items:
            print(f"... reached max-items ({args.max_items}), stopping listing.")
            break

        val = ckpt[key]
        # ensure tensor
        if not torch.is_tensor(val):
            try:
                val = torch.tensor(val)
            except Exception:
                print(f"[SKIP] {key}: not a tensor and cannot convert (type={type(val)})")
                continue

        s = summarize_tensor(val, sample_num=args.samples)
        total_tensors += 1
        if s["is_all_zero"]:
            total_zero += 1

        print("="*80)
        print(f"{i+1}. {key}")
        print(f"    shape={tuple(val.shape)}, dtype={val.dtype}, numel={s['numel']}")
        print(f"    nonzero={s['nonzero']} ({s['nonzero']/s['numel']:.3%} if numel>0 else 0)")
        print(f"    stats: min={s['min']}, max={s['max']}, mean={s['mean']}, std={s['std']}")
        print(f"    samples: {s['samples']}")
        if s["is_all_zero"]:
            print("    >>> ALL ZERO <<<")

    print("="*80)
    print(f"Inspected tensors: {total_tensors}, all-zero tensors: {total_zero}")

if __name__ == "__main__":
    main()

