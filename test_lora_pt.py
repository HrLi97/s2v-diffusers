# import torch
# import torch.nn as nn
# from models.pipeline_a2 import A2Pipeline, retrieve_latents, prompt_clean

# model_path = "/mnt/afs/fanruidi/projects/SkyReels-A2/checkpoints/checkpoints"

# pipe = A2Pipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16)
# pipe.to("cuda")


# print(pipe.transformer.patch_embedding.state_dict())

# lora_path = "/mnt/afs/fanruidi/projects/SkyReels-A2/outputs/my_first_experiment/a2.sft"

# lora_state_dict = pipe.lora_state_dict(lora_path)

# # transformer_lora_state_dict = {
# #     k.replace("transformer.", ""): v
# #     for k, v in lora_state_dict.items()
# #     if k.startswith("transformer.") and "lora" in k
# # }
# pipe.load_lora_into_transformer(
#     lora_state_dict, transformer=pipe.transformer, adapter_name="a2", _pipeline=pipe
# )
# pipe.set_adapters(["a2"], adapter_weights=[1.0])
# pipe.fuse_lora(components=["transformer"], lora_scale=1.0, adapter_names=["a2"])
# pipe.unload_lora_weights()

# print(pipe.transformer.patch_embedding.state_dict())

import os
import argparse
from safetensors.torch import load_file as safe_load_file
import torch

def load_state_dict(weight_path):
    if weight_path.endswith(".sft"):
        return safe_load_file(weight_path)
    else:
        return torch.load(weight_path, map_location="cpu")

def write_structure(state_dict, output_txt_path):
    with open(output_txt_path, "w") as f:
        f.write("LoRA Model Structure (sorted):\n")
        for name in sorted(state_dict.keys()):
            shape = tuple(state_dict[name].shape)
            f.write(f"{name}: {shape}\n")
    print(f"Structure written to: {output_txt_path}")

def main():
    parser = argparse.ArgumentParser(description="Write LoRA model structure to a text file.")
    parser.add_argument("--weights", type=str, default='/mnt/cfs/shanhai/fanruidi/projects/s2v-diffusers/outputs/lips_lora/checkpoint-step00002500/s2v.sft', help="Path to saved LoRA weights")
    parser.add_argument("--output", type=str, default= '/mnt/cfs/shanhai/fanruidi/projects/s2v-diffusers/outputs/lips_lora/checkpoint-step00002500/lora_para.txt', help="Path to output .txt file (default: <weights_basename>_structure.txt)")
    args = parser.parse_args()

    weight_path = args.weights
    output_txt = args.output or os.path.splitext(weight_path)[0] + "_structure.txt"

    state_dict = load_state_dict(weight_path)
    write_structure(state_dict, output_txt)

if __name__ == "__main__":
    main()
