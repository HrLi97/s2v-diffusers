import argparse
import logging
import os
import sys
import warnings
from datetime import datetime
from PIL import Image
import random 
import cv2 
os.environ["NCCL_DEBUG"] = "WARNING"

import torch
import torch.nn as nn
import torch.distributed as dist
import safetensors.torch as sttorch
import numpy as np
from pipelines.pipeline_wan_s2v import WanSpeechToVideoPipeline
from diffusers import ( 
    UniPCMultistepScheduler
)
# from diffusers.utils import export_to_video
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES, WAN_CONFIGS
from wan.utils.utils import merge_video_audio, save_video, str2bool
from models.transformer_wan_s2v import WanS2VTransformer3DModel as CustomWanS2VTransformer3DModel

EXAMPLE_PROMPT = {
    "t2v-A14B": {
        "prompt":
            "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    },
    "i2v-A14B": {
        "prompt":
            "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.",
        "image":
            "examples/i2v_input.JPG",
    },
    "ti2v-5B": {
        "prompt":
            "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    },
    "s2v-14B": {
        "prompt":
            "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.",
        "image":
            "examples/i2v_input.JPG",
        "audio":
            "examples/talk.wav",
    },
}

def pack_weights(layers, prefix="transformer"):
    layers_weights = layers.state_dict() if isinstance(layers, torch.nn.Module) else layers
    layers_state_dict = {f"{prefix}.{module_name}": param for module_name, param in layers_weights.items()}
    return layers_state_dict

# def merge_lora(pipeline:WanSpeechToVideoPipeline, lora_state_dict):
#     if lora_state_dict:

#         # Load transformer LoRA weights
#         transformer_lora_state_dict = pack_weights(lora_state_dict)
#         pipeline.load_lora_into_transformer(
#             transformer_lora_state_dict, transformer=pipeline.transformer, adapter_name="default", _pipeline=pipeline
#         )
#         pipeline.set_adapters(["default"], adapter_weights=[1.0])
#         pipeline.fuse_lora(components=["transformer"], lora_scale=1.0, adapter_names=["default"])
#         pipeline.unload_lora_weights()

#         # Load norm layers if present 
#         NORM_LAYER_PREFIXES = ["norm_q", "norm_k", "norm_added_q", "norm_added_k"]
#         transformer_norm_layers_state_dict = {
#             k.replace("transformer.", ""): v
#             for k, v in lora_state_dict.items()
#             if k.startswith("transformer.") and any(norm_k in k for norm_k in NORM_LAYER_PREFIXES)
#         }

#         if transformer_norm_layers_state_dict:
#             print("[INFO] Loading normalization layers from state dict...")
#             transformer_state_dict = pipeline.transformer.state_dict()
#             transformer_keys = set(transformer_state_dict.keys())
#             state_dict_keys = set(transformer_norm_layers_state_dict.keys())
#             extra_keys = list(state_dict_keys - transformer_keys)

#             if extra_keys:
#                 print(f"[WARNING] Ignoring unsupported keys: {extra_keys}")
#                 for key in extra_keys:
#                     transformer_norm_layers_state_dict.pop(key)
#             pipeline.transformer.load_state_dict(transformer_norm_layers_state_dict, strict=False)
#         else:
#             print("[INFO] No normalization layers found in state dict")
#     return pipeline

def add_new_patch_embedding_to_transformer(pipeline, lora_state_dict):
    """
    动态添加 new_patch_embedding 到已加载的 transformer 中
    """
    # 从 LoRA 权重推断 new_patch_embedding 的参数
    lora_A_key = "new_patch_embedding.lora_A.weight"
    lora_B_key = "new_patch_embedding.lora_B.weight"
    
    if lora_A_key not in lora_state_dict or lora_B_key not in lora_state_dict:
        print("Warning: new_patch_embedding LoRA weights not found in state dict")
        return pipeline
    
    # 使用你提供的实际参数
    in_channels = 32
    out_channels = 5120
    patch_size = (1, 2, 2)
    kernel_size = patch_size
    stride = patch_size
    
    print(f"Creating new_patch_embedding with parameters:")
    print(f"  in_channels={in_channels}")
    print(f"  out_channels={out_channels}")
    print(f"  kernel_size={kernel_size}")
    print(f"  stride={stride}")
    
    # 创建 new_patch_embedding
    new_patch_embedding = nn.Conv3d(
        in_channels=in_channels,
        out_channels=out_channels, 
        kernel_size=kernel_size,
        stride=stride
    ).to(pipeline.transformer.device, dtype=pipeline.transformer.dtype)
    
    # 添加到 transformer
    pipeline.transformer.new_patch_embedding = new_patch_embedding
    
    print(f"Successfully added new_patch_embedding to transformer")
    print(f"new_patch_embedding weight shape: {new_patch_embedding.weight.shape}")
    
    # 验证模块确实被添加了
    print("Verifying new_patch_embedding was added:")
    if hasattr(pipeline.transformer, 'new_patch_embedding'):
        actual_module = getattr(pipeline.transformer, 'new_patch_embedding')
        print(f"  ✓ new_patch_embedding exists in transformer")
        print(f"  ✓ Weight shape: {actual_module.weight.shape}")
        print(f"  ✓ Device: {actual_module.weight.device}")
        print(f"  ✓ Dtype: {actual_module.weight.dtype}")
    else:
        print("  ✗ new_patch_embedding NOT found in transformer!")
    
    # 验证 LoRA 权重形状是否匹配
    lora_A = lora_state_dict[lora_A_key]
    lora_B = lora_state_dict[lora_B_key]
    print(f"LoRA A shape: {lora_A.shape}")
    print(f"LoRA B shape: {lora_B.shape}")
    print(f"Expected LoRA A shape: (rank, {in_channels * kernel_size[0] * kernel_size[1] * kernel_size[2]})")
    print(f"Expected LoRA B shape: ({out_channels}, rank)")
    
    return pipeline


def merge_lora_with_dynamic_addition(pipeline, lora_state_dict, alpha=1.0):
    """
    先添加缺失的模块，再进行 LoRA merge
    """
    # 先添加 new_patch_embedding
    pipeline = add_new_patch_embedding_to_transformer(pipeline, lora_state_dict)
    
    # 再进行正常的 LoRA merge
    param_dict = dict(pipeline.transformer.named_parameters())
    merged, skipped = [], []

    with torch.no_grad():
        for key, lora_A in lora_state_dict.items():
            if not key.endswith("lora_A.weight"):
                continue

            base_key = key[:-len(".lora_A.weight")]
            lora_B_key = base_key + ".lora_B.weight"

            if lora_B_key not in lora_state_dict:
                skipped.append((base_key, "missing B"))
                continue

            lora_B = lora_state_dict[lora_B_key]

            if base_key == "new_patch_embedding":
                target_weight = param_dict.get("new_patch_embedding.weight", None)
                if target_weight is None:
                    skipped.append((base_key, "target weight not found"))
                    continue

                # Conv3D merge
                try:
                    rank = lora_A.shape[0]
                    A_flat = lora_A.flatten(1)
                    B_flat = lora_B.view(lora_B.shape[0], lora_B.shape[1])
                    update = (B_flat @ A_flat).view_as(target_weight) * (alpha / rank)
                    target_weight += update.to(target_weight.device, dtype=target_weight.dtype)
                    merged.append(base_key)
                    print(f"Successfully merged {base_key}")
                except Exception as e:
                    skipped.append((base_key, f"merge failed: {str(e)}"))
                    continue

            else:
                target_key = base_key + ".weight"
                target_weight = param_dict.get(target_key, None)
                if target_weight is None:
                    skipped.append((base_key, "target weight not found"))
                    continue

                try:
                    rank = lora_A.shape[0]
                    update = (lora_B @ lora_A) * (alpha / rank)
                    target_weight += update.to(target_weight.device, dtype=target_weight.dtype)
                    merged.append(base_key)
                except Exception as e:
                    skipped.append((base_key, f"merge failed: {str(e)}"))
                    continue

    print(f"[SUMMARY] LoRA merge finished.")
    print(f"  - Merged layers: {len(merged)}")
    print(f"  - Skipped layers: {len(skipped)}")
    if merged:
        print("  ✔ Merged:")
        for name in merged:
            print(f"    {name}")
    if skipped:
        print("  ⚠ Skipped:")
        for name, reason in skipped:
            print(f"    {name} ({reason})")

    # 最终验证
    print("\n[FINAL VERIFICATION]")
    print("All patch embedding modules in transformer:")
    for name, module in pipeline.transformer.named_modules():
        if 'patch_embedding' in name:
            if hasattr(module, 'weight'):
                print(f"  {name}: {type(module)} - weight shape: {module.weight.shape}")
            else:
                print(f"  {name}: {type(module)} - no weight attribute")
    
    # 确保 new_patch_embedding 确实存在且参数正确
    if hasattr(pipeline.transformer, 'new_patch_embedding'):
        npe = pipeline.transformer.new_patch_embedding
        print(f"✓ new_patch_embedding final check:")
        print(f"  - Weight shape: {npe.weight.shape}")
        # print(f"  - Expected shape: torch.Size([{out_channels}, {in_channels}, 1, 2, 2])")
        print(f"  - Device: {npe.weight.device}")
        print(f"  - Dtype: {npe.weight.dtype}")
    else:
        print("✗ new_patch_embedding missing after merge!")

    return pipeline


def quick_cfs_load(lora_path, device="cpu", target_dtype=None):
    import tempfile
    import shutil
    
    with tempfile.NamedTemporaryFile(delete=True, suffix='.sft') as tmp_file:
        shutil.copy2(lora_path, tmp_file.name)
        state_dict = sttorch.load_file(tmp_file.name, device=device)
        
        if target_dtype is not None:
            state_dict = {k: v.to(target_dtype) for k, v in state_dict.items()}
        
        return state_dict

def _validate_args(args):
    # Basic check
    assert args.task in WAN_CONFIGS, f"Unsupport task: {args.task}"
    assert args.task in EXAMPLE_PROMPT, f"Unsupport task: {args.task}"

    if args.prompt is None:
        args.prompt = EXAMPLE_PROMPT[args.task]["prompt"]
    if args.image is None and "image" in EXAMPLE_PROMPT[args.task]:
        args.image = EXAMPLE_PROMPT[args.task]["image"]
    if args.audio is None and "audio" in EXAMPLE_PROMPT[args.task]:
        args.audio = EXAMPLE_PROMPT[args.task]["audio"]

    if args.task == "i2v-A14B":
        assert args.image is not None, "Please specify the image path for i2v."

    cfg = WAN_CONFIGS[args.task]

    if args.sample_steps is None:
        args.sample_steps = cfg.sample_steps

    if args.sample_shift is None:
        args.sample_shift = cfg.sample_shift

    if args.sample_guide_scale is None:
        args.sample_guide_scale = cfg.sample_guide_scale

    if args.frame_num is None:
        args.frame_num = cfg.frame_num

    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(
        0, sys.maxsize)
    # Size check
    if not 's2v' in args.task:
        assert args.size in SUPPORTED_SIZES[
            args.
            task], f"Unsupport size {args.size} for task {args.task}, supported sizes are: {', '.join(SUPPORTED_SIZES[args.task])}"


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a image or video from a text prompt or image using Wan"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="s2v-14B",
        choices=list(WAN_CONFIGS.keys()),
        help="The task to run.")
    parser.add_argument(
        "--size",
        type=str,
        default="1024*704",
        choices=list(SIZE_CONFIGS.keys()),
        help="The area (width*height) of the generated video. For the I2V task, the aspect ratio of the output video will follow that of the input image."
    )
    parser.add_argument(
        "--frame_num",
        type=int,
        default=None,
        help="How many frames of video are generated. The number should be 4n+1"
    )
    parser.add_argument(
        "--offload_model",
        type=str2bool,
        default=None,
        help="Whether to offload the model to CPU after each model forward, reducing GPU memory usage."
    )
    parser.add_argument(
        "--ulysses_size",
        type=int,
        default=1,
        help="The size of the ulysses parallelism in DiT.")
    parser.add_argument(
        "--t5_fsdp",
        action="store_true",
        default=False,
        help="Whether to use FSDP for T5.")
    parser.add_argument(
        "--t5_cpu",
        action="store_true",
        default=False,
        help="Whether to place T5 model on CPU.")
    parser.add_argument(
        "--dit_fsdp",
        action="store_true",
        default=False,
        help="Whether to use FSDP for DiT.")
    parser.add_argument(
        "--save_file",
        type=str,
        default="/mnt/cfs/shanhai/fanruidi/projects/s2v-diffusers/outputs/validation/checkpoint-step00002500.mp4",
        help="The file to save the generated video to.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="A cartoon-style character is talking.",
        help="The prompt to generate the video from.")
    parser.add_argument(
        "--use_prompt_extend",
        action="store_true",
        default=False,
        help="Whether to use prompt extend.")
    parser.add_argument(
        "--prompt_extend_method",
        type=str,
        default="local_qwen",
        choices=["dashscope", "local_qwen"],
        help="The prompt extend method to use.")
    parser.add_argument(
        "--prompt_extend_model",
        type=str,
        default=None,
        help="The prompt extend model to use.")
    parser.add_argument(
        "--prompt_extend_target_lang",
        type=str,
        default="zh",
        choices=["zh", "en"],
        help="The target language of prompt extend.")
    parser.add_argument(
        "--base_seed",
        type=int,
        default=-1,
        help="The seed to use for generating the video.")
    parser.add_argument(
        "--image",
        type=str,
        default="/mnt/cfs/shanhai/zhouyang/Wan2.2_1/examples/test_maorong/cartoon_video_4.mp4",
        help="The image to generate the video from.")
    parser.add_argument(
        "--sample_solver",
        type=str,
        default='unipc',
        choices=['unipc', 'dpm++'],
        help="The solver used to sample.")
    parser.add_argument(
        "--sample_steps", type=int, default=None, help="The sampling steps.")
    parser.add_argument(
        "--sample_shift",
        type=float,
        default=None,
        help="Sampling shift factor for flow matching schedulers.")
    parser.add_argument(
        "--sample_guide_scale",
        type=float,
        default=None,
        help="Classifier free guidance scale.")
    parser.add_argument(
        "--convert_model_dtype",
        action="store_true",
        default=False,
        help="Whether to convert model paramerters dtype.")

    # following args only works for s2v
    parser.add_argument(
        "--num_clip",
        type=int,
        default=None,
        help="Number of video clips to generate, the whole video will not exceed the length of audio."
    )
    parser.add_argument(
        "--audio",
        type=str,
        default="/mnt/cfs/shanhai/zhouyang/Wan2.2_1/examples/cat_2.wav",
        help="Path to the audio file, e.g. wav, mp3")
    parser.add_argument(
        "--pose_video",
        type=str,
        default=None,
        help="Provide Dw-pose sequence to do Pose Driven")
    parser.add_argument(
        "--start_from_ref",
        action="store_true",
        default=False,
        help="whether set the reference image as the starting point for generation"
    )
    parser.add_argument(
        "--infer_frames",
        type=int,
        default=80,
        help="Number of frames per clip, 48 or 80 or others (must be multiple of 4) for 14B s2v"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default='/mnt/cfs/shanhai/zhouyang/diffusers/converted_models'
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default='/mnt/cfs/shanhai/fanruidi/projects/s2v-diffusers/outputs/lips_lora/checkpoint-step00002500/s2v.sft'
    )
    args = parser.parse_args()

    _validate_args(args)

    return args


def _init_logging(rank):
    # logging
    if rank == 0:
        # set format
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s: %(message)s",
            handlers=[logging.StreamHandler(stream=sys.stdout)])
    else:
        logging.basicConfig(level=logging.ERROR)


def load_audio(audio_path):
    """加载音频（适配 diffusers 输入格式）"""
    import librosa
    audio, sr = librosa.load(audio_path, sr=16000)  # 16kHz 采样率（与模型匹配）
    return {"tensor": torch.from_numpy(audio), "sampling_rate": sr}


def generate(args):
    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = local_rank
    # print(device)
    _init_logging(rank)

    if args.offload_model is None:
        args.offload_model = False if world_size > 1 else True
        logging.info(
            f"offload_model is not specified, set to {args.offload_model}.")
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size)
    cfg = WAN_CONFIGS[args.task]
    if args.sample_steps is None:
        args.sample_steps = cfg.sample_steps

    if args.sample_shift is None:
        args.sample_shift = cfg.sample_shift

    if args.sample_guide_scale is None:
        args.sample_guide_scale = cfg.sample_guide_scale

    if args.frame_num is None:
        args.frame_num = cfg.frame_num

    args.base_seed = args.base_seed if args.base_seed >= 0 else random.randint(
        0, sys.maxsize)
    
    # 加载模型
    logging.info(f"从 {args.model_path} 加载模型...")

    lora_state_dict = quick_cfs_load(args.lora_path, device="cpu", target_dtype=torch.float16)
    lora_state_dict = {k: v.to("cuda", dtype=torch.float16) for k, v in lora_state_dict.items()}

    # pipe = WanSpeechToVideoPipeline.from_pretrained(
    #     args.model_path,
    #     torch_dtype=torch.float16,
    #     device_map="cuda"
    # )
    # custom_transformer = CustomWanS2VTransformer3DModel.from_pretrained(
    #     args.model_path,
    #     subfolder="transformer",
    #     torch_dtype=torch.float16
    # ).to("cuda")
    # pipe.transformer = custom_transformer

    # pipe = pipe.to(device)
    lora_state_dict = {k.replace("transformer.", "", 1): v for k, v in lora_state_dict.items()}
    print("LoRA state dict keys containing 'new_patch_embedding':")
    for key in lora_state_dict.keys():
        if 'new_patch_embedding' in key:
            print(f"  {key}: {lora_state_dict[key].shape}")

    pipe = merge_lora_with_dynamic_addition(pipe, lora_state_dict)

    # # 设置调度器（与原始 sample_solver 对应）
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    # video_frames = read_video_cv2(args.image)
    # print(video_frames[0].shape, video_frames[0].dtype)
    input_kwargs = {
        # 基础参数（名称对应）
        "prompt": args.prompt,  
        "image": args.image,  ### 这个地方换成video，video代替噪声
        "audio": load_audio(args.audio)["tensor"],  
        "sampling_rate": 16000, 
        "num_inference_steps": args.sample_steps,  
        "guidance_scale": args.sample_guide_scale, 
        "width": SIZE_CONFIGS[args.size][0],
        "height": SIZE_CONFIGS[args.size][1],
        "generator": torch.Generator(device=device).manual_seed(args.base_seed),  # 原始 seed
        "size": MAX_AREA_CONFIGS[args.size]
    }

    # # 任务特定输入
    # input_kwargs["audio_path"] = load_audio(args.audio)
    # input_kwargs["ref_image_path"] = Image.open(args.image).convert("RGB")

    # 生成视频
    logging.info("开始生成视频...")
    with torch.autocast(f"cuda:{device}"):
        video = pipe.zy_forward(**input_kwargs)

    if rank == 0:
        if args.save_file is None:
            formatted_time = datetime.now().strftime("%Y%m%d_%H%M%S")
            formatted_prompt = args.prompt.replace(" ", "_").replace("/",
                                                                     "_")[:50]
            suffix = '.mp4'
            args.save_file = f"{args.task}_{args.size.replace('*','x') if sys.platform=='win32' else args.size}_{args.ulysses_size}_{formatted_prompt}_{formatted_time}" + suffix

        logging.info(f"Saving generated video to {args.save_file}")
        save_video(
            tensor=video[None],
            save_file=args.save_file,
            fps=cfg.sample_fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1))
        if "s2v" in args.task:
            merge_video_audio(video_path=args.save_file, audio_path=args.audio)
    del video

    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    logging.info("Finished.")


def read_video_cv2(video_path: str):
    # Open the video file
    cap = cv2.VideoCapture(video_path)

    # Check if the video was opened successfully
    if not cap.isOpened():
        print("Error: Could not open video.")
        return np.array([])

    frames = []

    while True:
        # Read a frame
        ret, frame = cap.read()

        # If frame is read correctly ret is True
        if not ret:
            break

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frames.append(frame_rgb)

    # Release the video capture object
    cap.release()

    return np.array(frames)
    

if __name__ == "__main__":
    args = _parse_args()
    generate(args)