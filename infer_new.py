

import argparse
import logging
import os
import warnings
from datetime import datetime
from PIL import Image
import random 
import cv2 
os.environ["NCCL_DEBUG"] = "WARNING"

import sys
import numpy as np
from transformers import AutoTokenizer, UMT5EncoderModel, Wav2Vec2ForCTC, Wav2Vec2Processor
import torch
import torch.nn as nn
import torch.distributed as dist
import safetensors.torch as sttorch
from pipelines.pipeline_wan_s2v import WanSpeechToVideoPipeline
from models.transformer_wan_s2v import WanS2VTransformer3DModel
from models.flow_match import FlowMatchScheduler
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES, WAN_CONFIGS
from wan.utils.utils import merge_video_audio, save_video, str2bool

from diffusers.models import AutoencoderKLWan 
# from diffusers.utils import logging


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

def merge_lora(pipeline, lora_state_dict, alpha=1.0):
    """
    Merge LoRA weights (A/B) into the pipeline's transformer, including new_patch_embedding.
    Assumes keys in lora_state_dict do NOT have the 'transformer.' prefix.
    """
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
                rank = lora_A.shape[0]
                A_flat = lora_A.flatten(1)
                B_flat = lora_B.view(lora_B.shape[0], lora_B.shape[1])
                update = (B_flat @ A_flat).view_as(target_weight) * (alpha / rank)
                target_weight += update.to(target_weight.device, dtype=target_weight.dtype)

            else:
                target_key = base_key + ".weight"
                target_weight = param_dict.get(target_key, None)
                if target_weight is None:
                    skipped.append((base_key, "target weight not found"))
                    continue

                rank = lora_A.shape[0]
                update = (lora_B @ lora_A) * (alpha / rank)
                target_weight += update.to(target_weight.device, dtype=target_weight.dtype)

            merged.append(base_key)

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
        # action="store_true",
        default=True,
        help="Whether to use FSDP for T5.")
    parser.add_argument(
        "--t5_cpu",
        action="store_true",
        default=False,
        help="Whether to place T5 model on CPU.")
    parser.add_argument(
        "--dit_fsdp",
        # action="store_true",
        default=True,
        help="Whether to use FSDP for DiT.")
    parser.add_argument(
        "--save_file",
        type=str,
        default="/mnt/cfs/shanhai/zhouyang/s2v-diffusers/outputs/validation/checkpoint-step00002000.mp4",
        help="The file to save the generated video to.")
    parser.add_argument(
        "--prompt",
        type=str,
        default='A cartoon-style character is talking.',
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
        "--sample_steps", type=int, default=40, help="The sampling steps.")
    parser.add_argument(
        "--sample_shift",
        type=float,
        default=7,
        help="Sampling shift factor for flow matching schedulers.")
    parser.add_argument(
        "--sample_guide_scale",
        type=float,
        default=4.5,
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
        default="/mnt/cfs/shanhai/zhouyang/Wan2.2_1/examples/test_maorong/cartoon_audio_3.wav",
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
        default='/mnt/cfs/shanhai/zhouyang/converted_models'
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default='/mnt/cfs/shanhai/zhouyang/s2v-diffusers/outputs/lips_lora/checkpoint-step00002000/s2v.sft'
    )
    args = parser.parse_args()

    _validate_args(args)

    return args

def load_audio(audio_path):
    """加载音频（适配 diffusers 输入格式）"""
    import librosa
    audio, sr = librosa.load(audio_path, sr=16000)  # 16kHz 采样率（与模型匹配）
    return {"tensor": torch.from_numpy(audio), "sampling_rate": sr}


def generate(args):

    cfg = WAN_CONFIGS[args.task]
    if args.sample_steps is None:
        args.sample_steps = cfg.sample_steps
    print(f"!!!!!!!!!!!!!!!!!!!!{args.sample_steps}")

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

    noise_scheduler = FlowMatchScheduler(shift=7, sigma_min=0.0, extra_one_step=True)
    noise_scheduler.set_timesteps(1000, training=True)


    vae = AutoencoderKLWan.from_pretrained(
        args.model_path,
        subfolder="vae"
    ) 
    text_encoder = UMT5EncoderModel.from_pretrained(
        args.model_path,
        subfolder="text_encoder",
        torch_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        subfolder="tokenizer",
    ) 
    transformer = WanS2VTransformer3DModel.from_pretrained(
        args.model_path,
        subfolder="transformer_new",
        torch_dtype=torch.bfloat16
    )
    audio_encoder = Wav2Vec2ForCTC.from_pretrained(
        args.model_path,
        subfolder="audio_encoder"
    )
    audio_processor = Wav2Vec2Processor.from_pretrained(
        args.model_path,
        subfolder="audio_processor"
    )
    lora_state_dict = quick_cfs_load(args.lora_path, device="cpu", target_dtype=transformer.dtype)
    lora_state_dict = {k: v.to("cuda", dtype=transformer.dtype) for k, v in lora_state_dict.items()}
    
    pipe = WanSpeechToVideoPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
        audio_encoder=audio_encoder,
        audio_processor=audio_processor,
        scheduler=noise_scheduler,
    )
    
    lora_state_dict = {k.replace("transformer.", "", 1): v for k, v in lora_state_dict.items()}
    pipe = merge_lora(pipe, lora_state_dict)


    # # # 设置调度器（与原始 sample_solver 对应）
    # pipe.scheduler = FlowMatchScheduler(shift=7, sigma_min=0.0, extra_one_step=True)  
    # pipe.scheduler.set_timesteps(1000, training=True)
    
    input_kwargs = {
        # 基础参数（名称对应）
        "prompt": args.prompt,  
        "image": args.image,  ### 这个地方换成video，video代替噪声
        "audio": load_audio(args.audio)["tensor"],  
        "sampling_rate": 16000, 
        "num_inference_steps": 40,#args.sample_steps,  
        "guidance_scale": args.sample_guide_scale, 
        "width": SIZE_CONFIGS[args.size][0],
        "height": SIZE_CONFIGS[args.size][1],
        "generator": torch.Generator(device='cuda:0').manual_seed(args.base_seed),  # 原始 seed
        "size": MAX_AREA_CONFIGS[args.size]
    }

    # 生成视频
    logging.info("开始生成视频...")
    with torch.no_grad(), torch.autocast('cuda:0'):
        # video = pipe(**input_kwargs) 
        video = pipe.zy_forward(**input_kwargs)

    # if rank == 0:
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