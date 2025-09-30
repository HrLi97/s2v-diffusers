from icecream import ic, install

install()
ic.configureOutput(includeContext=True)

import sys
import gc
import json
import logging
import math
import os
import typing
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
import random
import shutil
from PIL import Image
import numpy as np
import cv2
import re
import random
from moviepy import ImageSequenceClip, AudioFileClip
from transformers.pipelines.automatic_speech_recognition import ffmpeg_read
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
import face_alignment
import diffusers
import pyrallis
import torch
import torch.nn as nn
import torch.nn.functional as F
# import torchvision.transforms.v2 as transforms
from torchvision import transforms
import transformers
from transformers import UMT5EncoderModel, AutoTokenizer, CLIPImageProcessor, CLIPVisionModel
from einops import rearrange, repeat
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs, ProjectConfiguration, set_seed
# from diffusers import UniPCMultistepScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from diffusers.utils.torch_utils import is_compiled_module
from diffusers.utils.torch_utils import randn_tensor
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from tqdm.auto import tqdm

from config import Config  # isort:skip
from optim import get_optimizer, max_gradient  # isort: skip
# from rtmlib import Wholebody
from ema import EMAModel  # isort: skip
from diffusers.models import AutoencoderKLWan
# from diffusers.schedulers import UniPCMultistepScheduler
from dataloading.datasets_1 import BaseDataset
# from dataloading import utils
from models.transformer_wan_s2v import WanS2VTransformer3DModel as CustomWanS2VTransformer3DModel
# from models.autoencoder_kl_wan import AutoencoderKLWan
from models.flow_match import FlowMatchScheduler
from utils_inference.memory import offload_tools
from pipelines.pipeline_wan_s2v import WanSpeechToVideoPipeline, prompt_clean, retrieve_latents
# from pipelines.audio_to_features_whisper import AudioFeaturePipeline
# from utils.communications import broadcast, sp_parallel_dataloader_wrapper



NORM_LAYER_PREFIXES = ["norm_q", "norm_k", "norm_added_q", "norm_added_k"]
MAX_INFER_LEN = 81  # max generate frames
SUB_CLIP_LEN = 81
FPS = 25
SIDE = 640

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d:%(funcName)s] %(message)s",
    force=True,
    handlers=[logging.StreamHandler()],
)
warnings.filterwarnings("ignore")  # ignore warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


logger = get_logger(__name__)

def bytes_to_gigabytes(x: int) -> float:
    if x is not None:
        return x / 1024**3
    
def free_memory() -> None:
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def get_memory_statistics(precision: int = 3) -> typing.Dict[str, typing.Any]:
    memory_allocated = None
    memory_reserved = None
    max_memory_allocated = None
    max_memory_reserved = None

    if torch.cuda.is_available():
        device = torch.cuda.current_device()
        memory_allocated = torch.cuda.memory_allocated(device)
        memory_reserved = torch.cuda.memory_reserved(device)
        max_memory_allocated = torch.cuda.max_memory_allocated(device)
        max_memory_reserved = torch.cuda.max_memory_reserved(device)

    elif torch.backends.mps.is_available():
        memory_allocated = torch.mps.current_allocated_memory()

    else:
        logger.warning("No CUDA, MPS, or ROCm device found. Memory statistics are not available.")

    return {
        "memory_allocated": round(bytes_to_gigabytes(memory_allocated), ndigits=precision),
        "memory_reserved": round(bytes_to_gigabytes(memory_reserved), ndigits=precision),
        "max_memory_allocated": round(bytes_to_gigabytes(max_memory_allocated), ndigits=precision),
        "max_memory_reserved": round(bytes_to_gigabytes(max_memory_reserved), ndigits=precision),
    }


def get_nb_trainable_parameters(mod: torch.nn.Module):
    r"""
    Returns the number of trainable parameters and number of all parameters in the model.
    """
    # note: same as PeftModel.get_nb_trainable_parameters
    trainable_params = 0
    all_param = 0
    for _, param in mod.named_parameters():
        num_params = param.numel()
        # if using DS Zero 3 and the weights are initialized empty
        if num_params == 0 and hasattr(param, "ds_numel"):
            num_params = param.ds_numel

        # Due to the design of 4bit linear layers from bitsandbytes
        # one needs to multiply the number of parameters by 2 to get
        # the correct number of parameters
        if param.__class__.__name__ == "Params4bit":
            num_params = num_params * 2

        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params

    return trainable_params, all_param

def get_noisy_model_input_and_timesteps(
    cfg: Config, latents, noise, noise_scheduler, device, weight_dtype, scheduler_sigmas, generator=None
):
    batch_size = latents.size(0)
    if cfg.hparams.flow_match.timestep_sampling == "uniform":
        sigmas = torch.rand((batch_size,), device=device, generator=generator)
    elif cfg.hparams.flow_match.timestep_sampling == "sigmoid":
        # imported from cloneofsimo's minRF trainer: https://github.com/cloneofsimo/minRF
        # also used by: https://github.com/XLabs-AI/x-flux/tree/main
        # and: https://github.com/kohya-ss/sd-scripts/commit/8a0f12dde812994ec3facdcdb7c08b362dbceb0f
        sigmas = torch.sigmoid(
            cfg.hparams.flow_match.sigmoid_scale * torch.randn((batch_size,), device=device, generator=generator)
        )
    elif cfg.hparams.flow_match.timestep_sampling == "logit_normal":
        sigmas = torch.normal(
            cfg.hparams.flow_match.logit_mean,
            cfg.hparams.flow_match.logit_std,
            size=(batch_size,),
            device=device,
            generator=generator,
        )
        sigmas = torch.sigmoid(cfg.hparams.flow_match.sigmoid_scale * sigmas)

    if cfg.hparams.flow_match.discrete_flow_shift is not None and cfg.hparams.flow_match.discrete_flow_shift > 0:
        sigmas = (sigmas * cfg.hparams.flow_match.discrete_flow_shift) / (
            1 + (cfg.hparams.flow_match.discrete_flow_shift - 1) * sigmas
        )
    if cfg.experiment.sp_size > 1:
        # Make sure that the sigmas are the same across all sp processes.
        broadcast(sigmas)
    timesteps, sigmas = (sigmas * 1000.0).long(), sigmas.view(-1, 1, 1, 1, 1)
    noisy_model_input = (1.0 - sigmas) * latents + sigmas * noise
    return noisy_model_input, timesteps

# def prepare_latents(
#     vae: AutoencoderKLWan,
#     image_or_video: torch.Tensor,
#     device: Optional[torch.device] = None,
#     dtype: Optional[torch.dtype] = None,
#     generator: Optional[torch.Generator] = None,
# ) -> torch.Tensor:
#     device = device or vae.device
#     dtype = dtype or vae.dtype

#     image_or_video = image_or_video.to(device=device, dtype=vae.dtype)
#     latents_mean = (
#         torch.tensor(vae.config.latents_mean)
#         .view(1, vae.config.z_dim, 1, 1, 1)
#         .to(device, vae.dtype)
#     )
#     latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(
#         device, vae.dtype
#     )
#     latents = retrieve_latents(vae.encode(image_or_video), latents_mean, latents_std, generator, sample_mode="argmax")

#     latents = latents.to(dtype=dtype)
#     return latents
def read_last_n_frames(video_path, n_frames, target_fps=16, reverse=False):
    """
    Read the last `n_frames` from a video at the specified frame rate.

    Parameters:
        video_path (str): Path to the video file.
        n_frames (int): Number of frames to read.
        target_fps (int, optional): Target sampling frame rate. Defaults to 16.
        reverse (bool, optional): Whether to read frames in reverse order.
                                If True, reads the first `n_frames` instead of the last ones.

    Returns:
        np.ndarray: A NumPy array of shape [n_frames, H, W, 3], representing the sampled video frames.
    """
    vr = VideoReader(video_path)
    original_fps = vr.get_avg_fps()
    total_frames = len(vr)

    interval = max(1, round(original_fps / target_fps))

    required_span = (n_frames - 1) * interval

    start_frame = max(0, total_frames - required_span - 1) if not reverse else 0

    sampled_indices = []
    for i in range(n_frames):
        indice = start_frame + i * interval
        if indice >= total_frames:
            break
        else:
            sampled_indices.append(indice)

    return vr.get_batch(sampled_indices).asnumpy()

def load_pose_condition(pose_video, num_chunks, num_frames_per_chunk, size, sampling_fps, vae, device, dtype):
    HEIGHT, WIDTH = size
    if pose_video is not None:
        pose_seq = read_last_n_frames(
            pose_video, n_frames=num_frames_per_chunk * num_chunks, target_fps=sampling_fps, reverse=True
        )

        resize_opreat = transforms.Resize(min(HEIGHT, WIDTH))
        crop_opreat = transforms.CenterCrop((HEIGHT, WIDTH))

        cond_tensor = torch.from_numpy(pose_seq)
        cond_tensor = cond_tensor.permute(0, 3, 1, 2) / 255.0 * 2 - 1.0
        cond_tensor = crop_opreat(resize_opreat(cond_tensor)).permute(1, 0, 2, 3).unsqueeze(0)

        padding_frame_num = num_chunks * num_frames_per_chunk - cond_tensor.shape[2]
        cond_tensor = torch.cat([cond_tensor, -torch.ones([1, 3, padding_frame_num, HEIGHT, WIDTH])], dim=2)

        cond_tensors = torch.chunk(cond_tensor, num_chunks, dim=2)
    else:
        cond_tensors = [-torch.ones([1, 3, num_frames_per_chunk, HEIGHT, WIDTH])]

    pose_condition = []
    for cond in cond_tensors:
        cond = torch.cat([cond[:, :, 0:1], cond], dim=2)
        cond = cond.to(dtype=vae.dtype, device=vae.device)
        cond_lat = retrieve_latents(vae.encode(cond), sample_mode="argmax")[:, :, 1:]
        pose_condition.append(cond_lat)

    return pose_condition

def prepare_latents(
    vae: AutoencoderKLWan,
    video: torch.Tensor,  # input video (B, 3, T, H, W)
    batch_size: int = 1,
    latent_motion_frames: int = 19, 
    num_channels_latents: int = 16,
    num_frames_per_chunk: int = 81,
    motion_frames: int = 73,
    vae_scale_factor_temporal: int = 4,
    vae_scale_factor_spatial: int = 8,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
    pose_video: Optional[List[Image.Image]] = None,
    init_first_frame: bool = False,
    num_chunks: int = 1,
    sampling_fps: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    v2v prepare_latents:
    - video -> VAE -> vid_latents
    - first frame -> VAE -> latent_condition
    - generate motion_latents, videos_last_frames, pose_condition
    """
    height, width = video.shape[3], video.shape[4]
    # latents
    num_latent_frames = (num_frames_per_chunk + 3 + motion_frames) // vae_scale_factor_temporal - latent_motion_frames
    latent_height = height // vae_scale_factor_spatial
    latent_width = width // vae_scale_factor_spatial
    noise_shape = (batch_size, num_channels_latents, num_latent_frames, latent_height, latent_width)

    if isinstance(generator, list) and len(generator) != batch_size:
        raise ValueError(
            f"Got {len(generator)} generators for batch size {batch_size}."
        )

    latents = randn_tensor(noise_shape, generator=generator, device=device, dtype=dtype)
    for model in [vae.encoder, vae.quant_conv]:
        offload_tools.cuda_module(model, device=device, contain_sub=True)
    latents_mean = (torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(device=device, dtype=dtype))
    latents_std = 1.0 / (torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(device=device, dtype=dtype))

    # video encoding -> vid_latents
    video = video.to(device=device, dtype=vae.dtype)  # (B, 3, T, H, W)
    posterior = vae.encode(video)
    vid_latents = retrieve_latents(posterior, sample_mode="argmax")  # (B, C_lat, T//4, H/8, W/8)
    vid_latents = (vid_latents - latents_mean) * latents_std

    # first frame encoding -> latent_condition
    first_frame = video[:, :, 0:1, :, :]  # (B, 3, 1, H, W)
    latent_condition = retrieve_latents(vae.encode(first_frame), sample_mode="argmax")
    latent_condition = (latent_condition - latents_mean) * latents_std 

    # motion_latents & videos_last_frames
    motion_pixels = torch.zeros(
        [batch_size, 3, motion_frames, height, width],
        dtype=vae.dtype,
        device=device,
    )
    
    pose_condition = load_pose_condition(
        pose_video, num_chunks, num_frames_per_chunk, (height, width), sampling_fps, vae, device, dtype
    )

    # Encode motion latents
    if init_first_frame:
        drop_first_motion = False
        motion_pixels[:, :, -6:] = latent_condition

    videos_last_frames = motion_pixels.detach()
    motion_latents = torch.stack(
            [retrieve_latents(
                vae.encode(motion_pixels)
            )]
        ).squeeze(0)
    for model in [vae.encoder, vae.quant_conv]:
        offload_tools.offload_module(module=model)
    return latents, vid_latents, latent_condition, videos_last_frames, motion_latents, pose_condition



def get_t5_prompt_embeds(
    text_encoder: UMT5EncoderModel,
    tokenizer: AutoTokenizer,
    prompt: Union[str, List[str]],
    num_videos_per_prompt: int = 1,
    max_sequence_length: int = 512,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    device = device or text_encoder.device
    dtype = dtype or text_encoder.dtype
    prompt = [prompt] if isinstance(prompt, str) else prompt
    prompt = [prompt_clean(u) for u in prompt]
    batch_size = len(prompt)

    text_inputs = tokenizer(
        prompt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
    seq_lens = mask.gt(0).sum(dim=1).long()
    prompt_embeds = text_encoder(text_input_ids.to(device), mask.to(device)).last_hidden_state
    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
    prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
    prompt_embeds = torch.stack(
        [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0
    )

    # duplicate text embeddings for each generation per prompt, using mps friendly method
    _, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

    return prompt_embeds


def pack_weights(layers, prefix="transformer"):
    layers_weights = layers.state_dict() if isinstance(layers, torch.nn.Module) else layers
    layers_state_dict = {f"{prefix}.{module_name}": param for module_name, param in layers_weights.items()}
    return layers_state_dict

def merge_lora(pipeline:WanSpeechToVideoPipeline, lora_state_dict):
    if lora_state_dict:

        # Load transformer LoRA weights
        transformer_lora_state_dict = pack_weights(lora_state_dict)
        pipeline.load_lora_into_transformer(
            transformer_lora_state_dict, transformer=pipeline.transformer, adapter_name="s2v", _pipeline=pipeline
        )
        pipeline.set_adapters(["s2v"], adapter_weights=[1.0])
        pipeline.fuse_lora(components=["transformer"], lora_scale=1.0, adapter_names=["s2v"])
        pipeline.unload_lora_weights()

        # Load norm layers if present 
        NORM_LAYER_PREFIXES = ["norm_q", "norm_k", "norm_added_q", "norm_added_k"]
        transformer_norm_layers_state_dict = {
            k.replace("transformer.", ""): v
            for k, v in lora_state_dict.items()
            if k.startswith("transformer.") and any(norm_k in k for norm_k in NORM_LAYER_PREFIXES)
        }

        if transformer_norm_layers_state_dict:
            print("[INFO] Loading normalization layers from state dict...")
            transformer_state_dict = pipeline.transformer.state_dict()
            transformer_keys = set(transformer_state_dict.keys())
            state_dict_keys = set(transformer_norm_layers_state_dict.keys())
            extra_keys = list(state_dict_keys - transformer_keys)

            if extra_keys:
                print(f"[WARNING] Ignoring unsupported keys: {extra_keys}")
                for key in extra_keys:
                    transformer_norm_layers_state_dict.pop(key)
            pipeline.transformer.load_state_dict(transformer_norm_layers_state_dict, strict=False)
        else:
            print("[INFO] No normalization layers found in state dict")
    return pipeline

# def prepare_conditioning(pipe, cond_video, face_masks, height, width):
#     """Prepare conditioning frames for the model"""
#     video_transforms = transforms.Compose(
#         [
#             transforms.Lambda(lambda x: x / 255.0),
#             transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
#         ]
#     )

#     # Create conditioning video tensor
#     cond_video = torch.from_numpy(np.stack(cond_video, axis=0)).permute(0, 3, 1, 2)  # F C H W
#     cond_video = F.interpolate(cond_video, size=(height, width), mode="bicubic")
#     cond_video = torch.stack([video_transforms(x) for x in cond_video], dim=0)
#     face_masks = F.interpolate(face_masks, size=(height, width), mode="nearest-exact")  # F, 1, H, W
    
    
#     # Encode to latent space
#     with torch.inference_mode():
#         image_or_video = cond_video.to(device=pipe.device, dtype=pipe.dtype)
#         image_or_video = (image_or_video * (1 - face_masks)).unsqueeze(0)

#         image_or_video = image_or_video.permute(0, 2, 1, 3, 4).contiguous() # [B, F, C, H, W] -> [B, C, F, H, W]
#         cond_latents = prepare_latents(pipe.vae, image_or_video)
#         cond_latents = cond_latents.to(dtype=pipe.dtype)
    
#     return cond_latents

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

def paste_frame(orig_frame, generated_face, bbox):
    left, top, right, bottom = [int(x) for x in bbox]
    
    # Copy blended region back to original frame
    result = orig_frame.copy()
    result[top:bottom, left:right] = generated_face
    
    return result


def encode_audio_whisper(audio_path, audio_feat_pipe, generate_kwargs):
    out_last_encoder_hidden_state = audio_feat_pipe(audio_path, chunk_length_s=30, generate_kwargs=generate_kwargs)
    return out_last_encoder_hidden_state       


def save_video_with_numpy(video, path: str, fps):
    frames = []
    for img in video:
        frames.append(img)
    clip = ImageSequenceClip(frames, fps=fps)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clip.write_videofile(path, codec="libx264", bitrate="10M")

def save_video_with_audio(video, audio, path: str, fps):
    frames = []
    for img in video:
        frames.append(np.array(img))
    clip = ImageSequenceClip(frames, fps=fps)
    final_clip = clip.with_audio(audio)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    final_clip.write_videofile(path, codec="libx264", audio_codec="libmp3lame", bitrate="10M")

def save_video_frames(video, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    i = 0
    for img in video:
        cv2.imwrite(os.path.join(path, f"{i}.png"), np.array(img)[:, :, [2, 1, 0]])
        i += 1


def resize_image_to_bucket(image: Union[Image.Image, np.ndarray], bucket_reso: tuple[int, int]) -> np.ndarray:
    """Resize the image to the bucket resolution."""
    is_pil_image = isinstance(image, Image.Image)
    if is_pil_image:
        image_width, image_height = image.size
    else:
        image_height, image_width = image.shape[:2]
    
    if bucket_reso == (image_width, image_height):
        return np.array(image) if is_pil_image else image
    
    bucket_width, bucket_height = bucket_reso
    scale_width = bucket_width / image_width
    scale_height = bucket_height / image_height
    scale = max(scale_width, scale_height)
    image_width = int(image_width * scale + 0.5)
    image_height = int(image_height * scale + 0.5)

    if scale > 1:
        image = Image.fromarray(image) if not is_pil_image else image
        image = image.resize((image_width, image_height), Image.LANCZOS)
        image = np.array(image)
    else:
        image = np.array(image) if is_pil_image else image
        image = cv2.resize(image, (image_width, image_height), interpolation=cv2.INTER_AREA)
    
    # Crop the image to the bucket resolution
    crop_left = (image_width - bucket_width) // 2
    crop_top = (image_height - bucket_height) // 2
    image = image[crop_top: crop_top + bucket_height, crop_left: crop_left + bucket_width]

    return image


# def expand_patch_embedding_input(patch_embedding: torch.nn.Conv3d, new_in_dim: int = 32): # expand to 32 channels of in_dim
#     old_conv = patch_embedding
#     assert new_in_dim > old_conv.in_channels, \
#         f"new_in_dim({new_in_dim}) must larger than old in_channels({old_conv.in_channels})"

#     new_conv = torch.nn.Conv3d(
#         in_channels=new_in_dim,
#         out_channels=old_conv.out_channels,
#         kernel_size=old_conv.kernel_size,
#         stride=old_conv.stride,
#         padding=old_conv.padding,
#         dilation=old_conv.dilation,
#         groups=old_conv.groups,
#         bias=(old_conv.bias is not None),
#     )

#     with torch.no_grad():
#         # copy old weights
#         new_conv.weight[:, :old_conv.in_channels] = old_conv.weight
#         # init new weights
#         torch.nn.init.kaiming_normal_(new_conv.weight[:, old_conv.in_channels:])
#         if old_conv.bias is not None:
#             new_conv.bias.copy_(old_conv.bias)

#     return new_conv

# def log_validation(vae, image_encoder, image_processor, transformer3d, cfg, accelerator, weigth_dtype, global_step):
#     try:
#         logger.info("Running validation... ")

#         transformer3d_val = WanTransformer3DModel.from_pretrained(
#             os.path.join(cfg.model.pretrained_model_name_or_path, "transformer")
#         ).to(weigth_dtype)
#         # Modify input channels for conditioning
#         # with torch.no_grad():
#         #     initial_input_channels = transformer3d_val.config.in_channels
            
#         #     new_img_in = nn.Conv3d(transformer3d_val.config.in_channels * 2, 
#         #                             transformer3d_val.config.num_attention_heads * transformer3d_val.config.attention_head_dim,
#         #                             kernel_size=transformer3d_val.config.patch_size, 
#         #                             stride=transformer3d_val.config.patch_size)
        
#         #     # conv3d.weight = (out_channels, in_channels, kernel_depth, kernel_height, kernel_width)
#         #     new_img_in.weight.zero_()
#         #     new_img_in.weight[:, :initial_input_channels, ...].copy_(transformer3d_val.patch_embedding.weight)
#         #     if transformer3d_val.patch_embedding.bias is not None:
#         #         new_img_in.bias.copy_(transformer3d_val.patch_embedding.bias)
#         #     transformer3d_val.patch_embedding = new_img_in
#         #     assert torch.all(transformer3d_val.patch_embedding.weight[:, initial_input_channels:, ...] == 0)
#         #     transformer3d_val.register_to_config(in_channels=initial_input_channels * 2, out_channels=initial_input_channels)
            
#         lora_state_dict = get_peft_model_state_dict(accelerator.unwrap_model(transformer3d))
#         scheduler = FlowMatchScheduler(shift=7, sigma_min=0.0, extra_one_step=True)

#         pipeline = WanSpeechToVideoPipeline(
#             vae = accelerator.unwrap_model(vae).to(weigth_dtype),
#             image_encoder=accelerator.unwrap_model(image_encoder),
#             image_processor=image_processor,
#             transformer=transformer3d_val,
#             scheduler=scheduler,
#         )
#         pipeline = pipeline.to(accelerator.device)

#         pipeline = merge_lora(pipeline, lora_state_dict)

#         audio_model = AutoModelForSpeechSeq2Seq.from_pretrained(
#             "/mnt/cfs/shanhai/fanruidi/projects/wan_lipsync/weight/ckpt/whisper-small", torch_dtype=torch.float16, low_cpu_mem_usage=True
#         )
#         audio_processor = AutoProcessor.from_pretrained("/mnt/cfs/shanhai/fanruidi/projects/wan_lipsync/weight/ckpt/whisper-small")
#         audio_feat_pipe = AudioFeaturePipeline(audio_model, processor=audio_processor, torch_dtype=torch.float16)
#         generate_kwargs = {
#             "return_dict_in_generate": True,
#             "output_hidden_states": True,
#         }
#         wholebody = load_model()

#         if cfg.experiment.random_seed is None:
#             generator = None
#         else:
#             generator = torch.Generator(device=accelerator.device).manual_seed(cfg.experiment.random_seed)

#         for idx, validation_prompt in enumerate(cfg.experiment.validation_prompts):
#             video_path, audio_path, prompt, negative_prompt = validation_prompt

#             # load video
#             orig_video = read_video_cv2(video_path)
#             video_frame_len = len(orig_video)
#             if video_frame_len < MAX_INFER_LEN:
#                 infer_video_len = video_frame_len
#             else:
#                 infer_video_len = MAX_INFER_LEN

#             with open(audio_path, "rb") as f:
#                 inputs = f.read()
#             audio_array = ffmpeg_read(inputs, sampling_rate=16000) # 16KHz
#             audio_frame_len = int(len(audio_array) / 16000 * FPS)

#             if audio_frame_len < infer_video_len:
#                 infer_len = audio_frame_len
#             else:
#                 infer_len = infer_video_len
#                 audio_array = audio_array[:math.ceil(16000 * infer_len / FPS)]
            
#             pad_num_frames = (math.ceil(infer_len / SUB_CLIP_LEN) * SUB_CLIP_LEN - infer_len)
            
#             # pad audio
#             pad_array = np.zeros(int(16000 * pad_num_frames / FPS))
#             audio_array = np.concatenate([audio_array, pad_array])

#             out_audio = AudioFileClip(audio_path)
#             audio_hidden_states = encode_audio_whisper(audio_array, audio_feat_pipe, generate_kwargs)  # numpy array
#             audio_embeds = torch.from_numpy(audio_hidden_states).unsqueeze(0).to(device=accelerator.device, dtype=torch.bfloat16)
#             audio_embeds = rearrange(audio_embeds, "b (f p) d -> b f p d", p=2)

#             orig_frames_map = {}
#             bboxes_map = {}

#             generated_frames = []
#             orig_face_map = {}

#             for start_idx in range(0, infer_len, SUB_CLIP_LEN):
#                 # end_idx = min(start_idx + SUB_CLIP_LEN, infer_len)
#                 # current_frame_len = end_idx - start_idx
#                 end_idx = start_idx + SUB_CLIP_LEN
#                 batch_orig_frames = orig_video[list(range(start_idx, end_idx))]  # [f h w c]

#                 cropped_face, batch_max_bbox, batch_lmks = process_face_frames(batch_orig_frames, wholebody)

#                 if cropped_face is None:
#                     raise ValueError(f'No face detected in frames {start_idx} to {end_idx}')

#                 for i in range(batch_orig_frames.shape[0]):
#                     orig_frames_map[start_idx + i] = batch_orig_frames[i]
#                     bboxes_map[start_idx + i] = batch_max_bbox
#                     orig_face_map[start_idx + i] = cropped_face[i]
                
#                 # Prepare tensor for pipeline
#                 # batch_frames = torch.from_numpy(np.stack(cropped_face, axis=0)).permute(0, 3, 1, 2)  # [f h w c] -> [f c h w]
#                 # batch_frames = batch_frames.to(device=accelerator.device, dtype=torch.bfloat16) / 127.5 - 1  # [-1, 1]

#                 # Get corresponding audio embeddings for current batch
#                 batch_audio_embeds = audio_embeds[:, start_idx:end_idx]

#                 face_masks = []
#                 for lmks in batch_lmks:
#                     lmks = lmks[0]
#                     left, top, right, bottom = batch_max_bbox
#                     w = right - left
#                     h = bottom - top
#                     face_mask = utils.draw_mask((w, h), landmarks=lmks - np.array([left, top]))
#                     face_masks.append(face_mask[None, :, :])  # [1, h, w]
#                 face_masks = np.stack(face_masks, axis=0)  # [f, 1, h, w]
#                 face_mask_seq = torch.from_numpy(face_masks).to(accelerator.device)
#                 face_mask_seq = F.interpolate(face_mask_seq, size=(SIDE, SIDE), mode="nearest-exact")

#                 # mask_latents = rearrange(face_mask_seq[:, 0], "f (h p) (w q) -> 1 (p q) f h w", p=8, q=8)
#                 # mask_latents = F.interpolate(mask_latents, size=((mask_latents.shape[2] + 3) // 4, mask_latents.shape[3], mask_latents.shape[4]), mode='nearest-exact')
            
#                 # mask_latents = mask_latents.to(torch.float16) / 255.0  # [0, 1]
#                 face_mask_seq = face_mask_seq.to(torch.float16) / 255.0  # [0, 1]
                
#                 first_frame_mask = face_mask_seq[0:1, :, :]
#                 first_frame_mask = torch.repeat_interleave(first_frame_mask, dim=0, repeats=4)
#                 mask_lat_size = torch.concat([first_frame_mask, face_mask_seq[1:, :, :, :]], dim=0)  # f c h w
#                 mask_lat_size = F.interpolate(mask_lat_size, scale_factor=1/8, mode="nearest-exact")
#                 num_frames, _, latent_height, latent_width = mask_lat_size.shape
#                 mask_lat_size = mask_lat_size.view(1, num_frames//4, 4, latent_height, latent_width)  # b f c h w
#                 mask_lat_size = mask_lat_size.transpose(1, 2)                                         # b c f h w


#                 with torch.no_grad():
#                     with torch.autocast("cuda", dtype=weigth_dtype):
                        
#                         orig_h, orig_w = cropped_face[0].shape[:2]
#                         # Prepare conditioning
#                         cond_latents = prepare_conditioning(pipeline, cropped_face, face_mask_seq, SIDE, SIDE)

#                         video = pipeline(
#                             image = Image.fromarray(cropped_face[0]),
#                             audio_embeds = batch_audio_embeds,
#                             prompt = prompt,
#                             negative_prompt=negative_prompt,
#                             height=SIDE,
#                             width=SIDE,
#                             num_frames=81,
#                             num_inference_steps=30,
#                             guidance_scale=3.0,  # 5.0
#                             generator=generator,
#                             cond_latents=cond_latents,
#                             cond_masks=mask_lat_size,
#                         ).frames
                        
#                         video_frames = (video * 255.0).astype(np.uint8)[0]
#                         generated_frames += [cv2.resize(video_frame, (orig_w, orig_h)) for video_frame in video_frames]

#             # Restore frames to original size with smooth blending
#             final_frames = []
#             for k in range(infer_len):
#                 gen_frame = generated_frames[k]  # [h w c], [0, 255]
#                 orig_frame = orig_frames_map[k]
#                 bbox = bboxes_map[k]
                
#                 # Blend generated face back into original frame
#                 restored_frame = paste_frame(orig_frame, gen_frame, bbox)
#                 # restored_frame = paste_frame(orig_frame, orig_face_map[k], bbox)
                
#                 final_frames.append(restored_frame)

#             # Save video with audio
#             save_video_with_audio(final_frames, out_audio, f"{cfg.experiment.output_dirpath}/samples/sample-{global_step}/{idx}.mp4", fps=25)
               
#         del pipeline
#         del transformer3d_val
#         gc.collect()
#         torch.cuda.empty_cache()
#         torch.cuda.ipc_collect()

#     except Exception as e:
#         gc.collect()
#         torch.cuda.empty_cache()
#         torch.cuda.ipc_collect()
#         print(f"Eval error with info {e}")
#         return None



@pyrallis.wrap()
def main(cfg: Config):
    if cfg.experiment.ic_debug:
        ic.enable()
    else:
        ic.disable()
    
    # ======================================================
    # 1. configs & runtime variables
    # ======================================================
    output_dirpath = Path(cfg.experiment.output_dirpath) / cfg.experiment.run_id
    logging_dirpath = output_dirpath / "logs"

    accelerator_project_config = ProjectConfiguration(project_dir=output_dirpath, logging_dir=logging_dirpath)
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=cfg.ddp_kwargs.find_unused_parameters,
        gradient_as_bucket_view=cfg.ddp_kwargs.gradient_as_bucket_view,
        static_graph=cfg.ddp_kwargs.static_graph,
    )
    init_kwargs = InitProcessGroupKwargs(backend=cfg.ddp_kwargs.backend, timeout=timedelta(seconds=5400))

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.hparams.gradient_accumulation_steps,
        mixed_precision=cfg.hparams.mixed_precision,
        log_with=None,
        project_config=accelerator_project_config,
        kwargs_handlers=[ddp_kwargs, init_kwargs],
    )

    # print(accelerator.state)

    accelerator.print("\nENVIRONMENT\n")
    accelerator.print(f"  Python .......................... {sys.version}")
    accelerator.print(f"  torch.__version__ ............... {torch.__version__}")
    accelerator.print(f"  torch.version.cuda .............. {torch.version.cuda}")
    accelerator.print(f"  torch.backends.cudnn.version() .. {torch.backends.cudnn.version()}\n")
    accelerator.print("\n")
    accelerator.print(f">> Run ID : {cfg.experiment.run_id!r}")

    if accelerator.is_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if cfg.experiment.random_seed is not None:
        set_seed(cfg.experiment.random_seed)
    
    if accelerator.num_processes > 1:
        logger.info("DDP VARS: ")
        logger.info(f"  WORLD_SIZE: {os.getenv('WORLD_SIZE', 'N/A')}")
        logger.info(f"  LOCAL_WORLD_SIZE: {os.getenv('LOCAL_WORLD_SIZE', 'N/A')}")
        logger.info(f"  RANK: {os.getenv('RANK', 'N/A')}")
        logger.info(f"  MASTER_ADDR: {os.getenv('MASTER_ADDR', 'N/A')}")
        logger.info(f"  MASTER_PORT: {os.getenv('MASTER_PORT', 'N/A')}")
    
    if accelerator.is_main_process:
        output_dirpath.mkdir(parents=True, exist_ok=True)
    if not accelerator.is_main_process:
        ic.disable()
    
    if accelerator.is_main_process:
        logger.info(f"Saving config to {output_dirpath / 'config.yaml'}")
        yaml_cfg = pyrallis.dump(cfg)
        with open(output_dirpath / "config.yaml", "w") as f:
            f.write(yaml_cfg)

    logger.info(f"config = \n{pyrallis.dump(cfg)}")

    # ======================================================
    # 2. build model
    # ======================================================

    noise_scheduler = FlowMatchScheduler(shift=7, sigma_min=0.0, extra_one_step=True)
    noise_scheduler.set_timesteps(1000, training=True)
    load_dtype = torch.bfloat16
    vae = AutoencoderKLWan.from_pretrained(
        cfg.model.pretrained_model_name_or_path,
        subfolder="vae"
    )
    for model in [vae.encoder, vae.quant_conv]:
        offload_tools.malloc_pin_memory(model, accelerator.device)
        offload_tools.offload_module(module=model)
    text_encoder = UMT5EncoderModel.from_pretrained(
        cfg.model.pretrained_model_name_or_path,
        subfolder="text_encoder",
        torch_dtype=torch.float16,
    )
    offload_tools.malloc_pin_memory(text_encoder, accelerator.device)
    offload_tools.offload_module(module=text_encoder)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.pretrained_model_name_or_path,
        subfolder="tokenizer",
    )
    
    transformer = CustomWanS2VTransformer3DModel.from_pretrained(
        cfg.model.pretrained_model_name_or_path,
        subfolder="transformer_new",
    )
    logger.info(f"Loaded transformer model from {cfg.model.pretrained_model_name_or_path!r}")

    # with torch.no_grad():
    #     initial_input_channels = transformer.config.in_channels  # 原始输入通道数（如16）

    #     new_patch_embedding = nn.Conv3d(
    #             in_channels=initial_input_channels * 2 ,  # 新输入通道数（原通道数×2）
    #             out_channels=transformer.config.num_attention_heads * transformer.config.attention_head_dim,
    #             kernel_size=transformer.config.patch_size,
    #             stride=transformer.config.patch_size,
    #         )
    #     new_patch_embedding.weight.zero_() 
    #     new_patch_embedding.weight[:, :initial_input_channels, ...].copy_(transformer.patch_embedding.weight)
    #     if transformer.patch_embedding.bias is not None:
    #         new_patch_embedding.bias.copy_(transformer.patch_embedding.bias)
    #     transformer.new_patch_embedding = new_patch_embedding
    #     assert torch.all(transformer.new_patch_embedding.weight[:, initial_input_channels:, ...] == 0)


    accelerator.wait_for_everyone()

    weight_dtype = torch.float32
    if accelerator.state.deepspeed_plugin:
        # DeepSpeed is handling precision, use what's in the DeepSpeed config
        if (
            "fp16" in accelerator.state.deepspeed_plugin.deepspeed_config
            and accelerator.state.deepspeed_plugin.deepspeed_config["fp16"]["enabled"]
        ):
            weight_dtype = torch.float16
        if (
            "bf16" in accelerator.state.deepspeed_plugin.deepspeed_config
            and accelerator.state.deepspeed_plugin.deepspeed_config["bf16"]["enabled"]
        ):
            weight_dtype = torch.bfloat16
    else:
        if accelerator.mixed_precision == "fp16":
            weight_dtype = torch.float16
        elif accelerator.mixed_precision == "bf16":
            weight_dtype = torch.bfloat16
    logger.info(f"configured weight dtype: {weight_dtype!r}")

    if cfg.hparams.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()

    transformer.requires_grad_(False)
    # image_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    transformer.to(accelerator.device, dtype=weight_dtype)
    # vae.to(accelerator.device, dtype=weight_dtype)
    # image_encoder.to(accelerator.device, dtype=weight_dtype)
    # text_encoder.to(accelerator.device, dtype=weight_dtype)

    # transformer.patch_embedding = expand_patch_embedding_input(transformer.patch_embedding, new_in_dim=32)

    logger.info(f"dit dtype: {next(transformer.parameters()).dtype!r}")

    # if cfg.network.lora_layers is not None:
    #     if cfg.network.lora_layers != "all-linear":
    #         target_modules = [layer.strip() for layer in cfg.network.lora_layers.split(",")]
    #         if "new_patch_embedding" not in target_modules:
    #             target_modules.append("new_patch_embedding")
    #     elif cfg.network.lora_layers == "all-linear":
    #         target_modules = set()
    #         for name, module in transformer.named_modules():
    #             if isinstance(module, torch.nn.Linear):
    #                 target_modules.add(name)
    #         target_modules = list(target_modules)
    #         if "new_patch_embedding" not in target_modules:
    #             target_modules.append("new_patch_embedding")

    #     # 过滤掉 norm 层和 audio_injector 层
    #     target_modules = [
    #         t for t in target_modules
    #         if "norm" not in t and not t.startswith("audio_injector")
    #     ]
    # else:
    #     assert cfg.network.target_modules is not None, "either `lora_layers` or `target_modules` must be specified"
    #     target_modules = cfg.network.target_modules


    if cfg.network.lora_layers is not None:
        if cfg.network.lora_layers != "all-linear":
            target_modules = [layer.strip() for layer in cfg.network.lora_layers.split(",")]
            if "new_patch_embedding" not in target_modules:
                target_modules.append("new_patch_embedding")
        else:
            # "all-linear" -> 只选择 attention 的核心投影层 (只q)
            core_proj_pattern = re.compile(r".*\.(q_proj|to_q)$")

            target_modules = [] 
            for name, module in transformer.named_modules(): 
                # 只选择 Linear 
                if isinstance(module, torch.nn.Linear): 
                    if core_proj_pattern.match(name): 
                        target_modules.append(name)

            # 单独加上 new_patch_embedding 
            for name, module in transformer.named_modules(): 
                if name.endswith("new_patch_embedding") and name not in target_modules: 
                    target_modules.append(name) 
                    target_modules = list(dict.fromkeys(target_modules)) 
            target_modules = [ t for t in target_modules if "norm" not in t and not t.startswith("audio_injector") ]

    else:
        assert cfg.network.target_modules is not None, "either `lora_layers` or `target_modules` must be specified"
        target_modules = cfg.network.target_modules

    logger.info(f"using LoRA traning mode: ")
    logger.info(f"rank .......................................... {cfg.network.lora_rank!r}")
    logger.info(f"alpha ......................................... {cfg.network.lora_alpha!r}")
    logger.info(f"target_modules ................................ {json.dumps(target_modules, indent=4)}")

    transformer_lora_config = LoraConfig(
        r=cfg.network.lora_rank,
        lora_alpha=cfg.network.lora_alpha,
        lora_dropout=cfg.network.lora_dropout,
        target_modules=target_modules,
        init_lora_weights=cfg.network.init_lora_weights,
    )
    transformer.add_adapter(transformer_lora_config)
    accelerator.wait_for_everyone()

    trainable_params, all_param = get_nb_trainable_parameters(transformer)
    logger.info(
        f"trainable params: {trainable_params:,d} || "
        f"all params: {all_param:,d} || "
        f"trainable%: {100 * trainable_params / all_param:.4f}"
    )

    if cfg.network.train_norm_layers:
        train_norm_layers = []
        logger.info(f"train norm layers, setting requires_grad to True for layers matching {NORM_LAYER_PREFIXES!r}")
        for name, param in transformer.named_parameters():
            if any(k in name for k in NORM_LAYER_PREFIXES):
                param.requires_grad_(True)
                train_norm_layers.append(name)
        logger.info(f"train norm layers ............................. {json.dumps(train_norm_layers, indent=4)}")

    if cfg.hparams.mixed_precision == "fp16":
        logger.warning("full fp16 training is unstable, casting params to fp32")
        cast_training_params([transformer])

    if cfg.hparams.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    
    # for idx, (name, p) in enumerate(transformer.named_parameters()):
    #     if idx in {4,5,8,9,12,13,18,19,28,29,30,31,32,33,40,41}:
    #         print(idx, name, p.shape, p.requires_grad)

    transformer_lora_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))

    ema_model = None

    if accelerator.is_main_process and cfg.hparams.ema.use_ema:
        logger.info("Using EMA. Creating EMAModel.")
        ema_model_cls, ema_model_config = transformer.__class__, transformer.config
        ema_model = EMAModel(
            cfg.hparams.ema,
            accelerator,
            parameters=transformer_lora_parameters,
            model_cls=ema_model_cls,
            model_config=ema_model_config,
            decay=cfg.hparams.ema.ema_decay,
            foreach=not cfg.hparams.ema.ema_foreach_disable,
        )
        logger.info(f"EMA model creation completed with {ema_model.parameter_count():,} parameters")

    accelerator.wait_for_everyone()

    use_deepspeed_optimizer = (
        accelerator.state.deepspeed_plugin is not None
        and "optimizer" in accelerator.state.deepspeed_plugin.deepspeed_config
    )
    use_deepspeed_scheduler = (
        accelerator.state.deepspeed_plugin is not None
        and "scheduler" in accelerator.state.deepspeed_plugin.deepspeed_config
    )

    optimizer = get_optimizer(
        transformer_lora_parameters,
        optimizer_name=cfg.hparams.optimizer_type,
        learning_rate=cfg.hparams.learning_rate,
        optimizer_args_str=cfg.hparams.optimizer_args,
        use_deepspeed=use_deepspeed_optimizer,
    )

    # check parameters
    if accelerator.is_main_process:
        rec_txt1 = open('rec_para.txt', 'w')
        rec_txt2 = open('rec_para_train.txt', 'w')
        for name, para in transformer.named_parameters():
            if para.requires_grad is False:
                rec_txt1.write(f'{name}\n')
            else:
                rec_txt2.write(f'{name}\n')
        rec_txt1.close()
        rec_txt2.close()

    # ======================================================
    # 3. build dataset and dataloaders
    # ======================================================
    train_dataset = BaseDataset(cfg.data)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.dataloader_kwargs.num_workers,
        pin_memory=True,
    )


    # =======================================================
    # 4. distributed training preparation with accelerator
    # =======================================================
    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model
    
    def save_model_hook(models, weights, output_dir):
        if not accelerator.is_main_process:
            return
        
        if cfg.hparams.ema.use_ema and ema_model is not None:
            primary_model = unwrap_model(transformer)
            ema_model_path = os.path.join(output_dir, "ema_model.pt")
            logger.info(f"Saving EMA model state to {ema_model_path!r}")
            try:
                ema_model.save_state_dict(ema_model_path)
            except Exception as e:
                logger.error(f"Error saving EMA model: {e!r}")
            
            # we'll temporarily overwrite the LoRA parameters with the EMA parameters to save it.
            logger.info("Saving EMA model to disk.")
            trainable_parameters = [p for p in primary_model.parameters() if p.requires_grad]
            ema_model.store(trainable_parameters)
            ema_model.copy_to(trainable_parameters)
            transformer_lora_layers = get_peft_model_state_dict(primary_model)
            WanSpeechToVideoPipeline.save_lora_weights(
                os.path.join(output_dir, "ema"),
                transformer_lora_layers=transformer_lora_layers,
                weight_name=f"{cfg.experiment.name}.sft",
            )
            ema_model.restore(trainable_parameters)
        
        transformer_lora_layers_to_save = None
        for model in models:
            if isinstance(unwrap_model(model), type(unwrap_model(transformer))):
                model = unwrap_model(model)
                transformer_lora_layers_to_save = get_peft_model_state_dict(model)

                if cfg.network.train_norm_layers:
                    transformer_norm_layers_to_save = {
                        f"transformer.{name}": param
                        for name, param in model.named_parameters()
                        if any(k in name for k in NORM_LAYER_PREFIXES)
                    }
                    transformer_lora_layers_to_save = {
                        **transformer_lora_layers_to_save,
                        **transformer_norm_layers_to_save,
                    }
            else:
                raise ValueError(f"unexpected save model: {model.__class__}")

            if weights:
                weights.pop()
            
            WanSpeechToVideoPipeline.save_lora_weights(
                output_dir,
                transformer_lora_layers=transformer_lora_layers_to_save,
                weight_name=f"{cfg.experiment.name}.sft",
            )

        # if hasattr(train_dataloader, "state_dict"):
        #     torch.save(train_dataloader.state_dict(), os.path.join(output_dir, "train_dataloader_state.pt"))

    def load_model_hook(models, input_dir):
        # if hasattr(train_dataloader, "load_state_dict"):
        #     logger.info(f"Loading train dataloader state from Path: {input_dir!r}")
        #     train_dataloader.load_state_dict(torch.load(os.path.join(input_dir, "train_dataloader_state.pt")))

        if cfg.hparams.ema.use_ema and ema_model is not None:
            logger.info(f"Loading EMA model from Path: {input_dir!r}")
            try:
                ema_model.load_state_dict(os.path.join(input_dir, "ema_model.pt"))
            except Exception as e:
                logger.error(f"Could not load EMA model: {e!r}")

        transformer_ = None
        if not accelerator.distributed_type == DistributedType.DEEPSPEED:
            while len(models) > 0:
                model = models.pop()

                if isinstance(model, type(unwrap_model(transformer))):
                    transformer_ = model
                else:
                    raise ValueError(f"unexpected save model: {model.__class__}")
        else:
            transformer_ = WanTransformer3DModel.from_pretrained(
                cfg.model.pretrained_model_name_or_path, subfolder="transformer"
            )
            transformer_.to(accelerator.device, weight_dtype)


            # with torch.no_grad():
            #     initial_input_channels = transformer_.config.in_channels
            #     new_img_in = nn.Conv3d(transformer_.config.in_channels * 2, 
            #                    transformer_.config.num_attention_heads * transformer_.config.attention_head_dim,
            #                    kernel_size=transformer_.config.patch_size, 
            #                    stride=transformer_.config.patch_size)
        
                
            #     new_img_in.weight.zero_()
            #     new_img_in.weight[:, :initial_input_channels].copy_(transformer_.patch_embedding.weight)
            #     if transformer_.patch_embedding.bias is not None:
            #         new_img_in.bias.copy_(transformer_.patch_embedding.bias)
            #     transformer_.patch_embedding = new_img_in
            #     transformer_.register_to_config(
            #         in_channels=initial_input_channels * 2, out_channels=initial_input_channels
            #     )


            transformer_.add_adapter(transformer_lora_config)
        
        lora_weight_name = os.path.join(input_dir, f"{cfg.experiment.name}.sft")
        logger.info(f"Loading LoRA weights from Path: {lora_weight_name!r}")
        lora_state_dict = WanSpeechToVideoPipeline.lora_state_dict(lora_weight_name)
        transformer_lora_state_dict = {
            f'{k.replace("transformer.", "")}': v
            for k, v in lora_state_dict.items()
            if k.startswith("transformer.") and "lora" in k
        }
        incompatible_keys = set_peft_model_state_dict(transformer_, transformer_lora_state_dict, adapter_name="default")

        if incompatible_keys is not None:
            # check only for unexpected keys
            unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
            if unexpected_keys:
                logger.warning(
                    f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                    f" {unexpected_keys}. "
                )
        
        if cfg.network.train_norm_layers:
            transformer_norm_layers_state_dict = {
                f'{k.replace("transformer.", "")}': v
                for k, v in lora_state_dict.items()
                if k.startswith("transformer.") and any(norm_k in k for norm_k in NORM_LAYER_PREFIXES)
            }
            for key in list(transformer_norm_layers_state_dict.keys()):
                if key.split(".")[0] == "transformer":
                    transformer_norm_layers_state_dict[
                        key[len(f"transformer.") :]
                    ] = transformer_norm_layers_state_dict.pop(key)

            transformer_state_dict = transformer.state_dict()
            transformer_keys = set(transformer_state_dict.keys())
            state_dict_keys = set(transformer_norm_layers_state_dict.keys())
            extra_keys = list(state_dict_keys - transformer_keys)

            if extra_keys:
                logger.warning(
                    f"Unsupported keys found in state dict when trying to load normalization layers into the transformer. The following keys will be ignored:\n{extra_keys}."
                )

            for key in extra_keys:
                transformer_norm_layers_state_dict.pop(key)

            # We can't load with strict=True because the current state_dict does not contain all the transformer keys
            incompatible_keys = transformer.load_state_dict(transformer_norm_layers_state_dict, strict=False)
            unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)

            # We shouldn't expect to see the supported norm keys here being present in the unexpected keys.
            if unexpected_keys:
                if any(norm_key in k for k in unexpected_keys for norm_key in NORM_LAYER_PREFIXES):
                    raise ValueError(
                        f"Found {unexpected_keys} as unexpected keys while trying to load norm layers into the transformer."
                    )

        if cfg.hparams.mixed_precision == "fp16":
            cast_training_params([transformer_])

        logger.info(f"Completed loading checkpoint from Path: {input_dir!r}")


    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    # The epoch_size attribute of StreamingDataset is the number of samples per epoch of training.
    # The __len__() method returns the epoch_size divided by the number of devices – it is the number of samples seen per device, per epoch.
    # The size() method returns the number of unique samples in the underlying dataset.
    # Due to upsampling/downsampling, size() may not be the same as epoch_size.

    if cfg.hparams.max_train_steps is None:
        len_train_dataloader_after_sharding = len(train_dataloader)
        num_update_steps_per_epoch = math.ceil(
            len_train_dataloader_after_sharding / cfg.hparams.gradient_accumulation_steps
        )
        num_training_steps_for_scheduler = (
            cfg.hparams.num_train_epochs * num_update_steps_per_epoch * accelerator.num_processes
        )
    else:
        num_training_steps_for_scheduler = cfg.hparams.max_train_steps * accelerator.num_processes

    if use_deepspeed_scheduler:
        from accelerate.utils import DummyScheduler

        lr_scheduler = DummyScheduler(
            name=cfg.hparams.lr_scheduler,
            optimizer=optimizer,
            total_num_steps=num_training_steps_for_scheduler,
            num_warmup_steps=cfg.hparams.lr_warmup_steps * accelerator.num_processes,
        )
    else:
        lr_scheduler = get_scheduler(
            name=cfg.hparams.lr_scheduler,
            optimizer=optimizer,
            num_training_steps=num_training_steps_for_scheduler,
            num_warmup_steps=cfg.hparams.lr_warmup_steps * accelerator.num_processes,
            num_cycles=cfg.hparams.lr_scheduler_num_cycles,
            power=cfg.hparams.lr_scheduler_power,
        )
    
    if accelerator.state.deepspeed_plugin is not None:
        d = transformer.config.num_attention_heads * transformer.config.attention_head_dim
        accelerator.state.deepspeed_plugin.deepspeed_config["zero_optimization"]["reduce_bucket_size"] = d
        accelerator.state.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = cfg.data.batch_size
        accelerator.state.deepspeed_plugin.deepspeed_config[
            "gradient_accumulation_steps"
        ] = cfg.hparams.gradient_accumulation_steps
    
    # Prepare everything with our `accelerator`.
    
    transformer, train_dataloader, optimizer, lr_scheduler = accelerator.prepare(transformer, train_dataloader, optimizer, lr_scheduler)


    if cfg.hparams.ema.use_ema and ema_model is not None:
        if cfg.hparams.ema.ema_device == "accelerator":
            logger.info("Moving EMA model weights to accelerator...")

        ema_model.to((accelerator.device if cfg.hparams.ema.ema_device == "accelerator" else "cpu"), dtype=weight_dtype)

        if cfg.hparams.ema.ema_device == "cpu" and not cfg.hparams.ema.ema_cpu_only:
            logger.info("Pinning EMA model weights to CPU...")
            try:
                ema_model.pin_memory()
            except Exception as e:
                logger.error(f"Failed to pin EMA model to CPU: {e}")


    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / cfg.hparams.gradient_accumulation_steps)
    if cfg.hparams.max_train_steps is None:
        cfg.hparams.max_train_steps = cfg.hparams.num_train_epochs * num_update_steps_per_epoch
        if num_training_steps_for_scheduler != cfg.hparams.max_train_steps * accelerator.num_processes:
            logger.warning(
                f"The length of the 'train_dataloader' after 'accelerator.prepare' ({len(train_dataloader)}) does not match "
                f"the expected length ({len_train_dataloader_after_sharding}) when the learning rate scheduler was created. "
                f"This inconsistency may result in the learning rate scheduler not functioning properly."
            )
    
    # Afterwards we recalculate our number of training epochs
    cfg.hparams.num_train_epochs = math.ceil(cfg.hparams.max_train_steps / num_update_steps_per_epoch)

    total_batch_size = cfg.data.batch_size * accelerator.num_processes * cfg.hparams.gradient_accumulation_steps
    num_trainable_parameters = sum(p.numel() for p in transformer_lora_parameters)

    # fmt: off
    logger.info("***** Running training *****")
    logger.info(f"  Num trainable parameters ........................................... {num_trainable_parameters}")
    logger.info(f"  Num examples ....................................................... {len(train_dataset)}")
    logger.info(f"  Num batches each epoch ............................................. {len(train_dataloader)}")
    logger.info(f"  Num epochs ......................................................... {cfg.hparams.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device ................................ {cfg.data.batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) ... {total_batch_size}")
    logger.info(f"  Gradient accumulation steps ........................................ {cfg.hparams.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps ........................................... {cfg.hparams.max_train_steps}")
    # fmt: on
    
    global_step, first_epoch = 0, 0

    if not cfg.checkpointing.resume_from_checkpoint:
        initial_global_step = 0
    else:
        if cfg.checkpointing.resume_from_checkpoint != "latest":
            path = cfg.checkpointing.resume_from_checkpoint
        else:
            # Get the mos recent checkpoint
            dirs = os.listdir(cfg.experiment.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None
            path = os.path.join(cfg.experiment.output_dir, path)

        if path is None:
            accelerator.print(
                f"Checkpoint {cfg.checkpointing.resume_from_checkpoint!r} does not exist. Starting a new training run."
            )
            cfg.checkpointing.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path!r}")
            accelerator.load_state(path)

            global_step = int(path.split("checkpoint-step")[1])
            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch

            logger.info(f"Override: global_step={initial_global_step} | first_epoch={first_epoch}")
    
    memory_statistics = get_memory_statistics()
    logger.info(f"Memory before training start: {json.dumps(memory_statistics, indent=4)}")

    # =======================================================
    # 5. training loop
    # =======================================================
    accelerator.wait_for_everyone()
    progress_bar = tqdm(
        range(0, cfg.hparams.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        dynamic_ncols=True,
        disable=not accelerator.is_main_process,
    )

    model_config = transformer.module.config if hasattr(transformer, "module") else transformer.config
    generator = torch.Generator(device=accelerator.device)
    # scheduler_sigmas = noise_scheduler.sigmas.clone().to(device=accelerator.device, dtype=weight_dtype)
    if cfg.experiment.random_seed is not None:
        generator = generator.manual_seed(cfg.experiment.random_seed)
    
    vae_scale_factor_temporal = 4
    vae_scale_factor_spatial = 8
    for epoch in range(first_epoch, cfg.hparams.num_train_epochs):
        logger.info(f"epoch {epoch+1}/{ cfg.hparams.num_train_epochs}")
        transformer.train()

        for step, batch in enumerate(train_dataloader):
            offload_tools.flush_memory()
            models_to_accumulate = [transformer]

            with accelerator.accumulate(models_to_accumulate):
                # Convert images to latent space
                video = rearrange(batch["target_video"], "b f c h w -> b c f h w").to(dtype=weight_dtype)
                audio_embeds = batch["audio_emb"].to(dtype=weight_dtype).squeeze(0)
                audio_embeds = audio_embeds[..., 1:] # remove ref
                # audio_embeds = rearrange(batch["audio_emb"], "b (f n) d -> b f n d", f=cfg.data.nframes).to(dtype=weight_dtype)
                prompt = batch["prompt"]
                batch_size =  cfg.data.batch_size
                latent_motion_frames = (cfg.data.motion_frames + 3) // vae_scale_factor_temporal
                motion_frames = cfg.data.motion_frames
                with torch.inference_mode():
                    latents, vid_latents, latent_condition, videos_last_frames, motion_latents, pose_condition = prepare_latents(
                        vae=vae,
                        video=video, 
                        batch_size=batch_size,
                        latent_motion_frames=latent_motion_frames,
                        num_channels_latents=16,
                        num_frames_per_chunk=80,
                        motion_frames=motion_frames,
                        dtype=weight_dtype,
                        device=accelerator.device,
                        generator=generator,
                        )
                    motion_latents_input = motion_latents
                    pose_latents = pose_condition[0] # no pose video actually used

                    offload_tools.cuda_module(module=text_encoder, device=accelerator.device, contain_sub=True)
                    prompt_embeds = get_t5_prompt_embeds(text_encoder, tokenizer, prompt, device=latents.device, dtype=weight_dtype)
                    offload_tools.offload_module(module=text_encoder)

                timestep_id = torch.randint(0, noise_scheduler.num_train_timesteps, (1,))
                timestep = noise_scheduler.timesteps[timestep_id].to(dtype=weight_dtype, device=accelerator.device)
                # noisy_model_input = noise_scheduler.add_noise(vid_latents, noise, timestep)
                training_target = noise_scheduler.training_target(vid_latents[:,:,1:], latents, timestep)

                # weighting = compute_loss_weighting_for_sd3(
                #     cfg.hparams.flow_match.weighting_scheme, sigmas=scheduler_sigmas
                # )
                # while len(weighting.shape) < latents.ndim:
                #     weighting = weighting.unsqueeze(-1)
                
                # ic(noisy_model_input.shape, cond_latents.shape)

                denoised_latents = transformer(
                    hidden_states=torch.concat([latents, vid_latents[:,:,1:]], dim=1),  # concat along c-channel
                    timestep=timestep,
                    encoder_hidden_states=prompt_embeds,
                    motion_latents=motion_latents_input,
                    image_latents=latent_condition,
                    pose_latents=pose_latents,
                    audio_embeds=audio_embeds,
                    motion_frames=[motion_frames, latent_motion_frames],
                    drop_motion_frames=True,
                    return_dict=False,
                )[0]
                # print(f"debug*********************denoised_latent: {denoised_latents.shape}, traning_target:{training_target.shape}")
                # target = noise - latents

                # loss = torch.nn.functional.mse_loss(denoised_latents.to(weight_dtype), target, reduction="none")

                # if weighting is not None:
                #     loss = loss * weighting
                
                # loss = loss.mean()
                loss = torch.nn.functional.mse_loss(denoised_latents.float(), training_target.float())
                loss = loss * noise_scheduler.training_weight(timestep)
                assert torch.isnan(loss) == False, "NaN loss detected"

                accelerator.backward(loss)
                if cfg.hparams.gradient_precision == "fp32":
                    for param in transformer_lora_parameters:
                        if param.grad is not None:
                            param.grad.data = param.grad.data.to(torch.float32)
                
                grad_norm = max_gradient(transformer_lora_parameters)

                if accelerator.sync_gradients:
                    if accelerator.distributed_type == DistributedType.DEEPSPEED:
                        grad_norm = transformer.get_global_grad_norm()

                    elif cfg.hparams.max_grad_norm > 0:
                        if cfg.hparams.grad_clip_method == "norm":
                            grad_norm = accelerator.clip_grad_norm_(
                                transformer_lora_parameters, cfg.hparams.max_grad_norm
                            )
                        elif cfg.hparams.grad_clip_method == "value":
                            grad_norm = accelerator.clip_grad_value_(
                                transformer_lora_parameters, cfg.hparams.max_grad_norm
                            )
                if torch.is_tensor(grad_norm):
                    grad_norm = grad_norm.item()
                
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()
            
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if cfg.hparams.ema.use_ema and ema_model is not None:
                    ema_model.step(parameters=transformer_lora_parameters, global_step=global_step)
                if accelerator.is_main_process:
                    if global_step % cfg.checkpointing.save_every_n_steps == 0:
                        save_path = os.path.join(output_dirpath, f"checkpoint-step{global_step:08d}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path!r}")

                        if cfg.checkpointing.save_last_n_steps is not None:
                            remove_step_no = global_step - cfg.checkpointing.save_last_n_steps - 1
                            remove_step_no = remove_step_no - (remove_step_no % cfg.checkpointing.save_every_n_steps)
                            if remove_step_no < 0:
                                remove_step_no = None
                            if remove_step_no is not None:
                                remove_ckpt_name = os.path.join(output_dirpath, f"checkpoint-step{remove_step_no:08d}")
                                if os.path.exists(remove_ckpt_name):
                                    logger.info(f"removing old checkpoint: {remove_ckpt_name!r}")
                                    shutil.rmtree(remove_ckpt_name)

                    # if global_step % cfg.experiment.validation_steps == 0:
                    #     log_validation(
                    #         vae, 
                    #         image_encoder, 
                    #         image_processor, 
                    #         transformer, 
                    #         cfg, 
                    #         accelerator, 
                    #         weight_dtype, 
                    #         global_step
                    #     )

            logs = {}
            logs["loss"] = accelerator.reduce(loss.detach().clone(), reduction="mean").item()
            logs["grad_norm"] = grad_norm
            logs["lr"] = lr_scheduler.get_last_lr()[0]
            if ema_model is not None:
                logs["ema_decay"] = ema_model.get_decay()
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= cfg.hparams.max_train_steps:
                logger.info(f"max training steps={cfg.hparams.max_train_steps!r} reached.")
                break
        
        memory_statistics = get_memory_statistics()
        logger.info(f"Memory after epoch {epoch + 1}: {json.dumps(memory_statistics, indent=4)}")
        offload_tools.flush_memory()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        if cfg.hparams.ema.use_ema and ema_model is not None:
            ema_model.copy_to(transformer_lora_parameters)

        transformer = unwrap_model(transformer)
        transformer_lora_layers = get_peft_model_state_dict(transformer)
        WanSpeechToVideoPipeline.save_lora_weights(
            output_dirpath,
            transformer_lora_layers=transformer_lora_layers,
            safe_serialization=True,
            weight_name=f"{cfg.experiment.name}.sft",
        )
    accelerator.wait_for_everyone()

    memory_statistics = get_memory_statistics()
    logger.info(f"Memory after training end: {json.dumps(memory_statistics, indent=4)}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
