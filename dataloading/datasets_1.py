import random
import os
import csv
import torch
import numpy as np
from decord import VideoReader, cpu
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


ASPECT_RATIO_512 = {
    "0.25": [256.0, 1024.0],
    "0.28": [256.0, 928.0],
    "0.32": [288.0, 896.0],
    "0.33": [288.0, 864.0],
    "0.35": [288.0, 832.0],
    "0.4": [320.0, 800.0],
    "0.42": [320.0, 768.0],
    "0.48": [352.0, 736.0],
    "0.5": [352.0, 704.0],
    "0.52": [352.0, 672.0],
    "0.57": [384.0, 672.0],
    "0.6": [384.0, 640.0],
    "0.68": [416.0, 608.0],
    "0.72": [416.0, 576.0],
    "0.78": [448.0, 576.0],
    "0.82": [448.0, 544.0],
    "0.88": [480.0, 544.0],
    "0.94": [480.0, 512.0],
    "1.0": [512.0, 512.0],
    "1.07": [512.0, 480.0],
    "1.13": [544.0, 480.0],
    "1.21": [544.0, 448.0],
    "1.29": [576.0, 448.0],
    "1.38": [576.0, 416.0],
    "1.46": [608.0, 416.0],
    "1.67": [640.0, 384.0],
    "1.75": [672.0, 384.0],
    "2.0": [704.0, 352.0],
    "2.09": [736.0, 352.0],
    "2.4": [768.0, 320.0],
    "2.5": [800.0, 320.0],
    "3.0": [864.0, 288.0],
    "4.0": [1024.0, 256.0],
}

ASPECT_RATIO_640 = {
    "0.25": [320, 1280],
    "0.28": [320, 1120],
    "0.32": [352, 1088],
    "0.33": [352, 1024],
    "0.35": [352, 992],
    "0.4": [384, 960],
    "0.42": [384, 896],
    "0.48": [416, 864],
    "0.5": [416, 832],
    "0.52": [416, 800],
    "0.57": [448, 800],
    "0.6": [448, 768],
    "0.68": [480, 736],
    "0.72": [480, 704],
    "0.78": [512, 704],
    "0.82": [512, 672],
    "0.88": [544, 672],
    "0.94": [544, 640],
    "1.0": [640, 640],
    "1.07": [640, 608],
    "1.13": [672, 608],
    "1.21": [672, 576],
    "1.29": [704, 576],
    "1.38": [704, 544],
    "1.46": [736, 544],
    "1.67": [768, 512],
    "1.75": [800, 512],
    "2.0": [832, 448],
    "2.09": [864, 448],
    "2.4": [896, 416],
    "2.5": [928, 416],
    "3.0": [1024, 352],
    "4.0": [1280, 320],
}


def get_closest_ratio(height: float, width: float, ratios: dict):
    aspect_ratio = float(height / width)
    closest_ratio = min(ratios.keys(), key=lambda ratio: abs(float(ratio) - aspect_ratio))
    return ratios[closest_ratio], float(closest_ratio)

def _load_audio_emb_from_pt(pt_path: str):
    """把 .pt 里的 audio_embed_bucket 还原成 [T, C]，并读出 fps"""
    pkg = torch.load(pt_path, map_location="cpu")
    # print(pkg,"pkgpkgpkg")
    emb = pkg["audio_embed_bucket"]  # [1,C,T] 或 [1,L,C,T]
    meta = pkg.get("meta", {})
    audio_fps = int(meta.get("fps", 25))  # 生成 .pt 时写进去的 fps（模型时间轴）
    return emb, audio_fps

def _slice_audio_by_frames_lastdim(emb, frame_indices, video_fps: float, audio_fps: float):
    """
    emb: [1, C, T] 或 [1, L, C, T]（时间维在最后一维）
    """
    assert emb.ndim in (3, 4), f"expected 3D/4D, got {emb.ndim}D"
    T = emb.shape[-1]

    t0_v = int(frame_indices[0])
    t1_v = int(frame_indices[-1]) + 1  # 包含最后一帧
    a0 = int(round(t0_v * audio_fps / video_fps))
    a1 = int(round(t1_v * audio_fps / video_fps))

    a0 = max(0, min(a0, T))
    a1 = max(a0, min(a1, T))
    return emb[..., a0:a1] 

class BaseDataset(Dataset):
    def __init__(self, args):
        self.nframes = args.nframes
        self.repeat = 1
        self.metadata = self._load_metadata(args.csv_file_list)
        self.transform = None
        # self.data_root = args.data_root
    
    def _load_metadata(self, csv_file_list):
        metadata = []
        for csv_file in csv_file_list:
            print(csv_file_list,"csv_filecsv_file")
            with open(csv_file, 'r', encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    metadata.append(row)
        return metadata

    def _aug(self, frame, transform1, transform2=None, state=None):
        if state is not None:
            torch.set_rng_state(state)
        frame_transform1 = transform1(frame) if transform1 is not None else frame
        if transform2 is None:
            return frame_transform1
        else:
            return transform2(frame_transform1)

    def __len__(self):
        return len(self.metadata) * self.repeat

    def __getitem__(self, index):
        while True:
            index = index % len(self.metadata)
            # read video
            raw_data = self.metadata[index]
            vid_path = os.path.join(raw_data['vid_path'])
            # audio_emb_path = os.path.join(raw_data['whisper_feat_path'])  # whisper feat
            audio_pt_path = os.path.join(raw_data['audio_emb_path'])
            caption = os.path.join(raw_data['caption'])
            try:
                video_reader = VideoReader(vid_path, ctx=cpu(0), num_threads=4)
                fps = video_reader.get_avg_fps()
                if abs(fps - 25.0) > 0.5:
                    index += 1
                    continue
                
                if not (audio_pt_path and os.path.exists(audio_pt_path)):
                    index += 1
                    continue
                
                emb_tc, audio_fps = _load_audio_emb_from_pt(audio_pt_path)
                
                # print(emb_tc.shape,"emb_tcemb_tcemb_tc")
                
                if abs(audio_fps - 25.0) > 0.5:
                    index += 1
                    continue
                
                # ---- 计算起点范围（注意时间维在最后一维）----
                T_audio = emb_tc.shape[-1]
                video_fps = float(fps)    
                # tokens_per_frame = round(audio_fps / fps)  # 25fps video & 25fps audio => 每帧 1 token
                tokens_per_frame = 1
                need_audio_tokens = self.nframes * tokens_per_frame

                # 把“音频 token 数的缺口”映射回视频帧上的最大起点
                # max_start_video = floor((T_audio - need_tokens) * (video_fps / audio_fps))
                max_start_video = int((T_audio - need_audio_tokens) * (video_fps / audio_fps))
                max_start_video = max(0, min(max_start_video, len(video_reader) - self.nframes))
                if max_start_video <= 0:
                    index += 1
                    continue
                
                #---- 选连续片段----
                rand_idx = random.randint(0, max_start_video)
                frame_indices = list(range(rand_idx, rand_idx + self.nframes))  # 连续 self.nframes 帧
                video = video_reader.get_batch(frame_indices).asnumpy()  # [T, H, W, C]

                # ---- 按视频片段同步裁音频----
                out_audio_emb = _slice_audio_by_frames_lastdim(
                    emb_tc, frame_indices, video_fps=video_fps, audio_fps=audio_fps
                )  # [1, C, T'] 或 [1, L, C, T']

                # ---- 保证音频 token 与帧 1:1 对齐（裁/补都在最后一维）----
                target_tokens = self.nframes * tokens_per_frame   # = self.nframes
                
                cur_T = out_audio_emb.shape[-1]
                if cur_T < target_tokens:
                    pad_shape = list(out_audio_emb.shape)
                    pad_shape[-1] = target_tokens - cur_T
                    pad = torch.zeros(pad_shape, dtype=out_audio_emb.dtype)
                    out_audio_emb = torch.cat([out_audio_emb, pad], dim=-1)
                elif cur_T > target_tokens:
                    out_audio_emb = out_audio_emb[..., :target_tokens]


                video_h, video_w = video.shape[1:3]
                closest_size, closest_ratio = get_closest_ratio(video_h, video_w, ASPECT_RATIO_512)  # TODO
                closest_size = list(map(lambda x: int(x), closest_size))

                if closest_size[0] / video_h > closest_size[1] / video_w:
                    resize_size = closest_size[0], int(video_w * closest_size[0] / video_h)
                else:
                    resize_size = int(video_h * closest_size[1] / video_w), closest_size[1]

                self.transform = transforms.Compose([
                    transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.CenterCrop(closest_size),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ])  # [-1, 1]

                break
            except Exception as e:
                print(f"Get frames failed! path = {raw_data['vid_path']}, error is {e}")
                index += 1
                continue

        assert video.shape[0] == self.nframes, f"{video.shape[0]} != nframes={self.nframes}"
        
        input_imgs = []
        # full_imgs = []
        state = torch.get_rng_state()
        for t in range(self.nframes):
            img = Image.fromarray(video[t])
            input_img = self._aug(img, self.transform, None, state)  # crop to square, [-1, 1], for vae
            input_imgs.append(input_img)
        input_imgs = torch.stack(input_imgs, dim=0)  # T C H W

        outputs = {
            'prompt': caption,
            'target_video': input_imgs, 
            # 'condition_video': ref_imgs,
            'audio_emb': out_audio_emb,
        }
        return outputs



