"""The clips of a split (prepare.truckscenes or prepare.nuscenes) -> the latents data.py reads (1 GPU). Every video
goes through SANA-Video's Wan2.1 VAE. Writes $DATA/<split>/:

  rgb/<id>.safetensors     latents (16, 5, 60, 104): the camera resized to 400 x 832 between black bands (32 px above,
                           48 below), the band rows taken from an all-black clip
  radar/<id>.safetensors   latents (3, 16, 5, 60, 104): the density, RCS and Doppler maps (prepare.maps) of the
                           points the camera sees, each encoded on the whole 832 x 832 grid, then the forward 52 rows
                           between 4 + 4 rows of the black clip
  boxes/<id>.safetensors   camera (16, 5, 60, 104), bev (16, 5, 60, 104) (cropped as radar), annotated (17,)

  python -m prepare.encode --images $TRUCKSCENES --data $DATA --split val [--shard 0 --nshards 8]

Ablations, each writing one folder of a new $DATA whose <split> links the main $DATA's other files and folders:
  --linear_doppler          (w/o mu-law) only radar/, with linear Doppler maps
  --rgb_from <to_points>    only rgb/, from the camera videos of joint samples (radgb.to_points --rgb). Then
                            sample.py --setting camera_to_radar on that $DATA.
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from prepare.maps import frame_boxes, radar_maps, render_bev, render_camera
from radgb.model import CAMERA_BAND, STREAM_HW, load_wan_vae, wan_encode
from radgb.radar import BAND, TILE_HW, VAE_STRIDE, in_camera

CAMERA_HW = (400, 832)  # the camera image inside SANA-Video's 480 x 832 frame
BAND_PX = tuple(VAE_STRIDE * b for b in CAMERA_BAND)


def encoder(vae):
    """(T, H, W, 3) float32 in [0, 255] -> (16, T', H / 8, W / 8) bfloat16 latent (rounded to fp16 first: keep this
    op order, the data is reproduced bitwise)."""
    def encode(x):
        video = torch.from_numpy(np.ascontiguousarray(x)).float().permute(3, 0, 1, 2)[None] / 127.5 - 1.0
        return wan_encode(vae, video)[0].half().cpu().float().to(torch.bfloat16)
    return encode


def to_pixels(video):
    """(3, T, H, W) float32 in [-1, 1] -> (T, H, W, 3) float32 in [0, 255]."""
    return (torch.from_numpy(video).permute(1, 2, 3, 0).numpy() + 1) * 127.5


def framed(frames):
    """(T, H, W, 3) [0, 255] camera-view frames -> (T, 480, 832, 3): resized to CAMERA_HW, black bands added."""
    x = np.stack([cv2.resize(f, CAMERA_HW[::-1], interpolation=cv2.INTER_AREA) for f in frames])
    return np.pad(x, ((0, 0), BAND_PX, (0, 0), (0, 0)))


def main(a):
    d = os.path.join(a.data, a.split)
    only = "radar" if a.linear_doppler else "rgb" if a.rgb_from else None
    for k in (only,) if only else ("rgb", "radar", "boxes"):
        os.makedirs(os.path.join(d, k), exist_ok=True)
    encode = encoder(load_wan_vae())
    black = encode(np.zeros((17, VAE_STRIDE * STREAM_HW[0], VAE_STRIDE * STREAM_HW[1], 3), np.float32))
    rows = TILE_HW[0]
    banded = lambda z: torch.cat([black[..., :BAND[0], :], z[..., :rows, :], black[..., STREAM_HW[0] - BAND[1]:, :]], -2)
    band = torch.zeros(STREAM_HW[0], dtype=torch.bool)
    band[:CAMERA_BAND[0]], band[STREAM_HW[0] - CAMERA_BAND[1]:] = True, True
    records = [json.loads(x) for x in open(os.path.join(d, "clips.jsonl"))][a.shard::a.nshards]

    def save_rgb(cid, frames):
        rgb = encode(framed(frames))
        save_file({"latents": torch.where(band[:, None], black, rgb).contiguous()},
                  os.path.join(d, "rgb", cid + ".safetensors"))

    for r in records:
        cid = r["clip_id"]
        if os.path.exists(os.path.join(d, only or "boxes", cid + ".safetensors")):  # written last
            continue
        if a.rgb_from:
            save_rgb(cid, list(np.load(os.path.join(a.rgb_from, cid + ".npz"))["rgb"].astype(np.float32)))
            print("encoded", cid, flush=True)
            continue
        clip, calib = np.load(os.path.join(d, "clips", cid + ".npz")), np.load(os.path.join(d, "calib", cid + ".npz"))
        geometry = (calib["intrinsic"], calib["ego_from_camera"], tuple(calib["image_hw"]))
        points, offsets = clip["points"], clip["offsets"]
        maps = np.stack([radar_maps(p[in_camera(p[:, :3].astype(np.float64), *geometry)], a.linear_doppler)
                         for p in (points[offsets[t]:offsets[t + 1]] for t in range(len(offsets) - 1))])
        radar = torch.stack([banded(encode(to_pixels(maps[:, k].transpose(1, 0, 2, 3)))) for k in range(3)])
        save_file({"latents": radar.contiguous()}, os.path.join(d, "radar", cid + ".safetensors"))
        if a.linear_doppler:
            print("encoded", cid, flush=True)
            continue
        kept = slice(*calib["image_rows"]) if "image_rows" in calib else slice(None)  # nuScenes: the kept rows
        save_rgb(cid, [np.asarray(Image.open(os.path.join(a.images, f)).convert("RGB"), np.float32)[kept]
                       for f in clip["images"]])
        boxes = [frame_boxes(clip, t) for t in range(len(offsets) - 1)]
        bev = encode(to_pixels(np.stack([render_bev(b) for b in boxes], 1)))
        camera = encode(framed(to_pixels(np.stack([render_camera(b, *geometry) for b in boxes], 1))))
        save_file({"camera": camera.contiguous(), "bev": banded(bev).contiguous(),
                   "annotated": torch.from_numpy(clip["annotated"])}, os.path.join(d, "boxes", cid + ".safetensors"))
        print("encoded", cid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True,
                   help="the dataset root the clips' camera image paths are under (unused by the ablations)")
    p.add_argument("--data", required=True, help="$DATA, with prepare.truckscenes' or prepare.nuscenes' output")
    p.add_argument("--split", required=True, choices=("train", "val"))
    p.add_argument("--shard", type=int, default=0, help="with --nshards N: every N-th clip from this one")
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--linear_doppler", action="store_true", help="ablation: only the radar, linear Doppler maps")
    p.add_argument("--rgb_from", help="ablation: only the camera, from this radgb.to_points --rgb output dir")
    main(p.parse_args())
