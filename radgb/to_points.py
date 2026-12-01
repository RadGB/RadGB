"""sample.py latents -> radar points (and the decoded camera video).

Each radar stream's forward half (between its black bands) goes over the latent of an empty map for the rest of the BEV
grid, is Wan-decoded alone (the mean of its three channels is the map) and the points are recovered per frame
(radar.recover_points). Points are in each frame's ego frame with ground-relative Doppler. --linear_doppler: samples of a
model trained on prepare.encode --linear_doppler data (the w/o mu-law ablation).

Output per clip: <out>/<clip_id>.npz with radar_points (N, 5) x, y, z [m], RCS [dBsm], Doppler [m/s] of all frames,
radar_points_offsets (17 + 1,) (frame t: points[offsets[t]:offsets[t + 1]]). With --rgb also the video rgb (17, H, W, 3)
uint8 at the camera's image size (calib image_hw), without the black bands.

  python -m radgb.to_points --samples out/joint --data $DATA --out out/joint_points --rgb
"""

import argparse
import glob
import os

import numpy as np
import torch

from radgb.model import CAMERA_BAND, GROUPS, STREAM_HW, TIME_STRIDE, load_wan_vae, wan_decode, wan_encode
from radgb.radar import BAND, BEV_SIZE, TILE_HW, VAE_STRIDE, recover_points

EMPTY_MAP = (-1.0, -1.0, 0.0)  # density, RCS, Doppler of a map without points, in [-1, 1]


@torch.no_grad()
def empty_latents(vae, frames):
    """(3, 16, T', 104, 104): the Wan encoding of the three empty maps over the full BEV grid."""
    maps = torch.tensor(EMPTY_MAP)[:, None, None, None, None].expand(-1, 3, frames, BEV_SIZE, BEV_SIZE)
    return torch.cat([wan_encode(vae, m[None].contiguous().cuda()) for m in maps]).float()


def main(args):
    vae = load_wan_vae()
    empty = {}
    os.makedirs(args.out, exist_ok=True)
    files = sorted(f for f in glob.glob(os.path.join(args.samples, "*.npz")) if not f.endswith(".tmp.npz"))
    for f in files[args.shard::args.nshards]:
        clip_id = os.path.basename(f)[:-4]
        path = os.path.join(args.out, clip_id + ".npz")
        if os.path.exists(path):
            continue
        with np.load(f) as sample:
            streams = {k: torch.from_numpy(sample[k].astype(np.float32))[None].cuda() for k in sample.files}
        frames = TIME_STRIDE * (streams["rgb"].shape[2] - 1) + 1
        if frames not in empty:
            empty[frames] = empty_latents(vae, frames)
        z = empty[frames].clone()
        for m, name in enumerate(GROUPS["radar"]):
            z[m, :, :, :TILE_HW[0]] = streams[name][0, ..., BAND[0]:BAND[0] + TILE_HW[0], :]
        maps = torch.stack([wan_decode(vae, zm).mean(0) for zm in z], 1).clamp(-1, 1).cpu().numpy()  # (T, 3, H, W)
        points = [recover_points(m, args.linear_doppler) for m in maps]
        offsets = np.concatenate([[0], np.cumsum([len(p) for p in points])]).astype(np.int64)
        extra = {}
        if args.rgb:
            calib = np.load(os.path.join(args.data, args.split, "calib", clip_id + ".npz"))
            video = wan_decode(vae, streams["rgb"][0]).clamp(-1, 1).transpose(0, 1)  # (T, 3, 480, 832)
            video = video[:, :, CAMERA_BAND[0] * VAE_STRIDE:(STREAM_HW[0] - CAMERA_BAND[1]) * VAE_STRIDE]
            video = torch.nn.functional.interpolate(video, size=tuple(calib["image_hw"]), mode="bilinear",
                                                    align_corners=False)
            extra["rgb"] = ((video.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        np.savez_compressed(path + ".tmp.npz", radar_points=np.concatenate(points), radar_points_offsets=offsets,
                            **extra)
        os.replace(path + ".tmp.npz", path)
        print(clip_id, offsets[-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True, help="a sample.py output dir")
    p.add_argument("--out", required=True)
    p.add_argument("--rgb", action="store_true", help="also store the decoded camera video")
    p.add_argument("--data", help="the prepared data root ($DATA), needed with --rgb (the camera size)")
    p.add_argument("--split", default="val", help="the --split given to sample.py")
    p.add_argument("--linear_doppler", action="store_true", help="ablation: the data's Doppler maps are linear")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    a = p.parse_args()
    if a.rgb and not a.data:
        p.error("--rgb needs --data")
    main(a)
