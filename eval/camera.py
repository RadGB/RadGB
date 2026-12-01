"""Camera realism against the recorded frames, on frames 1..16 of each clip with 5 rows cut off the top and bottom:
FID on InceptionV3 pool3 features of all frames (pytorch-fid) and FVD on I3D features of the 16-frame clips
(StyleGAN-V's i3d_torchscript.pt, https://github.com/universome/stylegan-v).
"""

import os

import numpy as np
import torch
from PIL import Image

FRAMES, CROP_ROWS = slice(1, 17), 5


def models(i3d_path, device="cuda"):
    from pytorch_fid.inception import InceptionV3

    return (InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval(),
            torch.jit.load(i3d_path).to(device).eval())


@torch.no_grad()
def features(frames, nets, device="cuda"):
    """(16, 2048) Inception and (400,) I3D float32 features of (17, H, W, 3) uint8 frames."""
    x = torch.from_numpy(frames[FRAMES, CROP_ROWS:-CROP_ROWS]).to(device).permute(0, 3, 1, 2).float() / 255
    video = x.permute(1, 0, 2, 3)[None].contiguous()
    return (nets[0](x)[0][:, :, 0, 0].cpu().numpy().astype(np.float32),
            nets[1](video * 255, rescale=True, resize=True, return_features=True)[0].cpu().numpy().astype(np.float32))


def recorded(data, clip_id):
    return np.stack([np.asarray(Image.open(os.path.join(data, "val", "eval", "rgb", clip_id, f"{t:03d}.jpg")).convert(
        "RGB")) for t in range(17)])


def frechet(a, b):
    """Frechet distance of the Gaussians fitted to (N, D) and (M, D) features."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    values, vectors = np.linalg.eigh(cov_a)
    root = (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T
    trace_root = np.sqrt(np.clip(np.linalg.eigvalsh(root @ cov_b @ root), 0, None)).sum()
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(cov_a) + np.trace(cov_b) - 2 * trace_root)


def realism(generated, real):
    """{"FID", "FVD"} of {clip_id: (inception, i3d)} features against the recorded ones, on the clips both have."""
    clips = [c for c in generated if c in real]
    stack = lambda f, i: np.stack([f[c][i] for c in clips])
    return {"FID": frechet(stack(generated, 0).reshape(-1, 2048), stack(real, 0).reshape(-1, 2048)),
            "FVD": frechet(stack(generated, 1), stack(real, 1))}
