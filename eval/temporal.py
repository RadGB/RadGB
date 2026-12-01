"""Temporal consistency: per clip, the mean over frames 1..15 of the x, y Chamfer distance between frame t moved by the
ego motion to frame t + 1 and frame t + 1 (points with |x|, |y| < 50 m in the ego frame and in the camera's view; a
pair with an empty frame is skipped), then |generated - recorded| per clip, averaged over clips.
"""

import numpy as np

from eval.radar import chamfer, wedge
from radgb.radar import EXTENT_M

FRAMES = range(1, 16)


def clip(frames, calib):
    """Mean pair Chamfer of one clip's 17 ego-frame point arrays (N_t, 5), NaN without a valid pair."""
    poses = calib["global_from_ego"].astype(np.float64)
    keep = lambda p: p[np.all(np.abs(p[:, :2]) < EXTENT_M, axis=1) &
                       wedge(p, calib["ego_from_camera"], calib["intrinsic"], calib["image_hw"])]
    frames = [keep(p) for p in frames]
    pairs = []
    for t in FRAMES:
        a, b = frames[t], frames[t + 1]
        if len(a) and len(b):
            m = np.linalg.inv(poses[t + 1]) @ poses[t]
            xy = (np.column_stack([a[:, :2], np.zeros(len(a))]).astype(np.float64) @ m[:3, :3].T + m[:3, 3])[:, :2]
            pairs.append(0.5 * chamfer(xy.astype(np.float32), b[:, :2].astype(np.float32))[0])
    return float(np.mean(pairs)) if pairs else np.nan


def temporal(generated, recorded):
    """{"Temporal"}: mean over clips of |generated - recorded| ({clip_id: clip value}), clips both have."""
    gap = np.array([abs(generated[c] - recorded[c]) for c in generated if c in recorded], np.float64)
    return {"Temporal": float(gap[np.isfinite(gap)].mean())}
