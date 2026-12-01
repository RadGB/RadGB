"""Radar fidelity: RadarGen's metric suite (Borreda et al., https://github.com/tomerborreda/RadarGen) per scored
keyframe, on the points inside the region (|x|, |y| < 50 m in the flat-up frame and the clips' camera's view).

Generated points move from their frame's ego pose to the keyframe's flat-up frame, and their ground-relative Doppler
becomes sensor-relative with the velocity of the radar mount nearest in x, y. The recorded points keep the Doppler
the sensor stored. RadarGen's conventions are kept: Chamfer distances are Euclidean and halved, IoU takes the square
root of the distance before the 1 m threshold, MMD uses a data-dependent bandwidth, the 1:1 match runs in float32.
A keyframe without generated points has no CD-Loc or MMD, and IoU and F1 0.
"""

import numpy as np
import torch
from matplotlib.path import Path
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from radgb.radar import EXTENT_M, in_camera

IOU_M = 1.0
MATCH = (1.0, 8.0, 2.5)  # a 1:1 match: within this distance [m], RCS [dBsm] and Doppler [m/s]
MATCH_EPS, INVALID_COST = 1e-10, 1e5
MMD_KERNELS, MMD_MUL = 5, 2.0
MMD_COLUMNS = {"rcs": slice(2, 3), "doppler": slice(3, 4)}


# === Region and frames === #

def wedge(xy, points_from_camera, intrinsic, image_hw):
    """(N,) bool: ground points (N, >=2) that, at the camera's height, fall inside its image."""
    p = np.column_stack([xy[:, :2], np.full(len(xy), points_from_camera[2, 3])]).astype(np.float64)
    return in_camera(p, intrinsic, points_from_camera, tuple(image_hw))


def region(xy, gt):
    """(N,) bool: flat-up points (N, >=2) inside the range square and the clips' camera's view."""
    c = int(gt["camera"])
    inside = np.all(np.abs(xy[:, :2]) < EXTENT_M, axis=1)
    return inside & wedge(xy, gt["flatup_from_camera"][c], gt["camera_intrinsic"][c], gt["camera_hw"][c])


def sensor_doppler(xyz, doppler, gt):
    """(N,) sensor-relative Doppler of flat-up points (N, 3) with ground-relative doppler, (N,) the radar used (the
    one whose mount is nearest in x, y) and (N, 3) the rays unit(p - o_radar). raw = doppler - v_radar . ray."""
    origin, velocity = gt["radar_origin"], gt["radar_velocity"]
    radar = np.argmin(np.sum((xyz[:, None, :2] - origin[None, :, :2]) ** 2, axis=2), axis=1)
    rays = xyz - origin[radar]
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    return doppler - np.sum(velocity[radar] * rays, axis=1), radar, rays


def flat(points4):
    """(N, 4) x, y, RCS, Doppler -> (N, 5) float32 flat-up points with z = 0."""
    return np.insert(np.asarray(points4, np.float32).reshape(-1, 4), 2, 0.0, axis=1)


def to_gt_frame(points, global_from_ego, gt):
    """One generated frame (N, 5) ego x, y, z, RCS, ground-relative Doppler -> (N, 5) float32 flat-up x, y, 0, RCS,
    sensor-relative Doppler of the keyframe gt."""
    points = np.asarray(points, np.float64)
    m = gt["flatup_from_global"] @ np.asarray(global_from_ego, np.float64)
    xyz = points[:, :3] @ m[:3, :3].T + m[:3, 3]
    return flat(np.column_stack([xyz[:, :2], points[:, 3], sensor_doppler(xyz, points[:, 4], gt)[0]]))


# === Metrics === #

def chamfer(x, y):
    """mean NN distance y -> x + mean x -> y (Euclidean), (M,) y -> x and (N,) x -> y distances."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    y_to_x, x_to_y = cKDTree(x).query(y)[0], cKDTree(y).query(x)[0]
    return float(np.mean(y_to_x) + np.mean(x_to_y)), y_to_x, x_to_y


def iou(syn_xy, gt_xy):
    _, gt_to_syn, syn_to_gt = chamfer(syn_xy, gt_xy)
    p, r = np.mean(np.sqrt(gt_to_syn) < IOU_M), np.mean(np.sqrt(syn_to_gt) < IOU_M)
    return float(p) if p < 1e-3 and r < 1e-3 else float(p * r / (p + r - p * r))


def f1(gt, syn):
    """F1 of the 1:1 (Hungarian) match of (M, 4) and (N, 4) float32 tensors."""
    if len(gt) == 0 or len(syn) == 0:
        return float(len(gt) == len(syn))
    dist = torch.cdist(gt[:, :2], syn[:, :2], p=2.0)
    diff = torch.abs(gt[:, 2:].unsqueeze(1) - syn[:, 2:].unsqueeze(0))
    valid = (dist <= MATCH[0]) & (diff[..., 0] <= MATCH[1]) & (diff[..., 1] <= MATCH[2])
    cost = dist.clone()
    cost[~valid] = MATCH[0] + INVALID_COST
    rows, cols = linear_sum_assignment(cost.numpy())
    tp = valid[torch.from_numpy(rows), torch.from_numpy(cols)].sum().float()
    fn, fp = len(gt) - tp, len(syn) - tp
    recall, precision = tp / (tp + fn + MATCH_EPS), tp / (tp + fp + MATCH_EPS)
    return (2 * (precision * recall) / (precision + recall + MATCH_EPS)).item()


def mmd(x, y):
    """MMD of (N, D) and (M, D) tensors: sum of 5 RBF kernels, bandwidth = mean squared pairwise distance x 2^-2..2."""
    stacked = torch.vstack([x.to(torch.float64), y.to(torch.float64)])
    sq = torch.cdist(stacked, stacked) ** 2
    n = len(stacked)
    bandwidth = (sq.sum() / (n ** 2 - n) if n >= 2 else torch.tensor(1.0, dtype=torch.float64)) + torch.finfo(
        torch.float64).eps
    scales = MMD_MUL ** (torch.arange(MMD_KERNELS, dtype=torch.float64) - MMD_KERNELS // 2)
    k = torch.exp(-sq[None] / (bandwidth * scales)[:, None, None]).sum(dim=0)
    s = len(x)
    return max((k[:s, :s].mean() - 2 * k[:s, s:].mean() + k[s:, s:].mean()).item(), 0.0)


def keyframe(syn, gt):
    """Suite values of one keyframe: syn (N, 4) generated, gt the keyframe's ground truth, both cut to the region."""
    real = gt["points_raw"][region(gt["points_raw"], gt)]
    syn_t, real_t = torch.from_numpy(syn).float(), torch.from_numpy(real).float()
    out = {"cd_loc": np.nan, "iou": 0.0, "mmd_rcs": np.nan, "mmd_doppler": np.nan}
    if len(syn):
        out["cd_loc"] = 0.5 * chamfer(syn[:, :2], real[:, :2])[0]
        out["iou"] = iou(syn[:, :2], real[:, :2])
        out.update({f"mmd_{k}": mmd(syn_t[:, c], real_t[:, c]) for k, c in MMD_COLUMNS.items()})
    out["f1"] = f1(real_t, syn_t)
    hits = misses = 0
    density = []
    for corners in gt["box_bottom_corners"][region(gt["box_center"], gt)]:  # RadarGen's boxes in the region
        inside = Path(corners[:2, :].T)
        n_syn = int(inside.contains_points(syn[:, :2]).sum()) if len(syn) else 0
        n_real = int(inside.contains_points(real[:, :2]).sum()) if len(real) else 0
        density.append(1.0 if n_syn == n_real == 0 else min(n_syn, n_real) / max(n_syn, n_real))
        hits, misses = hits + (n_real > 0 and n_syn > 0), misses + (n_real > 0 and n_syn == 0)
    return dict(out, hits=hits, misses=misses, density=density)


def suite(frames, gts):
    """{column: value} over keyframes and the per-keyframe values. frames: {keyframe_id: (N, 5) flat-up points}."""
    per = {}
    for k, points in frames.items():
        syn = points[region(points, gts[k])][:, [0, 1, 3, 4]].astype(np.float32)
        per[k] = keyframe(syn, gts[k])

    def mean(key):
        v = np.array([per[k][key] for k in per], np.float64)
        return float(np.mean(v[np.isfinite(v)]))

    hits, misses = sum(p["hits"] for p in per.values()), sum(p["misses"] for p in per.values())
    density = np.array([d for p in per.values() for d in p["density"]], np.float64)
    return {"CD-Loc": mean("cd_loc"), "IoU@1m": mean("iou"), "F1": mean("f1"), "Hit rate": hits / (hits + misses),
            "Density sim.": float(np.mean(density)), "RCS MMD": mean("mmd_rcs"),
            "Doppler MMD": mean("mmd_doppler")}, per
