"""Radar consistency: how often a point's Doppler agrees with the scene's motion, as the share of the recorded points
minus the share of the generated points on the same keyframes (the tables show its absolute value).

Static: points outside every non-static box (moving, unknown velocity or the ego trailer, footprint grown 0.5 m)
whose sensor-relative Doppler is within 1 m/s of a static point's, seen from the nearest radar mount at z = 0.
Moving: points inside a box moving at least 1 m/s (not the ego trailer, footprint grown 0.5 m) whose Doppler is within
2 m/s of that prediction plus the box velocity along the ray. Shares are pooled over points.
"""

import numpy as np

from eval.radar import flat, region, sensor_doppler

MARGIN_M, MOVING_MPS, STATIC_TOL_MPS, MOVING_TOL_MPS = 0.5, 1.0, 1.0, 2.0


def footprint(xy, center, yaw, half_extents):
    """(N,) index of the first box whose x, y footprint, grown by MARGIN_M, holds each point, -1 for none."""
    if len(center) == 0:
        return np.full(len(xy), -1, np.int64)
    rot = np.zeros((len(yaw), 3, 3))
    rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1], rot[:, 2, 2] = (np.cos(yaw), -np.sin(yaw), np.sin(yaw),
                                                                            np.cos(yaw), 1.0)
    centers = np.column_stack([center[:, :2], np.zeros(len(center))])
    grown = np.column_stack([half_extents[:, :2] + MARGIN_M, np.full(len(yaw), np.inf)])
    points = np.column_stack([xy[:, :2], np.zeros(len(xy))])
    local = np.einsum("nbi,bij->nbj", points[:, None, :] - centers[None], rot)
    inside = np.all(np.abs(local) <= grown[None], axis=2)
    return np.where(inside.any(axis=1), np.argmax(inside, axis=1), -1).astype(np.int64)


def agreement(points, gt):
    """(static, moving) bool per point of one keyframe's flat-up points (N, 5) inside the region."""
    points = points[region(points, gt)].astype(np.float64)
    xy, doppler = points[:, :2], points[:, 4]
    ground = np.column_stack([xy, np.zeros(len(xy))])
    d_static, _, rays = sensor_doppler(ground, np.zeros(len(xy)), gt)
    velocity = np.asarray(gt["motion_velocity"], np.float64).reshape(-1, 2)
    speed, trailer = np.linalg.norm(velocity, axis=1), np.asarray(gt["motion_ego_trailer"], bool)
    box = footprint(xy, np.asarray(gt["motion_center"], np.float64).reshape(-1, 3), np.asarray(gt["motion_yaw"]),
                    np.asarray(gt["motion_lwh"], np.float64).reshape(-1, 3) / 2)
    nonstatic, moving = np.zeros(len(xy), bool), np.zeros(len(xy), bool)
    nonstatic[box >= 0] = (~(speed < MOVING_MPS) | trailer)[box[box >= 0]]  # unknown (NaN) speed: not static
    moving[box >= 0] = ((speed >= MOVING_MPS) & ~trailer)[box[box >= 0]]
    d_box = d_static[moving] + np.sum(velocity[box[moving]] * rays[moving, :2], axis=1)
    return (np.abs((doppler - d_static)[~nonstatic]) < STATIC_TOL_MPS,
            np.abs(doppler[moving] - d_box) < MOVING_TOL_MPS)


def consistency(frames, gts):
    """{"Static", "Moving"}: recorded share minus generated share, on the keyframes of frames."""
    gen = [agreement(frames[k], gts[k]) for k in frames]
    real = [agreement(flat(gts[k]["points_raw"]), gts[k]) for k in frames]
    share = lambda values, i: float(np.concatenate([v[i] for v in values]).astype(np.float64).mean())
    return {"Static": share(real, 0) - share(gen, 0), "Moving": share(real, 1) - share(gen, 1)}
