"""The images the VAE encodes, per frame: the radar maps and the two box renders (CPU).

Radar maps follow RadarGen (Borreda et al., https://github.com/tomerborreda/RadarGen): each point is snapped to its BEV
cell (one point per cell, the highest RCS), density = the occupancy splatted with a Gaussian, RCS and Doppler = the
value of the nearest occupied cell. Here on the 832 grid, only the points the camera sees, the Doppler mu-law coded
(linear: the w/o mu-law ablation).
Box renders: the BEV footprints in a flat class colour (static boxes x STATIC), and the camera view with every face in
its class colour darkened by range (SHADE_KNOTS) and gray box edges where no nearer box hides them. Gray background.
"""

import numpy as np
from scipy import ndimage

from radgb.radar import BEV_SIZE, DOPPLER_MPS, EXTENT_M, RCS_DBSM, RESOLUTION_M, SIGMA_CELLS, bev_to_ego, \
    gaussian_kernel, invert, mu_encode, transform

FILL_CELLS = 83.2  # RCS / Doppler fill radius [cells]: RadarGen's 51.2 at 512 cells, the same metres
# Class colours (prepare.truckscenes.CLASSES order); sign magenta, so no class is gray
COLORS = np.array([(0, 120, 255), (255, 140, 0), (255, 220, 0), (0, 220, 220), (255, 0, 0), (180, 0, 255),
                   (0, 200, 0), (255, 0, 200)], dtype=np.float64) / 255
STATIC = 0.5  # BEV colour factor of a static box
SHADE_KNOTS = ((0.0, 50.0, 150.0), (1.0, 0.3, 0.2))  # camera face brightness vs range [m]: steep to 50 m, then gentle
EDGE_COLOR = np.array([200, 200, 200], dtype=np.float64) / 255
EDGE_PX = 3  # edge width
NEAR_M = 0.1  # edges are cut at this camera depth
DEPTH_TOLERANCE, DEPTH_SLACK_M = 0.02, 0.25  # an edge sample is hidden beyond the nearest box by more than these
# Box corners (signs along box x, y, z) and the 12 edges
CORNERS = np.array([[1, 1, 1], [1, -1, 1], [1, -1, -1], [1, 1, -1],
                    [-1, 1, 1], [-1, -1, 1], [-1, -1, -1], [-1, 1, -1]], dtype=np.float64)
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def unit(values, low, high):
    """values clipped to [low, high], mapped linearly to [-1, 1]."""
    return (np.clip(values, low, high) - low) / (high - low) * 2 - 1


def radar_maps(points, linear=False):
    """(N, 5) ego-frame points (x, y, z, RCS, Doppler) -> (3, 3, 832, 832) float32 in [-1, 1]: the density, RCS and
    Doppler maps, each as 3 identical channels. linear: the Doppler map without the mu-law code."""
    doppler = points[:, 4]
    code = doppler if linear else mu_encode(doppler)
    cells = np.floor((EXTENT_M - points[:, :2]) / RESOLUTION_M).astype(np.int64)  # (row, col)
    ok = np.all((cells >= 0) & (cells < BEV_SIZE), axis=1)
    cells, rcs, code = cells[ok], points[ok, 3], code.astype(np.float32)[ok]
    by_rcs = np.argsort(-rcs, kind="stable")  # one point per cell: the highest RCS
    _, first = np.unique(cells[by_rcs, 0] * BEV_SIZE + cells[by_rcs, 1], return_index=True)
    keep = by_rcs[first]
    cells, rcs, code = cells[keep], rcs[keep], code[keep]
    occupied = np.zeros((BEV_SIZE, BEV_SIZE), dtype=bool)
    occupied[cells[:, 0], cells[:, 1]] = True
    if occupied.any():
        density = ndimage.convolve(occupied.astype(np.float64), gaussian_kernel(SIGMA_CELLS), mode="constant")
        density = density / density.max()
        distance, (row, col) = ndimage.distance_transform_edt(~occupied, return_indices=True)
        far = distance > FILL_CELLS
        filled = []
        for values, background in ((rcs, RCS_DBSM[0]), (code, 0.0)):
            sparse = np.full(occupied.shape, background, dtype=np.float64)
            sparse[cells[:, 0], cells[:, 1]] = values
            filled.append(np.where(far, background, sparse[row, col]))
    else:
        density, filled = np.zeros(occupied.shape), [np.full(occupied.shape, RCS_DBSM[0]), np.zeros(occupied.shape)]
    maps = np.stack([density * 2 - 1, unit(filled[0], *RCS_DBSM), unit(filled[1], -DOPPLER_MPS, DOPPLER_MPS)])
    return np.repeat(maps[:, None], 3, axis=1).astype(np.float32)


def frame_boxes(clip, t):
    """Frame t's boxes of a clips/<id>.npz: centers, rotations (ego_from_box), half extents, classes, moving."""
    a, b = clip["box_offsets"][t], clip["box_offsets"][t + 1]
    return [clip[k][a:b] for k in ("box_center", "box_rotation", "box_half_extents", "box_class", "box_moving")]


def render_bev(boxes):
    """(3, 832, 832) float32: each box's footprint (cell centres inside its rotated l x w rectangle, later boxes on
    top) in its class colour, x STATIC if static, 0 (gray) elsewhere."""
    centers, rotations, halves, classes, moving = boxes
    rows, cols = np.meshgrid(np.arange(BEV_SIZE), np.arange(BEV_SIZE), indexing="ij")
    xy = bev_to_ego(np.column_stack([rows.ravel(), cols.ravel()]) + 0.5)
    image = np.full((BEV_SIZE * BEV_SIZE, 3), -1.0)
    colors = COLORS[classes] * np.where(moving, 1.0, STATIC)[:, None]
    for center, rotation, half, color in zip(centers, rotations, halves, colors):
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        dx, dy = (xy - center[:2]).T
        inside = (np.abs(np.cos(yaw) * dx + np.sin(yaw) * dy) <= half[0]) & \
                 (np.abs(-np.sin(yaw) * dx + np.cos(yaw) * dy) <= half[1])
        image[inside] = 2 * color - 1
    image[(image == -1).all(1)] = 0.0
    return image.T.reshape(3, BEV_SIZE, BEV_SIZE).astype(np.float32)


def pixel_rays(uv, intrinsic):
    """(N, 2) pixel (column, row) -> (N, 3) unit rays in the camera frame."""
    rays = np.column_stack([uv, np.ones(len(uv))]).astype(np.float64) @ np.linalg.inv(intrinsic).T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def ray_box_entry(directions, centers, rotations, halves):
    """(N, B) distance [m] along each ray from the camera origin to where it enters each oriented box (slab method),
    0 from inside, inf on a miss or a box behind."""
    origin = np.einsum("bi,bij->bj", np.zeros(3) - centers, rotations)  # (B, 3)
    directions = np.einsum("ni,bij->nbj", directions, rotations)  # (N, B, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (-halves - origin) / directions, (halves - origin) / directions
    parallel = directions == 0
    inside = np.broadcast_to(np.abs(origin) <= halves, parallel.shape)
    t_lo = np.where(parallel, np.where(inside, -np.inf, np.inf), np.minimum(t0, t1)).max(axis=2)
    t_hi = np.where(parallel, np.where(inside, np.inf, -np.inf), np.maximum(t0, t1)).min(axis=2)
    entry = np.maximum(t_lo, 0.0)
    return np.where(t_hi >= entry, entry, np.inf)


def edge_pixels(corners, intrinsic, image_hw, nearest):
    """Flat pixel indices of one box's edges (camera-frame corners (8, 3)), cut at NEAR_M, sampled every half pixel,
    kept where no box is nearer on that pixel's ray by more than max(DEPTH_SLACK_M, DEPTH_TOLERANCE * range)."""
    height, width = image_hw
    kept = [np.zeros(0, np.int64)]
    for i, j in EDGES:
        a, b = corners[i], corners[j]
        if a[2] < NEAR_M and b[2] < NEAR_M:
            continue
        if min(a[2], b[2]) < NEAR_M:
            s = (NEAR_M - a[2]) / (b[2] - a[2])
            a, b = (a + s * (b - a), b) if a[2] < NEAR_M else (a, a + s * (b - a))
        ends = (np.array([a, b]) @ intrinsic.T)[:, :2] / np.array([a[2], b[2]])[:, None]
        n = int(min(2 * (height + width), 2 * np.linalg.norm(ends[1] - ends[0]) + 2))
        points = a + np.linspace(0, 1, n)[:, None] * (b - a)
        uv = np.rint((points @ intrinsic.T)[:, :2] / points[:, 2:3]).astype(np.int64)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        pixel = uv[ok, 1] * width + uv[ok, 0]
        r = np.linalg.norm(points[ok], axis=1)
        kept.append(pixel[r <= nearest[pixel] + np.maximum(DEPTH_SLACK_M, DEPTH_TOLERANCE * r)])
    return np.concatenate(kept)


def render_camera(boxes, intrinsic, ego_from_camera, image_hw):
    """(3, H, W) float32 at the calibration's image size: every box face pixel in its class colour times the
    SHADE_KNOTS brightness at the range of the nearest box on its ray, gray (EDGE_COLOR) edges on top, 0 (gray)
    elsewhere."""
    centers, rotations, halves, classes, _ = boxes
    height, width = image_hw
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    rays = pixel_rays(np.column_stack([cols.ravel(), rows.ravel()]).astype(np.float64), intrinsic)
    camera_from_ego = invert(np.asarray(ego_from_camera, dtype=np.float64))
    centers = transform(np.asarray(centers, np.float64).reshape(-1, 3), camera_from_ego)
    rotations = camera_from_ego[:3, :3] @ np.asarray(rotations, np.float64).reshape(-1, 3, 3)
    halves = np.asarray(halves, np.float64).reshape(-1, 3)
    nearest, index = np.full(len(rays), np.inf), np.full(len(rays), -1)
    for b in range(len(centers)):
        r = ray_box_entry(rays, centers[b:b + 1], rotations[b:b + 1], halves[b:b + 1])[:, 0]
        closer = r < nearest
        nearest[closer], index[closer] = r[closer], b
    image = np.full((len(rays), 3), -1.0)
    hit = index >= 0
    image[hit] = 2 * COLORS[np.asarray(classes)[index[hit]]] - 1
    for b in range(len(centers)):
        pixel = edge_pixels(centers[b] + (CORNERS * halves[b]) @ rotations[b].T, intrinsic, image_hw, nearest)
        for dv in range(-(EDGE_PX // 2), EDGE_PX - EDGE_PX // 2):
            for du in range(-(EDGE_PX // 2), EDGE_PX - EDGE_PX // 2):
                v, u = pixel // width + dv, pixel % width + du
                ok = (v >= 0) & (v < height) & (u >= 0) & (u < width)
                image[v[ok] * width + u[ok]] = 2 * EDGE_COLOR - 1
    image = image.astype(np.float32).T  # (3, H * W)
    edge = np.isclose(image, (2 * EDGE_COLOR - 1)[:, None], atol=1e-6).all(0)
    background = (image == -1).all(0)
    face = np.flatnonzero(~edge & ~background)
    image[:, face] = (image[:, face] + 1) * np.interp(nearest[face], *SHADE_KNOTS) - 1
    image[:, background] = 0.0
    return image.reshape(3, height, width).astype(np.float32)
