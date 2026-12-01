"""The radar side of RadGB: the BEV grid, the radar maps' value ranges, the Doppler mu-law code, the camera geometry,
the AzRoPE width positions and point recovery from generated maps.

BEV grid: 832 x 832 cells over +-50 m around the ego (x forward, y left; row 0 = 50 m ahead, column 0 = 50 m left).
Each radar stream is its forward half (416 x 832 px, 52 x 104 latent cells) between 4 + 4 latent rows of black, 60 x 104
latent cells, the camera stream's shape.

Point recovery is RadarGen's (Borreda et al., https://github.com/tomerborreda/RadarGen): the density map is deconvolved
by iteratively re-weighted L1 around FISTA, and every recovered cell reads its RCS and Doppler from the other two maps.
"""

import math

import numpy as np
import torch

EXTENT_M = 50.0  # the grid (and the eval region) covers +-50 m in x and y
BEV_SIZE = 832  # cells per side
RESOLUTION_M = 2 * EXTENT_M / BEV_SIZE
VAE_STRIDE = 8  # Wan2.1: pixels per latent cell
PATCH = 2  # SANA-Video: latent cells per token side
BAND = (4, 4)  # latent rows of black above / below the forward half in each radar stream
TILE_HW = (BEV_SIZE // VAE_STRIDE // 2, BEV_SIZE // VAE_STRIDE)  # (52, 104) latent cells
IMAGE_TOKENS_W = 832 // VAE_STRIDE // PATCH  # token columns of the camera image

RCS_DBSM = (-20.0, 66.0)  # RCS map range
DOPPLER_MPS = 60.0  # Doppler map range: +-60 m/s
DOPPLER_MU = 20  # mu-law code of the Doppler map

# Recovery (RadarGen's settings in metres, scaled to the 832 grid)
SIGMA_CELLS = 3.25  # density splat sigma
L1_WEIGHT = 0.0018
IRL1_ITERS = 5
FISTA_ITERS = 3000
MIN_STRENGTH = 2.0  # min deconvolved strength kept as a point
# FISTA constants of RadarGen's solver
LIPSCHITZ_MARGIN, IRL1_EPSILON = 1.05, 1e-6
FISTA_TOLERANCE, FISTA_CHECK_EVERY, FISTA_MIN_ITERS, NORM_EPSILON = 1e-5, 20, 10, 1e-9


def bev_to_ego(rc):
    """(N, 2) continuous (row, col) BEV cells -> (N, 2) ego x, y [m]."""
    return EXTENT_M - rc * RESOLUTION_M


def mu_encode(doppler):
    """Doppler [m/s] -> its mu-law code (mu_decode's inverse)."""
    return np.sign(doppler) * DOPPLER_MPS * np.log1p(
        DOPPLER_MU * np.minimum(np.abs(doppler), DOPPLER_MPS) / DOPPLER_MPS) / math.log1p(DOPPLER_MU)


def mu_decode(code):
    """Doppler mu-law code [m/s over +-DOPPLER_MPS] -> Doppler [m/s]. The code is v_max sign(v) log1p(mu |v| / v_max) /
    log1p(mu), v_max = DOPPLER_MPS, mu = DOPPLER_MU: finer steps near 0 m/s, where most points are."""
    v_max = DOPPLER_MPS
    return np.sign(code) * v_max / DOPPLER_MU * np.expm1(np.minimum(np.abs(code), v_max) / v_max * math.log1p(DOPPLER_MU))


def invert(a_from_b):
    """b_from_a of a rigid transform (4, 4). Its products run in the input's dtype."""
    rot_t = a_from_b[:3, :3].T  # a view: keep this op order, the data is reproduced bitwise
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot_t, -rot_t @ a_from_b[:3, 3]
    return m


def transform(points, a_from_b):
    """(N, 3) points in frame b -> frame a."""
    return points @ a_from_b[:3, :3].T + a_from_b[:3, 3]


def in_frustum(points_cam, intrinsic, image_hw):
    """(N,) bool: (N, 3) camera-frame points in front of the camera that project inside the image."""
    view = np.eye(4)
    view[:3, :3] = intrinsic
    p = points_cam.T
    uvw = np.dot(view, np.concatenate((p, np.ones((1, p.shape[1])))))[:3, :]
    uv = uvw / uvw[2]
    return (p[2, :] > 0) & (uv[0] >= 0) & (uv[0] < image_hw[1]) & (uv[1] >= 0) & (uv[1] < image_hw[0])


def in_camera(points, intrinsic, a_from_camera, image_hw):
    """(N,) bool: (N, 3) frame-a points in front of the camera that project inside the image (RadarGen's filter)."""
    return in_frustum(transform(points, invert(a_from_camera)), intrinsic, image_hw)


def azrope_columns(intrinsic, ego_from_camera, image_w):
    """(30, 52) float32 AzRoPE width position of each radar stream token: the camera token column (0..51 across the
    image) its BEV cell centre projects to. Pinhole. Cells outside the view keep the azimuth clipped to +-80 deg and the
    column to 15% beyond the image edges. The band token rows keep their own column 0..51. intrinsic (3, 3) and
    image_w are the camera's. ego_from_camera (4, 4)."""
    rows, cols = TILE_HW[0] // PATCH, TILE_HW[1] // PATCH
    rc = (np.stack(np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij"), -1).reshape(-1, 2) + 0.5) * (
        BEV_SIZE / cols)
    xy = bev_to_ego(rc)
    cam = transform(np.column_stack([xy, np.zeros(len(xy))]), invert(np.asarray(ego_from_camera)))
    azimuth = np.clip(np.arctan2(cam[:, 0], cam[:, 2]), -np.radians(80), np.radians(80))
    u = intrinsic[0, 2] + intrinsic[0, 0] * np.tan(azimuth)
    col = np.clip(u, -0.15 * image_w, 1.15 * image_w) / image_w * IMAGE_TOKENS_W - 0.5
    own = [np.broadcast_to(np.arange(cols, dtype=col.dtype), (b // PATCH, cols)) for b in BAND]
    return torch.from_numpy(np.concatenate([own[0], col.reshape(rows, cols), own[1]])).float()


def gaussian_kernel(sigma):
    """(K, K) float64 Gaussian of the density splat, K = 2 int(3 sigma) + 1, zero beyond 3 sigma."""
    half = int(3 * sigma)
    offsets = np.arange(-half, half + 1)
    d_sq = offsets[:, None] ** 2 + offsets[None, :] ** 2
    kernel = np.exp(-d_sq / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    kernel[d_sq >= (3 * sigma) ** 2] = 0.0
    return kernel


def _fista(target, kernel_fft, lipschitz, threshold):
    """FISTA for 1/2 |k * x - target|^2 + sum threshold lipschitz |x| (circular convolution)."""
    x = torch.zeros_like(target)
    z, x_prev, t = x.clone(), x.clone(), 1.0
    for i in range(FISTA_ITERS):
        residual = torch.fft.ifft2(kernel_fft * torch.fft.fft2(z)).real - target
        step = z - torch.fft.ifft2(torch.conj(kernel_fft) * torch.fft.fft2(residual)).real / lipschitz
        x_next = torch.sign(step) * torch.relu(torch.abs(step) - threshold)
        t_next = (1.0 + np.sqrt(1.0 + 4.0 * t ** 2)) / 2.0
        z = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x, t = x_next, t_next
        if i % FISTA_CHECK_EVERY == 0:
            change = torch.norm(x - x_prev) / (torch.norm(x_prev) + NORM_EPSILON)
            if i > FISTA_MIN_ITERS and change < FISTA_TOLERANCE:
                break
            x_prev = x.clone()
    return x


def deconvolve(density, device):
    """(H, W) density in [0, 1], max 1 -> (H, W) float32 sparse point strength (IRL1 around FISTA)."""
    kernel = torch.from_numpy(gaussian_kernel(SIGMA_CELLS)).float()
    density = torch.from_numpy(density).float().to(device)
    half, (h, w) = kernel.shape[0] // 2, density.shape
    psf = torch.zeros((h, w), device=device)
    psf[h // 2 - half:h // 2 + half + 1, w // 2 - half:w // 2 + half + 1] = kernel
    kernel_fft = torch.fft.fft2(torch.fft.ifftshift(psf))
    lipschitz = LIPSCHITZ_MARGIN * torch.max(torch.abs(kernel_fft) ** 2).item()
    weights = torch.ones_like(density)
    for _ in range(IRL1_ITERS):
        x = _fista(density, kernel_fft, lipschitz, L1_WEIGHT * weights / lipschitz)
        weights = 1.0 / (torch.abs(x) + IRL1_EPSILON)
    return x.cpu().numpy()


def from_unit(values, low, high):
    """[-1, 1] -> [low, high], linear."""
    return (values + 1) / 2 * (high - low) + low


def recover_points(maps, linear=False, device="cuda"):
    """(3, H, W) decoded density, RCS and Doppler maps in [-1, 1] -> (N, 5) float32 points x, y, z [m] (ego frame, z 0,
    at cell centres), RCS [dBsm], Doppler [m/s] (ground-relative, mu-law decoded unless linear), one per recovered
    cell."""
    density_map, rcs_map, doppler_map = (maps + maps + maps) / 3  # (3x)/3 as RadarGen's recovery: bitwise parity
    density = np.clip((density_map + 1) / 2, 0, None)
    if density.max() <= 0:
        return np.zeros((0, 5), np.float32)
    strength = deconvolve(density / density.max(), device)
    cells = np.argwhere(strength > MIN_STRENGTH)
    rcs = from_unit(rcs_map[cells[:, 0], cells[:, 1]], *RCS_DBSM)
    doppler = from_unit(doppler_map[cells[:, 0], cells[:, 1]], -DOPPLER_MPS, DOPPLER_MPS)
    points = np.column_stack([bev_to_ego(cells + 0.5), np.zeros(len(cells)), rcs, doppler]).astype(np.float32)
    if not linear:
        points[:, 4] = mu_decode(points[:, 4])
    return points
