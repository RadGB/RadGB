"""The RadGB model: SANA-Video 2B over four latent streams, {stream: (B, 16, T', 60, 104)} (STREAMS):

    rgb             the 400 x 832 camera image between 32 px of black above and 48 px below (480 x 832)
    radar_density   the radar maps of the forward half of the BEV grid (radar.py), 416 x 832 px between 32 px of
    radar_rcs       black above and below (480 x 832)
    radar_doppler

Inside the model the streams are stacked into one 240 x 104 latent video for SANA's forward. One attention runs over
all tokens. The FFN (a 3 x 3 convolution) runs on each stream alone, so no convolution mixes two streams.

Extra input channels on every token (zero-initialised weights, so at initialisation each stream is plain SANA-Video):
stream id (4) | box render latent (16) + box flag (1) (camera view on rgb, BEV on the radar streams).

Positions: rgb keeps SANA's RoPE positions. The three radar streams share one set: height = their row below the
camera rows, width = AzRoPE, the camera token column their BEV cell projects to (radar.azrope_columns).

Noise: each group (rgb, radar) has a timestep per latent frame, {group: (B, T')}. Given latents (the black bands, the
first camera frame, the whole camera stream in camera_to_radar) have timestep 0.

Radar only (the radar-only ablation, camera False): the rgb stream is not a token. The radar streams keep their
positions, and the forward returns rgb as given.
"""

import functools
import os
from types import SimpleNamespace

import pyrallis
import torch
import torch.nn as nn
from diffusers import FlowMatchEulerDiscreteScheduler

from diffusion.model.builder import MODELS, build_model, get_vae, vae_decode, vae_encode
from diffusion.model.nets.sana_blocks import PatchEmbedMS3D
from diffusion.model.nets.sana_multi_scale_video import SanaMSVideo
from diffusion.utils.config import SanaVideoConfig, model_video_init_config
from radgb import SANA
from radgb.conditioning import EgoTimestepEmbedder
from radgb.radar import BAND, PATCH

CONFIG = os.path.join(SANA, "configs", "sana_video_config", "Sana_2000M_480px_AdamW_fsdp.yaml")  # SANA-Video 2B 480p
PRETRAINED = "hf://Efficient-Large-Model/SANA-Video_2B_480p/checkpoints/SANA_Video_2B_480p.pth"
WAN_VAE = "hf://Efficient-Large-Model/SANA-Video_2B_480p/vae/Wan2.1_VAE.pth"
LATENT_CHANNELS = 16  # Wan2.1 VAE
TIME_STRIDE = 4  # Wan2.1: pixel frames per latent frame after frame 0
NUM_TIMESTEPS = 1000  # timestep = sigma * NUM_TIMESTEPS
STEPS, FLOW_SHIFT, CFG_TEXT = 50, 8.0, 6.0  # SANA-Video's sampler: Euler steps, shift, text guidance
D_EGO = TIME_STRIDE * 4 + 1  # ego per latent frame: 4 frames x (x, y, sin yaw, cos yaw), ego flag

STREAMS = ("rgb", "radar_density", "radar_rcs", "radar_doppler")
GROUPS = {"rgb": STREAMS[:1], "radar": STREAMS[1:]}
STREAM_HW = (60, 104)  # latent cells of every stream
CAMERA_BAND = (4, 6)  # latent rows of black above / below the camera image
BANDS = {"rgb": CAMERA_BAND, **{name: BAND for name in GROUPS["radar"]}}
AUX_CHANNELS = len(STREAMS) + LATENT_CHANNELS + 1  # stream id, box, box flag
# setting -> groups given on every frame. radar_only: the radar-only model, the camera unused
SETTINGS = {"joint": (), "camera_free": (), "camera_to_radar": ("rgb",), "radar_only": ("rgb",)}


def band_mask(name):
    """(1, 1, 1, *STREAM_HW) 1 on the stream's black band rows."""
    top, bottom = BANDS[name]
    m = torch.zeros((1, 1, 1, *STREAM_HW))
    m[..., :top, :] = 1
    m[..., STREAM_HW[0] - bottom:, :] = 1
    return m


def given_masks(frames, setting):
    """{stream: (1, 1, frames, *STREAM_HW)} 1 on the given (clean, timestep 0) cells of the setting."""
    m = {name: band_mask(name).repeat(1, 1, frames, 1, 1) for name in STREAMS}
    if setting == "joint":
        m["rgb"][:, :, 0] = 1
    for name in (s for g in SETTINGS[setting] for s in GROUPS[g]):
        m[name][:] = 1
    return m


def timesteps(level, setting, frames):
    """level (1,) timestep -> {group: (1, frames)} per latent frame, 0 on the frames the setting gives."""
    keep = {g: torch.ones((1, frames), dtype=torch.long, device=level.device) for g in GROUPS}
    if setting == "joint":
        keep["rgb"][:, 0] = 0
    for g in SETTINGS[setting]:
        keep[g][:] = 0
    return {g: level[:, None] * k for g, k in keep.items()}


def build_aux(box_cam, box_bev, has_box):
    """The extra input channels, {stream: (B, AUX_CHANNELS, T', *STREAM_HW)}. box_cam, box_bev (B, 16, T', 60, 104):
    box render latents. has_box (B, T'): 0/1 per latent frame."""
    b, _, t = box_cam.shape[:3]
    zeros = lambda ch: box_cam.new_zeros((b, ch, t, *STREAM_HW), dtype=torch.float32)  # noqa: E731
    flag = lambda v: v.float().view(b, 1, -1, 1, 1).expand(-1, -1, t, *STREAM_HW)  # noqa: E731
    streams = {}
    for i, name in enumerate(STREAMS):
        sid = zeros(len(STREAMS))
        sid[:, i] = 1
        box, box_flag = (box_cam if name == "rgb" else box_bev), flag(has_box)
        streams[name] = torch.cat([sid, box.float() * box_flag, box_flag], 1)
    return streams


def _stack(streams, names):
    """{stream: (B, C, T', h, w)} -> (B, C, T', len(names) h, w), the streams names stacked in order."""
    return torch.cat([streams[name] for name in names], -2)


class RadGB(SanaMSVideo):
    """SANA-Video over the four streams: the input layer takes the latent + AUX_CHANNELS, every block's FFN runs per
    stream, the radar streams get AzRoPE positions."""

    def __init__(self, **kwargs):
        kwargs["in_channels"] = LATENT_CHANNELS
        super().__init__(**kwargs)
        old = self.x_embedder
        self.x_embedder = PatchEmbedMS3D(old.patch_size, LATENT_CHANNELS + AUX_CHANNELS, old.proj.out_channels,
                                         kernel_size=old.kernel_size, bias=True)
        nn.init.zeros_(self.x_embedder.proj.weight)
        nn.init.zeros_(self.x_embedder.proj.bias)
        # tokens contiguous (B, N, C), not the transposed view PatchEmbedMS3D returns: the layout the weights were trained
        # with (the bf16 kernels downstream round differently on the two)
        self.x_embedder.register_forward_hook(lambda module, args, out: out.contiguous())
        self._columns = None  # AzRoPE columns of the current forward
        for block in self.blocks:
            block.mlp.forward = functools.partial(self._stream_ffn, block.mlp.forward)

    def _stream_ffn(self, ffn, x, HW=None, **kwargs):
        """The block's FFN on each stream alone: x (B, N, C), N = frames x streams x h x w tokens."""
        h, w, k = STREAM_HW[0] // PATCH, STREAM_HW[1] // PATCH, len(self.streams)
        per_stream = x.view(len(x), self.f, k, h * w, -1).transpose(1, 2).flatten(0, 1).flatten(1, 2)
        y = ffn(per_stream, HW=(self.f, h, w), **kwargs)
        return y.reshape(len(x), k, self.f, h * w, -1).transpose(1, 2).reshape(x.shape[:2] + y.shape[-1:])

    def forward(self, x, timestep, y, aux, columns, ego, mask=None, **kwargs):
        """One clip. x {stream: (1, 16, T', 60, 104)}. timestep {group: (1, T')}. aux: build_aux's. columns (1, 30, 52):
        radar.azrope_columns. ego (1, T', D_EGO). -> {stream: (1, 16, T', 60, 104)} flow velocity."""
        h = STREAM_HW[0] // PATCH  # token rows per stream
        groups = [g for g, names in GROUPS.items() for s in names if s in self.streams]
        rows = torch.cat([timestep[g][..., None].expand(-1, -1, h) for g in groups], -1)  # (1, T', token rows)
        band = torch.ones_like(rows[0, 0], dtype=torch.bool)
        for i, name in enumerate(self.streams):
            top, bottom = BANDS[name]
            band[i * h + top // PATCH:(i + 1) * h - bottom // PATCH] = False
        rows = torch.where(band, 0, rows).flatten(1)[:, None]  # (1, 1, T' x token rows), bands at 0
        self._columns = columns
        self.t_embedder.ego = ego.repeat_interleave(len(self.streams) * h, 1)  # one row per token row
        try:
            out = super().forward(_stack(x, self.streams), rows, y, mask=mask,
                                  data_info={"image_vae_embeds": _stack(aux, self.streams)}, **kwargs)
        finally:
            self.t_embedder.ego = None
        return {**x, **dict(zip(self.streams, out.split(STREAM_HW[0], -2)))}

    def _apply_positional_embedding(self, x, bs, start_f=None, end_f=None):
        """SANA's RoPE positions of the four streams stacked. The radar streams take the first radar stream's positions.
        With AzRoPE their width rotation is exp(i column omega_w) on every width frequency."""
        h = STREAM_HW[0] // PATCH
        pe = self.rope((self.f, len(STREAMS) * h, self.w), x.device).view(self.f, len(STREAMS) * h, self.w, -1).clone()
        n = self.rope.attention_head_dim // 6  # WanRotaryPosEmbed: temporal, then n height, n width frequencies
        if self.azrope:
            omega = torch.angle(self.rope.freqs[1, -n:]).to(pe.device)  # row 1 = position 1: its angle is omega
            angle = self._columns[0, ..., None].to(omega.dtype) * omega
            pe[:, h:2 * h, :, -n:] = torch.polar(torch.ones_like(angle), angle).to(pe.dtype)
        for i in (2, 3):
            pe[:, i * h:(i + 1) * h] = pe[:, h:2 * h]
        if not self.camera:
            pe = pe[:, h:]
        return x, pe.reshape(1, 1, -1, pe.shape[-1])


@MODELS.register_module()
def RadGB_2000M_P2_D20(**kwargs):
    return RadGB(depth=20, hidden_size=2240, patch_size=(1, PATCH, PATCH), num_heads=20, **kwargs)


def sigmas(steps, flow_shift):
    """(steps + 1,) the sampler's noise levels, 1 -> 0 (SANA-Video's FlowEuler)."""
    scheduler = FlowMatchEulerDiscreteScheduler(shift=flow_shift)
    scheduler.set_timesteps(steps)
    return scheduler.sigmas


@functools.cache
def sana_config():
    """SANA-Video's config (CONFIG)."""
    return pyrallis.load(SanaVideoConfig, open(CONFIG))


def build(azrope=True, camera=True, grad_checkpoint=False):
    """RadGB (SANA-Video 2B) with the ego embedder, before any weights are loaded. azrope False: the w/o AzRoPE
    ablation. camera False: the radar-only ablation. grad_checkpoint: recompute the activations in the backward
    (training)."""
    config = sana_config()
    model = build_model("RadGB_2000M_P2_D20", use_grad_checkpoint=grad_checkpoint,
                        use_fp32_attention=getattr(config.model, "fp32_attention", False),
                        # latent_size 64: SANA-Video's base size. No caption dropout inside SANA (the caller drops text)
                        **{**model_video_init_config(config, latent_size=64), "class_dropout_prob": 0.0})
    model.t_embedder = EgoTimestepEmbedder(model.t_embedder, model.t_block[-1].in_features, D_EGO)
    model.azrope, model.camera = azrope, camera
    model.streams = STREAMS if camera else GROUPS["radar"]
    return model


def load(ckpt, device="cuda"):
    """RadGB in eval mode with a checkpoint's weights. Its "azrope" and "camera" keys (absent: True) set the
    ablations."""
    state = torch.load(ckpt, map_location="cpu")
    model = build(azrope=state.get("azrope", True), camera=state.get("camera", True))
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def load_wan_vae(device="cuda"):
    """SANA-Video's Wan2.1 VAE (fp32)."""
    return get_vae("WanVAE", WAN_VAE, device, dtype=torch.float32,
                   config=SimpleNamespace(vae_latent_dim=LATENT_CHANNELS, vae_pretrained=WAN_VAE))


@torch.no_grad()
def wan_encode(vae, video):
    """(1, 3, T, H, W) in [-1, 1] -> (1, 16, T', H / 8, W / 8) Wan latent (the mean: deterministic)."""
    return vae_encode("WanVAE", vae, video, sample_posterior=False, device="cuda")


@torch.no_grad()
def wan_decode(vae, z):
    """(16, T', h, w) Wan latent -> (3, T, 8 h, 8 w) float in [-1, 1] (not clamped)."""
    return vae_decode("WanVAE", vae, [z])[0].float()
