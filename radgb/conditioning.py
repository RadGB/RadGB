"""Ego trajectory and text conditioning.

Ego: a small MLP maps the per-latent-frame ego features (model.D_EGO) to the model width and adds them to the timestep
embedding, so they modulate every block's adaLN like the timestep. Its last layer is zero-initialised. Without ego
all features are 0, the ego flag included.
Text: SANA's caption cross-attention, with the Gemma-2 embeddings of $DATA/captions. Without text: SANA's null caption.
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn


class EgoTimestepEmbedder(nn.Module):
    """SANA's t_embedder plus MLP(ego). The model sets .ego (B, G, D), one row per timestep row, around a forward."""

    def __init__(self, t_embedder, hidden, in_dim):
        super().__init__()
        self.inner = t_embedder
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.ego = None

    def forward(self, t):
        out = self.inner(t)
        e = self.ego.to(out.dtype)
        return out + self.mlp(e.reshape(-1, e.shape[-1]))


class Captions:
    """The caption embeddings of $DATA/captions: get(clip_id) -> (emb (300, 2304), mask (300,)). negative: the same for
    SANA-Video's negative prompt."""

    def __init__(self, root):
        d = os.path.join(root, "captions")
        self.caps = json.load(open(os.path.join(d, "captions.json")))
        self.index = json.load(open(os.path.join(d, "caption_index.json")))
        z = np.load(os.path.join(d, "embeds.npz"))
        self.emb = {int(k[4:]): torch.from_numpy(z[k].astype(np.float32)) for k in z.files if k.startswith("emb_")}
        self.mask = {int(k[5:]): torch.from_numpy(z[k].astype(np.int64)) for k in z.files if k.startswith("mask_")}
        neg = np.load(os.path.join(d, "negative.npz"))
        self.negative = torch.from_numpy(neg["emb"]).float(), torch.from_numpy(neg["mask"]).long()

    def get(self, clip_id):
        i = self.index[self.caps[clip_id]]
        return self.emb[i], self.mask[i]


def null_caption(model):
    """SANA's null caption: (emb (300, 2304), mask (300,))."""
    null = model.y_embedder.y_embedding.detach().float().cpu()
    return null, torch.ones(null.shape[0], dtype=torch.int64)


def text_input(emb, mask, device):
    """(emb, mask) -> y (1, 1, 300, C), mask (1, 1, 1, 300) on device."""
    return emb[None, None].to(device), mask[None, None, None].to(device)
