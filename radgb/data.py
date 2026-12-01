"""The prepared clips: 17 frames at 10 Hz, 5 latent frames, read from $DATA/<split>/

    clips.jsonl              one line per clip: clip_id, scene, caption. The clip order sets the sampling seeds
    rgb/<id>.safetensors     latents (16, 5, 60, 104): the camera, black bands included
    radar/<id>.safetensors   latents (3, 16, 5, 60, 104): density, RCS and Doppler maps, black bands included
    boxes/<id>.safetensors   camera, bev (16, 5, 60, 104): box render latents. annotated (17,): boxes per frame
    ego/<id>.npy             (17, 4) ego pose per frame relative to frame 0: x / 50 m, y / 50 m, sin yaw, cos yaw
    calib/<id>.npz           intrinsic (3, 3), image_hw (2,), ego_from_camera (4, 4), global_from_ego (17, 4, 4)
"""

import json
import os

import numpy as np
import torch
from safetensors.torch import load_file

from radgb.model import STREAMS, TIME_STRIDE
from radgb.radar import azrope_columns


def latent_flags(frames):
    """(17,) bool per frame -> (5,) 0/1 per latent frame: 1 where every frame it encodes is True (frame 0, then groups of
    TIME_STRIDE)."""
    return torch.cat([frames[:1], frames[1:].view(-1, TIME_STRIDE).all(1)]).float()


class Clips(torch.utils.data.Dataset):
    """Per clip of a split: the four stream latents {stream: (16, 5, 60, 104)}, the conditions {box_cam, box_bev
    (16, 5, 60, 104), has_box (5,), ego (5, D_EGO), columns (30, 52)} and its clip_id."""

    def __init__(self, root, split):
        self.dir = os.path.join(root, split)
        self.records = [json.loads(line) for line in open(os.path.join(self.dir, "clips.jsonl"))]

    def __len__(self):
        return len(self.records)

    def _load(self, kind, clip_id):
        return load_file(os.path.join(self.dir, kind, clip_id + ".safetensors"))

    def __getitem__(self, i):
        clip_id = self.records[i]["clip_id"]
        radar = self._load("radar", clip_id)["latents"].float()
        streams = dict(zip(STREAMS, [self._load("rgb", clip_id)["latents"].float(), *radar]))
        boxes = self._load("boxes", clip_id)
        ego = torch.from_numpy(np.load(os.path.join(self.dir, "ego", clip_id + ".npy")))
        # per latent frame: its TIME_STRIDE frames (latent frame 0: frame 0 repeated)
        ego = torch.cat([ego[:1].repeat(1, TIME_STRIDE), ego[1:].reshape(-1, TIME_STRIDE * ego.shape[1])])
        calib = np.load(os.path.join(self.dir, "calib", clip_id + ".npz"))
        cond = dict(box_cam=boxes["camera"].float(), box_bev=boxes["bev"].float(),
                    has_box=latent_flags(boxes["annotated"]),
                    ego=torch.cat([ego, torch.ones(len(ego), 1)], 1),
                    columns=azrope_columns(calib["intrinsic"], calib["ego_from_camera"], calib["image_hw"][1]))
        return streams, cond, clip_id
