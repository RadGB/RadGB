"""Generate camera video and radar with RadGB: SANA-Video's sampler (Euler, STEPS steps, shift FLOW_SHIFT, text guidance
CFG_TEXT against SANA-Video's negative prompt).

Settings (model.SETTINGS):
  joint            camera + radar from the first camera image, boxes, ego and text
  camera_free      camera + radar from boxes, ego and text (the first image is generated too)
  camera_to_radar  radar from the real camera video, boxes and text (no ego)
  radar_only       radar from boxes, ego and text, with a radar-only checkpoint (train.py --no_camera)
--drop box,ego,text drops conditions (the null input of training's condition dropout), e.g. camera_to_radar from the
video only: --drop box,text.

Output: <out>/<clip_id>.npz, one (16, 5, 60, 104) float16 latent per stream (to_points.py makes radar points).
Clip i of the split is sampled with seed + i.

  python -m radgb.sample --ckpt radgb.pt --data $DATA --setting joint --out out/joint
"""

import argparse
import os

import numpy as np
import torch

from radgb.conditioning import Captions, null_caption, text_input
from radgb.data import Clips
from radgb.model import CFG_TEXT, FLOW_SHIFT, NUM_TIMESTEPS, SETTINGS, STEPS, STREAMS, build_aux, given_masks, load, \
    sigmas, timesteps

DROPPABLE = ("box", "ego", "text")


@torch.no_grad()
def sample_clip(model, x_real, cond, text, negative, setting, generator):
    """One clip. x_real {stream: (1, 16, T', 60, 104)}: its given cells are kept. cond: data.Clips' conditions,
    batched. text, negative: (y, mask). v = v_neg + CFG_TEXT (v - v_neg). -> the sampled streams."""
    frames, device = x_real["rgb"].shape[2], x_real["rgb"].device
    clean = {s: m.to(device) for s, m in given_masks(frames, setting).items()}
    x = {s: torch.where(clean[s].bool(), x_real[s], torch.randn(x_real[s].shape, generator=generator, device=device))
         for s in STREAMS}
    kwargs = dict(aux=build_aux(cond["box_cam"], cond["box_bev"], cond["has_box"]),
                  columns=cond["columns"], ego=cond["ego"])
    sig = sigmas(STEPS, FLOW_SHIFT).to(device)
    for i in range(STEPS):
        level = timesteps((sig[i] * NUM_TIMESTEPS)[None], setting, frames)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = model(x, level, text[0], mask=text[1], **kwargs)  # flow velocity = noise - x0
            v_neg = model(x, level, negative[0], mask=negative[1], **kwargs)
        x = {s: x[s] + (sig[i + 1] - sig[i]) * (v_neg[s].float() + CFG_TEXT * (v[s].float() - v_neg[s].float()))
             * (1 - clean[s]) for s in STREAMS}
    return x


def main(args):
    device = "cuda"
    model = load(args.ckpt, device)
    if (args.setting == "radar_only") == model.camera:
        raise SystemExit("--setting radar_only needs a radar-only checkpoint, and a radar-only checkpoint needs it")
    captions = Captions(args.data)
    negative = text_input(*captions.negative, device)
    clips = Clips(args.data, args.split)
    names = [r["clip_id"] for r in clips.records]
    todo = list(range(len(clips)))
    if args.clips:  # one clip_id per line
        wanted = set(open(args.clips).read().split())
        todo = [i for i in todo if names[i] in wanted]
        assert len(todo) == len(wanted), f"{len(wanted) - len(todo)} wanted clips are not in {args.split}"
    if args.setting == "camera_to_radar":
        args.drop.append("ego")
    os.makedirs(args.out, exist_ok=True)
    for i in todo[args.shard::args.nshards]:
        path = os.path.join(args.out, names[i] + ".npz")
        if os.path.exists(path):
            continue
        x_real, cond, clip_id = clips[i]
        x_real = {k: v[None].to(device) for k, v in x_real.items()}
        cond = {k: v[None].to(device) for k, v in cond.items()}
        for c, key in (("box", "has_box"), ("ego", "ego")):
            if c in args.drop:
                cond[key] = torch.zeros_like(cond[key])
        text = text_input(*(null_caption(model) if "text" in args.drop else captions.get(clip_id)), device)
        generator = torch.Generator(device).manual_seed(args.seed + i)
        x = sample_clip(model, x_real, cond, text, negative, args.setting, generator)
        np.savez(path + ".tmp.npz", **{s: v[0].half().cpu().numpy() for s, v in x.items()})
        os.replace(path + ".tmp.npz", path)
        print(clip_id, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", required=True, help="the prepared data root ($DATA)")
    p.add_argument("--setting", choices=list(SETTINGS), default="joint")
    p.add_argument("--out", required=True, help="output dir, one <clip_id>.npz per clip")
    p.add_argument("--split", default="val")
    p.add_argument("--clips", default=None, help="file of clip_ids to sample (default: every clip of the split)")
    p.add_argument("--drop", type=lambda v: v.split(","), default=[], help=f"conditions to drop: {','.join(DROPPABLE)}")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    a = p.parse_args()
    if set(a.drop) - set(DROPPABLE):
        p.error(f"--drop: unknown conditions {set(a.drop) - set(DROPPABLE)}")
    main(a)
