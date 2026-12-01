"""The captions of every prepared clip (prepare.truckscenes or prepare.nuscenes) -> their text embeddings (1 GPU,
minutes). Each caption is encoded as SANA-Video encodes its own prompts (the config's chi prompt prefix, 300 tokens),
with SANA-Video's prompt suffix. The negative prompt (text guidance) is SANA-Video's default, encoded
without the chi prompt. Writes $DATA/captions/:

  captions.json         {clip_id: caption}
  caption_index.json    {caption: i}
  embeds.npz            emb_<i> (300, 2304) fp16, mask_<i> (300,)
  negative.npz          emb (300, 2304) fp16, mask (300,)

  python -m prepare.captions --data $DATA
"""

import argparse
import json
import os

import numpy as np
import torch

from radgb.model import sana_config  # first: importing radgb puts SANA on the path
from diffusion.longsana.utils.model_wrapper import SanaTextEncoder
from inference_video_scripts.inference_sana_video import SanaInference

BATCH = 16


def main(a):
    out = os.path.join(a.data, "captions")
    os.makedirs(out, exist_ok=True)
    caps = {r["clip_id"]: r["caption"] for split in ("train", "val")
            for r in map(json.loads, open(os.path.join(a.data, split, "clips.jsonl")))}
    unique = sorted(set(caps.values()))
    encoder = SanaTextEncoder(sana_config(), torch.device("cuda"), torch.float32)
    arrays = {}
    with torch.no_grad():
        for i in range(0, len(unique), BATCH):
            r = encoder.forward_chi([c + " motion score: 30." for c in unique[i:i + BATCH]], use_chi_prompt=True)
            for j in range(len(r["prompt_embeds"])):
                arrays[f"emb_{i + j}"] = r["prompt_embeds"][j].cpu().numpy().astype(np.float16)
                arrays[f"mask_{i + j}"] = r["mask"][j].cpu().numpy().astype(np.int8)
        neg = encoder.forward([SanaInference.negative_prompt])
    np.savez(os.path.join(out, "negative.npz"), emb=neg["prompt_embeds"][0].cpu().numpy().astype(np.float16),
             mask=neg["mask"][0].cpu().numpy().astype(np.int8))
    np.savez(os.path.join(out, "embeds.npz"), **arrays)
    json.dump(caps, open(os.path.join(out, "captions.json"), "w"), indent=1)
    json.dump({c: i for i, c in enumerate(unique)}, open(os.path.join(out, "caption_index.json"), "w"), indent=1)
    print(f"{len(caps)} clips, {len(unique)} captions ->", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True,
                   help="$DATA, with prepare.truckscenes' or prepare.nuscenes' train and val output")
    main(p.parse_args())
