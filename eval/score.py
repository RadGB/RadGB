"""to_points output -> the paper's radar and camera metrics on the scored val keyframes ($DATA/val/eval, made by
prepare.eval_gt). Writes one JSON with the columns, the per-keyframe suite values and the per-clip temporal values,
and prints the row in the paper's column order (Static and Moving as absolute gaps).

  python -m eval.score --samples out/joint_points --data $DATA --out scores.json [--camera --i3d i3d_torchscript.pt]
"""

import argparse
import json
import os

import numpy as np

from eval.physics import consistency
from eval.radar import suite, to_gt_frame
from eval.temporal import clip, temporal

COLUMNS = ("CD-Loc", "IoU@1m", "F1", "Hit rate", "Density sim.", "RCS MMD", "Doppler MMD", "Static", "Moving",
           "Temporal", "FID", "FVD")


def split(points, offsets):
    return [points[offsets[t]:offsets[t + 1]] for t in range(len(offsets) - 1)]


def main(a):
    val = os.path.join(a.data, "val")
    keyframes = [json.loads(line) for line in open(os.path.join(val, "eval", "keyframes.jsonl"))]
    clips = list(dict.fromkeys(kf["clip_id"] for kf in keyframes))
    samples = {c: os.path.join(a.samples, c + ".npz") for c in clips}
    samples = {c: path for c, path in samples.items() if os.path.exists(path)}
    print(f"{len(samples)} of {len(clips)} clips have samples", flush=True)
    calib = {c: dict(np.load(os.path.join(val, "calib", c + ".npz"))) for c in clips}
    gts, frames, generated, recorded = {}, {}, {}, {}
    for c in clips:
        real = np.load(os.path.join(val, "clips", c + ".npz"))
        recorded[c] = clip(split(real["points"], real["offsets"]), calib[c])
        if c not in samples:
            continue
        s = np.load(samples[c])
        points = split(s["radar_points"], s["radar_points_offsets"])
        generated[c] = clip(points, calib[c])
        for kf in (kf for kf in keyframes if kf["clip_id"] == c):
            k = kf["keyframe_id"]
            gts[k] = dict(np.load(os.path.join(val, "eval", "gt", k + ".npz")))
            frames[k] = to_gt_frame(points[kf["frame"]], calib[c]["global_from_ego"][kf["frame"]], gts[k])
    row, per_keyframe = suite(frames, gts)
    row.update(consistency(frames, gts))
    row.update(temporal(generated, recorded))
    if a.camera:
        from eval.camera import features, models, realism, recorded as recorded_rgb

        nets = models(a.i3d)
        gen = {c: features(np.load(samples[c])["rgb"], nets) for c in samples}
        real = {c: features(recorded_rgb(a.data, c), nets) for c in clips}
        row.update(realism(gen, real))
    with open(a.out, "w") as f:
        json.dump({"columns": row, "per_keyframe": per_keyframe, "temporal_per_clip": generated}, f, default=float)
    print("  ".join(f"{k} {abs(row[k]) if k in ('Static', 'Moving') else row[k]:.4f}" for k in COLUMNS if k in row))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--samples", required=True, help="radgb.to_points output (--rgb for the camera metrics)")
    p.add_argument("--data", required=True, help="$DATA, with prepare.eval_gt's output")
    p.add_argument("--out", required=True, help="scores JSON")
    p.add_argument("--camera", action="store_true", help="also FID and FVD (GPU)")
    p.add_argument("--i3d", help="StyleGAN-V's i3d_torchscript.pt, needed with --camera")
    a = p.parse_args()
    if a.camera and not a.i3d:
        p.error("--camera needs --i3d")
    main(a)
