"""TruckScenes -> the clips of a split (CPU). A clip is 17 consecutive frames (10 Hz) of the front-left camera. Per frame:
the camera image, the points of the 6 radars (each radar's nearest sweep, moved to the ego pose at the camera time) and
the annotated boxes. Writes $DATA/<split>/:

  clips.jsonl         one line per clip: clip_id, scene, caption (in the devkit's scene order)
  clips/<id>.npz      images (17,) source image paths under $TRUCKSCENES, points (N, 5) x, y, z [m] (ego frame), RCS
                      [dBsm], Doppler [m/s] (ground-relative, interval-corrected), offsets (18,) frame t's points are
                      points[offsets[t]:offsets[t + 1]], and the boxes per frame (boxes_at)
  calib/<id>.npz      intrinsic (3, 3) at image_hw, image_hw (2,), ego_from_camera (4, 4), global_from_ego (17, 4, 4)
  ego/<id>.npy        (17, 4) ego pose per frame relative to frame 0: x / 50 m, y / 50 m, sin yaw, cos yaw

The camera calibration is expressed at 480 x 1008 (IMAGE_HW), the size the model's camera frustum and AzRoPE positions
were computed at. The writer (write_scene, main) takes a dataset spec: this module or prepare.nuscenes.

  python -m prepare.truckscenes --truckscenes $TRUCKSCENES --data $DATA --split val --workers 16
"""

import argparse
import functools
import json
import multiprocessing
import os
import sys

import numpy as np
from pyquaternion import Quaternion
from PIL import Image
from truckscenes import TruckScenes
from truckscenes.utils.data_classes import RadarPointCloud
from truckscenes.utils.splits import create_splits_scenes

from radgb.radar import invert, transform

CAMERA = "CAMERA_LEFT_FRONT"
RADARS = ("RADAR_LEFT_FRONT", "RADAR_RIGHT_FRONT", "RADAR_LEFT_SIDE", "RADAR_RIGHT_SIDE", "RADAR_LEFT_BACK",
          "RADAR_RIGHT_BACK")
CLIP_FRAMES = 17  # non-overlapping clips
IMAGE_HW = (480, 1008)  # the camera calibration's image size
IMAGE_ROWS = None  # the camera rows kept: all
MAX_GAP = 1.5  # a camera gap above this x the scene's median gap is a dropped frame: no clip spans it
VELOCITY_WINDOW_US = 50_000  # a sweep's sensor velocity: ego poses this far before and after it
POSITION_SCALE_M = 50.0  # ego x, y divisor

# Box classes (index = class id) -> devkit categories (a category matches an entry or its dot-prefixed children)
CLASSES = {"car": ("vehicle.car", "vehicle.emergency"),
           "truck": ("vehicle.truck", "vehicle.bus", "vehicle.construction", "vehicle.other", "vehicle.train"),
           "trailer": ("vehicle.trailer",), "two_wheeler": ("vehicle.bicycle", "vehicle.motorcycle"),
           "pedestrian": ("human.pedestrian",), "animal": ("animal",), "barrier": ("movable_object",),
           "sign": ("static_object",)}
MOVING_MPS = 1.0  # a box moves at or above this horizontal speed

# Doppler interval correction: the radars sometimes resolve the velocity ambiguity wrongly, off by the sweep's width W
DEFAULT_W_MPS = 50.0  # W when a sweep has too few wrap candidates
W_SEARCH_MPS = (40.0, 60.0)  # candidate offsets from the expected Doppler that estimate W
W_MIN_COUNT = 3
STATIC_TOL_MPS = 2.0  # outside moving boxes: |doppler - s W| below this -> corrected
BOX_TOL_MPS = 3.0  # inside a moving box: k W bringing the point this close to the box's radial velocity
BOX_MARGIN_M = 0.5  # box half-extents grow by this for membership

# Captions: scene tags -> phrases, in this order (an empty phrase is left out)
PREFIX = "A driving scene filmed from a truck"
PHRASES = {"area": {"highway": "on a highway", "city": "in a city", "residential": "in a residential area",
                    "rural": "on a rural road", "terminal": "at a logistics terminal", "parking": "in a parking lot",
                    "other_area": "", "higterminalhway": ""},
           "weather": {"clear": "in clear weather", "overcast": "under an overcast sky", "rain": "in the rain",
                       "snow": "in snow", "fog": "in fog", "hail": "in hail", "other_weather": ""},
           "daytime": {"morning": "in the morning", "noon": "at midday", "night": "at night"}}
LIGHTING = {"twilight": "twilight", "dark": "dark", "glare": "sun glare"}


def caption(description):
    """The scene's caption from its tags ("weather.clear;area.highway;..."): PREFIX, the PHRASES, then the lighting."""
    tags = dict(tag.partition(".")[::2] for tag in description.split(";"))
    body = ", ".join(p for p in (PHRASES[k][tags[k]] for k in PHRASES) if p)
    text = f"{PREFIX} {body}." if body else f"{PREFIX}."
    light = LIGHTING.get(tags.get("lighting"))
    return text[:-1] + f", {light}." if light else text


def rotation(q_wxyz):
    """(3, 3) rotation of a (w, x, y, z) quaternion."""
    w, x, y, z = np.asarray(q_wxyz, dtype=np.float64) / np.linalg.norm(q_wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose(record):
    """(4, 4) parent_from_child of a devkit ego_pose / calibrated_sensor record."""
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rotation(record["rotation"]), record["translation"]
    return m


def chain(ts, sample, channel):
    """A channel's sample_data records over the whole scene of sample, in time order (the devkit has a few next links
    to missing records: the chain ends there)."""
    record = ts.get("sample_data", sample["data"][channel])
    while record["prev"]:
        record = ts.get("sample_data", record["prev"])
    out = [record]
    while record["next"]:
        try:
            record = ts.get("sample_data", record["next"])
        except KeyError:
            break
        out.append(record)
    return out


def clip_starts(timestamps):
    """Start frames of a scene's clips: every CLIP_FRAMES frames, skipping windows over a dropped camera frame."""
    gaps = np.diff(timestamps)
    dropped = gaps > MAX_GAP * np.median(gaps)
    return [s for s in range(0, len(timestamps) - CLIP_FRAMES + 1, CLIP_FRAMES)
            if not dropped[s:s + CLIP_FRAMES - 1].any()]


def boxes_at(ts, samples, record, velocity_of):
    """Every annotated box at a sample_data record's time (dicts in the global frame), or None outside the annotated
    span. Only instances annotated in both samples bracketing it get a box. A keyframe record takes its own sample's
    annotation moved along its velocity to the record's time, another record interpolates the two (centre and velocity
    linear, rotation slerped, size of the later one)."""
    times = np.array([s["timestamp"] for s in samples])
    i = int(np.searchsorted(times, record["timestamp"], side="right")) - 1
    if i < 0 or i + 1 >= len(samples):
        return None
    before, after = ({a["instance_token"]: a for a in (ts.get("sample_annotation", t) for t in s["anns"])}
                     for s in samples[i:i + 2])
    shared = [k for k in before if k in after]
    if record["is_key_frame"]:
        own = {a["instance_token"]: a for a in (ts.get("sample_annotation", t)
                                                for t in ts.get("sample", record["sample_token"])["anns"])}
        t0 = t1 = ts.get("sample", record["sample_token"])["timestamp"]
        pairs = [(own[k], own[k], k) for k in shared if k in own]
    else:
        t0, t1 = samples[i]["timestamp"], samples[i + 1]["timestamp"]
        pairs = [(before[k], after[k], k) for k in shared]
    out = []
    for a0, a1, instance in pairs:
        v0, v1 = velocity_of(a0["token"]), velocity_of(a1["token"])
        amount = 0.0 if t1 == t0 else (record["timestamp"] - t0) / (t1 - t0)
        center = (1 - amount) * np.asarray(a0["translation"], float) + amount * np.asarray(a1["translation"], float)
        if t1 == t0 and np.all(np.isfinite(v0)):
            center = center + np.asarray(v0, float) * (record["timestamp"] - t0) * 1e-6
        width, length, height = a1["size"]
        out.append({"center": center, "half_extents": np.array([length, width, height]) / 2, "instance": instance,
                    "rotation": rotation(Quaternion.slerp(Quaternion(a0["rotation"]), Quaternion(a1["rotation"]),
                                                          amount=amount).elements),
                    "velocity": (1 - amount) * np.asarray(v0, float) + amount * np.asarray(v1, float)})
    return out


def moving(box):
    return bool(np.all(np.isfinite(box["velocity"]))) and np.linalg.norm(box["velocity"][:2]) >= MOVING_MPS


def correct_doppler(doppler, sign, box_doppler):
    """One sweep's interval correction. W = the median offset of the wrap candidates (static points: s * doppler;
    points in moving boxes: |doppler - box radial velocity|) inside W_SEARCH_MPS. Outside moving boxes, a point near
    s * W (s: the side a static return wraps to) moves by -s * W. Inside one, the shift k * W (k = -1, 0, 1) that
    brings it closest to the box's radial velocity, if within BOX_TOL_MPS. -> (N,) float32."""
    in_box = np.isfinite(box_doppler)
    outside = ~in_box & (sign != 0)
    offsets = np.concatenate([sign[outside] * doppler[outside], np.abs(doppler[in_box] - box_doppler[in_box])])
    inside = offsets[(offsets >= W_SEARCH_MPS[0]) & (offsets <= W_SEARCH_MPS[1])]
    w = float(np.median(inside)) if len(inside) >= W_MIN_COUNT else DEFAULT_W_MPS
    static = outside & (np.abs(doppler - sign * w) < STATIC_TOL_MPS)
    ks = np.array([-1, 0, 1])
    residuals = np.where(in_box[:, None], np.abs(doppler[:, None] - ks[None] * w - box_doppler[:, None]), np.inf)
    best = np.argmin(residuals, axis=1)
    boxed = in_box & (ks[best] != 0) & (residuals[np.arange(len(best)), best] < BOX_TOL_MPS)
    out = doppler.astype(np.float32)
    out[static] = (doppler - sign * w)[static]
    out[boxed] = (doppler - ks[best] * w)[boxed]
    return out


def sensor_velocity(dk, timestamp, ego_from_radar, global_from_radar):
    """(3,) a radar's own velocity [m/s, radar frame] from the ego poses VELOCITY_WINDOW_US around timestamp."""
    before = dk.getclosest("ego_pose", timestamp - VELOCITY_WINDOW_US)
    after = dk.getclosest("ego_pose", timestamp + VELOCITY_WINDOW_US)
    shift = (pose(after) @ ego_from_radar)[:3, 3] - (pose(before) @ ego_from_radar)[:3, 3]
    return global_from_radar[:3, :3].T @ (shift / ((after["timestamp"] - before["timestamp"]) * 1e-6))


def radar_points(ts, sweep, global_from_ego, boxes_of):
    """(N, 5) one sweep's points in the ego frame at the camera time: x, y, z, RCS and the ground-relative Doppler
    (the sensor's own velocity, from the ego poses VELOCITY_WINDOW_US around the sweep, added back), interval-corrected
    against the moving boxes (boxes_of: record -> boxes_at)."""
    boxes = boxes_of(sweep)
    ego_from_radar = pose(ts.get("calibrated_sensor", sweep["calibrated_sensor_token"]))
    global_from_radar = pose(ts.get("ego_pose", sweep["ego_pose_token"])) @ ego_from_radar
    velocity = sensor_velocity(ts, sweep["timestamp"], ego_from_radar, global_from_radar)
    cloud = RadarPointCloud.from_file(ts.get_sample_data_path(sweep["token"])).points  # (7, N)
    xyz, rays = cloud[:3].T, cloud[:3].T / np.linalg.norm(cloud[:3].T, axis=1, keepdims=True)
    doppler = np.sum((cloud[3:6].T + velocity) * rays, axis=1)
    box_doppler = np.full(len(doppler), np.nan)  # radial velocity of the moving box holding the point
    boxes = [b for b in boxes or [] if moving(b)]
    if boxes:
        radar_from_global = invert(global_from_radar)
        centers = transform(np.stack([b["center"] for b in boxes]), radar_from_global)
        rotations = radar_from_global[:3, :3] @ np.stack([b["rotation"] for b in boxes])
        local = np.einsum("nbi,bij->nbj", xyz[:, None] - centers[None], rotations)
        inside = np.all(np.abs(local) <= np.stack([b["half_extents"] for b in boxes])[None] + BOX_MARGIN_M, axis=2)
        index = np.where(inside.any(1), np.argmax(inside, 1), -1)
        hit = index >= 0
        velocities = np.stack([b["velocity"] for b in boxes]) @ radar_from_global[:3, :3].T
        box_doppler[hit] = np.sum(velocities[index[hit]] * rays[hit], axis=1)
    doppler = correct_doppler(doppler, np.sign(rays @ velocity).astype(np.int8), box_doppler)
    return np.column_stack([transform(xyz, invert(global_from_ego) @ global_from_radar), cloud[6], doppler])


def class_of(category, classes):
    """The class id (CLASSES order) of a devkit category, None if no class takes it. classes: class name -> the
    dataset's categories."""
    for name, entries in classes.items():
        if any(category == e or category.startswith(e + ".") for e in entries):
            return list(CLASSES).index(name)
    return None


def frame_boxes(per_frame, global_from_ego, class_of_instance):
    """The clip's boxes of a kept class (class_of_instance: instance token -> class id or None), in each frame's ego
    frame -> the arrays of clips/<id>.npz: box_center (B, 3), box_rotation (B, 3, 3) ego_from_box, box_half_extents
    (B, 3) (l, w, h) / 2, box_class (B,), box_moving (B,), box_offsets (18,) and annotated (17,): the frame has
    annotations."""
    cols = {k: [] for k in ("box_center", "box_rotation", "box_half_extents", "box_class", "box_moving")}
    offsets = [0]
    for boxes, g in zip(per_frame, global_from_ego):
        ego_from_global = invert(g)
        for b in boxes or []:
            c = class_of_instance(b["instance"])
            if c is None:
                continue
            cols["box_center"].append(transform(b["center"][None], ego_from_global)[0])
            cols["box_rotation"].append(ego_from_global[:3, :3] @ b["rotation"])
            cols["box_half_extents"].append(b["half_extents"])
            cols["box_class"].append(c)
            cols["box_moving"].append(moving(b))
        offsets.append(len(cols["box_class"]))
    return {"box_center": np.array(cols["box_center"], np.float32).reshape(-1, 3),
            "box_rotation": np.array(cols["box_rotation"], np.float32).reshape(-1, 3, 3),
            "box_half_extents": np.array(cols["box_half_extents"], np.float32).reshape(-1, 3),
            "box_class": np.array(cols["box_class"], np.int16), "box_moving": np.array(cols["box_moving"], bool),
            "box_offsets": np.array(offsets, np.int64), "annotated": np.array([b is not None for b in per_frame])}


def ego_features(global_from_ego):
    """(17, 4) float32 each frame's pose relative to frame 0: x, y / POSITION_SCALE_M, sin yaw, cos yaw."""
    rel = invert(global_from_ego[0])[None] @ global_from_ego
    yaw = np.arctan2(rel[:, 1, 0], rel[:, 0, 0])
    return np.stack([rel[:, 0, 3] / POSITION_SCALE_M, rel[:, 1, 3] / POSITION_SCALE_M, np.sin(yaw), np.cos(yaw)],
                    1).astype(np.float32)


def write_clip(spec, dk, out, clip_id, frames, radar_chains, samples, category_of, velocity_of):
    """One clip's clips/, calib/ and ego/ files (frames: its CLIP_FRAMES camera records)."""
    boxes_of = lambda record: spec.boxes_at(dk, samples, record, velocity_of)
    radar_times = [np.array([s["timestamp"] for s in c]) for c in radar_chains]
    points, global_from_ego, boxes = [], [], []
    for frame in frames:
        global_from_ego.append(pose(dk.get("ego_pose", frame["ego_pose_token"])))
        sweeps = [c[np.argmin(np.abs(t - frame["timestamp"]))] for c, t in zip(radar_chains, radar_times)]
        points.append(np.concatenate([spec.radar_points(dk, s, global_from_ego[-1], boxes_of)
                                      for s in sweeps]).astype(np.float32))
        boxes.append(boxes_of(frame))
    global_from_ego = np.stack(global_from_ego)
    calib = dk.get("calibrated_sensor", frames[0]["calibrated_sensor_token"])
    with Image.open(dk.get_sample_data_path(frames[0]["token"])) as image:
        top, bottom = spec.IMAGE_ROWS or (0, image.height)
        scale = np.array(IMAGE_HW[::-1]) / (image.width, bottom - top)  # (x, y): pixel centres stay centres
    intrinsic = np.array(calib["camera_intrinsic"], dtype=np.float64)
    intrinsic[1, 2] -= top
    intrinsic[:2] *= scale[:, None]
    intrinsic[:2, 2] += 0.5 * scale - 0.5
    np.savez_compressed(os.path.join(out, "clips", clip_id + ".npz"), images=np.array([f["filename"] for f in frames]),
                        points=np.concatenate(points), offsets=np.cumsum([0] + [len(p) for p in points]),
                        **frame_boxes(boxes, global_from_ego, lambda i: class_of(category_of[i], spec.CLASSES)))
    rows = {"image_rows": np.array(spec.IMAGE_ROWS)} if spec.IMAGE_ROWS else {}
    np.savez(os.path.join(out, "calib", clip_id + ".npz"), intrinsic=intrinsic, image_hw=np.array(IMAGE_HW), **rows,
             ego_from_camera=pose(calib), global_from_ego=global_from_ego)
    np.save(os.path.join(out, "ego", clip_id + ".npy"), ego_features(global_from_ego))


def write_scene(scene, spec, dk, out):
    """The scene's clips (none if it lacks a sensor) -> their clips.jsonl records."""
    first = dk.get("sample", scene["first_sample_token"])
    if any(ch not in first["data"] for ch in (spec.CAMERA, *spec.RADARS)):
        return []
    camera = chain(dk, first, spec.CAMERA)
    radar_chains = [chain(dk, first, r) for r in spec.RADARS]
    samples = [first]
    while samples[-1]["next"]:
        samples.append(dk.get("sample", samples[-1]["next"]))
    category_of = {a["instance_token"]: a["category_name"]
                   for s in samples for a in (dk.get("sample_annotation", t) for t in s["anns"])}
    velocity_of = functools.lru_cache(maxsize=None)(dk.box_velocity)
    records = []
    for start in clip_starts(np.array([f["timestamp"] for f in camera])):
        clip_id = f"{scene['name']}_{start:04d}"
        if not os.path.exists(os.path.join(out, "ego", clip_id + ".npy")):  # written last
            write_clip(spec, dk, out, clip_id, camera[start:start + CLIP_FRAMES], radar_chains, samples, category_of,
                       velocity_of)
        records.append({"clip_id": clip_id, "scene": scene["name"], "caption": spec.caption(scene["description"])})
    return records


_FORKED = ()  # (spec, devkit tables, out dir), set before the fork: the workers inherit them instead of pickling them


def _write_scene(scene):
    return write_scene(scene, *_FORKED)


def devkit(root, split):
    """The devkit tables and the split's scene names."""
    return TruckScenes("v1.0-trainval", root), set(create_splits_scenes()[split])


def main(spec, dataset, root_help):
    """python -m prepare.<dataset> --<dataset> ROOT --data --split --workers, with the dataset's spec module."""
    global _FORKED
    p = argparse.ArgumentParser()
    p.add_argument(f"--{dataset}", required=True, help=root_help)
    p.add_argument("--data", required=True, help="output root ($DATA)")
    p.add_argument("--split", required=True, choices=("train", "val"))
    p.add_argument("--workers", type=int, default=1, help="scenes in parallel")
    a = p.parse_args()
    dk, names = spec.devkit(getattr(a, dataset), a.split)
    out = os.path.join(a.data, a.split)
    for k in ("clips", "calib", "ego"):
        os.makedirs(os.path.join(out, k), exist_ok=True)
    _FORKED = (spec, dk, out)
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        records = pool.map(_write_scene, [s for s in dk.scene if s["name"] in names], chunksize=1)
    with open(os.path.join(out, "clips.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for scene in records for r in scene)


if __name__ == "__main__":
    main(sys.modules[__name__], "truckscenes", "TruckScenes root (holds v1.0-trainval/)")
