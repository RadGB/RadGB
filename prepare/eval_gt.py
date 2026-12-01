"""TruckScenes or nuScenes val -> the ground truth the metrics compare with (CPU), after prepare.truckscenes or
prepare.nuscenes. Writes $DATA/val/eval/:

  keyframes.jsonl        the scored keyframes in score order: keyframe_id, clip_id, frame (clip frame 0 never scored)
  gt/<keyframe_id>.npz   the recorded radar as RadarGen's evaluation reads it: the sweep of each radar moved to the
                         reference sensor's keyframe pose in RadarGen's flat-up frame (x right, y forward), the Doppler
                         as the sensor stores it (sensor-relative), kept inside the cameras and |x|, |y| < 50 m:
                         points_raw (M, 4) x, y [m], RCS [dBsm], Doppler [m/s], flatup_from_global, each
                         radar's radar_origin / radar_velocity (flat-up), the cameras' flatup_from_camera /
                         camera_intrinsic / camera_hw, camera (the index of the clips' camera), RadarGen's boxes
                         (box_name, box_center, box_wlh, box_rotation, box_bottom_corners), and the boxes with
                         velocities (motion_*: RadarGen's boxes, then the clip boxes no RadarGen box matched)
  rgb/<clip_id>/NNN.jpg  the recorded camera frames at 480 x 1008 (the camera metrics' real frames)

Keyframes follow RadarGen's evaluation (Borreda et al., https://github.com/tomerborreda/RadarGen): its keyframe walk,
annotation filter and frustum test, on every val scene (night included). A box's velocity is the annotation centre
difference of the neighbouring samples, read off the interpolated clip boxes (their sample time estimated from where
the bracket lines meet), moved onto RadarGen's boxes by a 2-D rigid fit and matched by centre.

TruckScenes: reference LIDAR_LEFT, 4 cameras, RadarGen's Doppler |vrel| sign(vrel . p). nuScenes: reference LIDAR_TOP,
CAM_FRONT, each radar's sweep nearest the camera time, the radial Doppler vrel . p / |p|, each radar's velocity the one
nuScenes compensated the sweep with, every val clip but each scene's middle one.

  python -m prepare.eval_gt --truckscenes $TRUCKSCENES --data $DATA --workers 16     (or --nuscenes $NUSCENES)
"""

import argparse
import functools
import json
import multiprocessing
import os

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
from truckscenes import TruckScenes
from truckscenes.utils.data_classes import RadarPointCloud
from truckscenes.utils.geometry_utils import BoxVisibility, transform_matrix

import prepare.nuscenes as nus
import prepare.truckscenes as trk
from prepare.truckscenes import CLIP_FRAMES, IMAGE_HW, chain, rotation
from radgb.radar import EXTENT_M, in_frustum, invert

# Per dataset: the reference sensor, the cameras of the frustum union (RadarGen's order; the first one leads the
# keyframe walk), the region's camera, the camera keys of a sample, the annotation visibility levels RadarGen drops
DATASETS = {
    "truckscenes": dict(reference="LIDAR_LEFT", camera_key="CAMERA", dropped_visibility=(1, 2), camera=trk.CAMERA,
                        radars=trk.RADARS, image_rows=trk.IMAGE_ROWS,
                        cameras=("CAMERA_RIGHT_FRONT", "CAMERA_LEFT_FRONT", "CAMERA_RIGHT_BACK", "CAMERA_LEFT_BACK")),
    "nuscenes": dict(reference="LIDAR_TOP", camera_key="CAM_", dropped_visibility=(), camera=nus.CAMERA,
                     radars=nus.RADARS, image_rows=nus.IMAGE_ROWS, cameras=(nus.CAMERA,)),
}
D = DATASETS["truckscenes"]  # set by main
EGO_TRAILER = "vehicle.ego_trailer"
# Box velocities: clip frames this close to a sample are not used, frames searched either side, centre match [m],
# rigid-fit gates [m], sample-time estimate: instance match [m] and minimum velocity change [m/s]
BRACKET_MARGIN_US, FRAME_SEARCH, MATCH_M, ALIGN_GATES_M, TRACK_MATCH_M, MIN_DV_MPS = 30_000, 8, 0.25, (0.5, 0.2), 1.0, 0.5
JPEG_QUALITY = 95


def devkit_pose(record, inverse=False):
    """The devkit's pose matrix (pyquaternion), as RadarGen builds it: not bitwise prepare.truckscenes.pose."""
    return transform_matrix(record["translation"], Quaternion(record["rotation"]), inverse=inverse)


def flat_up(ego_rotation_wxyz, ego_from_reference):
    """RadarGen's flat-up frame of an ego pose: its yaw only, then +90 deg about the reference sensor's z axis."""
    w, x, y, z = np.asarray(ego_rotation_wxyz, np.float64) / np.linalg.norm(ego_rotation_wxyz)
    global_from_ego = rotation(ego_rotation_wxyz)
    yaw = np.arctan2(2 * (w * z - x * y), 1 - 2 * (y * y + z * z))
    flat = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]) @ global_from_ego.T
    axis = flat @ np.asarray(ego_from_reference, np.float64)[:3, :3] @ np.array([0.0, 0.0, 1.0])
    ax, ay, az = axis / np.linalg.norm(axis)
    cross = np.array([[0, -az, ay], [az, 0, -ax], [-ay, ax, 0]])
    m = np.eye(4)
    m[:3, :3] = (np.eye(3) + cross + cross @ cross) @ flat
    return m


def sweep(path):
    """(7, N) radar points as TruckScenes stores them: x, y, z, vrel x, y, z (sensor-relative), RCS. nuScenes: its
    raw vx, vy, and (7, N) the same with its ego-motion compensated vx_comp, vy_comp."""
    if D is DATASETS["truckscenes"]:
        return RadarPointCloud.from_file(path).points, None
    p = nus.RadarPointCloud.from_file(path).points
    return [nus.cloud(p, i) for i in (6, 8)]


def compensation_velocity(raw, comp):
    """nuScenes: the (3,) sensor velocity [m/s, sensor frame] it compensated the sweep with (least squares over the
    sweep), None when the sweep's rays do not span x, y."""
    rays = raw[:2].T / np.linalg.norm(raw[:2].T, axis=1, keepdims=True)
    if np.linalg.matrix_rank(rays, tol=1e-3) < 2:
        return None
    rays = raw[:3].T / np.linalg.norm(raw[:3].T, axis=1, keepdims=True)
    target = np.asarray(nus.radial(comp[:3].T, comp[3:6].T), np.float64) - np.sum(raw[3:6].T * rays, axis=1)
    return np.linalg.lstsq(rays, target, rcond=None)[0]


def sweep_at_camera_time(ts, sample, token):
    """nuScenes: the radar sweep of token's chain nearest the sample's camera time (the clips' rule)."""
    t = ts.get("sample_data", sample["data"][D["cameras"][0]])["timestamp"]
    sd = ts.get("sample_data", token)
    for step in ("prev", "next"):
        while sd[step] and abs((n := ts.get("sample_data", sd[step]))["timestamp"] - t) < abs(sd["timestamp"] - t):
            sd = n
    return sd


def keyframe(ts, sample):
    """One keyframe's ground truth (gt/ arrays without boxes), its reference sensor record and whether it is
    scorable."""
    ref_sd = ts.get("sample_data", sample["data"][D["reference"]])
    ref_cs = ts.get("calibrated_sensor", ref_sd["calibrated_sensor_token"])
    ref_pose = ts.get("ego_pose", ref_sd["ego_pose_token"])
    ref_from_global = functools.reduce(np.dot, [devkit_pose(ref_cs, True), devkit_pose(ref_pose, True)])
    flatup_from_ref = flat_up(np.array(ref_pose["rotation"]), devkit_pose(ref_cs)) @ devkit_pose(ref_cs)
    rows, origins, velocities, sizes = [], [], [], []
    for radar in D["radars"]:  # each radar's keyframe sweep: the Doppler as stored, positions to flat-up
        sd = ts.get("sample_data", sample["data"][radar])
        if D is DATASETS["nuscenes"]:
            sd = sweep_at_camera_time(ts, sample, sd["token"])
        ego_from_radar = devkit_pose(ts.get("calibrated_sensor", sd["calibrated_sensor_token"]))
        global_from_car = devkit_pose(ts.get("ego_pose", sd["ego_pose_token"]))
        ref_from_sensor = functools.reduce(np.dot, [ref_from_global, global_from_car, ego_from_radar])
        p, comp = sweep(ts.get_sample_data_path(sd["token"]))
        raw = p
        sizes.append(p.shape[1])
        p = p[:, np.linalg.norm(p[:3], axis=0) >= 0.0]  # RadarGen's minimum distance 0 (drops NaN points)
        if comp is None:  # RadarGen's |vrel| sign(vrel . p)
            doppler = np.linalg.norm(p[3:6], axis=0) * np.sign(np.sum(p[3:6] * p[:3], axis=0))
        else:  # nuScenes: the radial component
            doppler = nus.radial(p[:3].T, p[3:6].T)
        xyz = ref_from_sensor.dot(np.vstack((p[:3], np.ones(p.shape[1]))))[:3]
        xyz = flatup_from_ref.dot(np.vstack((xyz, np.ones(xyz.shape[1]))))[:3]
        rows.append(np.vstack((xyz, p[3:6], p[6:7], doppler[None])).T)
        flatup_from_sensor = flatup_from_ref @ ref_from_sensor
        origins.append(flatup_from_sensor[:3, 3])
        own = trk.sensor_velocity(ts, sd["timestamp"], ego_from_radar, global_from_car @ ego_from_radar)
        fit = None if comp is None else compensation_velocity(raw, comp)
        velocities.append(flatup_from_sensor[:3, :3] @ (own if fit is None else fit))
    pcl = np.vstack(rows).astype(np.float32)
    flatup32 = flatup_from_ref.astype(np.float32)
    cams, in_view = [], np.zeros(len(pcl), bool)
    homogeneous = np.vstack((pcl[:, :3].T, np.ones(len(pcl))))
    for name in D["cameras"]:  # union of the camera frustums, float32 poses as RadarGen
        sd = ts.get("sample_data", sample["data"][name])
        cs = ts.get("calibrated_sensor", sd["calibrated_sensor_token"])
        global_from_car = devkit_pose(ts.get("ego_pose", sd["ego_pose_token"]))
        ref_from_camera = functools.reduce(np.dot, [ref_from_global, global_from_car, devkit_pose(cs)])
        cams.append((flatup32 @ ref_from_camera.astype(np.float32), np.array(cs["camera_intrinsic"]).astype(np.float32),
                     (sd["height"], sd["width"])))
        in_view |= in_frustum(invert(cams[-1][0]).dot(homogeneous)[:3].T, cams[-1][1], cams[-1][2])
    kept = pcl[in_view & (np.abs(pcl[:, 0]) < EXTENT_M) & (np.abs(pcl[:, 1]) < EXTENT_M)]
    # RadarGen's test of keys holding "CAMERA" (nuScenes has none)
    has_next = all(ts.get("sample_data", t)["next"] != "" for k, t in sample["data"].items() if "CAMERA" in k)
    gt = {"points_raw": kept[:, [0, 1, 6, 7]], "flatup_from_global": flatup_from_ref @ ref_from_global,
          "radar_origin": np.stack(origins), "radar_velocity": np.stack(velocities),
          "camera_intrinsic": np.stack([c[1] for c in cams]), "flatup_from_camera": np.stack([c[0] for c in cams]),
          "camera_hw": np.array([c[2] for c in cams], np.int64), "camera": D["cameras"].index(D["camera"])}
    return gt, ref_sd, has_next and min(sizes) > 0 and len(kept) > 0


def radargen_boxes(ts, sample, reference_token):
    """RadarGen's boxes of a keyframe: visible annotations, flat vehicle frame, centre within EXTENT_M."""
    kept = []
    for token in sample["anns"]:
        ann = ts.get("sample_annotation", token)
        level = ann["visibility_token"] and ts.get("visibility", ann["visibility_token"])["level"]
        if ann["visibility_token"] and level not in D["dropped_visibility"]:
            kept.append(token)
    boxes = ts.get_sample_data(reference_token, box_vis_level=BoxVisibility.ANY, use_flat_vehicle_coordinates=True,
                               selected_anntokens=kept)[1] if sample["anns"] else []
    if D is DATASETS["nuscenes"]:  # its flat vehicle frame is x forward: turned into the flat-up frame
        for b in boxes:
            b.rotate(Quaternion(axis=[0, 0, 1], angle=np.pi / 2))
    boxes = [b for b in boxes if abs(b.center[0]) <= EXTENT_M and abs(b.center[1]) <= EXTENT_M]
    return {"box_name": np.array([b.name for b in boxes], dtype=str),
            "box_center": np.array([b.center for b in boxes], np.float64).reshape(-1, 3),
            "box_wlh": np.array([b.wlh for b in boxes], np.float64).reshape(-1, 3),
            "box_rotation": np.array([b.rotation_matrix for b in boxes], np.float64).reshape(-1, 3, 3),
            "box_bottom_corners": np.array([b.bottom_corners() for b in boxes], np.float64).reshape(-1, 3, 4)}


def walk(camera_chains, keyframe_tokens):
    """RadarGen's keyframe walk: each keyframe's 10 Hz index on the first camera's chain, None once one is missed."""
    chain0 = camera_chains[D["cameras"][0]]
    out, k = [None] * len(keyframe_tokens), 0
    for i in range(min(len(c) for c in camera_chains.values()) - 1):
        if k == len(keyframe_tokens):
            break
        if chain0[i] == keyframe_tokens[k]:
            out[k], k = i, k + 1
    return out


# === Box velocities === #

@functools.lru_cache(maxsize=64)
def clip_boxes(data, clip_id):
    clip = np.load(os.path.join(data, "clips", clip_id + ".npz"))
    keys = ("annotated", "box_offsets", "box_center", "box_rotation", "box_half_extents", "box_class")
    return {k: clip[k] for k in keys}, np.load(os.path.join(data, "calib", clip_id + ".npz"))["global_from_ego"]


def clip_frame(data, clip_id, t):
    """A clip frame's boxes in the global frame (None if not annotated)."""
    clip, poses = clip_boxes(data, clip_id)
    if not clip["annotated"][t]:
        return None
    g = poses[t].astype(np.float64)
    lo, hi = clip["box_offsets"][t], clip["box_offsets"][t + 1]
    return {"center": clip["box_center"][lo:hi].astype(np.float64) @ g[:3, :3].T + g[:3, 3],
            "rotation": g[:3, :3] @ clip["box_rotation"][lo:hi].astype(np.float64),
            "half_extents": clip["box_half_extents"][lo:hi].astype(np.float64), "box_class": clip["box_class"][lo:hi]}


def yaw(rotation, flatup_from_global):
    """(B,) flat-up yaw [rad] of the box length axis."""
    axis = rotation[:, :, 0] @ flatup_from_global[:3, :3].T
    return np.arctan2(axis[:, 1], axis[:, 0])


def bracket(frames, t_k, flatup_from_global):
    """Boxes at t_k from the first and last of frames (inside one sample bracket, same instances) with their segment
    velocity, None with fewer than two frames or other instances."""
    if len(frames) < 2:
        return None
    a, b = frames[0], frames[-1]
    if len(a["box_class"]) != len(b["box_class"]) or np.any(a["box_class"] != b["box_class"]):
        return None
    dt = (b["t_us"] - a["t_us"]) * 1e-6
    v = (b["center"] - a["center"]) / dt
    yaw_a, yaw_b = (yaw(f["rotation"], flatup_from_global) for f in (a, b))
    yaw_rate = np.angle(np.exp(1j * (yaw_b - yaw_a))) / dt
    lead = (t_k - a["t_us"]) * 1e-6
    return {"center": a["center"] + v * lead, "velocity": v, "yaw": yaw_a + yaw_rate * lead,
            "yaw_rate": yaw_rate, "lwh": 2 * b["half_extents"], "box_class": a["box_class"]}


def offset(before, after):
    """Sample time minus reference time [s]: median time the two bracket lines of an instance meet."""
    if before is None or after is None or not len(before["center"]) or not len(after["center"]):
        return None
    out = []
    for i, c in enumerate(before["center"]):
        d = np.linalg.norm(after["center"][:, :2] - c[:2], axis=1)
        j = int(np.argmin(d))
        dv = (before["velocity"][i] - after["velocity"][j])[:2]
        if d[j] <= TRACK_MATCH_M and after["box_class"][j] == before["box_class"][i] and np.linalg.norm(dv) >= MIN_DV_MPS:
            out.append(-float((c[:2] - after["center"][j, :2]) @ dv) / float(dv @ dv))
    return float(np.median(out)) if out else None


def match(centers, targets, ok):
    """Greedy centre match: each of centers (N, >=2) in order takes its nearest unclaimed target (M, >=2) in x, y if
    within MATCH_M and ok(i, j). -> (N,) the target index, -1 for none, and (M,) claimed."""
    index, claimed = np.full(len(centers), -1), np.zeros(len(targets), bool)
    for i, c in enumerate(centers):
        d = np.linalg.norm(targets[:, :2] - c[:2], axis=1)
        d[claimed] = np.inf
        j = int(np.argmin(d)) if len(d) else -1
        if j >= 0 and d[j] < MATCH_M and ok(i, j):
            index[i], claimed[j] = j, True
    return index, claimed


def merged(before, after, dt_before, dt_after):
    """The instances of both brackets, matched by centre, velocity as the devkit's centre difference."""
    empty = {"center": np.zeros((0, 3)), "velocity": np.zeros((0, 3)), "yaw": np.zeros(0), "yaw_rate": np.zeros(0),
             "lwh": np.zeros((0, 3)), "box_class": np.zeros(0, np.int16)}
    before, after = before or empty, after or empty
    out = {k: list(v) for k, v in before.items()}
    index, claimed = match(before["center"], after["center"],
                           lambda i, j: after["box_class"][j] == before["box_class"][i])
    for i in np.flatnonzero(index >= 0):
        v_before, v_after = before["velocity"][i], after["velocity"][index[i]]
        out["velocity"][i] = (v_before * dt_before + v_after * dt_after) / (dt_before + dt_after)
    for j in np.flatnonzero(~claimed):
        for k in out:
            out[k].append(after[k][j])
    return {k: np.array(v).reshape((-1,) + empty[k].shape[1:]) for k, v in out.items()}


def kabsch_xy(source, target):
    """(2, 2) rotation and (2,) translation best mapping source (N, 2) onto target."""
    sm, tm = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - sm).T @ (target - tm))
    r = vt.T @ np.diag([1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return r, tm - sm @ r.T


def motion_boxes(br, offset_s, gt):
    """motion_* arrays: RadarGen's boxes with the velocity of their clip box (NaN without one), then the clip boxes no
    RadarGen box claimed, at the sample time, flat-up frame, centre in the range square."""
    f = np.asarray(gt["flatup_from_global"], np.float64)
    shift = lambda b: None if b is None else dict(b, center=b["center"] + b["velocity"] * offset_s,
                                                  yaw=b["yaw"] + b["yaw_rate"] * offset_s)
    t_ref, t_prev, t_next = br["t_ref"], br["t_prev"], br["t_next"]
    lay = merged(shift(br["before"]), shift(br["after"]), (t_ref - (t_prev or t_ref)) * 1e-6,
                 ((t_next or t_ref) - t_ref) * 1e-6)
    lay["center"] = lay["center"] @ f[:3, :3].T + f[:3, 3]
    lay["velocity"] = (lay["velocity"] @ f[:3, :3].T)[:, :2]
    gt_center, names = np.asarray(gt["box_center"], np.float64).reshape(-1, 3), np.asarray(gt["box_name"]).astype(str)
    rot, trans = np.eye(2), np.zeros(2)
    for gate in ALIGN_GATES_M:  # clip boxes onto RadarGen's (a few ms of ego motion apart)
        moved = lay["center"][:, :2] @ rot.T + trans
        pairs = []
        for c in gt_center[:, :2]:
            d = np.linalg.norm(moved - c, axis=1) if len(moved) else np.zeros(0)
            if len(d) and d.min() < gate:
                pairs.append((int(np.argmin(d)), c))
        if len(pairs) < 2:
            break
        rot, trans = kabsch_xy(lay["center"][[j for j, _ in pairs], :2], np.array([c for _, c in pairs]))
    lay["center"] = np.column_stack([lay["center"][:, :2] @ rot.T + trans, lay["center"][:, 2]])
    lay["velocity"], lay["yaw"] = lay["velocity"] @ rot.T, lay["yaw"] + np.arctan2(rot[1, 0], rot[0, 0])
    index, claimed = match(gt_center, lay["center"], lambda i, j: names[i] != EGO_TRAILER)
    velocity = np.full((len(gt_center), 2), np.nan)
    velocity[index >= 0] = lay["velocity"][index[index >= 0]]
    rest = ~claimed
    center = np.vstack([gt_center, lay["center"][rest]])
    gt_yaw = np.arctan2(gt["box_rotation"][:, 1, 0], gt["box_rotation"][:, 0, 0]) if len(gt_center) else np.zeros(0)
    out = {"motion_center": center,
           "motion_lwh": np.vstack([np.asarray(gt["box_wlh"], np.float64).reshape(-1, 3)[:, [1, 0, 2]], lay["lwh"][rest]]),
           "motion_yaw": np.concatenate([gt_yaw, lay["yaw"][rest]]),
           "motion_velocity": np.vstack([velocity, lay["velocity"][rest]]),
           "motion_ego_trailer": np.concatenate([names == EGO_TRAILER, np.zeros(rest.sum(), bool)])}
    keep = (np.abs(center[:, 0]) < EXTENT_M) & (np.abs(center[:, 1]) < EXTENT_M)
    return {k: v[keep] for k, v in out.items()}


# === Per scene, then the whole set === #

def scene_keyframes(ts, scene, clips, data):
    """A scene's scored keyframes: [(keyframe_id, clip_id, frame, gt, brackets)], and its camera frames written."""
    first = ts.get("sample", scene["first_sample_token"])
    samples = [first]
    while samples[-1]["next"]:
        samples.append(ts.get("sample", samples[-1]["next"]))
    chains = {}
    for key, token in first["data"].items():  # RadarGen's camera chains: every camera key of the first sample
        if D["camera_key"] in key:
            records, r = [token], ts.get("sample_data", token)
            while r["next"]:
                try:
                    r = ts.get("sample_data", r["next"])
                except KeyError:
                    break
                records.append(r["token"])
            chains[key] = records
    indices = walk(chains, [s["data"][D["cameras"][0]] for s in samples])
    camera = chain(ts, first, D["camera"])
    frame_of = {r["token"]: i for i, r in enumerate(camera)}
    starts = {int(c[-4:]): c for c in clips}
    for start, c in starts.items():  # the camera metrics' real frames
        os.makedirs(os.path.join(data, "eval", "rgb", c), exist_ok=True)
        for t, r in enumerate(camera[start:start + CLIP_FRAMES]):
            image = Image.open(ts.get_sample_data_path(r["token"])).convert("RGB")
            if D["image_rows"]:
                image = image.crop((0, D["image_rows"][0], image.width, D["image_rows"][1]))
            image.resize(IMAGE_HW[::-1], Image.BILINEAR).save(os.path.join(data, "eval", "rgb", c, f"{t:03d}.jpg"),
                                                             quality=JPEG_QUALITY)
    ref_times, kept = {}, []
    for k, (sample, index) in enumerate(zip(samples, indices)):
        gt, ref_sd, ok = keyframe(ts, sample)
        ref_times[k] = ref_sd["timestamp"]
        f = frame_of.get(sample["data"][D["camera"]])
        covering = [s for s in starts if f is not None and s <= f < s + CLIP_FRAMES]
        if index is None or not ok or not covering or f == covering[0]:
            continue
        gt.update(radargen_boxes(ts, sample, ref_sd["token"]))
        kept.append((f"{scene['name']}_kf{k:03d}", starts[covering[0]], f - covering[0], k, f, gt))
    out = []
    for kid, clip_id, t, k, f, gt in kept:  # the clip boxes bracketing the keyframe's reference sensor time
        g = np.asarray(gt["flatup_from_global"], np.float64)
        t_ref, t_prev, t_next = ref_times[k], ref_times.get(k - 1), ref_times.get(k + 1)

        def frames(lo, hi):
            got = []
            if lo is None or hi is None:
                return got
            for sf in range(f - FRAME_SEARCH, f + FRAME_SEARCH + 1):
                s = next((s for s in starts if s <= sf < s + CLIP_FRAMES), None)
                box = None if s is None else clip_frame(data, starts[s], sf - s)
                if box is not None and lo + BRACKET_MARGIN_US < camera[sf]["timestamp"] < hi - BRACKET_MARGIN_US:
                    got.append(dict(box, t_us=camera[sf]["timestamp"]))
            return got
        before, after = bracket(frames(t_prev, t_ref), t_ref, g), bracket(frames(t_ref, t_next), t_ref, g)
        out.append((kid, clip_id, t, gt, {"before": before, "after": after, "t_ref": t_ref, "t_prev": t_prev,
                                          "t_next": t_next, "offset": offset(before, after)}))
    return out


_FORKED = ()


def _scene(args):
    return scene_keyframes(*_FORKED, *args)


def nuscenes(root):
    """The nuScenes devkit with the TruckScenes devkit's getclosest (the nearest ego pose, ties to the later one)."""
    ns = nus.NuScenes("v1.0-trainval", root, verbose=False)
    times = np.array([p["timestamp"] for p in ns.ego_pose])
    order = np.argsort(times, kind="stable")
    times = times[order]

    def getclosest(table, t):
        i = np.searchsorted(times, t).clip(1, len(times) - 1)
        i -= t - times[i - 1] < times[i] - t
        return ns.ego_pose[order[i]]
    ns.getclosest = getclosest
    return ns


def main(a):
    global _FORKED, D
    D = DATASETS["nuscenes" if a.nuscenes else "truckscenes"]
    ts = nuscenes(a.nuscenes) if a.nuscenes else TruckScenes("v1.0-trainval", a.truckscenes)
    data = os.path.join(a.data, "val")
    os.makedirs(os.path.join(data, "eval", "gt"), exist_ok=True)
    clips = {}
    for line in open(os.path.join(data, "clips.jsonl")):
        r = json.loads(line)
        clips.setdefault(r["scene"], []).append(r["clip_id"])
    if a.nuscenes:  # each scene's middle clip is held out for checkpoint selection: not scored
        clips = {s: c[:(len(c) - 1) // 2] + c[(len(c) - 1) // 2 + 1:] for s, c in clips.items()}
    _FORKED = (ts,)
    jobs = [(s, clips[s["name"]], data) for s in ts.scene if s["name"] in clips]
    with multiprocessing.get_context("fork").Pool(a.workers) as pool:
        scored = [kf for scene in pool.map(_scene, jobs, chunksize=1) for kf in scene]
    scored.sort(key=lambda kf: (kf[0][:-6], kf[0]))  # (scene, keyframe index)
    own = {kf[0]: kf[4]["offset"] for kf in scored if kf[4]["offset"] is not None}
    by_scene = {}
    for k, v in own.items():
        by_scene.setdefault(k[:-6], []).append(v)
    overall = float(np.median(list(own.values())))
    with open(os.path.join(data, "eval", "keyframes.jsonl"), "w") as f:
        for kid, clip_id, t, gt, br in scored:
            s = own.get(kid, float(np.median(by_scene[kid[:-6]])) if kid[:-6] in by_scene else overall)
            gt.update(motion_boxes(br, s, gt))
            np.savez_compressed(os.path.join(data, "eval", "gt", kid + ".npz"), **gt)
            f.write(json.dumps({"keyframe_id": kid, "clip_id": clip_id, "frame": t}) + "\n")
    print(len(scored), "keyframes,", len({kf[1] for kf in scored}), "clips")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    root = p.add_mutually_exclusive_group(required=True)
    root.add_argument("--truckscenes", help="TruckScenes root (holds v1.0-trainval/)")
    root.add_argument("--nuscenes", help="nuScenes root (holds samples/, sweeps/, v1.0-trainval/)")
    p.add_argument("--data", required=True, help="$DATA, with prepare.truckscenes' or prepare.nuscenes' val output")
    p.add_argument("--workers", type=int, default=1, help="scenes in parallel")
    main(p.parse_args())
