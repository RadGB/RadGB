"""nuScenes -> the clips of a split, written by prepare.truckscenes with this module as the dataset spec, in its
layout, so maps, encode, captions, training and sampling run unchanged. What differs from TruckScenes:

  camera   CAM_FRONT, rows 69-830 of the 1600 x 900 image (1600 x 762, the 1008:480 shape) are the clip's image
           (calib image_rows, used by prepare.encode and the intrinsic)
  radar    the 5 radars, nuScenes' own ego-motion compensation: Doppler = (vx_comp, vy_comp) . ray, no interval
           correction (nuScenes does not wrap)
  boxes    the 10 nuScenes detection classes, each drawn in its TruckScenes counterpart's colour (CLASSES maps them to
           the TruckScenes class ids). A scene's first CAM_FRONT keyframe is stamped a few ms before its sample: it
           takes that sample's boxes
  captions the prefix, then "in the rain" / "at night" when the scene description says so
  frames   the camera runs at 12 Hz (50 or 100 ms apart): a clip spans 1.3-1.5 s

  python -m prepare.nuscenes --nuscenes $NUSCENES --data $DATA --split val --workers 16
"""

import re
import sys

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud
from nuscenes.utils.splits import create_splits_scenes

import prepare.truckscenes as ts_prep
from prepare.truckscenes import pose
from radgb.radar import invert, transform

CAMERA = "CAM_FRONT"
RADARS = ("RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT")
IMAGE_ROWS = (69, 831)  # the camera rows kept
# nuScenes categories of each TruckScenes class id (prepare.truckscenes.CLASSES); other categories are dropped
CLASSES = {"car": ("vehicle.car",),
           "truck": ("vehicle.truck", "vehicle.bus", "vehicle.construction"),
           "trailer": ("vehicle.trailer",), "two_wheeler": ("vehicle.motorcycle", "vehicle.bicycle"),
           "pedestrian": ("human.pedestrian.adult", "human.pedestrian.child", "human.pedestrian.construction_worker",
                          "human.pedestrian.police_officer"),
           "barrier": ("movable_object.trafficcone", "movable_object.barrier")}
PREFIX = "A driving scene filmed from a car in a city"


def caption(description):
    words = set(re.findall(r"[a-z]+", description.lower()))
    return PREFIX + (", in the rain" if "rain" in words else "") + (", at night" if "night" in words else "") + "."


def cloud(p, i=8):
    """(7, N) of the devkit's (18, N) radar points, as TruckScenes stores them: x, y, z, the velocity at rows i, i + 1
    (8: ego-motion compensated, 6: raw), 0, RCS."""
    return np.stack([p[0], p[1], p[2], p[i], p[i + 1], np.zeros_like(p[0]), p[5]])


def radial(points, velocity):
    """(N,) velocity . unit(points) of (N, 3) points (its vx, vy are a full 2-D velocity)."""
    return np.sum(points * velocity, axis=1) / np.linalg.norm(points, axis=1)


def radar_points(ns, sweep, global_from_ego, _boxes_of):
    """(N, 5) one sweep's points in the ego frame at the camera time: x, y, z, RCS, Doppler (vx_comp, vy_comp) . ray.
    No boxes needed: no interval correction."""
    global_from_radar = pose(ns.get("ego_pose", sweep["ego_pose_token"])) @ pose(
        ns.get("calibrated_sensor", sweep["calibrated_sensor_token"]))
    c = cloud(RadarPointCloud.from_file(ns.get_sample_data_path(sweep["token"])).points)  # the devkit's filters
    xyz = c[:3].T
    return np.column_stack([transform(xyz, invert(global_from_ego) @ global_from_radar), c[6], radial(xyz, c[3:6].T)])


def boxes_at(ns, samples, record, velocity_of):
    """prepare.truckscenes.boxes_at, a keyframe stamped before the scene's first sample taken as that sample."""
    if record["is_key_frame"] and record["timestamp"] < samples[0]["timestamp"]:
        record = dict(record, timestamp=samples[0]["timestamp"])
    return ts_prep.boxes_at(ns, samples, record, velocity_of)


def devkit(root, split):
    """The devkit tables and the split's scene names."""
    return NuScenes("v1.0-trainval", root, verbose=False), set(create_splits_scenes()[split])


if __name__ == "__main__":
    ts_prep.main(sys.modules[__name__], "nuscenes", "nuScenes root (holds samples/, sweeps/, v1.0-trainval/)")
