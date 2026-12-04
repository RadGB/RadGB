# <img src="assets/logo.png" alt="" height="36" align="top"> RadGB: Joint Radar-RGB Driving Video Generation, Rain or Shine

<p align="center"><img src="assets/teaser.png" alt="RadGB jointly generates camera video and radar from 3D boxes, ego trajectory, text and camera frames. Left: three generated scenes with their inputs, one object linked across the boxes, the camera and the radar. Right: a camera-radar detector trained on real data keeps most of its real-data score on RadGB scenes from good to poor visibility, but drops on the two baselines." width="100%"></p>

<p align="center"><a href="https://arxiv.org/abs/2612.05501">Paper</a> · <a href="https://radgb.github.io">Project page</a> · <a href="https://huggingface.co/RadGB/RadGB">Checkpoints</a></p>

Code for the paper *RadGB: Joint Radar-RGB Driving Video Generation, Rain or Shine*. RadGB is a
single video diffusion model that generates a driving camera video and its radar together, from
any combination of 3D boxes over time, ego trajectory, text and the first camera frame:

- **Joint generation**: camera and radar are denoised together as one sequence by SANA-Video,
  so the radar follows the scene description and not a generated video. It keeps the objects
  even when the camera sees little (night, rain, fog, glare).
- **Radar as video**: each radar frame is three bird's-eye-view maps (density, RCS and Doppler),
  encoded by the same frozen video autoencoder as the camera. Radar points are recovered from
  the decoded maps.
- **Doppler**: ground-relative Doppler, coded with a mu-law for precision at small velocities.
- **AzRoPE**: radar tokens share the camera's horizontal positions through the sensor
  calibration, so both sensors see the same azimuth.

Supported data: **MAN TruckScenes** (the paper's main dataset) and **nuScenes**.

## Repository layout

```
radgb/                 the package
  model.py             SANA-Video 2B over the camera and the three radar streams, AzRoPE, the settings
  conditioning.py      ego trajectory and text conditioning
  data.py              the prepared clips (17 frames at 10 Hz, 5 latent frames)
  radar.py             BEV grid, map value ranges, Doppler mu-law, camera geometry, point recovery
  train.py             training (the defaults are the paper's recipe)
  sample.py            generation (SANA-Video's sampler)
  to_points.py         latents -> radar points and the decoded camera video
prepare/               raw TruckScenes / nuScenes -> clips (truckscenes.py, nuscenes.py), radar maps and
                       box renders (maps.py), latents (encode.py), caption embeddings (captions.py),
                       evaluation ground truth (eval_gt.py)
eval/                  the paper's metrics: radar fidelity (radar.py, RadarGen's suite), radar
                       consistency (physics.py), temporal consistency (temporal.py), FID / FVD
                       (camera.py), the scorer (score.py)
third_party/Sana/      SANA-Video, a git submodule, unmodified
assets/                the README teaser figure (paper Fig. 1)
```

Settings of `radgb.sample` (`--setting`):

| setting | given | generated |
|---|---|---|
| `joint` | first camera image, boxes, ego trajectory, text | camera video + radar |
| `camera_free` | boxes, ego trajectory, text | camera video + radar |
| `camera_to_radar` | real camera video, boxes, text | radar |
| `radar_only` | boxes, ego trajectory, text (radar-only model) | radar |

`--drop box,ego,text` drops conditions, e.g. camera-to-radar from the video alone:
`--setting camera_to_radar --drop box,text`.

Ablations, named as in the paper (Tab. 4):

| switch | paper name |
|---|---|
| `radgb.train --no_azrope` | w/o AzRoPE |
| `prepare.encode --linear_doppler` (and `radgb.to_points --linear_doppler`) | w/o mu-law |
| `prepare.encode --rgb_from <to_points --rgb dir>`, then `--setting camera_to_radar` | Ours as cascade |
| `radgb.train --no_camera` | radar only, pretrained init |
| `radgb.train --no_camera --random_init` | radar only, random init |

## Installation

Tested in SANA's environment (Python 3.11, PyTorch with CUDA 12.8) on Linux with NVIDIA H200
and L40 GPUs.

```bash
git clone --recursive https://github.com/RadGB/RadGB.git && cd RadGB
bash third_party/Sana/environment_setup.sh radgb && conda activate radgb
pip install -r requirements.txt
```

`requirements.txt` pins numpy, Pillow and OpenCV to the versions the paper's data was made with,
since they set the exact pixels before the autoencoder.

## Data

### TruckScenes

Download MAN TruckScenes (see the [devkit](https://github.com/TUMFTM/truckscenes-devkit)) to
`$TRUCKSCENES`. `$DATA` is where the prepared clips, latents and captions go. This gives the
paper's 5,749 training and 825 validation clips.

```bash
python -m prepare.truckscenes --truckscenes $TRUCKSCENES --data $DATA --split train --workers 16
python -m prepare.truckscenes --truckscenes $TRUCKSCENES --data $DATA --split val --workers 16
python -m prepare.encode --images $TRUCKSCENES --data $DATA --split train
python -m prepare.encode --images $TRUCKSCENES --data $DATA --split val
python -m prepare.captions --data $DATA
```

### nuScenes

Download [nuScenes](https://www.nuscenes.org/nuscenes) to `$NUSCENES`, and prepare it in its own
data root:

```bash
python -m prepare.nuscenes --nuscenes $NUSCENES --data $NUS_DATA --split train --workers 16
python -m prepare.nuscenes --nuscenes $NUSCENES --data $NUS_DATA --split val --workers 16
python -m prepare.encode --images $NUSCENES --data $NUS_DATA --split train
python -m prepare.encode --images $NUSCENES --data $NUS_DATA --split val
python -m prepare.captions --data $NUS_DATA
```

Then train, sample and evaluate as below, with `--data $NUS_DATA` (and `prepare.eval_gt --nuscenes`).

## Training

```bash
torchrun --standalone --nproc_per_node=8 -m radgb.train --data $DATA --work_dir runs/radgb
```

The paper model trains for 80k updates (the default) from SANA-Video's released weights, with an
effective batch of 16 clips, in about 74 hours on 8 NVIDIA H200 GPUs.

## Generation

Download the TruckScenes checkpoint with `hf download RadGB/RadGB radgb.pt --local-dir .` The nuScenes checkpoint will be released soon.

```bash
python -m radgb.sample --ckpt radgb.pt --data $DATA --setting joint --out out/joint
python -m radgb.to_points --samples out/joint --data $DATA --out out/joint_points --rgb
```

`radgb.sample` writes one latent file per clip, and `radgb.to_points` decodes it into radar points
(and, with `--rgb`, the camera video). On one H200, a clip takes about 50 s to sample and 100 s to
decode and recover the points. `--shard i --nshards N` splits the clips over N processes.

## Evaluation

```bash
python -m prepare.eval_gt --truckscenes $TRUCKSCENES --data $DATA --workers 16
python -m eval.score --samples out/joint_points --data $DATA --out scores.json
```

`eval.score` gives the radar metrics of the paper's main tables (CD-Loc, IoU, F1, hit rate, MMD,
Static, Moving, Temporal). Add `--camera --i3d <i3d_torchscript.pt>` for FID and FVD.

## Citation

```bibtex
@article{keidar2026radgb,
  title   = {RadGB: Joint Radar-RGB Driving Video Generation, Rain or Shine},
  author  = {Keidar, Merav and Klinghoffer, Tzofi and Borreda, Tomer and Litany, Or},
  journal = {arXiv preprint arXiv:2612.05501},
  year    = {2026}
}
```

## Acknowledgments

RadGB builds on [SANA-Video](https://github.com/NVlabs/Sana) (Apache 2.0, a submodule in
`third_party/Sana`). The radar map representation, the point recovery and the radar fidelity
metrics follow [RadarGen](https://github.com/tomerborreda/RadarGen). See `NOTICE`.

## License

Apache License 2.0, see `LICENSE`.
