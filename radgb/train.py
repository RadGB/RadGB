"""Train RadGB from SANA-Video's released weights on $DATA/train (prepare/). The defaults are the paper's recipe.

Per clip one noise level for camera and radar (SANA's logit-normal). The clip's setting (model.SETTINGS):
camera_to_radar in --camera_to_radar_prob of the clips, else joint, or camera_free when its first camera frame is dropped
(--frame0_drop). Ablations: --no_azrope, --no_camera (radar only, every clip radar_only), --random_init (SANA-Video's
initialisation instead of its released weights). Boxes, ego and text are each dropped in 10% of the clips. Loss:
flow-velocity MSE of each stream over its noisy cells (not the given cells, not the black bands), averaged over the
streams that have any.
An update is --clips_per_update clips (GPUs x gradient accumulation). LR warmup, then linear decay to 0 over the last
--cooldown of the run. Writes <work_dir>/latest.pt every --save_every updates (a restart resumes from it) and keeps
step<N>.pt every --keep_every (the checkpoint radgb.sample loads).

  torchrun --standalone --nproc_per_node=8 -m radgb.train --data $DATA --work_dir runs/radgb
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from radgb.conditioning import Captions, null_caption, text_input
from radgb.data import Clips
from radgb.model import (GROUPS, LATENT_CHANNELS, NUM_TIMESTEPS, PRETRAINED, STREAMS, build, build_aux, given_masks,
                          sana_config, timesteps)
from diffusion import Scheduler
from diffusion.model.respace import compute_density_for_timestep_sampling
from tools.download import find_model


def init_from_sana(model):
    """SANA-Video's released weights. The extra input channels stay 0, the ego MLP keeps its own init."""
    ego, model.t_embedder = model.t_embedder, model.t_embedder.inner  # the released weights have the plain embedder
    released = find_model(PRETRAINED)
    released = released.get("state_dict", released)
    own = model.state_dict()
    state = {k: v for k, v in released.items() if k in own and "pos_embed" not in k}
    w = torch.zeros_like(own["x_embedder.proj.weight"])  # (D, 16 + extra, kt, kh, kw)
    w[:, :LATENT_CHANNELS] = state["x_embedder.proj.weight"]
    state["x_embedder.proj.weight"] = w
    model.load_state_dict(state, strict=False)
    model.t_embedder = ego


def init_random(model):
    """SANA-Video's initialisation (the model as built) with its patch embedding's init for the latent input channels.
    Only the null caption (for the dropped text) comes from the released weights."""
    w = torch.empty_like(model.x_embedder.proj.weight[:, :LATENT_CHANNELS])
    torch.nn.init.xavier_uniform_(w.view(len(w), -1))
    released = find_model(PRETRAINED)
    with torch.no_grad():
        model.x_embedder.proj.weight[:, :LATENT_CHANNELS] = w
        model.y_embedder.y_embedding.copy_(released.get("state_dict", released)["y_embedder.y_embedding"])


def clip_loss(model, scheduler, timestep_map, x0, cond, text, level, setting):
    """One clip at noise level (1,) timestep: {stream: its flow-velocity MSE, averaged over its noisy cells} (the
    streams that have any)."""
    frames, device = x0["rgb"].shape[2], x0["rgb"].device
    t = timesteps(level, setting, frames)
    given = {s: m.to(device) for s, m in given_masks(frames, setting).items()}
    noise = {s: torch.randn_like(x0[s]) for s in STREAMS}
    x_t = {s: torch.where(given[s].bool(), x0[s], scheduler.q_sample(x0[s], t[g][:, None, :, None, None], noise=noise[s]))
           for g, names in GROUPS.items() for s in names}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v = model(x_t, {g: timestep_map[k] for g, k in t.items()}, text[0], mask=text[1],
                  aux=build_aux(cond["box_cam"], cond["box_bev"], cond["has_box"]), columns=cond["columns"],
                  ego=cond["ego"])
    noisy = {s: 1 - given[s] for s in STREAMS}
    return {s: ((v[s].float() - (noise[s] - x0[s]).float()) ** 2 * w).sum() / (w.sum() * LATENT_CHANNELS)
            for s, w in noisy.items() if w.any()}


def main(args):
    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    else:
        rank, world = 0, 1
    assert args.clips_per_update % world == 0, f"--clips_per_update {args.clips_per_update} over {world} GPUs"
    accum = args.clips_per_update // world
    log = print if rank == 0 else (lambda *a, **k: None)
    torch.manual_seed(args.seed + rank)
    device = torch.device("cuda", torch.cuda.current_device())
    os.makedirs(args.work_dir, exist_ok=True)
    ablation = {"azrope": not args.no_azrope, "camera": not args.no_camera}
    model = build(**ablation, grad_checkpoint=not args.no_grad_checkpoint).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-10, weight_decay=0.0)
    latest = os.path.join(args.work_dir, "latest.pt")
    step, opt_state = 0, None
    if os.path.exists(latest):
        state = torch.load(latest, map_location="cpu", mmap=True)
        assert all(state[k] == v for k, v in ablation.items()), f"{latest} has {[state[k] for k in ablation]}"
        model.load_state_dict(state["model"])
        step, opt_state = state["step"], state["optimizer"]  # loaded at the first update: less GPU memory before it
        log(f"resumed from {latest} at step {step}")
        del state
    elif args.random_init:
        init_random(model)
    else:
        init_from_sana(model)
    wrapped = model
    if distributed:
        wrapped = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index],
                                                            gradient_as_bucket_view=True, static_graph=True)
    config = sana_config().scheduler
    scheduler = Scheduler(str(NUM_TIMESTEPS), noise_schedule=config.noise_schedule, predict_flow_v=config.predict_flow_v,
                          learn_sigma=False, pred_sigma=False, snr=False, flow_shift=config.flow_shift)
    timestep_map = torch.tensor(scheduler.timestep_map, device=device, dtype=torch.long)
    captions = Captions(args.data)
    dataset = Clips(args.data, "train")
    sampler = torch.utils.data.DistributedSampler(dataset, shuffle=True, drop_last=True) if distributed else None
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=sampler is None, sampler=sampler,
                                         num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    log(f"{len(dataset)} clips, {world} GPU(s) x accumulation {accum}")
    t0, losses, micro = time.time(), [], 0
    epoch = step * args.clips_per_update // len(dataset)
    while step < args.max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch += 1
        for x0, cond, clip_id in loader:
            x0, cond = {k: v.to(device) for k, v in x0.items()}, {k: v.to(device) for k, v in cond.items()}
            u = compute_density_for_timestep_sampling("logit_normal", 1, logit_mean=config.logit_mean,
                                                      logit_std=config.logit_std)
            cond["has_box"] = cond["has_box"] * (torch.rand(1, device=device) >= args.box_drop).float()
            cond["ego"] = cond["ego"] * (torch.rand(1, device=device) >= args.ego_drop).float()
            text = text_input(*(null_caption(model) if torch.rand(1).item() < args.text_drop
                                else captions.get(clip_id[0])), device)
            camera_to_radar = torch.rand(1).item() < args.camera_to_radar_prob
            frame0_given = (torch.rand(1, device=device) >= args.frame0_drop).item()
            setting = ("radar_only" if args.no_camera else "camera_to_radar" if camera_to_radar else
                       "joint" if frame0_given else "camera_free")
            per_stream = clip_loss(wrapped, scheduler, timestep_map, x0, cond, text,
                                   (u * NUM_TIMESTEPS).long().to(device), setting)
            loss = torch.stack(list(per_stream.values())).mean()
            (loss / accum).backward()
            losses.append([per_stream[s].item() if s in per_stream else np.nan for s in STREAMS])
            micro += 1
            if micro % accum:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if opt_state is not None:
                optimizer.load_state_dict(opt_state)
                opt_state = None
            scale = min(1.0, (step + 1) / args.warmup_steps) if args.warmup_steps else 1.0
            if args.cooldown:  # linear to 0 over the last cooldown share of max_steps
                scale = min(scale, (args.max_steps - step) / (args.cooldown * args.max_steps))
            for g in optimizer.param_groups:
                g["lr"] = args.lr * scale
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                sl = np.nanmean(losses, 0)
                log(f"step {step} loss {np.nanmean(sl):.4f} | " + " ".join(f"{s} {v:.4f}" for s, v in zip(STREAMS, sl)) +
                    f" | grad_norm {grad_norm:.3f} {(time.time() - t0) / args.log_every:.2f}s/step "
                    f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB lr {optimizer.param_groups[0]['lr']:.2e}",
                    flush=True)
                t0, losses = time.time(), []
            if rank == 0 and (step % args.save_every == 0 or step == args.max_steps):
                weights = {"model": model.state_dict(), "step": step, **ablation}
                torch.save(dict(weights, optimizer=optimizer.state_dict()), latest + ".tmp")
                os.replace(latest + ".tmp", latest)
                if step % args.keep_every == 0:
                    torch.save(weights, os.path.join(args.work_dir, f"step{step:06d}.pt"))
            if step >= args.max_steps:
                break
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="the prepared data root ($DATA)")
    p.add_argument("--work_dir", required=True)
    p.add_argument("--max_steps", type=int, default=80000)
    p.add_argument("--clips_per_update", type=int, default=16, help="a multiple of the GPU count")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--cooldown", type=float, default=0.3)
    p.add_argument("--grad_clip", type=float, default=0.1)
    p.add_argument("--camera_to_radar_prob", type=float, default=0.15)
    p.add_argument("--frame0_drop", type=float, default=0.15)
    p.add_argument("--box_drop", type=float, default=0.1)
    p.add_argument("--ego_drop", type=float, default=0.1)
    p.add_argument("--text_drop", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--keep_every", type=int, default=5000)
    p.add_argument("--no_grad_checkpoint", action="store_true", help="faster, more GPU memory")
    p.add_argument("--no_azrope", action="store_true", help="ablation: the radar streams' own width positions")
    p.add_argument("--no_camera", action="store_true", help="ablation: radar only (no camera tokens)")
    p.add_argument("--random_init", action="store_true", help="ablation: SANA-Video's initialisation, not its weights")
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
