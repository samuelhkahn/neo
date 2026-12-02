"""Train the residual diffusion model (neo/residual.py): what a clean prediction leaves out.

The config is the clean generator's own training config (its data paths, sky floors, augmentation,
generator and norm are read from it unchanged, so the frozen generator sees exactly what it was
trained on) plus a [RESIDUAL] section:

    clean_checkpoint  the generator's checkpoint (weights only are used; it is never trained here)
    train_steps, lr, warmup_steps, grad_clip, ema_decay, crop_size
    base_channels, channel_mults, blocks_per_level, dropout, sigma_data, p_mean, p_std
    sample_steps, sample_every   a draw on one validation image every sample_every steps
    stats_batches                training batches the normalisation statistics are measured on

and its own [IDENTIFIER], [COMET_TAG] and [CHECKPOINT] ckpt_dir. Per step: a training batch goes
through the frozen generator (train mode, as its images are made), the residual HST - clean is
cut into crops on the LR pixel grid, and the denoiser is trained with the EDM loss, conditioned on
the clean crop, the upsampled LSST crop and the target's sky sigma.

Usage:
    python train_residual.py <config_file> [--resume]

Every training step goes to <ckpt_dir>/diagnostics.csv (step, loss, gradient norm), as train.py
does for its runs, so the same launchers can say where a run stands.
"""

import argparse
import configparser
import math
import os
from pathlib import Path

import torch
from comet_ml import Experiment, OfflineExperiment
from tqdm import tqdm

from neo import checkpoint, residual
from neo.data import floors
from neo.data.augment import dataset_classes
from neo.data.collate_fn import collate_fn
from neo.log_figure import log_figure
from neo.models.norm import norm_name
from neo.models.registry import check_generator, generator_name, make_generator
from neo.noise import NoiseModel
from neo.pix2pix import Pix2Pix

CENTRE = slice(residual.PAD, residual.PAD + residual.HR_SIZE)


def central(x):
    return x[..., CENTRE, CENTRE]


def save_checkpoint(path, model, ema, opt, step, clean, sky_floors):
    """Model, EMA and optimizer state, crash-safely (neo/checkpoint.py), with what the clean
    image came from: a draw is only meaningful on top of that generator."""
    state = {
        "step": step,
        "model": model.state_dict(),
        "ema": ema.model.state_dict(),
        "opt": opt.state_dict(),
        "clean_checkpoint": clean["path"],
        "clean_step": clean["step"],
        "generator": clean["generator"],
        "norm": clean["norm"],
        **sky_floors,
    }
    checkpoint.save(state, path)


def load_checkpoint(state, model, ema, opt, clean):
    if state.get("clean_step") != clean["step"] or state.get("generator") != clean["generator"]:
        raise ValueError(
            f"the checkpoint was trained on a clean image from step {state.get('clean_step')} of "
            f"a {state.get('generator')} generator, the config names step {clean['step']} of a "
            f"{clean['generator']}"
        )
    model.load_state_dict(state["model"])
    ema.model.load_state_dict(state["ema"])
    opt.load_state_dict(state["opt"])
    return state["step"]


def load_clean_generator(config, path, device):
    """The frozen generator of the config, with the checkpoint's weights, and what it is."""
    gen = make_generator(config)
    state = torch.load(path, map_location="cpu", weights_only=True)
    check_generator(state, config, path)
    floors.check(state, config, path)
    gen.load_state_dict(state["gen"])
    gen.to(device).requires_grad_(False)
    clean = {
        "path": str(path),
        "step": int(state.get("step", -1)),
        "generator": generator_name(config),
        "norm": norm_name(config),
    }
    return gen, clean


@torch.no_grad()
def prepare(batch, gen, noise, device):
    """A dataset batch -> (target, clean, LSST, seg) on the central 600 px, log space, and the
    targets' sky sigma (B,), all on the device."""
    hr_real, lr, hsc_hr, seg = (t.unsqueeze(1).to(device) for t in batch)
    real, lsst, seg = central(hr_real), central(hsc_hr), central(seg)
    clean = residual.clean_prediction(gen, lr)
    return real, clean, lsst, seg, noise.target_sigma(real, seg)


@torch.no_grad()
def measure_stats(dataloader, gen, noise, device, n_batches):
    """Training-set statistics for the normalisation (neo/residual.py STATS), over n_batches."""
    sums = torch.zeros(3, 3, dtype=torch.float64)  # rows: residual, clean, LSST; n, sum, sum^2
    depths, hr_max = [], float("-inf")
    for i, batch in enumerate(dataloader):
        if i == n_batches:
            break
        real, clean, lsst, _, sigma = prepare(batch, gen, noise, device)
        for row, v in enumerate([real - clean, clean, lsst]):
            v = v.cpu().double()  # the MPS backend has no float64
            sums[row] += torch.tensor([v.numel(), v.sum().item(), (v**2).sum().item()])
        depths.append(torch.log(sigma).cpu())
        hr_max = max(hr_max, real.max().item())
    n, s, s2 = sums.unbind(1)
    mean = s / n
    std = (s2 / n - mean**2).sqrt()
    depths = torch.cat(depths)
    return {
        "res_std": math.sqrt(float(s2[0] / n[0])),  # about zero, not about its mean
        "clean_mean": mean[1].item(),
        "clean_std": std[1].item(),
        "cond_mean": mean[2].item(),
        "cond_std": std[2].item(),
        "depth_mean": depths.mean().item(),
        "depth_std": max(depths.std().item(), 1e-3),
        "hr_max": hr_max,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train the residual diffusion model from an .ini config"
    )
    parser.add_argument(
        "config", help="training .ini file (the clean generator's, plus [RESIDUAL])"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the newest readable checkpoint in <ckpt_dir>",
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"device: {device}")

    config = configparser.ConfigParser()
    assert config.read(args.config), args.config
    rcfg = config["RESIDUAL"]
    expand = os.path.expandvars
    identifier = config["IDENTIFIER"]["identifier"].strip().strip('"')
    comet_tag = config["COMET_TAG"]["comet_tag"].strip().strip('"')
    batch_size = int(config["BATCH_SIZE"]["batch_size"])
    hst_dim, hsc_dim = int(config["HST_DIM"]["hst_dim"]), int(config["HSC_DIM"]["hsc_dim"])
    save_steps = int(config["SAVE_STEPS"]["save_steps"])
    ckpt_dir = Path(expand(config.get("CHECKPOINT", "ckpt_dir")))
    latest_every = config.getint("CHECKPOINT", "latest_every", fallback=save_steps)
    num_workers = config.getint("DATALOADER", "num_workers", fallback=0)
    data_aug = config.getboolean("DATA_AUG", "data_aug", fallback=False)
    display_step = int(config["DISPLAY_STEPS"]["display_steps"])
    total_steps = rcfg.getint("train_steps")
    lr = rcfg.getfloat("lr", 1e-4)
    warmup_steps = rcfg.getint("warmup_steps", 2000)
    grad_clip = rcfg.getfloat("grad_clip", 1.0)
    ema_decay = rcfg.getfloat("ema_decay", 0.9999)
    crop_size = rcfg.getint("crop_size", 256)
    p_mean, p_std = rcfg.getfloat("p_mean", -1.2), rcfg.getfloat("p_std", 1.2)
    sample_steps = rcfg.getint("sample_steps", 18)
    sample_every = rcfg.getint("sample_every", 2000)
    stats_batches = rcfg.getint("stats_batches", 50)

    api_key = os.environ.get("COMET_ML_ASTRO_API_KEY")
    comet_kwargs = dict(
        project_name=config.get("COMET_PROJECT", "comet_project", fallback="neo-rubin-lsst"),
        workspace="samkahn-astro",
    )
    if api_key:
        experiment = Experiment(api_key=api_key, **comet_kwargs)
    else:
        print("COMET_ML_ASTRO_API_KEY not set; logging offline to ./comet_offline")
        experiment = OfflineExperiment(offline_directory="comet_offline", **comet_kwargs)
    experiment.add_tag(comet_tag)
    experiment.add_tags([identifier, "residual diffusion"])
    experiment.set_name(identifier)
    experiment.log_parameters({f"residual_{k}": v for k, v in rcfg.items()})

    sky_floors = floors.floors(config)
    floors.unsupported_with(sky_floors, config)
    augment, TrainDataset, ValDataset = dataset_classes(config)
    experiment.log_parameter("augment", augment)

    def make_loader(split, dataset_class):
        return torch.utils.data.DataLoader(
            dataset_class(
                hst_path=expand(config["DEFAULT"][f"hst_path_{split}"]),
                hsc_path=expand(config["DEFAULT"][f"hsc_path_{split}"]),
                hr_size=[hst_dim, hst_dim],
                lr_size=[hsc_dim, hsc_dim],
                transform_type="ds9_scale",
                data_aug=data_aug,
                experiment=None,
                **sky_floors,
            ),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )

    dataloader_train = make_loader("train", TrainDataset)
    dataloader_val = make_loader("val", ValDataset)
    val_iter = iter(dataloader_val)

    def next_val_batch():
        nonlocal val_iter
        try:
            return next(val_iter)
        except StopIteration:
            val_iter = iter(dataloader_val)
            return next(val_iter)

    gen, clean_info = load_clean_generator(config, expand(rcfg["clean_checkpoint"]), device)
    print(
        f"clean image: {clean_info['generator']} ({clean_info['norm']} norm) at step "
        f"{clean_info['step']}, {clean_info['path']}"
    )
    experiment.log_parameters({f"clean_{k}": v for k, v in clean_info.items()})
    # only its scale and its sky-sigma measure are used: the run's own cached template is read
    noise = NoiseModel.from_config(config, device, measure=False)

    model = residual.build(rcfg).to(device)
    ema = residual.EMA(model, decay=ema_decay)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if crop_size % model.unet.factor:
        raise SystemExit(f"[RESIDUAL] crop_size must be a multiple of {model.unet.factor}")
    n_weights = residual.n_parameters(model)
    print(f"residual model: {n_weights:.1f} M parameters, stride {model.unet.factor}")
    experiment.log_parameter("residual_params", sum(p.numel() for p in model.parameters()))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cur_step = 0
    latest = ckpt_dir / "latest.pt"
    path, state = checkpoint.load_latest(ckpt_dir, device) if args.resume else (None, None)
    if state is not None:
        cur_step = load_checkpoint(state, model, ema, opt, clean_info)
        floors.check(state, config, path)
        print(f"resumed from {path} at step {cur_step}")
    else:
        stats = measure_stats(dataloader_train, gen, noise, device, stats_batches)
        model.set_stats(**stats)
        ema.model.set_stats(**stats)
    print("statistics: " + residual.scale_check(model))
    experiment.log_parameter("start_step", cur_step)
    experiment.log_parameters({k: v.item() for k, v in model.named_buffers() if v.ndim == 0})

    diag_path = ckpt_dir / "diagnostics.csv"
    diag_new = not diag_path.exists()
    diag_file = open(diag_path, "a", buffering=1 << 16)
    if diag_new:
        diag_file.write("step,loss,grad_norm\n")

    def loss_of(net, batch, generator=None):
        real, clean, lsst, _, sigma = prepare(batch, gen, noise, device)
        offsets = residual.crop_offsets(real.shape[0], crop_size, generator=generator)
        res_crop, clean_crop, lsst_crop = residual.apply_crops(
            offsets, crop_size, real - clean, clean, lsst
        )
        depth = net.depth_label(sigma, real.shape[0], device)
        return residual.edm_loss(
            net,
            net.normalize(res_crop),
            net.conditioning(clean_crop, lsst_crop),
            depth,
            p_mean,
            p_std,
        )

    model.train()
    while cur_step < total_steps:
        for batch in tqdm(dataloader_train, position=0):
            for group in opt.param_groups:
                group["lr"] = lr * min(1.0, (cur_step + 1) / warmup_steps)
            loss = loss_of(model, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            ema.update(model, cur_step)
            loss_value, grad_value = loss.item(), grad_norm.item()
            experiment.log_metrics({"EDM Loss": loss_value, "Grad Norm": grad_value}, step=cur_step)
            diag_file.write(f"{cur_step},{loss_value:.6g},{grad_value:.6g}\n")
            if not math.isfinite(loss_value):
                raise RuntimeError(f"non-finite loss at step {cur_step}")

            if cur_step % display_step == 0 and cur_step > 0:
                val_batch = next_val_batch()
                with torch.no_grad():
                    val_loss = loss_of(ema.model, val_batch).item()
                experiment.log_metric("EDM Val Loss", val_loss, step=cur_step)
                if cur_step % sample_every == 0:
                    real, clean, lsst, seg, sigma = prepare(val_batch, gen, noise, device)
                    draw = residual.refine(ema.model, clean[:1], lsst[:1], sigma[:1], sample_steps)
                    fraction = Pix2Pix.sky_noise_fraction(draw, real[:1], seg[:1]).item()
                    spread = ((draw - clean[:1]).std() / (real[:1] - clean[:1]).std()).item()
                    experiment.log_metrics(
                        {
                            "Sky Noise Val Fraction (draw / HST)": fraction,
                            "Residual Val Spread (draw / HST)": spread,
                        },
                        step=cur_step,
                    )
                    print(
                        f"Step: {cur_step}, EDM val loss {val_loss:.4f}, sky noise of a draw / HST "
                        f"{fraction:.3f}, residual spread {spread:.3f}"
                    )
                    hst_img = real[0, 0].cpu().numpy()
                    lims = [
                        float(v)
                        for v in torch.quantile(
                            real[0, 0].flatten().cpu()[::7], torch.tensor([0.01, 0.998])
                        )
                    ]
                    for image, name in (
                        (clean[0, 0].cpu().numpy(), "600x600 Clean Val Image"),
                        (draw[0, 0].cpu().numpy(), "600x600 Clean + Drawn Residual"),
                        (hst_img, "600x600 Real Val Image (HST)"),
                    ):
                        log_figure(image, name, experiment, set_lims=True, lims=lims, step=cur_step)

            cur_step += 1
            if cur_step % save_steps == 0:
                save_checkpoint(
                    ckpt_dir / f"step_{cur_step:08d}.pt",
                    model,
                    ema,
                    opt,
                    cur_step,
                    clean_info,
                    sky_floors,
                )
            if cur_step % latest_every == 0:
                save_checkpoint(latest, model, ema, opt, cur_step, clean_info, sky_floors)
                diag_file.flush()
            if cur_step >= total_steps:
                break

    save_checkpoint(latest, model, ema, opt, cur_step, clean_info, sky_floors)
    diag_file.close()


if __name__ == "__main__":
    main()
