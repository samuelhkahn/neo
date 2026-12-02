"""Training script for the NEO super-resolution model.

Trains a Pix2Pix conditional GAN to translate ground-based HSC images to
space-based HST quality using paired FITS image cutouts.

Usage:
    python train.py <config_file> [--resume]

Example:
    python train.py neo/configs/example.ini
    python train.py neo/configs/lux.ini --resume   # continue from <ckpt_dir>/latest.pt
"""

import argparse
import configparser
import math
import os
from pathlib import Path

import numpy as np
import torch
from comet_ml import Experiment, OfflineExperiment
from torchvision.transforms import CenterCrop
from tqdm import tqdm

from neo import checkpoint
from neo.blank import BlankSkyPenalty
from neo.consistency import ConsistencyLoss
from neo.data import floors
from neo.data.augment import dataset_classes, hsc_hr_8bit_mode
from neo.data.collate_fn import collate_fn
from neo.log_figure import log_figure
from neo.models.norm import norm_name
from neo.models.registry import generator_name, make_discriminator, make_generator
from neo.noise import NoiseModel
from neo.pix2pix import Pix2Pix

# diagnostics.csv columns of a run with the learned noise layer (neo/models/noise_head.py stats)
HEAD_COLUMNS = ("head_scale", "head_gain", "head_lag1", "head_lag1_diag", "head_lag2")


def save_checkpoint(path, pix2pix, step, model_name, sky_floors=None):
    """Write model + optimizer state crash-safely (neo/checkpoint.py): never a truncated file."""
    state = {
        "step": step,
        "model_name": model_name,
        # the [MODEL] generator (set by main): neo and neo_relu checkpoints have the same keys, so
        # only this tells them apart (neo/models/registry.py check_generator)
        "generator": pix2pix.generator_name,
        # [MODEL] norm (neo/models/norm.py): batch, or instance = per-image statistics
        "norm": getattr(pix2pix, "norm_name", "batch"),
        # [DATASET] hr_floor / lr_floor: the clip the model's log space is anchored to
        # (neo/data/floors.py); evaluation refuses a config with other floors
        **(sky_floors or {}),
        "gen": pix2pix.gen.state_dict(),
        "patch_gan": pix2pix.patch_gan.state_dict(),
        "gen_opt": pix2pix.gen_opt.state_dict(),
        "disc_opt": pix2pix.disc_opt.state_dict(),
    }
    # [NOISE] source = learned: the noise layer's weights are in "gen", its optimizer is its own
    noise_opt = getattr(pix2pix, "noise_opt", None)
    if noise_opt is not None:
        state["noise_opt"] = noise_opt.state_dict()
    checkpoint.save(state, path)


def load_checkpoint(state, pix2pix, from_other_run=False):
    """Weights, optimizers and the step count of a checkpoint.

    A run with the learned noise layer ([NOISE] source = learned) may start from a checkpoint of a
    run without it ([CHECKPOINT] init_from, from_other_run): everything else is taken over, the
    layer keeps the state it was built with and its optimizer starts fresh. Its own checkpoints
    hold the layer, and resuming from one without it is refused like any other mismatch."""
    head_keys = {k for k in pix2pix.gen.state_dict() if k.startswith("noise_head.")}
    if head_keys and from_other_run and not any(k.startswith("noise_head.") for k in state["gen"]):
        result = pix2pix.gen.load_state_dict(state["gen"], strict=False)
        if result.unexpected_keys or set(result.missing_keys) != head_keys:
            missing = sorted(set(result.missing_keys) - head_keys)
            raise RuntimeError(
                f"the checkpoint does not fit the generator beyond its noise layer: missing "
                f"{missing}, unexpected {result.unexpected_keys}"
            )
        print("the checkpoint has no noise layer: the layer starts from its initial state")
    else:
        pix2pix.gen.load_state_dict(state["gen"])
        noise_opt = getattr(pix2pix, "noise_opt", None)
        if noise_opt is not None and "noise_opt" in state:
            noise_opt.load_state_dict(state["noise_opt"])
    pix2pix.patch_gan.load_state_dict(state["patch_gan"])
    pix2pix.gen_opt.load_state_dict(state["gen_opt"])
    pix2pix.disc_opt.load_state_dict(state["disc_opt"])
    return state["step"]


def extra_metrics(extras, val):
    """Comet metrics of the optional loss terms (Pix2Pix._gen_step extras); val = "" or "Val "."""
    names = {
        "flux_loss": f"Flux Consistency {val}Loss",
        "flux_ratio": f"Flux Consistency {val}Ratio",
        "noise_sigma": f"Noise Sigma {val}(batch median)",
        "l1_full": f"L1 {val}Reconstruction Loss (full resolution)",
        "sky_noise_fraction": f"Sky Noise {val}Fraction (SR / HST)",
        "noisy_sky_fraction": f"Sky Noise {val}Fraction (SR + noise / HST)",
        "noise_real_share": f"Noise {val}Share From Real Sky",
        "d_real": f"Discriminator {val}Loss (real half)",
        "d_fake": f"Discriminator {val}Loss (fake half)",
        "logit_real": f"Discriminator {val}Mean Logit (real)",
        "logit_fake": f"Discriminator {val}Mean Logit (fake)",
        "blank_loss": f"Blank Sky {val}Penalty",
        "blank_px": f"Blank Sky {val}Pixels Charged (per image)",
        "head_scale": f"Noise Layer {val}Scale (on the target's sky sigma)",
        "head_gain": f"Noise Layer {val}Photon Gain",
        "head_lag1": f"Noise Layer {val}Lag-1 Correlation",
        "head_lag1_diag": f"Noise Layer {val}Lag-1 Correlation (diagonal)",
        "head_lag2": f"Noise Layer {val}Lag-2 Correlation",
    }
    return {names[key]: value.item() for key, value in extras.items()}


def main():
    parser = argparse.ArgumentParser(description="Train NEO from an .ini config")
    parser.add_argument("config", help="training .ini file")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the newest readable checkpoint in <ckpt_dir> (latest.pt, "
                             "else the newest step_*.pt)")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = 'cuda'
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'
    print(f"device: {device}")

    # Load configuration
    config = configparser.ConfigParser()
    config.read(args.config)

    # Data paths; environment variables such as ${NEO_DATA} are expanded
    hst_path_train = os.path.expandvars(config["DEFAULT"]["hst_path_train"])
    hsc_path_train = os.path.expandvars(config["DEFAULT"]["hsc_path_train"])
    hst_path_val = os.path.expandvars(config["DEFAULT"]["hst_path_val"])
    hsc_path_val = os.path.expandvars(config["DEFAULT"]["hsc_path_val"])

    # Image dimensions
    hst_dim = int(config["HST_DIM"]["hst_dim"])
    hsc_dim = int(config["HSC_DIM"]["hsc_dim"])

    # Training parameters
    # The .ini quotes the tag; without stripping, Comet shows the quotes as part of it
    comet_tag = config["COMET_TAG"]["comet_tag"].strip().strip('"')
    comet_project = config.get("COMET_PROJECT", "comet_project", fallback="neo-rubin-lsst")
    batch_size = int(config["BATCH_SIZE"]["batch_size"])
    total_steps = int(config["GAN_STEPS"]["gan_steps"])
    save_steps = int(config["SAVE_STEPS"]["save_steps"])
    ckpt_dir = Path(os.path.expandvars(config.get("CHECKPOINT", "ckpt_dir", fallback="models")))
    latest_every = config.getint("CHECKPOINT", "latest_every", fallback=save_steps)
    num_workers = config.getint("DATALOADER", "num_workers", fallback=0)
    data_aug = eval(config["DATA_AUG"]["data_aug"])
    identifier = eval(config["IDENTIFIER"]["identifier"])
    display_step = eval(config["DISPLAY_STEPS"]["display_steps"])
    # Figures (6 per logging step) only every figure_steps steps: Comet accepts at most 100,000
    # images per experiment, which display_steps = 25 reaches at ~417k steps. Default: display_steps.
    figure_step = config.getint("DISPLAY_STEPS", "figure_steps", fallback=display_step)

    # Optimizer parameters
    lr = eval(config["LR"]["lr"])
    disc_lr = eval(config["DISC_LR"]["disc_lr"])

    # Loss weights
    lambda_recon = eval(config["LAMBDA_RECON"]["lambda_recon"])
    lambda_segmap = eval(config["LAMBDA_SEGMAP"]["lambda_segmap"])
    lambda_vgg = eval(config["LAMBDA_VGG"]["lambda_vgg"])
    lambda_adv = eval(config["LAMBDA_ADV"]["lambda_adv"])

    # Discriminator settings
    disc_update_freq = int(config["DISC_UPDATE_FREQ"]["disc_update_freq"])

    # Pretrained models
    pretrained_generator = config["PRETRAINED_GENERATOR"]["pretrained_generator"]
    pretrained_discriminator = config["PRETRAINED_DISCRIMINATOR"]["pretrained_discriminator"]
    vgg_loss_weights = eval(config["VGG_LOSS_WEIGHTS"]["vgg_loss_weights"])

    # Comet ML experiment tracking; logs locally when no API key is set
    api_key = os.environ.get('COMET_ML_ASTRO_API_KEY')
    comet_kwargs = dict(project_name=comet_project, workspace="samkahn-astro")
    if api_key:
        experiment = Experiment(api_key=api_key, **comet_kwargs)
    else:
        print("COMET_ML_ASTRO_API_KEY not set; logging offline to ./comet_offline")
        experiment = OfflineExperiment(offline_directory="comet_offline", **comet_kwargs)

    experiment.add_tag(comet_tag)
    # Short tags and a readable name, so runs can be filtered and told apart in Comet's tables
    augment_name = config.get("DATA_AUG", "augment", fallback="none")
    experiment.add_tags([identifier, generator_name(config), f"augment {augment_name}"])
    experiment.set_name(identifier)
    experiment.log_parameter("batch_size", batch_size)
    experiment.log_parameter("total_steps", total_steps)
    experiment.log_parameter("save_steps", save_steps)
    experiment.log_parameter("data_aug", data_aug)
    experiment.log_parameter("display_step", display_step)
    experiment.log_parameter("figure_step", figure_step)
    experiment.log_parameter("lr", lr)
    experiment.log_parameter("disc_lr", disc_lr)
    experiment.log_parameter("lambda_recon", lambda_recon)
    experiment.log_parameter("lambda_vgg", lambda_vgg)
    experiment.log_parameter("lambda_segrecon", lambda_segmap)
    experiment.log_parameter("lambda_adv", lambda_adv)
    experiment.log_parameter("disc_update_freq", disc_update_freq)
    for i in range(5):
        experiment.log_parameter(f"vgg_layer_{i+1}", vgg_loss_weights[i])

    model_name = (
        f"gaussian_bcegan_{identifier}_global_lr={lr}_recon={lambda_recon}"
        f"_segrecon={lambda_segmap}_vgg={lambda_vgg}"
        f"_adv={lambda_adv}_discupdate={disc_update_freq}"
        f"_vgglayer_weights_{str(vgg_loss_weights)}"
    )
    print(model_name)

    # Create dataloaders; [DATA_AUG] augment applies to training only (val keeps the centre crop),
    # [DATASET] hsc_hr_8bit to both
    augment, TrainDataset, ValDataset = dataset_classes(config)
    experiment.log_parameter("augment", augment)
    experiment.log_parameter("hsc_hr_8bit", hsc_hr_8bit_mode(config))
    # [DATASET] hr_floor / lr_floor: the clip's lower bound (neo/data/floors.py; 0 = the paper's)
    sky_floors = floors.floors(config)
    floors.unsupported_with(sky_floors, config)
    experiment.log_parameters(sky_floors)
    print(f"sky floors (stored units): {sky_floors}")
    dataloader_train = torch.utils.data.DataLoader(
        TrainDataset(
            hst_path=hst_path_train, hsc_path=hsc_path_train,
            hr_size=[hst_dim, hst_dim], lr_size=[hsc_dim, hsc_dim],
            transform_type="ds9_scale", data_aug=data_aug, experiment=None, **sky_floors,
        ),
        batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
        num_workers=num_workers, persistent_workers=num_workers > 0,
        pin_memory=device == "cuda",
    )

    dataloader_val = torch.utils.data.DataLoader(
        ValDataset(
            hst_path=hst_path_val, hsc_path=hsc_path_val,
            hr_size=[hst_dim, hst_dim], lr_size=[hsc_dim, hsc_dim],
            transform_type="ds9_scale", data_aug=data_aug, experiment=None, **sky_floors,
        ),
        batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
        num_workers=num_workers, persistent_workers=num_workers > 0,
        pin_memory=device == "cuda",
    )
    val_iter = iter(dataloader_val)

    def next_val_batch():
        nonlocal val_iter
        try:
            return next(val_iter)
        except StopIteration:
            val_iter = iter(dataloader_val)
            return next(val_iter)

    # Screening arms behind optional sections, off when absent: [CONSISTENCY] adds the flux
    # consistency loss (neo/consistency.py), [NOISE] adds HST-like noise to the clean prediction
    # before the discriminator (neo/noise.py; its template is cached in ckpt_dir)
    consistency = noise = None
    if ConsistencyLoss.enabled(config):
        consistency = ConsistencyLoss.from_config(config, device)
        experiment.log_parameters(consistency.parameters())
    if NoiseModel.enabled(config):
        noise = NoiseModel.from_config(config, device)
        experiment.log_parameter("noise_sigma_default", noise.sigma_default)
        experiment.log_parameter("noise_vgg_on", noise.vgg_on)
        experiment.log_parameter("noise_source", noise.source)
        experiment.log_parameter("noise_photon_gain", noise.photon_gain)
        experiment.log_parameter("noise_dilate", noise.dilate)
        experiment.log_parameter("noise_background", noise.background)
    # [BLANK_SKY] weight > 0 charges compact structure of the clean prediction where HST has no
    # source (neo/blank.py); it reads the clean image, so it needs [NOISE]
    blank_sky = None
    if BlankSkyPenalty.enabled(config):
        if noise is None:
            raise SystemExit("[BLANK_SKY] needs [NOISE] with add_noise = true")
        blank_sky = BlankSkyPenalty.from_config(config)
        experiment.log_parameters(blank_sky.parameters())
    # [RECON] pool = k: whole-image L1 on k x k block averages; [LOGGING] diagnostics = true: the
    # painted sky-noise fraction and the real / fake halves of the discriminator loss, per step
    recon_pool = config.getint("RECON", "pool", fallback=1)
    diagnostics = config.getboolean("LOGGING", "diagnostics", fallback=False)
    experiment.log_parameter("recon_pool", recon_pool)
    experiment.log_parameter("diagnostics", diagnostics)

    # Initialize model; [MODEL] generator swaps in a different generator (default: the NEO U-Net)
    gen_name = generator_name(config)
    norm = norm_name(config)  # [MODEL] norm: batch (the paper's) or instance (per image)
    experiment.log_parameter("generator", gen_name)
    experiment.log_parameter("norm", norm)
    pix2pix = Pix2Pix(
        in_channels=1, out_channels=1, device=device,
        learning_rate=lr, disc_learning_rate=disc_lr,
        vgg_loss_weights=vgg_loss_weights, lambda_recon=lambda_recon,
        lambda_segmap=lambda_segmap, lambda_vgg=lambda_vgg,
        lambda_adv=lambda_adv,
        display_step=display_step, pretrained_generator=pretrained_generator,
        pretrained_discriminator=pretrained_discriminator,
        generator=None if (gen_name, norm) == ("neo", "batch") else make_generator(config),
        discriminator=None if norm == "batch" else make_discriminator(config),
        consistency=consistency, noise=noise, recon_pool=recon_pool, diagnostics=diagnostics,
        blank_sky=blank_sky,
        head_lr=config.getfloat("NOISE", "head_lr", fallback=None) if noise is not None else None,
    )
    # [NOISE] source = learned: the generator's noise layer starts from the run's measured noise
    # template (its power spectrum and its files' sky sigmas) unless head_init = white; a
    # checkpoint that holds the layer replaces this below
    if pix2pix.head is not None:
        head_init = config.get("NOISE", "head_init", fallback="template")
        if head_init not in ("template", "white"):
            raise SystemExit(f"[NOISE] head_init must be template or white, not {head_init!r}")
        if head_init == "template":
            pix2pix.head.init_from_template(noise.template)
        experiment.log_parameter("noise_head_init", head_init)
        experiment.log_parameter("noise_head_grid", pix2pix.head.grid)
        experiment.log_parameter("noise_head_lr", pix2pix.noise_opt.param_groups[0]["lr"]
                                 if pix2pix.noise_opt is not None else 0.0)
        n_head = sum(p.numel() for p in pix2pix.head.parameters() if p.requires_grad)
        print(f"noise layer: kernel {pix2pix.head.size} px, start {head_init}, "
              f"{n_head} parameters trained")
    n_params = sum(p.numel() for p in pix2pix.gen.parameters())
    print(f"generator: {gen_name} ({n_params / 1e6:.1f} M parameters)")
    experiment.log_parameter("generator_params", n_params)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pix2pix.generator_name = gen_name  # recorded in every checkpoint (save_checkpoint)
    pix2pix.norm_name = norm
    # [LOGGING] diagnostics: every training step also goes to <ckpt_dir>/diagnostics.csv, because
    # Comet keeps 15,000 points per curve and experiment (1 step in 14 of a 24-hour job), too few
    # to order events inside a 10-30 step switch. Appended to on resume (steps may repeat).
    diag_file = None
    if diagnostics:
        diag_path = ckpt_dir / "diagnostics.csv"
        diag_new = not diag_path.exists()
        diag_file = open(diag_path, "a", buffering=1 << 16)
        if diag_new:
            diag_file.write("step,adversarial,l1,vgg,segmap_l1,discriminator,d_real,d_fake,"
                            "logit_real,logit_fake,sky_noise_fraction,noisy_sky_fraction"
                            + ("," + ",".join(HEAD_COLUMNS) if pix2pix.head is not None else "")
                            + "\n")
    cur_step = 0
    latest = ckpt_dir / "latest.pt"
    # [CHECKPOINT] init_from = <a checkpoint of another run>: where this run starts while its own
    # ckpt_dir holds no checkpoint. Weights, both optimizers and the step count are taken over, so
    # a config that differs from that run's only in a loss term continues its training under the
    # new loss; once this run has written its own latest.pt, --resume continues from that one.
    init_from = os.path.expandvars(config.get("CHECKPOINT", "init_from", fallback="")).strip()
    path, state, from_other_run = checkpoint.load_start(ckpt_dir, args.resume, init_from, device)
    if state is not None:
        cur_step = load_checkpoint(state, pix2pix, from_other_run)
        print(f"resumed from {path} at step {cur_step}")
    experiment.log_parameter("start_step", cur_step)
    experiment.log_parameter("init_from", str(path) if from_other_run else "")
    if state is not None:
        # neo and neo_relu checkpoints have the same keys, so the strict load above accepts either:
        # stop before the first step if this one was written by another generator
        from neo.models.registry import check_generator

        check_generator(state, config, path)
        floors.check(state, config, path)  # nor with other sky floors

    # Training loop
    while cur_step < total_steps:
        for hr_real, lr, hsc_hr, seg_map_real in tqdm(dataloader_train, position=0):
            # Add channel dimension: (B, H, W) -> (B, 1, H, W)
            hr_real = hr_real.unsqueeze(1).to(device)
            hsc_hr = hsc_hr.unsqueeze(1).to(device)
            lr = lr.unsqueeze(1).to(device)
            seg_map_real = seg_map_real.unsqueeze(1).to(device)

            # Generator step ([CONSISTENCY] ramps its weight over the first warmup_steps steps)
            if consistency is not None:
                consistency.step = cur_step
            losses = pix2pix.training_step(hr_real, lr, hsc_hr, seg_map_real, "generator")
            gen_loss = losses[0].item()
            adv_loss = losses[1].item()
            recon_loss = losses[2].item()
            vgg_loss = losses[3].item()
            segmap_loss = losses[4].item()

            # Discriminator step (at specified frequency)
            if cur_step % disc_update_freq == 0:
                disc_losses = pix2pix.training_step(hr_real, lr, hsc_hr, seg_map_real, "discriminator")
                disc_loss = disc_losses[0].item()
                fake_disc_logits = disc_losses[1]
                real_disc_logits = disc_losses[2]

            experiment.log_metrics({
                "Generator Loss": gen_loss,
                "Discriminator Loss": disc_loss,
                "VGG Loss": vgg_loss,
                "L1 Reconstruction Loss": recon_loss,
                "L1 Segmap Reconstruction Loss": segmap_loss,
                "L1 Segmap/L1 Recon Ratio": segmap_loss / recon_loss,
                "Adversarial Loss": adv_loss,
                **extra_metrics(losses[5], ""),
                **extra_metrics(pix2pix.last_disc, ""),
            }, step=cur_step)
            if diag_file is not None:
                d = pix2pix.last_disc
                values = [adv_loss, recon_loss, vgg_loss, segmap_loss, disc_loss,
                          *(float(d.get(k, float("nan"))) for k in ("d_real", "d_fake", "logit_real", "logit_fake")),
                          float(losses[5].get("sky_noise_fraction", float("nan"))),
                          float(losses[5].get("noisy_sky_fraction", float("nan")))]
                if pix2pix.head is not None:
                    values += [float(losses[5].get(k, float("nan"))) for k in HEAD_COLUMNS]
                diag_file.write(f"{cur_step}," + ",".join(f"{x:.6g}" for x in values) + "\n")
            # a non-finite loss has already been backpropagated into the weights: stop before a
            # checkpoint records them, so retry.sh / --resume restart from the last finite one
            if not (math.isfinite(gen_loss) and math.isfinite(disc_loss)):
                raise RuntimeError(f"non-finite loss at step {cur_step}: generator {gen_loss}, "
                                   f"discriminator {disc_loss}")

            # Validation and logging
            if cur_step % display_step == 0 and cur_step > 0:
                hr_real_val, lr_val, hsc_hr_val, seg_map_real_val = next_val_batch()

                hr_real_val = hr_real_val.unsqueeze(1).to(device)
                hsc_hr_val = hsc_hr_val.unsqueeze(1).to(device)
                lr_val = lr_val.unsqueeze(1).to(device)
                seg_map_real_val = seg_map_real_val.unsqueeze(1).to(device)

                # Generators that can measure their decoder ReLUs (neo/models/generator_variants.py)
                # do so in this pass only, so training steps pay nothing
                records_activations = hasattr(pix2pix.gen, "activation_stats")
                if records_activations:
                    pix2pix.gen.record_activations = True
                val_losses = pix2pix.validation_step(hr_real_val, lr_val, hsc_hr_val, seg_map_real_val, "generator")
                if records_activations:
                    pix2pix.gen.record_activations = False
                gen_val_loss = val_losses[0].item()
                adv_val_loss = val_losses[1].item()
                recon_val_loss = val_losses[2].item()
                vgg_val_loss = val_losses[3].item()
                segmap_val_loss = val_losses[4].item()

                disc_val_losses = pix2pix.validation_step(hr_real_val, lr_val, hsc_hr_val, seg_map_real_val, "discriminator")
                disc_val_loss = disc_val_losses[0].item()
                fake_disc_val_logits = disc_val_losses[1]
                real_disc_val_logits = disc_val_losses[2]

                fake_val_images = pix2pix.generate_fake_images(lr_val)
                print(f'Step: {cur_step}, Generator loss: {gen_val_loss:.5f}, Discriminator loss: {disc_val_loss:.5f}')

                # Extract single images for visualization
                hr_val = hr_real_val[0, :, :, :].squeeze(0).cpu()
                lr_val_img = lr_val[0, :, :, :].squeeze(0).cpu()
                fake_val = fake_val_images[0, 0, :, :].cpu().double()
                real_disc_val_map = real_disc_val_logits[0, 0, :, :].cpu()
                fake_disc_val_map = fake_disc_val_logits[0, 0, :, :].cpu()

                # Log visualization figures
                img_diff = CenterCrop(600)(fake_val - hr_val).cpu().detach().numpy()
                # Symmetric difference scale from the 99.5th percentile, not the single worst pixel
                vmax = np.percentile(np.abs(img_diff), 99.5)

                if cur_step % figure_step == 0:
                    # SR and HST share HST's colour scale, and the two logit maps share one symmetric
                    # scale, so panels (and steps) can be compared by eye; LR keeps its own scale
                    hst_img = CenterCrop(600)(hr_val).detach().numpy()
                    sr_img = CenterCrop(600)(fake_val).detach().numpy()
                    hst_lims = list(np.percentile(hst_img, [1, 99.8]))
                    real_map, fake_map = real_disc_val_map.detach().numpy(), fake_disc_val_map.detach().numpy()
                    logit_max = max(np.abs(real_map).max(), np.abs(fake_map).max(), 1e-6)
                    log_figure(CenterCrop(100)(lr_val_img).detach().numpy(), "100x100 Conditioned Val Image (LR)", experiment, step=cur_step)
                    log_figure(sr_img, "600x600 Generated Val Image (SR)", experiment, set_lims=True, lims=hst_lims, step=cur_step)
                    if pix2pix.noise is not None:
                        # the SR figure above is the clean prediction; this is what the
                        # discriminator saw: the prediction plus its target's sky noise
                        crop = CenterCrop(600)
                        sigma_val = pix2pix.noise.target_sigma(
                            crop(hr_real_val[:1]), crop(seg_map_real_val[:1])
                        )
                        with torch.no_grad():  # a picture: no gradient, no depth statistics
                            noisy_val = pix2pix.noise.add_noise(
                                crop(fake_val_images[:1]), sigma_val,
                                crop(hr_real_val[:1]), crop(seg_map_real_val[:1])
                            )
                        log_figure(noisy_val[0, 0].cpu().numpy(),
                                   "600x600 Generated Val Image (SR + noise)",
                                   experiment, set_lims=True, lims=hst_lims, step=cur_step)
                    log_figure(hst_img, "600x600 Real Val Image (HST)", experiment, set_lims=True, lims=hst_lims, step=cur_step)
                    log_figure(real_map, "Real Disc Val Logits", experiment, cmap="coolwarm", set_lims=True, lims=[-logit_max, logit_max], step=cur_step)
                    log_figure(fake_map, "Fake Disc Val Logits", experiment, cmap="coolwarm", set_lims=True, lims=[-logit_max, logit_max], step=cur_step)
                    log_figure(img_diff, "Paired Image Difference", experiment, cmap="bwr_r", set_lims=True, lims=[-vmax, vmax], step=cur_step)

                experiment.log_metrics({
                    "Generator Val Loss": gen_val_loss,
                    "Discriminator Val Loss": disc_val_loss,
                    "VGG Val Loss": vgg_val_loss,
                    "L1 Val Reconstruction Loss": recon_val_loss,
                    "L1 Val Segmap Reconstruction Loss": segmap_val_loss,
                    "L1 Val Segmap/L1 Recon Ratio": segmap_val_loss / recon_val_loss,
                    "Adversarial Val Loss": adv_val_loss,
                    **extra_metrics(val_losses[5], "Val "),
                    **extra_metrics(pix2pix.last_disc, "Val "),
                }, step=cur_step)
                if records_activations:
                    # per block, the fraction of its batch-norm output <= 0, measured before dropout
                    experiment.log_metrics({
                        f"Decoder ReLU zero fraction/{name}": fraction
                        for name, fraction in pix2pix.gen.activation_stats().items()
                    }, step=cur_step)

            cur_step += 1
            # cur_step now counts completed steps, so a resumed run continues exactly here
            if cur_step % save_steps == 0:
                save_checkpoint(ckpt_dir / f"step_{cur_step:08d}.pt", pix2pix, cur_step, model_name,
                                sky_floors)
            if cur_step % latest_every == 0:
                save_checkpoint(latest, pix2pix, cur_step, model_name, sky_floors)
                if diag_file is not None:
                    diag_file.flush()
            if cur_step >= total_steps:
                break

    save_checkpoint(latest, pix2pix, cur_step, model_name, sky_floors)
    if diag_file is not None:
        diag_file.close()
    # Whole-model files for the inference snippet in the README
    torch.save(pix2pix.gen, ckpt_dir / f'gen_pix2pixsr_{model_name}_final.pt')
    torch.save(pix2pix.patch_gan, ckpt_dir / f'patchgan_pix2pixsr_{model_name}_final.pt')


if __name__ == "__main__":
    main()
