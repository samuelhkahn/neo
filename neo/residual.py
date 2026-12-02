"""What a clean prediction leaves out, drawn by a small diffusion model ([RESIDUAL] in a config).

A noise-separation generator (neo/noise.py) predicts a clean image: per pixel, the median of what
HST could show for this LSST image. HST minus that image is sky noise, photon noise on sources, and
the structure a median cannot hold (knots, arms, faint companions). This module learns the
distribution of that residual given the clean image and the LSST input,

    p(HST - clean | clean, LSST, depth),

with EDM diffusion (Karras et al. 2022, arXiv:2206.00364), in the run's training log space. A draw
added to the clean image is an HST-like image: positions and fluxes are the clean image's (the
network only ever adds a residual to it), noise and fine texture are drawn.

  conditioning   three image channels into the denoiser: the noisy residual, the clean prediction
                 and the 6x-upsampled LSST image (the dataset's `hsc_hr`), each normalised with
                 training-set statistics; and one number per image, the HST sky noise level
                 ("depth": ln of the target's sky sigma, NoiseModel.target_sigma), embedded like
                 the noise level of the diffusion. HST's depth is not in the LSST image, so it is
                 given: the target's own in training, the training targets' mean, or any level
                 inside their range, afterwards.
  network        neo/models/diffusion_unet.py, small by default (4 levels, so a 600 px window
                 samples as it is; no attention, so any size that is a multiple of 8 works).
  the clean      comes from a frozen generator run the way it is used (train mode, one image's
  image          statistics per image: neo/models/norm.py), computed on the fly in training.
  crops          training crops start on multiples of the LR pixel (6 HR px), so the upsampled
                 LSST image has the same phase in every crop as at inference.

Nothing here knows about sources or sky: the loss is the plain EDM loss over all pixels.
"""

import copy
import math

import torch
import torch.nn as nn

from neo.models.diffusion_unet import DiffusionUNet, FourierEmbedding

GRID = 6  # HR pixels per LR pixel
HR_SIZE = 600  # the central window of the 768 px padded images that everything is trained on
PAD = 84
STATS = {
    "res_std": 1.0,  # std of (HST - clean), log space
    "clean_mean": 0.0,
    "clean_std": 1.0,
    "cond_mean": 0.0,
    "cond_std": 1.0,
    "depth_mean": 0.0,  # mean and std of ln(target sky sigma)
    "depth_std": 1.0,
    "hr_max": float("inf"),  # brightest target pixel seen (samples are clamped to it)
}


class ResidualEDM(nn.Module):
    """EDM denoiser of the residual (module docstring). All images (B, 1, H, W), log space."""

    def __init__(self, unet: DiffusionUNet, sigma_data: float = 0.5):
        super().__init__()
        self.unet = unet
        self.sigma_data = sigma_data
        emb_dim = unet.map_noise[-1].out_features
        base = unet.conv_in.out_channels
        self.map_depth = nn.Sequential(
            FourierEmbedding(base, scale=1.0),
            nn.Linear(base, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        nn.init.zeros_(self.map_depth[-1].weight)  # starts as no dependence on depth
        nn.init.zeros_(self.map_depth[-1].bias)
        for name, value in STATS.items():
            self.register_buffer(name, torch.tensor(value))

    def set_stats(self, **stats):
        for name, value in stats.items():
            getattr(self, name).fill_(float(value))

    # ---- normalisation
    def normalize(self, residual):
        return residual / self.res_std * self.sigma_data

    def denormalize(self, y):
        return y / self.sigma_data * self.res_std

    def conditioning(self, clean, lsst):
        """(B, 2, H, W): the clean prediction and the upsampled LSST image, normalised."""
        clean = (clean - self.clean_mean) / self.clean_std * self.sigma_data
        lsst = (lsst - self.cond_mean) / self.cond_std * self.sigma_data
        return torch.cat([clean, lsst], dim=1)

    def depth_label(self, sigma_sky, batch, device):
        """(B,) standardised ln(sky sigma); None = the training targets' mean depth."""
        if sigma_sky is None:
            return torch.zeros(batch, device=device)
        sigma_sky = torch.as_tensor(sigma_sky, dtype=torch.float32, device=device).expand(batch)
        return (torch.log(sigma_sky.clamp(min=1e-20)) - self.depth_mean) / self.depth_std

    def forward(self, x, sigma, cond, depth):
        """Denoised residual D(x; sigma | cond, depth): x and cond normalised, sigma, depth (B,)."""
        s = sigma.view(-1, 1, 1, 1)
        sd = self.sigma_data
        c_skip = sd**2 / (s**2 + sd**2)
        c_out = s * sd / (s**2 + sd**2).sqrt()
        c_in = 1 / (sd**2 + s**2).sqrt()
        f = self.unet(torch.cat([c_in * x, cond], dim=1), sigma.log() / 4, self.map_depth(depth))
        return c_skip * x + c_out * f


def edm_loss(model: ResidualEDM, y, cond, depth, p_mean=-1.2, p_std=1.2):
    """EDM's weighted denoising loss on normalised residuals y (B, 1, H, W)."""
    sigma = (torch.randn(y.shape[0], device=y.device) * p_std + p_mean).exp()
    noisy = y + torch.randn_like(y) * sigma.view(-1, 1, 1, 1)
    denoised = model(noisy, sigma, cond, depth)
    sd = model.sigma_data
    weight = ((sigma**2 + sd**2) / (sigma * sd) ** 2).view(-1, 1, 1, 1)
    return (weight * (denoised - y) ** 2).mean()


def sigma_steps(steps, sigma_min=0.002, sigma_max=80.0, rho=7.0):
    i = torch.arange(steps, dtype=torch.float64)
    lo, hi = sigma_min ** (1 / rho), sigma_max ** (1 / rho)
    t = (hi + i / max(steps - 1, 1) * (lo - hi)) ** rho
    return torch.cat([t, torch.zeros(1, dtype=torch.float64)]).tolist()


@torch.no_grad()
def heun_sample(model: ResidualEDM, cond, depth, steps=18):
    """EDM Algorithm 1 (deterministic Heun, 2 * steps - 1 denoiser calls): a normalised residual.
    float32 throughout (the MPS backend has no float64)."""
    t = sigma_steps(steps)
    b = cond.shape[0]
    x = torch.randn(b, 1, *cond.shape[-2:], device=cond.device) * t[0]
    for i in range(steps):
        t_cur, t_next = t[i], t[i + 1]
        d = (x - model(x, cond.new_full((b,), t_cur), cond, depth)) / t_cur
        x_next = x + (t_next - t_cur) * d
        if i < steps - 1:
            d2 = (x_next - model(x_next, cond.new_full((b,), t_next), cond, depth)) / t_next
            x_next = x + (t_next - t_cur) * (0.5 * d + 0.5 * d2)
        x = x_next
    return x


@torch.no_grad()
def refine(model: ResidualEDM, clean, lsst, sigma_sky=None, steps=18, floor_log=-1.0):
    """One HST-like image per clean prediction: clean + a drawn residual, log space.

    clean, lsst: (B, 1, H, W) with H and W multiples of the network's stride (600 is). sigma_sky:
    the sky noise level to draw at, stored linear units (a number or (B,)); None = the training
    targets' mean depth. The result is clamped to what a target can hold: the scale's floor and
    the brightest target pixel seen in training (the log scale turns an overshoot into an
    exponentially large flux)."""
    depth = model.depth_label(sigma_sky, clean.shape[0], clean.device)
    y = heun_sample(model, model.conditioning(clean, lsst), depth, steps)
    return (clean + model.denormalize(y)).clamp(floor_log, float(model.hr_max))


def crop_offsets(n, size, full=HR_SIZE, generator=None):
    """(n, 2) top-left (y, x) offsets of size px crops inside a full px image, on multiples of the
    LR pixel (CPU, int64)."""
    if size > full:
        raise ValueError(f"crop size {size} exceeds the {full} px image")
    return GRID * torch.randint((full - size) // GRID + 1, (n, 2), generator=generator)


def apply_crops(offsets, size, *images):
    """Crop each of images (B, ..., H, W) at the per-image (y, x) offsets; one stack per input."""
    crops = [[] for _ in images]
    for i, (y, x) in enumerate(offsets.tolist()):
        for out, image in zip(crops, images, strict=True):
            out.append(image[i, ..., y : y + size, x : x + size])
    return tuple(torch.stack(out) for out in crops)


class EMA:
    """Exponential moving average of a module's parameters (buffers are copied)."""

    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        decay = min(self.decay, (1 + step) / (10 + step))
        for e, p in zip(self.model.parameters(), model.parameters(), strict=True):
            e.lerp_(p, 1 - decay)
        for e, b in zip(self.model.buffers(), model.buffers(), strict=True):
            e.copy_(b)


def build(section) -> ResidualEDM:
    """ResidualEDM from a config's [RESIDUAL] section (or a dict); missing keys use defaults."""
    unet = DiffusionUNet(
        in_channels=3,
        base=int(section.get("base_channels", 48)),
        mults=tuple(int(m) for m in str(section.get("channel_mults", "1,2,2,2")).split(",")),
        blocks=int(section.get("blocks_per_level", 2)),
        dropout=float(section.get("dropout", 0.0)),
    )
    if HR_SIZE % unet.factor:
        raise ValueError(f"the {HR_SIZE} px window must be a multiple of the stride {unet.factor}")
    return ResidualEDM(unet, sigma_data=float(section.get("sigma_data", 0.5)))


@torch.no_grad()
def clean_prediction(generator, lr):
    """The frozen generator's clean image for LR inputs (B, 1, 128, 128), central 600 px, log
    space. The generator is left in train mode (dropout on), the way its images are made."""
    generator.train()
    out = generator(lr)
    return out[..., PAD : PAD + HR_SIZE, PAD : PAD + HR_SIZE]


def n_parameters(model) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def scale_check(model) -> str:
    return (
        ", ".join(f"{k} {float(getattr(model, k)):.4g}" for k in STATS)
        + f"; ln 10 = {math.log(10):.3f}"
    )
