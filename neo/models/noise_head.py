"""The generator's noise layer ([NOISE] source = learned): HST-like noise made inside the network.

The noise-separation runs (neo/noise.py) train a generator that predicts a clean image and hand the
discriminator that image plus real HST sky noise cut from the target; at inference a measured
noise template is added. Here the noise is the generator's own last layer instead, with
parameters trained by the discriminator like every other layer:

    white   ~ N(0, 1) per HR pixel
    var     = (scale * sigma)^2 + gain * max(clean, 0)         linear stored units, per pixel
    noise   = kernel (*) (sqrt(var) * white)                   one convolution, wrapping at edges
    output  = log scale of max(clean + noise, hr_floor)        as the dataset clips HST

  kernel   one convolution kernel for every image, (grid - 1)^2 px, normalised to sum(k^2) = 1, so
           the noise has the variance `var` and the kernel's autocorrelation. It is not stored as
           pixel values but as its log power spectrum on a grid x grid frequency grid (`log_power`):
           kernel = cosine transform of exp(log_power / 2), the zero-phase filter with that power
           spectrum. Any stationary Gaussian noise is reached this way, each parameter is the
           noise power at one spatial frequency (what one compares with a measured HST spectrum),
           and a step of the optimizer changes a power by a factor, never its sign. The spectrum
           is held symmetric under the 8 symmetries of the square: the training views are rotated
           and flipped at random ([DATA_AUG] augment = shift_d4), so real sky reaches the
           discriminator in all 8 orientations and a kernel without that symmetry would have to
           be rotated with every view (on the COSMOS-Web pairs the measured sky autocorrelation
           is 0.538 / 0.528 at lag 1 along x / y and 0.281 / 0.306 on the two diagonals).
  sigma    the sky noise level of the image, per image. HST's exposure depth is not in the LSST
           input, so it is given: the target's own sky sigma in training
           (neo.noise.NoiseModel.target_sigma), anything the caller asks for at inference, and the
           running geometric mean of the training targets' sigmas (kept like a batch-norm
           statistic) when the caller gives none.
  scale    one learned factor on sigma (starts at 1): where the discriminator puts the level
           relative to the measured one.
  gain     photon noise of the predicted sources: variance gain * flux on top of the sky's, with
           the same correlation (it passes through the same resampling). Learned, positive.

The layer is linear in the white noise, so its output averages to the clean image exactly: it can
change how an image looks, not what is in it, and the mean of many draws (a mosaic's overlapping
windows) is the clean prediction. The clean image enters `var` without a gradient: the generator
cannot buy noise by changing its flux.

Training (neo/pix2pix.py): only the adversarial term reaches these parameters. The L1 terms and
the blank-sky penalty read the clean image, and the VGG term gets the same noise draw through
detached parameters (`frozen=True`): two independent noise fields are closest when one of them is
zero, so a reconstruction loss would pull the level below HST's (the end-to-end runs' painted sky
noise sits at 0.84-0.86 of HST's).

The generator's forward pass still returns the clean image, so every tool that scores or mosaics
a clean output works unchanged; `gen.noise_head(clean)` is the noisy image.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neo import noise as _noise
from neo.data import floors as _floors

GRID = 48  # frequency grid; the kernel is GRID - 1 = 47 px, the PatchGAN's receptive field is 46


class NoiseHead(nn.Module):
    """White noise -> HST-like noise on a clean prediction (module docstring).

    Args:
        grid: side of the frequency grid (even); the kernel is (grid - 1)^2 px.
        hr_floor: [DATASET] hr_floor, the run's clip (0 = the paper's clip at zero).
        gain: initial photon gain (stored units: variance per unit flux).
        learn_scale, learn_gain, learn_spectrum: False freezes that parameter at its start.
    """

    def __init__(self, grid: int = GRID, hr_floor: float = 0.0, gain: float = 2e-5,
                 learn_scale: bool = True, learn_gain: bool = True, learn_spectrum: bool = True):
        super().__init__()
        if grid < 8 or grid % 2:
            raise ValueError(f"[NOISE] head_grid must be an even number >= 8, not {grid}")
        if gain <= 0:
            raise ValueError(f"[NOISE] head_gain must be > 0, not {gain}")
        self.grid = int(grid)
        self.size = self.grid - 1
        self.hr_floor = float(hr_floor)
        self.log_power = nn.Parameter(torch.zeros(grid, grid), requires_grad=learn_spectrum)
        self.log_scale = nn.Parameter(torch.zeros(()), requires_grad=learn_scale)
        self.log_gain = nn.Parameter(torch.tensor(math.log(gain)), requires_grad=learn_gain)
        # running statistics of ln(sigma) over the training targets (first and second moment)
        self.register_buffer("log_sigma_mean", torch.zeros(()))
        self.register_buffer("log_sigma_sq", torch.zeros(()))
        self.register_buffer("sigma_seen", torch.zeros((), dtype=torch.long))
        # kernel[y, x] = sum_f amplitude[f] cos(2 pi f . (y, x)) / grid^2: a fixed matrix, so the
        # kernel follows log_power on every device without an FFT
        r = self.size // 2
        freq = torch.fft.fftfreq(grid, dtype=torch.float64)
        pos = torch.arange(-r, r + 1, dtype=torch.float64)
        phase_y = 2 * math.pi * freq[:, None] * pos[None, :]  # (grid, size)
        phase = phase_y[:, None, :, None] + phase_y[None, :, None, :]  # (fy, fx, y, x)
        basis = torch.cos(phase).reshape(grid * grid, self.size * self.size).T / grid**2
        self.register_buffer("basis", basis.to(torch.float32).contiguous(), persistent=False)
        self.last_white = None  # the last draw, for a second pass with frozen parameters

    @classmethod
    def from_config(cls, config):
        section = config["NOISE"]
        return cls(
            grid=section.getint("head_grid", fallback=GRID),
            hr_floor=_floors.floors(config)["hr_floor"],
            gain=section.getfloat("head_gain", fallback=2e-5),
            learn_scale=section.getboolean("head_learn_scale", fallback=True),
            learn_gain=section.getboolean("head_learn_gain", fallback=True),
            learn_spectrum=section.getboolean("head_learn_spectrum", fallback=True),
        )

    # ------------------------------------------------------------------ the run's scale
    def to_linear(self, x: torch.Tensor) -> torch.Tensor:
        return _floors.unscale(x, self.hr_floor) if self.hr_floor else _noise.to_linear(x)

    def to_log(self, v: torch.Tensor) -> torch.Tensor:
        if self.hr_floor:
            return _floors.scale(v.clamp(min=self.hr_floor), self.hr_floor)
        return _noise.to_log(v.clamp(min=0))

    # ------------------------------------------------------------------ kernel
    def spectrum(self, frozen: bool = False) -> torch.Tensor:
        """ln(power) on the (grid, grid) frequency grid in FFT order, symmetric under f -> -f (a
        real kernel) and under the 8 symmetries of the square."""
        t = self.log_power.detach() if frozen else self.log_power

        def mirrored(x, dims):  # frequency index i -> -i mod grid along dims
            return torch.roll(torch.flip(x, dims), [1] * len(dims), dims)

        t = 0.5 * (t + mirrored(t, (0, 1)))
        t = 0.5 * (t + mirrored(t, (0,)))
        return 0.5 * (t + t.T)

    def kernel(self, frozen: bool = False) -> torch.Tensor:
        """The (size, size) convolution kernel, sum(k^2) = 1."""
        amplitude = torch.exp(0.5 * self.spectrum(frozen)).reshape(-1)
        k = (self.basis @ amplitude).view(self.size, self.size)
        return k / torch.sqrt((k * k).sum())

    @torch.no_grad()
    def autocorrelation(self, max_lag: int = 15) -> torch.Tensor:
        """Autocorrelation of the layer's noise for lags -max_lag..max_lag per axis (lag 0 in the
        middle, = 1): that of white noise through the kernel."""
        k = self.kernel(frozen=True)[None, None]
        acf = F.conv2d(F.pad(k, (max_lag,) * 4), k)[0, 0]
        return acf / acf[max_lag, max_lag]

    @torch.no_grad()
    def init_from_template(self, template: dict) -> None:
        """Start from a measured noise template, and from the sky sigmas of its files as the
        first depth statistics. A checkpoint that holds the layer overwrites all of it.

        With a 2D autocorrelation in the template ("acf", lag 0 in the middle) the layer starts
        with that autocorrelation, averaged over the square's symmetries, out to the lags its
        kernel reaches. Without one, from the azimuthally averaged power spectrum ("k", "power"),
        which is exactly what NoiseModel.sample shapes its noise with."""
        if "acf" in template:
            acf = _noise.symmetrise(np.asarray(template["acf"], dtype=np.float64))
            lag = acf.shape[0] // 2
            keep = min(lag, self.grid // 2 - 1)
            padded = np.zeros((self.grid, self.grid))
            idx = np.arange(-keep, keep + 1)  # negative indices: the wrapped (negative) lags
            padded[np.ix_(idx, idx)] = acf[lag - keep : lag + keep + 1, lag - keep : lag + keep + 1]
            power = np.fft.fft2(padded).real
        else:
            freq = np.fft.fftfreq(self.grid)
            k = np.hypot(freq[:, None], freq[None, :])
            power = np.interp(k, np.asarray(template["k"]), np.asarray(template["power"]))
        power = np.clip(power, 1e-6 * power.max(), None)  # a power spectrum is positive
        self.log_power.copy_(torch.as_tensor(np.log(power / power.max()), dtype=torch.float32))
        sigmas = np.atleast_1d(np.asarray(template.get("sigma", template["sigma_median"]), float))
        sigmas = sigmas[np.isfinite(sigmas) & (sigmas > 0)]
        if sigmas.size == 0:
            sigmas = np.array([float(template["sigma_median"])])
        logs = np.log(sigmas)
        centre = math.log(float(template["sigma_median"]))
        self.log_sigma_mean.fill_(centre)
        self.log_sigma_sq.fill_(centre**2 + float(np.var(logs)))
        self.sigma_seen.fill_(int(sigmas.size))

    # ------------------------------------------------------------------ depth
    @torch.no_grad()
    def _see(self, sigma: torch.Tensor, momentum: float = 0.002) -> None:
        logs = torch.log(sigma.detach().float().clamp(min=1e-20))
        mean, square = logs.mean(), (logs * logs).mean()
        if int(self.sigma_seen) == 0:
            self.log_sigma_mean.copy_(mean)
            self.log_sigma_sq.copy_(square)
        else:
            self.log_sigma_mean.lerp_(mean, momentum)
            self.log_sigma_sq.lerp_(square, momentum)
        self.sigma_seen += logs.numel()

    def default_sigma(self) -> float:
        """The typical sky sigma of the training targets (geometric running mean), stored units."""
        return float(torch.exp(self.log_sigma_mean))

    # ------------------------------------------------------------------ the layer
    def forward(self, s_log: torch.Tensor, sigma=None, white=None, frozen: bool = False):
        """The clean prediction s_log (B, 1, H, W; training log space) with noise, in log space.

        sigma: sky sigma per image, (B,) or a number, linear stored units; None = the training
        targets' typical one. white: the N(0, 1) draw to use (default: a new one, kept in
        last_white). frozen: the layer's parameters carry no gradient (the clean image still does)
        and the depth statistics are not updated.
        """
        linear = self.to_linear(s_log)
        if sigma is None:
            sigma = torch.exp(self.log_sigma_mean)
        sigma = torch.as_tensor(sigma, dtype=linear.dtype, device=linear.device)
        if sigma.ndim == 0:
            sigma = sigma.expand(linear.shape[0])
        elif self.training and not frozen and torch.is_grad_enabled():
            self._see(sigma)
        log_scale = self.log_scale.detach() if frozen else self.log_scale
        log_gain = self.log_gain.detach() if frozen else self.log_gain
        sky = (torch.exp(log_scale) * sigma).view(-1, 1, 1, 1) ** 2
        var = sky + torch.exp(log_gain) * linear.detach().clamp(min=0)
        if white is None:
            white = torch.randn_like(linear)
        self.last_white = white
        n = self.correlate(torch.sqrt(var) * white, self.kernel(frozen).to(linear.dtype))
        return self.to_log(linear + n)

    def correlate(self, x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        """x (B, 1, H, W) through the (size, size) kernel, wrapping at the image's edges.

        With wrap-around a convolution is a product of Fourier transforms, and that is how it is
        done: for a batch of 8 at 600 px and 47 px, with gradients, 28 ms on the Mac's GPU against
        609 ms for conv2d, and on a CPU conv2d would unfold size^2 numbers per pixel (3 GB per
        image). An image smaller than the kernel goes through conv2d."""
        r = self.size // 2
        height, width = x.shape[-2:]
        if min(height, width) < self.size:
            padded = F.pad(x, (r, r, r, r), mode="circular")
            return F.conv2d(padded, kernel.view(1, 1, self.size, self.size))
        k = F.pad(kernel, (0, width - self.size, 0, height - self.size))
        k = torch.roll(k, (-r, -r), (0, 1))  # the kernel's centre at the origin
        product = torch.fft.rfft2(x) * torch.conj(torch.fft.rfft2(k))  # conv2d is a correlation
        return torch.fft.irfft2(product, s=(height, width))

    @torch.no_grad()
    def stats(self) -> dict:
        """What the layer has learned, as scalars for the training log."""
        acf = self.autocorrelation(2)
        return {
            "head_scale": torch.exp(self.log_scale),
            "head_gain": torch.exp(self.log_gain),
            "head_lag1": acf[2, 3],
            "head_lag1_diag": acf[3, 3],
            "head_lag2": acf[2, 4],
        }
