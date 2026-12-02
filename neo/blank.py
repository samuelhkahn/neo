"""Blank-sky penalty for the noise-separation runs ([BLANK_SKY] section; needs [NOISE]).

With noise separation the generator predicts a clean image, so where HST has no source its output
should be smooth sky. A pixel that stands well above its own surroundings there is compact
structure the generator drew and HST does not have: an invented source. The whole-image L1 charges
such a pixel like any other error, and the adversarial term pays for it, because HST shows more
sources per image than the LSST input can place (the sweep of the two noise-separation runs: 1
false 5-sigma source per image at 25k steps, 4-7 at 75k, about 70% of them on HST-blank sky,
while the share of HST sources recovered did not move). This term charges it again:

    local     = (2 radius + 1)^2 box mean of the clean prediction, linear units, no gradient
    threshold = log space value of (local + k * the target's sky sigma)
    blank     = 1 on pixels more than `margin` px from the target's segmentation map, else 0
    penalty   = mean over the crop of  max(0, fake - threshold) * blank

fake is the clean prediction in training log space. The mean runs over every pixel of the crop, as
in nn.L1Loss, so `weight` compares with lambda_recon directly: on a charged pixel the push down is
(1 + weight / lambda_recon) times L1's. Everything else is untouched, by construction:
  - where HST has a source (its segmap grown by `margin`) the term and its gradient are zero, so
    the fluxes and shapes of real sources are trained exactly as before;
  - the threshold follows the prediction's own level, so smooth light (halos, gradients, a sky
    offset) is never charged, only structure narrower than the box;
  - the box mean carries no gradient, so the only way to lower the term is to lower the charged
    pixels (with a gradient it could also be lowered by raising a pedestal around them);
  - for a correct clean image the term is exactly zero: outside the segmap HST has no pixel above
    the 3-sigma detection threshold, and the clean sky's own structure is 0.05 sigma.
Measured on the two runs' Comet validation pictures (figure rasters), the term is 14 times larger
after Arm A began to invent sources than before (0.8e-6 at 10-30k steps, 10.7e-6 at 120-138k),
with 45-67% of it on sources that have no HST counterpart; a plain brightness threshold on the
same pixels did not move, because diffuse light dominates it.

What it does not reach: false sources within `margin` px of a real one (a companion drawn beside
it, a real source in the wrong place). Those are 1-2 per image at every training step scored.
"""

import torch
import torch.nn.functional as F


class BlankSkyPenalty:
    """Charge compact structure of the clean prediction on HST-blank sky (module docstring).

    Args:
        weight: multiplies the penalty in the generator loss, on the scale of lambda_recon.
        k: threshold above the local level, in sky sigmas of the target.
        margin: px around the target's segmap that count as source (not charged).
        radius: the local level is the box mean over (2 radius + 1)^2 px.
    """

    def __init__(self, weight: float, k: float = 3.0, margin: int = 6, radius: int = 10):
        if weight < 0 or k < 0 or margin < 0 or radius < 1:
            raise ValueError(
                f"[BLANK_SKY] needs weight >= 0, k >= 0, margin >= 0 and radius >= 1, "
                f"not {weight}, {k}, {margin}, {radius}"
            )
        self.weight = float(weight)
        self.k = float(k)
        self.margin = int(margin)
        self.radius = int(radius)

    @staticmethod
    def enabled(config) -> bool:
        """[BLANK_SKY] present with weight > 0."""
        if not config.has_section("BLANK_SKY"):
            return False
        return config.getfloat("BLANK_SKY", "weight", fallback=0.0) > 0

    @classmethod
    def from_config(cls, config):
        section = config["BLANK_SKY"]
        return cls(
            section.getfloat("weight"),
            k=section.getfloat("k", fallback=3.0),
            margin=section.getint("margin", fallback=6),
            radius=section.getint("radius", fallback=10),
        )

    def parameters(self) -> dict:
        """For the experiment log."""
        return {
            "blank_sky_weight": self.weight,
            "blank_sky_k": self.k,
            "blank_sky_margin": self.margin,
            "blank_sky_radius": self.radius,
        }

    @torch.no_grad()
    def blank(self, seg: torch.Tensor) -> torch.Tensor:
        """1.0 on pixels more than `margin` px from the segmap, (B, 1, H, W) in seg's float type."""
        src = (seg > 0).to(torch.float32)
        m = self.margin
        if m:
            src = F.max_pool2d(src, 2 * m + 1, stride=1, padding=m)
        return 1.0 - src

    @torch.no_grad()
    def threshold(self, fake_log: torch.Tensor, noise, sigma: torch.Tensor) -> torch.Tensor:
        """Log-space value of (the prediction's local level + k sigma), (B, 1, H, W); no gradient.

        noise is the run's NoiseModel (its to_linear / to_log are the run's scale, floors
        included); sigma (B,) is the targets' sky sigma in linear units (NoiseModel.target_sigma).
        """
        r = self.radius
        linear = noise.to_linear(fake_log)
        local = F.avg_pool2d(F.pad(linear, (r, r, r, r), mode="reflect"), 2 * r + 1, stride=1)
        return noise.to_log(local + self.k * sigma.to(linear.dtype).view(-1, 1, 1, 1))

    def __call__(self, fake_log, seg, noise, sigma):
        """(penalty, charged pixels per image): the penalty carries the gradient, the count is a
        diagnostic (0 once nothing on blank sky stands k sigma above its surroundings)."""
        excess = F.relu(fake_log - self.threshold(fake_log, noise, sigma)) * self.blank(seg).to(fake_log.dtype)
        charged = (excess.detach() > 0).sum(dim=(1, 2, 3)).to(fake_log.dtype).mean()
        return excess.mean(), charged
