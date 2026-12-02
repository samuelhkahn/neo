"""Pix2Pix conditional GAN for astronomical image super-resolution.

Implements a Pix2Pix model with a multi-component loss function designed for
astronomical imagery:
    - BCE adversarial loss (PatchGAN discriminator)
    - L1 reconstruction loss
    - VGG-19 perceptual loss
    - Segmentation-masked L1 loss (emphasizes source regions)
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import CenterCrop
from torchvision.transforms.functional import InterpolationMode as IMode

from neo.models.generator import Pix2PixGenerator
from neo.models.patchgan import PatchGAN
from neo.models.vgg19_loss import VGGLoss


class Pix2Pix:
    """Pix2Pix conditional GAN for HSC -> HST super-resolution.

    Trains a U-Net generator to produce HST-quality images from HSC inputs,
    using a PatchGAN discriminator and a composite loss function that
    balances adversarial, reconstruction, perceptual, and
    segmentation-weighted objectives.

    Args:
        in_channels: Number of input image channels.
        out_channels: Number of output image channels.
        device: Torch device ('cuda', 'mps' or 'cpu').
        vgg_loss_weights: Per-layer weights for VGG perceptual loss (5 values).
        learning_rate: Generator learning rate.
        disc_learning_rate: Discriminator learning rate.
        lambda_recon: Weight for L1 reconstruction loss.
        lambda_segmap: Weight for segmentation-masked L1 loss.
        lambda_vgg: Weight for VGG perceptual loss.
        lambda_adv: Weight for adversarial loss.
        display_step: Logging frequency (in training steps).
        pretrained_generator: Filename of pretrained generator checkpoint (or empty string).
        pretrained_discriminator: Filename of pretrained discriminator checkpoint (or empty string).
        generator: A drop-in replacement for the NEO U-Net (default: Pix2PixGenerator).
        consistency: neo.consistency.ConsistencyLoss ([CONSISTENCY] in the config), or None.
        noise: neo.noise.NoiseModel ([NOISE] in the config), or None. With it the generator
            predicts a clean image: the discriminator (and VGG, if noise.vgg_on == "noisy") see
            it with HST-like noise added, the L1 terms see it clean. With [NOISE] source = learned
            the noise is the generator's own layer (generator.noise_head): the adversarial term
            trains it, through an optimizer of its own (noise_opt, the generator's settings unless
            head_lr is given), so that a run can start from a checkpoint without the layer.
        head_lr: learning rate of the noise layer (default: learning_rate).
        recon_pool: k > 1 computes the whole-image L1 term on k x k block averages of both
            images ([RECON] pool; the segmap L1 stays at full resolution). 1 = the paper's L1.
        diagnostics: log, per step, the painted sky-noise fraction and the two halves of the
            discriminator loss ([LOGGING] diagnostics; nothing in the losses changes).
        discriminator: a drop-in replacement for PatchGAN(2) (neo.models.registry.make_discriminator).
    """

    def __init__(self, in_channels, out_channels, device,
                 vgg_loss_weights=(1.0, 1.0, 0.0, 0.0, 0.0),
                 learning_rate=0.0002, disc_learning_rate=0.0002,
                 lambda_recon=200, lambda_segmap=200, lambda_vgg=200,
                 lambda_adv=5, display_step=25,
                 pretrained_generator="", pretrained_discriminator="", generator=None,
                 consistency=None, noise=None, recon_pool=1, diagnostics=False,
                 discriminator=None, blank_sky=None, head_lr=None):

        super().__init__()

        if blank_sky is not None and noise is None:
            raise ValueError("[BLANK_SKY] needs [NOISE]: the penalty is on the clean prediction")
        self.device = device
        self.display_step = display_step
        self.consistency = consistency
        self.noise = noise
        self.blank_sky = blank_sky  # neo.blank.BlankSkyPenalty or None
        self.recon_pool = int(recon_pool)
        self.diagnostics = bool(diagnostics)
        self.last_disc = {}  # real / fake halves of the last discriminator loss (diagnostics)

        # Initialize generator (a drop-in replacement for the NEO U-Net may be passed in)
        if pretrained_generator:
            print(f"Loading Pretrained Generator: {pretrained_generator}")
            path = os.path.join(os.getcwd(), "models", pretrained_generator)
            self.gen = torch.load(path, weights_only=False)
        elif generator is not None:
            self.gen = generator
        else:
            self.gen = Pix2PixGenerator(in_channels, out_channels)

        # Initialize discriminator
        if pretrained_discriminator:
            print(f"Loading Pretrained Discriminator: {pretrained_discriminator}")
            path = os.path.join(os.getcwd(), "models", pretrained_discriminator)
            self.patch_gan = torch.load(path, weights_only=False)
        elif discriminator is not None:
            self.patch_gan = discriminator  # e.g. the PatchGAN with [MODEL] norm = instance
        else:
            self.patch_gan = PatchGAN(2)

        # Loss weights
        self.lr = learning_rate
        self.disc_lr = disc_learning_rate
        self.lambda_recon = lambda_recon
        self.lambda_vgg = lambda_vgg
        self.lambda_adv = lambda_adv
        self.lambda_segmap = lambda_segmap

        # Loss functions
        self.adversarial_criterion = nn.BCEWithLogitsLoss()
        self.recon_criterion_l1 = nn.L1Loss()
        self.vgg_criterion = VGGLoss(self.device, weights=vgg_loss_weights)

        # Optimizers. The noise layer of a [NOISE] source = learned generator has its own (the
        # same Adam): the generator's optimizer then holds exactly the parameters it holds in a
        # run without the layer, whose checkpoint it can therefore take over.
        self.head = getattr(self.gen, "noise_head", None)
        if noise is not None:
            noise.attach(self.gen)
        elif self.head is not None:
            raise ValueError("a generator with a noise layer needs [NOISE]")
        body = [p for name, p in self.gen.named_parameters() if not name.startswith("noise_head.")]
        self.gen_opt = torch.optim.Adam(body, lr=self.lr)
        self.noise_opt = None
        if self.head is not None:
            learned = [p for p in self.head.parameters() if p.requires_grad]
            if learned:
                rate = self.lr if head_lr is None else head_lr
                self.noise_opt = torch.optim.Adam(learned, lr=rate)
        self.disc_opt = torch.optim.Adam(self.patch_gan.parameters(), lr=self.disc_lr)

        self.hr_transforms = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(768, interpolation=IMode.BILINEAR),
            transforms.ToTensor(),
        ])

        # Move models to device
        self.gen.to(self.device)
        self.patch_gan.to(self.device)

    @staticmethod
    def l1_loss_with_mask(x_real, x_fake, seg_map_real):
        """L1 loss weighted by a binary segmentation mask."""
        return torch.sum(torch.abs(x_real - x_fake) * seg_map_real) / torch.sum(seg_map_real)

    @staticmethod
    def l2_loss_with_mask(x_real, x_fake, seg_map_real):
        """L2 loss weighted by a binary segmentation mask."""
        return torch.sum(((x_real - x_fake) * seg_map_real) ** 2.0) / torch.sum(seg_map_real)

    @staticmethod
    @torch.no_grad()
    def sky_noise_fraction(fake, real, seg, box=5, margin=3):
        """rms of the fake's small-scale sky structure over the target's, per batch: both images
        minus their box x box running mean, over pixels more than `margin` px from the segmap.
        About 0.9 when the generator paints HST-like noise, 0.2-0.3 in the smooth state."""
        sky = F.max_pool2d((seg > 0).to(fake.dtype), 2 * margin + 1, stride=1, padding=margin) <= 0
        pad = box // 2

        def high(x):
            return x - F.avg_pool2d(F.pad(x, (pad,) * 4, mode="reflect"), box, stride=1)

        hf, hr = high(fake)[sky], high(real)[sky]
        if hr.numel() == 0:
            return fake.new_tensor(float("nan"))
        return torch.sqrt(hf.pow(2).mean() / hr.pow(2).mean().clamp(min=1e-20))

    def _gen_step(self, real_images, conditioned_images, hsc_hr, seg_map_real):
        """Compute generator loss with all components.

        Returns (total, adversarial, L1, VGG, segmap L1, extras): extras is a dict of the optional
        terms' values, empty unless [CONSISTENCY] / [NOISE] are on (flux_loss, flux_ratio,
        noise_sigma).
        """
        output = self.gen(conditioned_images)  # the full 768 px output, for the forward model

        # Center crop to remove border artifacts
        fake_images = CenterCrop(600)(output)
        real_images = CenterCrop(600)(real_images)
        seg_map_real = CenterCrop(600)(seg_map_real)
        hsc_hr = CenterCrop(600)(hsc_hr)

        extras = {}
        # [NOISE]: the clean prediction gets its target's sky noise before the discriminator (and
        # VGG, by default) so that the generator need not synthesise noise; the L1 terms below
        # keep the clean image, whose optimum is then the clean conditional median
        disc_input = vgg_input = fake_images
        if self.noise is not None:
            sigma = self.noise.target_sigma(real_images, seg_map_real)
            noisy = self.noise.add_noise(fake_images, sigma, real_images, seg_map_real)
            disc_input = noisy
            if self.noise.vgg_on == "noisy":
                vgg_input = noisy
                if self.head is not None:
                    # the noise layer learns from the discriminator alone: VGG gets the same draw
                    # through the layer's detached parameters (neo/models/noise_head.py)
                    vgg_input = self.head(
                        fake_images, sigma, white=self.head.last_white, frozen=True
                    )
            extras["noise_sigma"] = sigma.median().detach()
            if self.head is not None:
                extras.update(self.head.stats())
            if self.diagnostics:
                # what the discriminator is shown: must sit near 1 (the fake has its target's noise)
                extras["noisy_sky_fraction"] = self.sky_noise_fraction(
                    noisy, real_images, seg_map_real
                )
                extras["noise_real_share"] = noisy.new_tensor(self.noise.transplant_fraction)

        # Adversarial loss
        disc_logits = self.patch_gan(disc_input, hsc_hr)
        adversarial_loss = self.adversarial_criterion(
            disc_logits.flatten(), torch.ones_like(disc_logits).flatten()
        )

        # Reconstruction losses
        if self.recon_pool > 1:
            # [RECON] pool: the whole-image L1 on block averages, so that small-scale sky noise in
            # the output costs less of it; sources keep the full-resolution segmap L1 below
            k = self.recon_pool
            recon_loss = self.recon_criterion_l1(
                F.avg_pool2d(fake_images, k), F.avg_pool2d(real_images, k)
            )
            extras["l1_full"] = self.recon_criterion_l1(fake_images, real_images).detach()
        else:
            recon_loss = self.recon_criterion_l1(fake_images, real_images)
        if self.diagnostics:
            extras["sky_noise_fraction"] = self.sky_noise_fraction(
                fake_images, real_images, seg_map_real
            )
        vgg_loss = self.vgg_criterion(vgg_input, real_images)
        segmap_loss = self.l1_loss_with_mask(fake_images, real_images, seg_map_real)

        # Weighted total loss
        total_loss = self.lr * (
            self.lambda_adv * adversarial_loss
            + self.lambda_recon * recon_loss
            + self.lambda_vgg * vgg_loss
            + self.lambda_segmap * segmap_loss
        )
        # [CONSISTENCY]: the (clean) output through the LSST forward model against the LR input,
        # weighted like the terms above (added separately so the default total is untouched)
        if self.consistency is not None:
            flux_loss, flux_ratio = self.consistency(output, conditioned_images, seg_map_real)
            total_loss = total_loss + self.lr * (self.consistency.weight * flux_loss)
            extras["flux_loss"] = flux_loss.detach()
            extras["flux_ratio"] = flux_ratio
        # [BLANK_SKY]: compact structure of the clean prediction where HST has no source
        # (neo/blank.py), weighted like the terms above and added separately, as [CONSISTENCY]
        if self.blank_sky is not None:
            blank_loss, charged = self.blank_sky(fake_images, seg_map_real, self.noise, sigma)
            total_loss = total_loss + self.lr * (self.blank_sky.weight * blank_loss)
            extras["blank_loss"] = blank_loss.detach()
            extras["blank_px"] = charged

        return total_loss, adversarial_loss, recon_loss, vgg_loss, segmap_loss, extras

    @torch.no_grad()
    def generate_fake_images(self, conditioned_images, identity_map=False):
        """Generate super-resolved images from low-resolution inputs."""
        return self.gen(conditioned_images)

    def _disc_step(self, real_images, conditioned_images, hsc_hr, seg_map_real=None):
        """Compute discriminator loss on real and fake images."""
        fake_images = self.gen(conditioned_images).detach()

        # Center crop to remove border artifacts
        fake_images = CenterCrop(600)(fake_images)
        real_images = CenterCrop(600)(real_images)
        hsc_hr = CenterCrop(600)(hsc_hr)

        # [NOISE]: the discriminator judges the clean prediction plus a fresh noise realisation
        # at the target's sky sigma, as in the generator step
        if self.noise is not None:
            seg = CenterCrop(600)(seg_map_real)
            sigma = self.noise.target_sigma(real_images, seg)
            with torch.no_grad():  # no parameter of the generator, its noise layer included
                fake_images = self.noise.add_noise(fake_images, sigma, real_images, seg)

        fake_logits = self.patch_gan(fake_images, hsc_hr)
        real_logits = self.patch_gan(real_images, hsc_hr)

        fake_loss = self.adversarial_criterion(
            fake_logits.flatten(), torch.zeros_like(fake_logits).flatten()
        )
        real_loss = self.adversarial_criterion(
            real_logits.flatten(), torch.ones_like(real_logits).flatten()
        )
        if self.diagnostics:
            self.last_disc = {
                "d_real": real_loss.detach(),
                "d_fake": fake_loss.detach(),
                "logit_real": real_logits.mean().detach(),
                "logit_fake": fake_logits.mean().detach(),
            }
        return real_loss + fake_loss, fake_logits, real_logits

    def training_step(self, real, condition, hsc_hr, seg_map_real, optimizer):
        """Execute one training step for the specified optimizer.

        Args:
            real: Ground truth HR images (HST).
            condition: Low-resolution input images (HSC).
            hsc_hr: Upsampled HSC images for discriminator conditioning.
            seg_map_real: Binary segmentation maps of detected sources.
            optimizer: Which model to train - "generator" or "discriminator".

        Returns:
            For generator: (total_loss, adv_loss, recon_loss, vgg_loss, seg_loss, extras)
            For discriminator: (disc_loss, fake_logits, real_logits)
        """
        if optimizer == "discriminator":
            loss, fake_logits, real_logits = self._disc_step(real, condition, hsc_hr, seg_map_real)
            self.disc_opt.zero_grad()
            loss.backward()
            self.disc_opt.step()
            return loss, fake_logits, real_logits
        elif optimizer == "generator":
            losses = self._gen_step(real, condition, hsc_hr, seg_map_real)
            self.gen_opt.zero_grad()
            if self.noise_opt is not None:
                self.noise_opt.zero_grad()
            losses[0].backward()
            self.gen_opt.step()
            if self.noise_opt is not None:
                self.noise_opt.step()
            return losses

    @torch.no_grad()
    def validation_step(self, real, condition, hsc_hr, seg_map_real, optimizer):
        """Evaluate losses without updating model weights.

        Same interface and return values as ``training_step``.
        """
        if optimizer == "discriminator":
            return self._disc_step(real, condition, hsc_hr, seg_map_real)
        elif optimizer == "generator":
            return self._gen_step(real, condition, hsc_hr, seg_map_real)
