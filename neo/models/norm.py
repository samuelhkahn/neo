"""[MODEL] norm: whose statistics the networks' normalisation layers use.

batch (default)
    nn.BatchNorm2d, as the paper's code: in training each layer normalises with the mean and
    variance of the current batch, so an image's output depends on the other images of its batch
    (generator), and the discriminator, which sees the real and the fake batch in separate passes,
    can tell them apart by the two sets of batch statistics instead of by any one image.
instance
    nn.InstanceNorm2d with the same learned scale and offset per channel: every image is
    normalised with its own statistics, in training and at inference alike. There are no running
    statistics, so train and eval mode differ only by dropout, and the batch size cannot change
    an output. This is what the paper's batch-norm layers already compute when the generator is
    run in train mode on one image (sweep.py and mosaic.py), and what pix2pix itself trains with
    (batch size 1). Applied to the generator and the discriminator.

A checkpoint records its norm; the two layouts also differ in their state_dict keys (no running
statistics with instance), so a strict load cannot mix them up.
"""

import torch.nn as nn

NORMS = ("batch", "instance")


def norm_name(config) -> str:
    name = config.get("MODEL", "norm", fallback="batch")
    if name not in NORMS:
        raise ValueError(f"[MODEL] norm must be one of {NORMS}, not {name!r}")
    return name


def per_image_(module: nn.Module) -> nn.Module:
    """Replace every BatchNorm2d below `module` by InstanceNorm2d(affine=True), in place."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.InstanceNorm2d(child.num_features, eps=child.eps, affine=True))
        else:
            per_image_(child)
    return module


def apply_norm(module: nn.Module, config) -> nn.Module:
    """The network with the config's [MODEL] norm (the networks are built with batch norm)."""
    return per_image_(module) if norm_name(config) == "instance" else module
