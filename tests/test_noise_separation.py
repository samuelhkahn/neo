"""The noise-separation arms: the target's own sky as the fake's noise ([NOISE] source = sky,
neo/noise.py) and per-image normalisation ([MODEL] norm = instance, neo/models/norm.py)."""

import configparser

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter

from neo import noise
from neo.models.norm import norm_name
from neo.models.registry import check_generator, make_discriminator, make_generator

HR_FLOOR = -0.01
SIGMA = 0.002  # sky sigma of the synthetic targets, stored units
SIZE = 240


def model_config(norm=None, generator="neo_relu"):
    config = configparser.ConfigParser()
    config["MODEL"] = {"generator": generator}
    if norm is not None:
        config["MODEL"]["norm"] = norm
    return config


def white_template():
    """A template whose noise is white: only the holes that no copy of the field fills use it."""
    k = np.linspace(0, 0.75, 49)
    return {"k": k, "power": np.ones_like(k), "sigma_median": SIGMA}


def targets(n=3, seed=0):
    """(linear, seg): correlated sky of sigma SIGMA around a gradient, plus Gaussian sources."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    images, segs = [], []
    for i in range(n):
        sky = gaussian_filter(rng.normal(0, 1, (SIZE, SIZE)), 0.8, mode="wrap")
        image = sky / sky.std() * SIGMA + 2e-6 * (xx - SIZE / 2)  # a sky gradient of 0.24 sigma
        seg = np.zeros((SIZE, SIZE))
        for _ in range(5):
            cy, cx = rng.uniform(20, SIZE - 20, 2)
            r2 = (yy - cy) ** 2 + (xx - cx) ** 2
            image += 60 * SIGMA * np.exp(-0.5 * r2 / 2.0**2)
            seg[r2 < 6**2] = i + 1
        images.append(image)
        segs.append(seg)
    as_tensor = lambda a: torch.tensor(np.stack(a), dtype=torch.float32)[:, None]  # noqa: E731
    return as_tensor(images), as_tensor(segs)


def sky_model(**kwargs):
    return noise.NoiseModel(white_template(), "cpu", hr_floor=HR_FLOOR, source="sky", **kwargs)


def test_sky_field_leaves_out_the_sources_and_the_local_background():
    linear, seg = targets()
    model = sky_model(dilate=8, background=24.0)
    field, weight = model.sky_field(linear, seg)
    near = nn.functional.max_pool2d((seg > 0).float(), 17, stride=1, padding=8) > 0
    assert (field[near] == 0).all() and (weight[near] == 0).all()
    assert 0 <= weight.min() and weight.max() <= 1
    sky = weight == 1
    assert sky.float().mean() > 0.4
    assert field[sky].std() == pytest.approx(SIGMA, rel=0.05)
    # the gradient is in the background, not in the field: left and right halves have one mean
    left, right = field[..., : SIZE // 2][sky[..., : SIZE // 2]], field[..., SIZE // 2 :][sky[..., SIZE // 2 :]]
    assert abs(left.mean() - right.mean()) < 0.05 * SIGMA


def test_real_sky_noise_keeps_the_variance_and_is_never_the_targets_own_pixel():
    linear, seg = targets()
    model = sky_model(dilate=8, background=24.0)
    fallback = model.sample(linear.shape, SIGMA)
    built = model.real_sky(linear, seg, fallback)
    assert model.transplant_fraction > 0.97  # nearly all of it is real sky, not template
    far = nn.functional.max_pool2d((seg > 0).float(), 41, stride=1, padding=20) <= 0
    far = far & torch.rot90(far, 2, (2, 3))
    assert built[far].std() == pytest.approx(SIGMA, rel=0.05)
    assert built.std() == pytest.approx(SIGMA, rel=0.05)  # holes are filled, at the same variance
    field, _ = model.sky_field(linear, seg)
    own = np.corrcoef(built[far].numpy(), field[far].numpy())[0, 1]
    assert abs(own) < 0.02  # unpaired with the target's own noise at the same pixel
    # no source light: the brightest pixel of the noise is a noise peak, not 60 sigma
    assert built.abs().max() < 8 * SIGMA


def test_add_noise_with_the_sky_source_is_differentiable_and_independent_of_the_prediction():
    linear, seg = targets()
    model = sky_model(dilate=8, background=24.0)
    real_log = model.to_log(linear)
    # not exactly 0: the signed log scale has a zero subgradient at the one point x = 0
    clean_a = model.to_log(torch.full_like(linear, 0.5 * SIGMA)).requires_grad_(True)
    clean_b = model.to_log(torch.full_like(linear, 3 * SIGMA))
    torch.manual_seed(0)
    noisy_a = model.add_noise(clean_a, SIGMA, real_log, seg)
    torch.manual_seed(0)
    noisy_b = model.add_noise(clean_b, SIGMA, real_log, seg)
    (grad,) = torch.autograd.grad(noisy_a.sum(), clean_a)
    assert torch.isfinite(grad).all() and (grad > 0).float().mean() > 0.99
    # the noise added is the same whatever the generator predicted (the floor clip aside)
    added_a = model.to_linear(noisy_a.detach()) - model.to_linear(clean_a.detach())
    added_b = model.to_linear(noisy_b) - model.to_linear(clean_b)
    unclipped = model.to_linear(noisy_a.detach()) > HR_FLOOR * 0.999
    assert torch.allclose(added_a[unclipped], added_b[unclipped], atol=2e-5)
    # without a target (inference) the sky source falls back to template noise
    plain = model.add_noise(clean_b, SIGMA)
    assert (model.to_linear(plain) - model.to_linear(clean_b)).std() == pytest.approx(SIGMA, rel=0.1)


def test_noise_source_must_be_known():
    with pytest.raises(ValueError, match="source"):
        noise.NoiseModel(white_template(), "cpu", source="nope")


def test_norm_defaults_to_batch_and_refuses_unknown_names():
    assert norm_name(configparser.ConfigParser()) == "batch"
    assert norm_name(model_config("instance")) == "instance"
    with pytest.raises(ValueError, match="norm"):
        norm_name(model_config("layer"))


@pytest.mark.parametrize("make", [make_generator, make_discriminator])
def test_instance_norm_replaces_every_batch_norm_and_keeps_the_parameters(make):
    batch, instance = make(model_config("batch")), make(model_config("instance"))
    kinds = lambda net, kind: sum(isinstance(m, kind) for m in net.modules())  # noqa: E731
    assert kinds(batch, nn.BatchNorm2d) > 0 and kinds(batch, nn.InstanceNorm2d) == 0
    assert kinds(instance, nn.BatchNorm2d) == 0
    assert kinds(instance, nn.InstanceNorm2d) == kinds(batch, nn.BatchNorm2d)
    count = lambda net: sum(p.numel() for p in net.parameters())  # noqa: E731
    assert count(instance) == count(batch)
    assert not any("running" in key for key in instance.state_dict())
    with pytest.raises(RuntimeError):  # a strict load cannot put one layout's weights in the other
        batch.load_state_dict(instance.state_dict())


def test_with_instance_norm_an_output_does_not_depend_on_its_batch_or_on_the_mode():
    torch.manual_seed(0)
    lr = torch.randn(3, 1, 128, 128)
    gen = make_generator(model_config("instance"))
    for module in gen.modules():
        if isinstance(module, nn.Dropout2d):
            module.p = 0.0  # dropout is the one thing train and eval mode still differ by
    gen.train()
    with torch.no_grad():
        alone, together = gen(lr[:1]), gen(lr)[:1]
        gen.eval()
        evaluated = gen(lr[:1])
    assert torch.allclose(alone, together, atol=1e-5)
    assert torch.allclose(alone, evaluated, atol=1e-5)
    # the same input through batch norm does depend on its batch-mates in train mode
    batch = make_generator(model_config("batch")).train()
    for module in batch.modules():
        if isinstance(module, nn.Dropout2d):
            module.p = 0.0
    with torch.no_grad():
        assert not torch.allclose(batch(lr[:1]), batch(lr)[:1], atol=1e-5)


def test_instance_norm_discriminator_judges_each_image_on_its_own():
    torch.manual_seed(0)
    image, cond = torch.randn(4, 1, 96, 96), torch.randn(4, 1, 96, 96)
    disc = make_discriminator(model_config("instance")).train()
    with torch.no_grad():
        assert torch.allclose(disc(image[:1], cond[:1]), disc(image, cond)[:1], atol=1e-5)


def test_a_checkpoint_is_refused_by_a_config_with_another_norm():
    check_generator({"generator": "neo_relu"}, model_config())  # no record: batch norm
    check_generator({"generator": "neo_relu", "norm": "instance"}, model_config("instance"))
    with pytest.raises(ValueError, match="norm"):
        check_generator({"generator": "neo_relu", "norm": "instance"}, model_config())
    with pytest.raises(ValueError, match="norm"):
        check_generator({"generator": "neo_relu"}, model_config("instance"))
