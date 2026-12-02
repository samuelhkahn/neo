"""The blank-sky penalty ([BLANK_SKY], neo/blank.py) and [CHECKPOINT] init_from (neo/checkpoint.py)."""

import configparser

import numpy as np
import pytest
import torch

from neo import checkpoint, noise
from neo.blank import BlankSkyPenalty
from test_noise_separation import SIGMA, SIZE, sky_model
from test_screening_arms import batch, pix2pix_with
from test_screening_arms import random_vgg  # noqa: F401 - the fixture (VGG without the download)

SOURCES = ((60, 60), (120, 180), (190, 90))  # (y, x) of the real sources of scene()
FREE = (150, 60)  # a place on blank sky, 50 px from the nearest source


def blob(y, x, peak, width):
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    return peak * SIGMA * np.exp(-0.5 * ((yy - y) ** 2 + (xx - x) ** 2) / width**2)


def scene(*extra):
    """(clean image in log space, seg, noise model, sigma): three sources of 60 sigma on a sky
    gradient, each with a segmap disk of 6 px; `extra` are (y, x, peak in sigma, width px) blobs."""
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    linear = 2e-6 * (xx - SIZE / 2)
    seg = np.zeros((SIZE, SIZE))
    for i, (y, x) in enumerate(SOURCES):
        linear = linear + blob(y, x, 60, 2.0)
        seg[(yy - y) ** 2 + (xx - x) ** 2 < 6**2] = i + 1
    for y, x, peak, width in extra:
        linear = linear + blob(y, x, peak, width)
    model = sky_model(dilate=8, background=24.0)
    as_tensor = lambda a: torch.tensor(a, dtype=torch.float32)[None, None]  # noqa: E731
    return model.to_log(as_tensor(linear)), as_tensor(seg), model, torch.full((1,), SIGMA)


def test_a_correct_clean_image_costs_nothing():
    fake, seg, model, sigma = scene()
    penalty, charged = BlankSkyPenalty(2000.0)(fake, seg, model, sigma)
    assert penalty.item() == 0 and charged.item() == 0


def test_an_invented_source_is_charged_on_its_own_pixels_only_and_like_l1():
    fake, seg, model, sigma = scene((*FREE, 15, 1.5))
    fake.requires_grad_(True)
    penalty, charged = BlankSkyPenalty(2000.0)(fake, seg, model, sigma)
    assert penalty.item() > 0 and 5 <= charged.item() <= 60
    (grad,) = torch.autograd.grad(penalty, fake)
    hit = grad[0, 0] != 0
    assert int(hit.sum()) == int(charged.item())
    ys, xs = torch.nonzero(hit, as_tuple=True)
    assert ((ys - FREE[0]).abs().max() <= 5) and ((xs - FREE[1]).abs().max() <= 5)
    # each charged pixel is pushed down by 1 / N, the gradient nn.L1Loss gives a pixel that is too
    # bright: this is what lets `weight` be read against lambda_recon. No pixel is pushed up
    # (the local level carries no gradient, so a pedestal around the source does not pay)
    assert torch.allclose(grad[0, 0][hit], torch.full((int(hit.sum()),), 1.0 / fake.numel()))
    l1 = torch.nn.L1Loss()(fake, (fake - 1.0).detach())
    assert torch.allclose(torch.autograd.grad(l1, fake)[0][0, 0][hit], grad[0, 0][hit])
    assert (grad >= 0).all()


def test_the_same_source_beside_a_real_one_is_not_charged():
    y, x = SOURCES[0]
    fake, seg, model, sigma = scene((y, x + 8, 15, 1.5))
    penalty, charged = BlankSkyPenalty(2000.0)(fake, seg, model, sigma)
    assert penalty.item() == 0 and charged.item() == 0
    # without the margin the part of it outside the segmap is
    assert BlankSkyPenalty(2000.0, margin=0)(fake, seg, model, sigma)[0].item() > 0


def test_smooth_light_and_a_sky_offset_are_not_charged():
    halo, seg, model, sigma = scene((*FREE, 10, 40.0))
    assert BlankSkyPenalty(2000.0)(halo, seg, model, sigma)[0].item() == 0
    flat, seg, model, sigma = scene()
    offset = model.to_log(model.to_linear(flat) + 5 * SIGMA)
    assert BlankSkyPenalty(2000.0)(offset, seg, model, sigma)[0].item() == 0


def test_k_is_in_sky_sigmas_of_the_target():
    fake, seg, model, sigma = scene((*FREE, 2.0, 1.5))
    assert BlankSkyPenalty(2000.0, k=3)(fake, seg, model, sigma)[0].item() == 0
    assert BlankSkyPenalty(2000.0, k=1)(fake, seg, model, sigma)[0].item() > 0
    # a deeper target (half the sky sigma) halves the threshold
    assert BlankSkyPenalty(2000.0, k=3)(fake, seg, model, sigma / 2)[0].item() > 0


def test_the_section_turns_it_on_and_bad_values_are_refused():
    config = configparser.ConfigParser()
    assert not BlankSkyPenalty.enabled(config)
    config["BLANK_SKY"] = {"weight": "0"}
    assert not BlankSkyPenalty.enabled(config)
    config["BLANK_SKY"] = {"weight": "2000", "k": "2.5", "margin": "4", "radius": "7"}
    assert BlankSkyPenalty.enabled(config)
    penalty = BlankSkyPenalty.from_config(config)
    assert penalty.parameters() == {
        "blank_sky_weight": 2000.0, "blank_sky_k": 2.5, "blank_sky_margin": 4, "blank_sky_radius": 7,
    }
    config["BLANK_SKY"] = {"weight": "10000"}
    assert BlankSkyPenalty.from_config(config).parameters() == {
        "blank_sky_weight": 10000.0, "blank_sky_k": 3.0, "blank_sky_margin": 6, "blank_sky_radius": 10,
    }
    for bad in ({"weight": -1.0}, {"weight": 1.0, "k": -1.0}, {"weight": 1.0, "radius": 0}):
        with pytest.raises(ValueError, match="BLANK_SKY"):
            BlankSkyPenalty(**bad)


def test_the_generator_loss_gets_the_weighted_term_and_nothing_else_changes(random_vgg, tmp_path):  # noqa: F811
    from test_noise import write_cutouts

    template = noise.measure_template(write_cutouts(tmp_path / "hst", 2), 2)
    hr, lr, hsc_hr, seg = batch()
    p = pix2pix_with(random_vgg, noise=noise.NoiseModel(template, "cpu"), blank_sky=BlankSkyPenalty(2000.0))
    q = pix2pix_with(random_vgg, noise=noise.NoiseModel(template, "cpu"))
    torch.manual_seed(1)
    with_arm = p._gen_step(hr, lr, hsc_hr, seg)
    torch.manual_seed(1)
    without = q._gen_step(hr, lr, hsc_hr, seg)
    for a, b in zip(with_arm[1:5], without[1:5], strict=True):
        assert torch.equal(a, b)
    extras = with_arm[5]
    assert set(extras) - set(without[5]) == {"blank_loss", "blank_px"}
    assert torch.isfinite(extras["blank_loss"]) and extras["blank_loss"] >= 0
    expected = without[0] + p.lr * (2000.0 * extras["blank_loss"])
    assert with_arm[0].item() == pytest.approx(expected.item(), rel=1e-6)
    with_arm[0].backward()
    assert all(param.grad is not None for param in p.gen.parameters())
    # the Comet names exist for both new values (train.py would raise a KeyError otherwise)
    import train

    assert {"Blank Sky Penalty", "Blank Sky Pixels Charged (per image)"} <= set(train.extra_metrics(extras, ""))
    assert "Blank Sky Val Penalty" in train.extra_metrics(extras, "Val ")


def test_the_penalty_needs_the_noise_model(random_vgg):  # noqa: F811
    with pytest.raises(ValueError, match="NOISE"):
        pix2pix_with(random_vgg, blank_sky=BlankSkyPenalty(2000.0))


def test_a_run_starts_from_another_runs_checkpoint_only_until_it_has_its_own(tmp_path):
    other = tmp_path / "other" / "step_00150000.pt"
    other.parent.mkdir()
    checkpoint.save({"step": 150000}, other)
    own = tmp_path / "own"
    own.mkdir()
    # from scratch: no --resume, no init_from
    assert checkpoint.load_start(own, False) == (None, None, False)
    assert checkpoint.load_start(own, True) == (None, None, False)
    # an empty ckpt_dir: the other run's checkpoint, with or without --resume
    for resume in (True, False):
        path, state, from_other_run = checkpoint.load_start(own, resume, str(other))
        assert (path, state["step"], from_other_run) == (other, 150000, True)
    # after the first save of its own, --resume continues from that one
    checkpoint.save({"step": 151000}, own / checkpoint.LATEST)
    path, state, from_other_run = checkpoint.load_start(own, True, str(other))
    assert (path, state["step"], from_other_run) == (own / checkpoint.LATEST, 151000, False)
    with pytest.raises(FileNotFoundError, match="init_from"):
        checkpoint.load_start(tmp_path / "empty", True, str(tmp_path / "missing.pt"))
