"""The generator's learned noise layer ([NOISE] source = learned, neo/models/noise_head.py)."""

import configparser

import numpy as np
import pytest
import torch
from test_noise_separation import SIGMA, white_template
from test_screening_arms import (
    TinyGenerator,
    batch,
    random_vgg,  # noqa: F401 - the fixture (VGG without the download)
)

from neo import noise
from neo.models.noise_head import NoiseHead
from neo.models.registry import has_noise_head, make_generator
from neo.pix2pix import Pix2Pix

HR_FLOOR = -0.01
VGG_WEIGHTS = [0.0, 1.0, 0.0, 0.0, 0.0]


def correlated_template(width=0.9):
    """A template whose noise is correlated: power falling with frequency (Gaussian, `width` px)."""
    k = np.linspace(0, 0.75, 49)
    return {
        "k": k,
        "power": np.exp(-((2 * np.pi * k * width) ** 2)),
        "sigma_median": SIGMA,
        "sigma": SIGMA * np.array([0.8, 1.0, 1.25]),
    }


def learned_config(**noise_options):
    config = configparser.ConfigParser()
    config["MODEL"] = {"generator": "neo_relu", "norm": "instance"}
    config["DATASET"] = {"hr_floor": str(HR_FLOOR), "lr_floor": "-0.2"}
    config["NOISE"] = {"add_noise": "true", "source": "learned", **noise_options}
    return config


def flat(head, value, n=2, size=96):
    """A clean image of constant flux `value` (linear units), in the layer's log space."""
    return head.to_log(torch.full((n, 1, size, size), float(value)))


def added(head, clean_log, out_log):
    return head.to_linear(out_log) - head.to_linear(clean_log)


def test_a_new_layer_makes_white_noise_at_the_asked_level_per_image():
    torch.manual_seed(0)
    head = NoiseHead(grid=16, hr_floor=HR_FLOOR, gain=1e-12)
    clean = flat(head, 5 * SIGMA, n=3)
    sigma = SIGMA * torch.tensor([0.5, 1.0, 2.0])
    n = added(head, clean, head(clean, sigma))
    for i in range(3):
        assert n[i].std().item() == pytest.approx(sigma[i].item(), rel=0.05)
    acf = head.autocorrelation(2)
    assert acf[2, 2].item() == pytest.approx(1.0) and abs(acf[2, 3].item()) < 1e-5
    k = head.kernel()
    assert k.shape == (15, 15) and (k * k).sum().item() == pytest.approx(1.0, rel=1e-5)
    assert k[7, 7].item() == pytest.approx(1.0, abs=1e-4)  # a delta: nothing is correlated yet


def test_a_layer_started_from_a_template_makes_the_templates_noise():
    template = correlated_template()
    head = NoiseHead(grid=32, hr_floor=HR_FLOOR)
    head.init_from_template(template)
    h = torch.as_tensor(noise.shaping_kernel(template), dtype=torch.float32)[None, None]
    pad = torch.nn.functional.pad(h, (3, 3, 3, 3))
    want = torch.nn.functional.conv2d(pad, h)[0, 0]
    want = want / want[3, 3]
    got = head.autocorrelation(3)
    assert want[3, 4].item() > 0.3  # the template is correlated at all
    assert torch.allclose(got, want, atol=0.01)
    # the depth statistics start from the template's files
    assert head.default_sigma() == pytest.approx(SIGMA, rel=1e-5)
    assert int(head.sigma_seen) == 3
    # and the noise it makes has that correlation
    torch.manual_seed(0)
    clean = flat(head, 5 * SIGMA, n=2, size=128)
    n = added(head, clean, head(clean, SIGMA))
    lag1 = (n[..., 1:] * n[..., :-1]).mean() / (n * n).mean()
    assert lag1.item() == pytest.approx(want[3, 4].item(), abs=0.02)
    assert n.std().item() == pytest.approx(SIGMA, rel=0.05)


def test_a_layer_started_from_a_2d_autocorrelation_has_it():
    """A template with "acf": axis and diagonal lags are kept apart (an azimuthal average would
    blur a square-shaped autocorrelation), the two diagonals are averaged."""
    lag = 15
    yy, xx = np.mgrid[-lag : lag + 1, -lag : lag + 1]
    # separable, wider along x than y, with a sheared term the square's symmetries average away
    acf = np.exp(-np.abs(xx) / 1.6 - np.abs(yy) / 1.2) * (1 + 0.1 * np.sign(xx * yy))
    template = {**correlated_template(), "acf": acf}
    head = NoiseHead(grid=32, hr_floor=HR_FLOOR)
    head.init_from_template(template)
    got = head.autocorrelation(3).numpy()
    want = noise.symmetrise(acf)[lag - 3 : lag + 4, lag - 3 : lag + 4]
    assert np.allclose(got, want, atol=0.02)
    assert got[3, 4] == pytest.approx(0.5 * (acf[lag, lag + 1] + acf[lag + 1, lag]), abs=0.02)
    assert abs(got[3, 4] - got[4, 4]) > 0.15  # axis against diagonal: not a function of radius


def test_the_kernel_keeps_the_squares_symmetries_whatever_the_parameters():
    torch.manual_seed(1)
    head = NoiseHead(grid=16, hr_floor=HR_FLOOR)
    with torch.no_grad():
        head.log_power.copy_(torch.randn(16, 16))
    k = head.kernel()
    assert (k * k).sum().item() == pytest.approx(1.0, rel=1e-5)
    for other in (k.T, k.flip(0), k.flip(1), k.flip(0, 1)):
        assert torch.allclose(k, other, atol=1e-6)
    # a constant added to the log power changes nothing: only the spectrum's shape is a parameter
    with torch.no_grad():
        head.log_power.add_(3.0)
    assert torch.allclose(head.kernel(), k, atol=1e-5)


def test_the_noise_averages_to_the_clean_image_and_sources_get_photon_noise():
    torch.manual_seed(2)
    gain = 2e-4
    head = NoiseHead(grid=16, hr_floor=HR_FLOOR, gain=gain)
    head.init_from_template(correlated_template())
    flux = 50 * SIGMA
    clean = flat(head, flux, n=4, size=128)
    n = added(head, clean, head(clean, SIGMA))
    assert abs(n.mean().item()) < 0.02 * n.std().item()  # zero mean: the clean image is the mean
    assert n.var().item() == pytest.approx(SIGMA**2 + gain * flux, rel=0.06)
    sky = flat(head, 0.0, n=4, size=128)
    assert added(head, sky, head(sky, SIGMA)).var().item() == pytest.approx(SIGMA**2, rel=0.06)
    # the clean image carries the gradient of the sum, never that of the noise level
    clean.requires_grad_(True)
    out = head(clean, SIGMA)
    (grad,) = torch.autograd.grad(out.sum(), clean)
    assert torch.isfinite(grad).all() and (grad > 0).float().mean().item() > 0.99
    # the dataset's clip: nothing below the floor
    deep = flat(head, HR_FLOOR * 0.5, n=1)
    assert head.to_linear(head(deep, 50 * SIGMA)).min().item() >= HR_FLOOR * 1.0001


def test_a_frozen_pass_repeats_the_draw_without_a_gradient_to_the_layer():
    torch.manual_seed(3)
    head = NoiseHead(grid=16, hr_floor=HR_FLOOR)
    head.init_from_template(correlated_template())
    clean = flat(head, 10 * SIGMA).requires_grad_(True)
    sigma = torch.full((2,), SIGMA)
    live = head(clean, sigma)
    frozen = head(clean, sigma, white=head.last_white, frozen=True)
    assert torch.allclose(live, frozen, atol=1e-6)
    parameters = [head.log_power, head.log_scale, head.log_gain]
    to_layer = torch.autograd.grad(frozen.sum(), parameters, allow_unused=True, retain_graph=True)
    assert all(g is None for g in to_layer)
    (to_clean,) = torch.autograd.grad(frozen.sum(), clean, retain_graph=True)
    assert to_clean.abs().sum().item() > 0
    live_grads = torch.autograd.grad((live * head.last_white).sum(), parameters, allow_unused=True)
    assert all(g is not None and torch.isfinite(g).all() for g in live_grads)
    assert live_grads[1].abs().item() > 0  # the level


def test_the_depth_statistics_follow_the_training_targets_only():
    head = NoiseHead(grid=16, hr_floor=HR_FLOOR)
    clean = flat(head, 0.0)
    assert int(head.sigma_seen) == 0
    head.train()
    head(clean, torch.tensor([SIGMA, SIGMA]))
    assert head.default_sigma() == pytest.approx(SIGMA, rel=1e-5)  # the first batch sets them
    for _ in range(200):
        head._see(torch.tensor([2 * SIGMA, 2 * SIGMA]), momentum=0.05)
    assert head.default_sigma() == pytest.approx(2 * SIGMA, rel=0.01)
    before = (head.default_sigma(), int(head.sigma_seen))
    with torch.no_grad():  # validation, pictures, the discriminator's pass
        head(clean, torch.tensor([9 * SIGMA, 9 * SIGMA]))
    head(clean, torch.tensor([9 * SIGMA, 9 * SIGMA]), frozen=True)  # VGG's pass
    head(clean, 9 * SIGMA)  # a level the caller chose
    head.eval()
    head(clean, torch.tensor([9 * SIGMA, 9 * SIGMA]))
    assert (head.default_sigma(), int(head.sigma_seen)) == before
    # no sigma given: the typical depth of the training targets
    torch.manual_seed(4)
    n = added(head, clean, head(clean))
    assert n.std().item() == pytest.approx(2 * SIGMA, rel=0.06)
    assert {"log_sigma_mean", "log_sigma_sq", "sigma_seen"} <= set(head.state_dict())
    assert "basis" not in head.state_dict()  # rebuilt from the grid, not stored


def test_the_spectrum_can_be_trained_through_the_noise_it_makes():
    """Adam on the layer's parameters, with a loss that only sees the noise: the lag-1 correlation
    of white noise is brought to 0.5 (what a discriminator asks for, without a discriminator)."""
    torch.manual_seed(5)
    head = NoiseHead(grid=16, hr_floor=HR_FLOOR)
    clean = flat(head, 0.0, n=4, size=64)
    opt = torch.optim.Adam([head.log_power], lr=0.05)
    for _ in range(300):
        n = added(head, clean, head(clean, SIGMA))
        along_x = (n[..., 1:] * n[..., :-1]).mean()
        along_y = (n[..., 1:, :] * n[..., :-1, :]).mean()
        lag1 = 0.5 * (along_x + along_y) / (n * n).mean()
        loss = (lag1 - 0.5) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert head.autocorrelation(1)[1, 2].item() == pytest.approx(0.5, abs=0.05)


def test_the_fourier_product_is_the_convolution():
    torch.manual_seed(7)
    head = NoiseHead(grid=16, hr_floor=HR_FLOOR)
    head.init_from_template(correlated_template())
    x = torch.randn(2, 1, 40, 56)
    kernel = head.kernel()
    padded = torch.nn.functional.pad(x, (7, 7, 7, 7), mode="circular")
    want = torch.nn.functional.conv2d(padded, kernel.view(1, 1, 15, 15))
    assert torch.allclose(head.correlate(x, kernel), want, atol=1e-5)
    odd = torch.randn(1, 1, 33, 41)  # odd sides too
    padded = torch.nn.functional.pad(odd, (7, 7, 7, 7), mode="circular")
    want = torch.nn.functional.conv2d(padded, kernel.view(1, 1, 15, 15))
    assert torch.allclose(head.correlate(odd, kernel), want, atol=1e-5)
    # the kernel's gradient comes through the transforms
    live = head.kernel()
    (grad,) = torch.autograd.grad(head.correlate(x, live).square().sum(), head.log_power)
    assert torch.isfinite(grad).all() and grad.abs().sum().item() > 0


def test_bad_settings_are_refused():
    with pytest.raises(ValueError, match="head_grid"):
        NoiseHead(grid=15)
    with pytest.raises(ValueError, match="head_gain"):
        NoiseHead(gain=0.0)


def test_only_a_learned_run_gets_the_layer_and_its_forward_pass_stays_clean():
    config = learned_config(head_grid="16", head_gain="3e-5")
    assert has_noise_head(config)
    gen = make_generator(config)
    head = gen.noise_head
    assert isinstance(head, NoiseHead) and head.grid == 16 and head.hr_floor == HR_FLOOR
    assert torch.exp(head.log_gain).item() == pytest.approx(3e-5, rel=1e-5)
    keys = {"noise_head.log_power", "noise_head.log_scale", "noise_head.log_gain"}
    assert keys <= set(gen.state_dict())
    sky = learned_config()
    sky["NOISE"]["source"] = "sky"
    off = learned_config()
    off["NOISE"]["add_noise"] = "false"
    for other in (sky, off, configparser.ConfigParser()):
        assert not has_noise_head(other)
        plain = make_generator(other) if other.has_section("MODEL") else None
        assert plain is None or not hasattr(plain, "noise_head")
    # a strict load tells the two layouts apart, in both directions
    plain = make_generator(sky)
    with pytest.raises(RuntimeError):
        gen.load_state_dict(plain.state_dict())
    with pytest.raises(RuntimeError):
        plain.load_state_dict(gen.state_dict())
    options = {"head_grid": "16", "head_learn_gain": "false", "head_learn_scale": "false"}
    frozen = make_generator(learned_config(**options)).noise_head
    assert not frozen.log_gain.requires_grad and not frozen.log_scale.requires_grad
    assert frozen.log_power.requires_grad


def test_the_noise_model_hands_its_noise_to_the_layer_and_refuses_a_mix_up():
    template = white_template()
    learned = noise.NoiseModel(template, "cpu", hr_floor=HR_FLOOR, source="learned")
    gen = TinyGenerator()
    with pytest.raises(RuntimeError, match="attach"):
        learned.add_noise(torch.zeros(1, 1, 32, 32), SIGMA)
    with pytest.raises(ValueError, match="noise layer"):
        learned.attach(gen)  # a learned run whose generator has no layer
    gen.noise_head = NoiseHead(grid=16, hr_floor=HR_FLOOR)
    with pytest.raises(ValueError, match="noise layer"):
        noise.NoiseModel(template, "cpu", hr_floor=HR_FLOOR, source="sky").attach(gen)
    learned.attach(gen)
    clean = flat(gen.noise_head, 3 * SIGMA)
    torch.manual_seed(6)
    through_model = learned.add_noise(clean, SIGMA, real_log=clean, seg=torch.zeros_like(clean))
    torch.manual_seed(6)
    assert torch.equal(through_model, gen.noise_head(clean, SIGMA))
    assert learned.transplant_fraction == 0.0
    other = noise.NoiseModel(template, "cpu", hr_floor=HR_FLOOR, source="sky")
    other.attach(TinyGenerator())  # nothing to attach, nothing wrong
    assert other.head is None


def head_trainer(random_vgg, **head_options):  # noqa: F811
    torch.manual_seed(0)
    gen = TinyGenerator()
    gen.noise_head = NoiseHead(grid=16, **head_options)
    gen.noise_head.init_from_template(correlated_template())
    model = noise.NoiseModel(correlated_template(), "cpu", source="learned")
    return Pix2Pix(1, 1, "cpu", vgg_loss_weights=VGG_WEIGHTS, generator=gen, noise=model)


def test_only_the_adversarial_term_trains_the_layer(random_vgg):  # noqa: F811
    p = head_trainer(random_vgg)
    head = p.head
    assert head is p.gen.noise_head and p.noise.head is head
    in_gen_opt = {id(q) for group in p.gen_opt.param_groups for q in group["params"]}
    in_noise_opt = {id(q) for group in p.noise_opt.param_groups for q in group["params"]}
    assert in_noise_opt == {id(q) for q in head.parameters()} and not in_gen_opt & in_noise_opt
    assert len(in_gen_opt) == len(list(TinyGenerator().parameters()))  # as without the layer
    hr, lr, hsc_hr, seg = batch()
    torch.manual_seed(1)
    total, adversarial, recon, vgg, segmap, extras = p._gen_step(hr, lr, hsc_hr, seg)
    assert {"head_scale", "head_gain", "head_lag1", "head_lag1_diag", "head_lag2"} <= set(extras)
    parameters = [head.log_power, head.log_scale, head.log_gain]
    for term in (recon, vgg, segmap):
        grads = torch.autograd.grad(term, parameters, allow_unused=True, retain_graph=True)
        assert all(g is None or g.abs().sum().item() == 0 for g in grads)
    grads = torch.autograd.grad(adversarial, parameters, retain_graph=True)
    assert all(torch.isfinite(g).all() for g in grads) and grads[1].abs().item() > 0
    # VGG does reach the generator through the noisy image
    body = [q for name, q in p.gen.named_parameters() if not name.startswith("noise_head.")]
    assert any(g is not None and g.abs().sum().item() > 0
               for g in torch.autograd.grad(vgg, body, allow_unused=True, retain_graph=True))
    # the Comet names exist (train.py would raise a KeyError otherwise)
    import train

    names = set(train.extra_metrics(extras, ""))
    assert {"Noise Layer Scale (on the target's sky sigma)", "Noise Layer Photon Gain",
            "Noise Layer Lag-1 Correlation"} <= names
    assert set(train.HEAD_COLUMNS) <= set(extras)


def test_a_generator_step_moves_the_layer_and_a_discriminator_step_does_not(random_vgg):  # noqa: F811
    p = head_trainer(random_vgg)
    head = p.head
    hr, lr, hsc_hr, seg = batch()
    before = {name: q.detach().clone() for name, q in head.named_parameters()}
    torch.manual_seed(1)
    p.training_step(hr, lr, hsc_hr, seg, "discriminator")
    assert all(q.grad is None for q in head.parameters())  # nothing reached it
    assert all(torch.equal(q, before[name]) for name, q in head.named_parameters())
    torch.manual_seed(2)
    p.training_step(hr, lr, hsc_hr, seg, "generator")
    assert all(not torch.equal(q, before[name]) for name, q in head.named_parameters())
    # the depth statistics saw the generator step's targets once
    assert int(head.sigma_seen) == 3 + 2


def test_a_run_with_the_layer_starts_from_a_checkpoint_without_it(random_vgg, tmp_path):  # noqa: F811
    import train

    torch.manual_seed(0)
    sky = noise.NoiseModel(correlated_template(), "cpu", source="sky")
    old = Pix2Pix(1, 1, "cpu", vgg_loss_weights=VGG_WEIGHTS, generator=TinyGenerator(), noise=sky)
    old.generator_name = "tiny"
    hr, lr, hsc_hr, seg = batch()
    old.training_step(hr, lr, hsc_hr, seg, "generator")  # the optimizer has a state to hand over
    train.save_checkpoint(tmp_path / "old.pt", old, 7, "old")
    state = torch.load(tmp_path / "old.pt", weights_only=True)
    assert "noise_opt" not in state

    new = head_trainer(random_vgg)
    new.generator_name = "tiny"
    start = {name: q.detach().clone() for name, q in new.head.named_parameters()}
    with pytest.raises(RuntimeError):  # resuming its own run from a file without the layer
        train.load_checkpoint(state, new)
    assert train.load_checkpoint(state, new, from_other_run=True) == 7
    for name, q in old.gen.named_parameters():
        assert torch.equal(q, dict(new.gen.named_parameters())[name])
    assert all(torch.equal(q, start[name]) for name, q in new.head.named_parameters())
    assert new.gen_opt.state_dict()["state"]  # the generator's optimizer state came with it

    torch.manual_seed(3)
    new.training_step(hr, lr, hsc_hr, seg, "generator")
    train.save_checkpoint(tmp_path / "new.pt", new, 8, "new")
    state = torch.load(tmp_path / "new.pt", weights_only=True)
    assert "noise_opt" in state and any(k.startswith("noise_head.") for k in state["gen"])
    again = head_trainer(random_vgg)
    assert train.load_checkpoint(state, again) == 8
    for name, q in new.gen.named_parameters():
        assert torch.equal(q, dict(again.gen.named_parameters())[name])
    assert again.head.default_sigma() == pytest.approx(new.head.default_sigma())
    states = [p.noise_opt.state_dict()["state"] for p in (again, new)]
    assert states[0].keys() == states[1].keys() and len(states[0]) == 3
    # a run without the layer refuses a checkpoint that has one
    with pytest.raises(RuntimeError):
        train.load_checkpoint(state, old, from_other_run=True)


def test_a_generator_with_the_layer_needs_the_noise_section(random_vgg):  # noqa: F811
    gen = TinyGenerator()
    gen.noise_head = NoiseHead(grid=16)
    with pytest.raises(ValueError, match="NOISE"):
        Pix2Pix(1, 1, "cpu", generator=gen)
