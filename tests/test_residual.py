"""The residual diffusion model (neo/residual.py) and its training script's helpers."""

import pytest
import torch

from neo import residual

SMALL = {"base_channels": 16, "channel_mults": "1,2", "blocks_per_level": 1}


def small_model(**stats):
    torch.manual_seed(0)
    model = residual.build(SMALL)
    model.set_stats(
        res_std=0.1,
        clean_mean=-0.6,
        clean_std=0.2,
        cond_mean=-0.5,
        cond_std=0.3,
        depth_mean=-6.2,
        depth_std=0.25,
        hr_max=0.4,
        **stats,
    )
    return model


def test_build_reads_the_section_and_refuses_a_stride_that_does_not_divide_the_window():
    model = residual.build({})
    assert model.unet.factor == 8 and residual.HR_SIZE % model.unet.factor == 0
    assert model.unet.conv_in.in_channels == 3  # noisy residual, clean image, LSST image
    assert 4 < residual.n_parameters(model) < 7
    with pytest.raises(ValueError, match="stride"):
        residual.build({"channel_mults": "1,1,2,3,4"})  # stride 16 does not divide 600


def test_normalisation_round_trips_and_the_conditioning_has_two_channels():
    model = small_model()
    r = torch.randn(2, 1, 16, 16) * 0.1
    assert torch.allclose(model.denormalize(model.normalize(r)), r, atol=1e-6)
    assert model.normalize(r).std().item() == pytest.approx(0.5, rel=0.2)  # sigma_data
    cond = model.conditioning(torch.full((2, 1, 16, 16), -0.6), torch.full((2, 1, 16, 16), -0.2))
    assert cond.shape == (2, 2, 16, 16)
    assert cond[:, 0].abs().max().item() < 1e-6 and cond[:, 1].mean().item() == pytest.approx(0.5)


def test_depth_label_is_standardised_and_defaults_to_the_training_mean():
    model = small_model()
    assert torch.equal(model.depth_label(None, 3, "cpu"), torch.zeros(3))
    sigma = torch.exp(torch.tensor([-6.2, -6.2 + 0.25]))
    assert torch.allclose(model.depth_label(sigma, 2, "cpu"), torch.tensor([0.0, 1.0]), atol=1e-4)
    assert model.depth_label(0.002, 4, "cpu").shape == (4,)


def test_a_new_model_ignores_depth_and_learns_to_use_it():
    model = small_model()
    x, cond, sigma = torch.randn(2, 1, 16, 16), torch.randn(2, 2, 16, 16), torch.tensor([1.0, 0.3])
    shallow, deep = torch.full((2,), 2.0), torch.full((2,), -2.0)
    assert torch.equal(model(x, sigma, cond, shallow), model(x, sigma, cond, deep))
    # The depth embedding's last layer starts at zero. So do the network's output convolutions
    # (EDM's initialisation), which keeps every embedding without a gradient for the first step;
    # once they have moved, the depth embedding gets one.
    with torch.no_grad():
        for name, p in model.unet.named_parameters():
            if name.endswith("conv2.weight") or name.endswith("conv_out.weight"):
                p.normal_(0, 0.05)
    y = torch.randn(2, 1, 16, 16)
    residual.edm_loss(model, y, cond, shallow).backward()
    assert model.map_depth[-1].weight.grad.abs().sum().item() > 0


def test_the_loss_trains_the_denoiser_on_a_residual_it_can_predict():
    """The residual is a fixed multiple of the clean image plus small noise: the denoiser must
    learn to read it off the conditioning, and the loss falls well below its start."""
    model = small_model()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(1)
    first = last = None
    for step in range(150):
        clean = torch.randn(8, 1, 16, 16, generator=g) * 0.2 - 0.6
        lsst = torch.randn(8, 1, 16, 16, generator=g) * 0.3 - 0.5
        res = 0.4 * (clean + 0.6) + 0.01 * torch.randn(8, 1, 16, 16, generator=g)
        loss = residual.edm_loss(
            model, model.normalize(res), model.conditioning(clean, lsst), torch.zeros(8)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = loss.item() if step == 0 else first
        last = loss.item()
    assert last < 0.5 * first


def test_a_draw_is_the_clean_image_plus_a_residual_inside_the_scales_range():
    model = small_model()
    clean = torch.full((2, 1, 16, 24), -0.6)
    lsst = torch.zeros(2, 1, 16, 24)
    torch.manual_seed(3)
    a = residual.refine(model, clean, lsst, steps=4)
    torch.manual_seed(3)
    b = residual.refine(model, clean, lsst, sigma_sky=0.002, steps=4)
    assert a.shape == clean.shape and torch.isfinite(a).all()
    assert a.min().item() >= -1.0 and a.max().item() <= float(model.hr_max)  # the floor, hr_max
    assert float(model.hr_max) == pytest.approx(0.4)
    assert torch.allclose(a, b, atol=1e-5)  # an untrained depth embedding changes nothing
    torch.manual_seed(4)
    assert not torch.equal(a, residual.refine(model, clean, lsst, steps=4))  # another draw
    with pytest.raises(ValueError, match="multiple"):
        residual.refine(model, torch.zeros(1, 1, 15, 16), torch.zeros(1, 1, 15, 16), steps=2)


def test_crops_start_on_the_lr_pixel_grid_and_stay_inside():
    g = torch.Generator().manual_seed(0)
    offsets = residual.crop_offsets(200, 96, full=120, generator=g)
    assert (offsets % residual.GRID == 0).all() and offsets.min() >= 0 and offsets.max() <= 24
    assert set(offsets.unique().tolist()) == {0, 6, 12, 18, 24}
    images = torch.arange(2 * 120 * 120, dtype=torch.float32).view(2, 1, 120, 120)
    (crops,) = residual.apply_crops(offsets[:2], 96, images)
    y, x = offsets[1].tolist()
    assert crops.shape == (2, 1, 96, 96) and torch.equal(
        crops[1], images[1, :, y : y + 96, x : x + 96]
    )
    with pytest.raises(ValueError, match="exceeds"):
        residual.crop_offsets(1, 606)


def test_ema_follows_the_model_and_copies_its_statistics():
    model = small_model()
    ema = residual.EMA(model, decay=0.5)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    model.set_stats(res_std=0.2)
    ema.update(model, step=1000)
    for e, p in zip(ema.model.parameters(), model.parameters(), strict=True):
        assert torch.allclose(e, p - 0.5, atol=1e-5)
    assert float(ema.model.res_std) == pytest.approx(0.2)
    assert not any(p.requires_grad for p in ema.model.parameters())


def test_the_clean_image_is_the_generators_central_window_in_train_mode():
    class Fake(torch.nn.Module):
        def forward(self, lr):
            return torch.arange(768.0).view(1, 1, 768, 1).expand(lr.shape[0], 1, 768, 768)

    gen = Fake().eval()
    out = residual.clean_prediction(gen, torch.zeros(2, 1, 128, 128))
    assert out.shape == (2, 1, 600, 600) and gen.training
    assert out[0, 0, 0, 0].item() == residual.PAD and out[0, 0, -1, 0].item() == residual.PAD + 599


def test_a_checkpoint_remembers_its_clean_generator(tmp_path):
    import train_residual

    model = small_model()
    ema, opt = residual.EMA(model), torch.optim.Adam(model.parameters())
    clean = {"path": "arm_b.pt", "step": 300000, "generator": "neo_relu", "norm": "instance"}
    train_residual.save_checkpoint(
        tmp_path / "c.pt", model, ema, opt, 12, clean, {"hr_floor": -0.01, "lr_floor": -0.2}
    )
    state = torch.load(tmp_path / "c.pt", weights_only=True)
    assert state["clean_step"] == 300000 and state["hr_floor"] == -0.01
    other = small_model()
    assert (
        train_residual.load_checkpoint(
            state, other, residual.EMA(other), torch.optim.Adam(other.parameters()), clean
        )
        == 12
    )
    with pytest.raises(ValueError, match="clean image"):
        train_residual.load_checkpoint(
            state,
            other,
            residual.EMA(other),
            torch.optim.Adam(other.parameters()),
            {**clean, "step": 275000},
        )
