"""The same validation images through ONE saved generator in every mode it has been run in.

Everything seen on Comet (figures, validation losses) is the generator in train mode on a batch of
8: dropout on, BatchNorm on the statistics of those 8 images (train.py never calls .eval()).
predict.py defaults to eval mode (BatchNorm running statistics, no dropout); sweep.py and mosaic.py
default to train mode at batch size 1 (BatchNorm on each image's own statistics). This script runs
the run's fixed validation set (the config's hst_path_val / hsc_path_val, 298 cutouts) through one
checkpoint in each of those modes and measures the output arrays, not figures.

Conditions (name: what it is)
  t8_k0..k{K-1}   train mode, batches of 8 in name order, K dropout draws. The seed is set before
                  every batch, so in draw k batch position j has the same dropout mask in every batch.
  t8_nd           as t8_k0 with dropout off (BatchNorm still on batch statistics)
  t8_r1..r{R}     as t8_k0, other batch-mates: every image keeps its batch position (hence its
                  dropout mask) and the batches are re-dealt column by column
  t8_sort_nsrc, t8_sort_lrmax   batches of 8 after sorting the images by HST source count / LR peak
  t1_k0..k{K-1}   train mode at batch size 1 (sweep.py / mosaic.py default), K dropout draws
  t1_nd           batch size 1, dropout off (= instance normalisation with the trained gamma, beta)
  ev              eval mode with the running statistics stored in the checkpoint (predict.py default)
  ev_rd, ev_rn    eval mode after re-measuring the running statistics over --recal-n LR cutouts with
                  dropout on (rd: what the stored statistics estimate, without the noise of a
                  10-batch moving average) and with dropout off (rn: what eval mode actually sees)
  t8_med, t8_mean, t1_med, t1_mean   stacks of the K draws (neo.eval.stack.stack)
  (swap.csv)      if a smooth batch exists: one image at a time exchanged between a smooth and an
                  ordinary batch of t8_k0, to find an image that tips its batch

Measured per image on the central 600 px (per_image.csv), v = the training log space:
  q          SR / HST sky-noise ratio (robust sigma of v on HST-blank sky); q_njy the same in flux;
             q_hf from neighbour-pixel differences (texture at the pixel scale); dsky = sky offset
  a6..a96    amplitude (1e-3 v) of the grid-locked pattern that first appears at that HR period,
             from the covariance of two half-image folds (unbiased by noise); a_le48 = all <= 48 px
  n_sr5, n_false5, n_miss5   SEP sources at 5 HST sky sigma; false = no HST 3-sigma source within
             5 px; miss = HST 5-sigma source with no SR 3-sigma source within 5 px
  l1, seg_l1 as training defines them; fake_logit = the checkpoint's own discriminator, run as in
             training (train mode, the 8 fakes of a batch in one pass; pix2pix.py:199-208)
sources.csv has one row per matched HST source (aperture fluxes, sizes); summary.csv one row per
condition (medians, smooth share q < 0.7, fine-structure T / R / k50 from neo.eval.fine_structure,
discriminator, and the selection score: T_band if every gate in GATES passes, else empty);
batches.csv one row per batch; contrasts.txt the comparisons that decide between the readings;
bn_audit.csv the BatchNorm bookkeeping per layer; hst.csv the HST-side controls.

Several checkpoints may be given: the images are loaded once and each checkpoint gets
<out>/<file stem>/, with every summary row also appended to <out>/all_summary.csv; a checkpoint
whose summary.csv exists is skipped, so a pre-empted job can be resubmitted. --light runs only
t8_k0, t1_k0, ev and ev_rn (a fixed-set sweep with the image metrics sweep.py does not have).

Nothing here trains or writes into a run's directories: checkpoints and pairs are only read.

Run on Lux from the repo root of the branch that trained the run, with this file next to train.py:
  uv run python mode_matrix.py --config neo/configs/lux_neo_relu_floor_cleand.ini \
      --checkpoint $NEO_DATA/checkpoints/lux_cosmosweb_i_neo_relu_floor_cleand/step_02500000.pt \
      --out $NEO_DATA/diagnostics/mode_matrix/cleand_02500000
or both runs on the two GPUs of one node: sbatch mode_matrix.sbatch (LIGHT=1 for the sweep).
Time on a V100 node (estimate: about 0.1 s of CPU per image and condition, measured on a laptop):
full, 27 conditions x 298 images: 20-25 min per checkpoint; --light: about 2.5 min per checkpoint.
"""

import argparse
import configparser
import copy
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import sep
import torch
import torch.nn as nn
from scipy import ndimage
from scipy.spatial import cKDTree
from torchvision.transforms import CenterCrop

from neo.data import floors
from neo.data.augment import dataset_classes
from neo.eval import fine_structure, stack, stars
from neo.eval.postprocess import HR_SIZE, to_physical
from neo.eval.realism import disk, sky_level
from neo.eval.sweep import SATURATION_LOG, load_images, load_state
from neo.models.patchgan import PatchGAN
from neo.models.registry import make_generator

CROP = CenterCrop(HR_SIZE)
PERIODS = (6, 12, 24, 48, 96)  # HR px: sub-pixel block (1 LR px), then decoder blocks d7, d6, d5, d4
FOLD = slice(12, 588)  # 576 px, a multiple of every period
SMOOTH_Q = 0.7  # below: the smooth state (EVIDENCE E2: 0.2-0.6 against 0.9-0.95)
MATCH_PX = 5.0
APERTURE_PX = 6.0


# ------------------------------------------------------------------ modes
def is_bn(m):
    return isinstance(m, nn.modules.batchnorm._BatchNorm)


def set_mode(net, bn_batch_stats: bool, dropout: bool):
    """BatchNorm on batch statistics or on its running statistics; dropout on or off. Running
    statistics are frozen either way (momentum 0), so one condition cannot change the next."""
    net.eval()
    for m in net.modules():
        if is_bn(m):
            m.train(bn_batch_stats)
            m.momentum = 0.0
        elif isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train(dropout)


@torch.no_grad()
def recalibrated(gen, lr_batches, dropout: bool, device):
    """A copy of gen whose running statistics are the plain average of the batch statistics over
    lr_batches (BatchNorm momentum None = cumulative average), with dropout on or off."""
    g = copy.deepcopy(gen)
    g.eval()
    for m in g.modules():
        if is_bn(m):
            m.reset_running_stats()
            m.momentum = None
            m.train(True)
        elif isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.train(dropout)
    torch.manual_seed(12345)
    for lr in lr_batches:
        g(lr.to(device))
    g.eval()
    return g


@torch.no_grad()
def run(gen, lr_all, batches, seed, device):
    """SR in v units, (N, 600, 600) float32 on the CPU; NaN rows for images in no batch."""
    out = torch.full((len(lr_all), HR_SIZE, HR_SIZE), float("nan"))
    for k, b in enumerate(batches):
        if seed is not None:
            torch.manual_seed(seed if np.isscalar(seed) else seed[k])
        out[b] = CROP(gen(lr_all[b].to(device)))[:, 0].float().cpu()
    return out


@torch.no_grad()
def judge(disc, sr, real, cond, batches, device):
    """The checkpoint's discriminator as in training: 8 fakes in one pass, 8 reals in another."""
    bce = nn.BCEWithLogitsLoss()
    per_image = np.full(len(sr), np.nan)
    rows = []
    for k, b in enumerate(batches):
        if torch.isnan(sr[b]).any():
            continue
        f, r, c = (t[b][:, None].to(device) for t in (sr, real, cond))
        lf, lr_ = disc(f, c), disc(r, c)
        per_image[b] = lf.mean(dim=(1, 2, 3)).cpu().numpy()
        adv = bce(lf.flatten(), torch.ones_like(lf).flatten()).item()
        d = bce(lr_.flatten(), torch.ones_like(lr_).flatten()).item() + bce(
            lf.flatten(), torch.zeros_like(lf).flatten()
        ).item()
        rows.append({"batch": k, "adv": adv, "d_loss": d, "members": b})
    return per_image, rows


# ------------------------------------------------------------------ measurements
def robust_sigma(x):
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med))


def diff_sigma(v, sky):
    """Noise from differences of horizontally adjacent sky pixels (pixel-scale texture)."""
    ok = sky[:, 1:] & sky[:, :-1]
    return robust_sigma((v[:, 1:] - v[:, :-1])[ok]) / np.sqrt(2)


def highpass(v, sky, size=96):
    """v minus its box-smoothed sky (a 96 px box passes none of PERIODS), NaN off the sky."""
    w = ndimage.uniform_filter(sky.astype(float), size, mode="reflect")
    s = ndimage.uniform_filter(np.where(sky, v, 0.0), size, mode="reflect")
    return np.where(sky, v - s / np.maximum(w, 1e-6), np.nan)


def fold(r, p, half=None):
    """Mean of r over all pixels at the same position modulo p (NaN ignored); half 0 / 1 uses
    every other p x p tile, so the two halves share the pattern but not the noise."""
    r = r[FOLD, FOLD]
    n = r.shape[0] // p
    t = r.reshape(n, p, n, p).transpose(0, 2, 1, 3)  # (tile y, tile x, a, b)
    if half is not None:
        yy, xx = np.indices((n, n))
        t = t[(yy + xx) % 2 == half]
    else:
        t = t.reshape(-1, p, p)
    with np.errstate(invalid="ignore"):
        cell = np.nanmean(t, axis=0)
    return cell - np.nanmean(cell)


def lattice(v, sky):
    """{a<P>: amplitude in 1e-3 v of the pattern first appearing at period P}, a_le48, cell24."""
    r = highpass(v, sky)
    cov = {}
    for p in PERIODS:
        a, b = fold(r, p, 0), fold(r, p, 1)
        cov[p] = float(np.nanmean(a * b))
    out, prev = {}, 0.0
    for p in PERIODS:
        out[f"a{p}"] = 1e3 * np.sqrt(max(cov[p] - prev, 0.0))
        prev = cov[p]
    out["a_le48"] = 1e3 * np.sqrt(max(cov[48], 0.0))
    return out, np.nan_to_num(fold(r, 24)).astype(np.float32)


def catalogue(data, thresh):
    try:
        objs = sep.extract(np.ascontiguousarray(data), thresh, minarea=5, deblend_cont=0.005)
    except Exception:  # noqa: BLE001 - e.g. sep's pixel-buffer limit on a blown image
        return np.zeros(0, dtype=[("x", float), ("y", float), ("a", float), ("b", float)])
    edge = 8
    ok = (
        (objs["x"] > edge)
        & (objs["x"] < HR_SIZE - edge)
        & (objs["y"] > edge)
        & (objs["y"] < HR_SIZE - edge)
    )
    return objs[ok]


def near(a, b, radius=MATCH_PX):
    """For each source of a: index of the nearest source of b within radius, else -1."""
    if not len(a) or not len(b):
        return np.full(len(a), -1)
    d, i = cKDTree(np.c_[b["x"], b["y"]]).query(np.c_[a["x"], a["y"]], distance_upper_bound=radius)
    return np.where(np.isfinite(d), i, -1)


class Image:
    """What is fixed per validation image: the HST side of every measurement."""

    def __init__(self, im, spectra, hr_floor):
        self.name = im["name"]
        self.njy = im["njy"]
        self.hst_v = CROP(im["hst"][None])[0].numpy().astype(np.float64)
        self.seg = CROP(im["seg"][None])[0].numpy() > 0
        self.hst_njy = to_physical(self.hst_v, hr_floor) * self.njy  # the target as trained on
        self.star_mask = im["star_mask"]
        self.sources = fine_structure.HstSources(im["hst_njy"], spectra, exclude=im["star_mask"])
        sky = ~ndimage.binary_dilation(self.sources.mask, structure=disk(6))
        if im["star_mask"] is not None:
            sky &= ~im["star_mask"]
        self.sky = sky
        self.sig_v = robust_sigma(self.hst_v[sky])
        self.sig_hf = diff_sigma(self.hst_v, sky)
        self.sky_njy, self.sig_njy = sky_level(self.hst_njy, sky)
        self.sky_med = float(np.median(self.hst_njy[sky]))
        data = self.hst_njy - self.sky_med
        self.cat5 = self.keep(catalogue(data, 5 * self.sig_njy), im["star_mask"])
        self.cat3 = catalogue(data, 3 * self.sig_njy)
        self.flux = (
            sep.sum_circle(data, self.cat5["x"], self.cat5["y"], APERTURE_PX)[0]
            if len(self.cat5)
            else np.zeros(0)
        )
        self.lr_max = float(im["lr"].max())
        lat, _ = lattice(self.hst_v, sky)
        self.hst_lattice = lat

    @staticmethod
    def keep(objs, star_mask):
        if star_mask is None or not len(objs):
            return objs
        inside = star_mask[np.rint(objs["y"]).astype(int), np.rint(objs["x"]).astype(int)]
        return objs[~inside]

    def measure(self, v, hr_floor):
        """(per-image row, per-source rows, 24 px cell, SR in nJy) for one SR image in v units."""
        v = np.asarray(v, dtype=np.float64)
        sr = to_physical(v, hr_floor) * self.njy
        sky = self.sky
        lat, cell = lattice(v, sky)
        err = np.abs(v - self.hst_v)
        row = {
            "q": robust_sigma(v[sky]) / self.sig_v,
            "q_njy": sky_level(sr, sky)[1] / self.sig_njy,
            "q_hf": diff_sigma(v, sky) / self.sig_hf,
            "dsky": (float(np.median(sr[sky])) - self.sky_med) / self.sig_njy,
            **lat,
            "l1": float(err.mean()),
            "seg_l1": float(err[self.seg].mean()) if self.seg.any() else np.nan,
            "v_max": float(v.max()),
        }
        data = sr - np.median(sr[sky])
        s5 = self.keep(catalogue(data, 5 * self.sig_njy), self.star_mask)
        s3 = catalogue(data, 3 * self.sig_njy)
        row["n_hst5"], row["n_sr5"] = len(self.cat5), len(s5)
        row["n_false5"] = int((near(s5, self.cat3) < 0).sum())
        row["n_miss5"] = int((near(self.cat5, s3) < 0).sum())
        match = near(self.cat5, s5)
        back = near(s5, self.cat5)
        src = []
        if len(self.cat5):
            flux = sep.sum_circle(data, self.cat5["x"], self.cat5["y"], APERTURE_PX)[0]
            noise = self.sig_njy * np.sqrt(np.pi) * APERTURE_PX
            for i, j in enumerate(match):
                mutual = j >= 0 and back[j] == i
                size = (
                    0.5 * np.log(s5["a"][j] * s5["b"][j] / (self.cat5["a"][i] * self.cat5["b"][i]))
                    if mutual
                    else np.nan
                )
                src.append(
                    {
                        "image": self.name,
                        "x": float(self.cat5["x"][i]),
                        "y": float(self.cat5["y"][i]),
                        "hst_snr": float(self.flux[i] / noise),
                        "hst_flux": float(self.flux[i]),
                        "sr_flux": float(flux[i]),
                        "ln_size": float(size),
                    }
                )
        return row, src, cell, sr


def icc(values, groups):
    """One-way intraclass correlation of values grouped into equal-size groups (1 = the value
    belongs to the group, 0 = to the member)."""
    x = np.array([[values[i] for i in g] for g in groups], dtype=float)
    x = x[np.isfinite(x).all(axis=1)]
    if len(x) < 2:
        return np.nan
    k = x.shape[1]
    msb = k * x.mean(axis=1).var(ddof=1)
    msw = x.var(axis=1, ddof=1).mean()
    return float((msb - msw) / (msb + (k - 1) * msw))


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else np.nan


# ------------------------------------------------------------------ BatchNorm bookkeeping
@torch.no_grad()
def bn_audit(gen, lr_all, batches, device, label):
    """Per BatchNorm layer, over `batches` with the generator as it is now: the variance of the
    layer's input over batch x space divided by its running variance, the shift of its mean in
    running sigmas, and the scatter of the batch mean between batches in running sigmas."""
    got = {}

    def pre(name, bn):
        def f(_, inp):
            x = inp[0].transpose(0, 1).flatten(1)
            got.setdefault(name, []).append(
                torch.stack(
                    [
                        x.var(dim=1) / bn.running_var,
                        (x.mean(dim=1) - bn.running_mean) / bn.running_var.sqrt(),
                    ]
                ).cpu()
            )

        return f

    hooks = [m.register_forward_pre_hook(pre(n, m)) for n, m in gen.named_modules() if is_bn(m)]
    for b in batches:
        torch.manual_seed(1000)
        gen(lr_all[b].to(device))
    for h in hooks:
        h.remove()
    rows = []
    for name, v in got.items():
        v = torch.stack(v).numpy()  # (batches, 2, channels)
        ratio, shift = v[:, 0].mean(0), v[:, 1].mean(0)
        rows.append(
            {
                "stats": label,
                "layer": name,
                "values_per_channel": len(batches[0]) * int(np.prod(SHAPES.get(name, (0, 0)))),
                "var_ratio_median": float(np.median(ratio)),
                "var_ratio_p05": float(np.percentile(ratio, 5)),
                "var_ratio_p95": float(np.percentile(ratio, 95)),
                "abs_mean_shift_median": float(np.median(np.abs(shift))),
                "abs_mean_shift_p95": float(np.percentile(np.abs(shift), 95)),
                "batch_mean_scatter_median": float(np.median(v[:, 1].std(axis=0))),
                "batch_var_scatter_median": float(np.median(v[:, 0].std(axis=0) / ratio)),
            }
        )
    return rows


SHAPES = {}


def short(layer):
    """encoders.4.bn -> e5, decoders.0.bn -> d1 (blocks counted from 1, as in the Comet metrics)."""
    kind, index = layer.split(".")[:2]
    return f"{kind[0]}{int(index) + 1}"


@torch.no_grad()
def record_shapes(gen, lr, device):
    hooks = [
        m.register_forward_hook(lambda mod, i, o, n=n: SHAPES.__setitem__(n, tuple(o.shape[2:])))
        for n, m in gen.named_modules()
        if is_bn(m)
    ]
    gen(lr.to(device))
    for h in hooks:
        h.remove()


# ------------------------------------------------------------------ selection scalar
# Gates from the evidence sheet (E2, E8): the smooth state has q 0.2-0.6 and sources a third too
# large (ln size +0.28); ordinary outputs q 0.9-0.95 and +0.02 to +0.08; a lattice is plain to the
# eye from about 0.3 of the sky noise. A checkpoint outside any gate is not ranked.
GATES = (
    ("smooth_share", 0.0, 0.10),
    ("q_median", 0.80, 1.15),
    ("lattice_over_hst", 0.0, 0.10),
    ("blown_or_saturated", 0.0, 0.01),
    ("ln_size_median", -0.10, 0.10),
)


def selection(s):
    """(score, failed gates). score = T_band, the share of HST's fine structure (1.5-8 cycles per
    arcsec, inside HST sources) that the SR image reproduces in phase (neo.eval.fine_structure):
    blur lowers it, invented texture and painted noise do not raise it. NaN if a gate fails."""
    failed = [k for k, lo, hi in GATES if not (np.isfinite(s[k]) and lo <= s[k] <= hi)]
    return (s["T_band"] if not failed else float("nan")), " ".join(failed)


# ------------------------------------------------------------------ main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, help="the run's training .ini")
    p.add_argument("--checkpoint", required=True, nargs="+",
                   help="step_*.pt / latest.pt of that run; several: each gets <out>/<file stem>/")
    p.add_argument("--out", required=True)
    p.add_argument("--light", action="store_true",
                   help="sweep mode: only t8_k0, t1_k0, ev, ev_rn and summary.csv / per_image.csv "
                   "(about a tenth of the time; for scoring many checkpoints)")
    p.add_argument("--limit", type=int, help="first N validation images by name (default: all)")
    p.add_argument("--draws", type=int, default=5, help="K dropout draws")
    p.add_argument("--shuffles", type=int, default=5, help="R re-dealt batch compositions")
    p.add_argument("--recal-n", type=int, default=2000, help="LR cutouts for ev_rd / ev_rn")
    p.add_argument("--recal-from", choices=["train", "val"], default="train")
    p.add_argument("--save-arrays", type=int, default=16, help="first N SR images kept per condition")
    p.add_argument("--no-stars", action="store_true", help="skip the Gaia star masks")
    p.add_argument("--device", default="auto")
    p.add_argument("--random-weights", action="store_true", help=argparse.SUPPRESS)  # dry run
    return p.parse_args(argv)


def stack_draws(draws, floor, chunk=32):
    """neo.eval.stack.stack over K draws of (N, 600, 600), a few images at a time (float64 inside)."""
    d = torch.stack(draws)
    parts = {"median": [], "mean": []}
    for i in range(0, d.shape[1], chunk):
        s = stack.stack(d[:, i : i + chunk], floor)
        for key in parts:
            parts[key].append(s[key].float())
    return {key: torch.cat(v) for key, v in parts.items()}


def lr_only(items):
    return torch.stack([it[1] for it in items if it[1] is not None])[:, None]


def recal_batches(config, which, n, val_lr):
    """LR batches of 8 for the recalibration: n training cutouts through the un-augmented
    dataset class (centre crop), or the validation LR images themselves."""
    if which == "val":
        return [val_lr[i : i + 8] for i in range(0, len(val_lr) - 7, 8)]
    _, _, cls = dataset_classes(config)
    hst = os.path.expandvars(config["DEFAULT"]["hst_path_train"])
    hsc = os.path.expandvars(config["DEFAULT"]["hsc_path_train"])
    ds = cls(
        hst_path=hst,
        hsc_path=hsc,
        hr_size=[HR_SIZE, HR_SIZE],
        lr_size=[100, 100],
        transform_type="ds9_scale",
        data_aug=False,
        experiment=None,
        **floors.floors(config),
    )
    order = sorted(range(len(ds)), key=lambda i: ds.filenames[i])
    pick = [order[i] for i in np.linspace(0, len(order) - 1, min(n, len(order))).astype(int)]
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, pick),
        batch_size=8,
        shuffle=False,
        drop_last=True,
        num_workers=8,
        collate_fn=lr_only,
    )
    return [b for b in loader if len(b) == 8]


def write(path, rows, mode="w"):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    new = mode == "w" or not Path(path).exists()
    with open(path, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        if new:
            w.writeheader()
        w.writerows(rows)


def main(argv=None):
    args = parse_args(argv)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    config = configparser.ConfigParser()
    assert config.read(args.config), args.config
    top = Path(args.out)
    top.mkdir(parents=True, exist_ok=True)
    hr_floor = floors.floors(config)["hr_floor"]

    star_opts = None
    if not args.no_stars:
        star_opts = {
            "hst_epoch": stars.HST_EPOCH,
            "lsst_epoch": stars.LSST_EPOCH,
            "radius_arcsec": stars.MIN_RADIUS_ARCSEC,
        }
    images = load_images(config, args.limit, star_opts)  # sweep.py: filename order, val dataset class
    n_all = len(images)
    nb = n_all // 8
    n = nb * 8  # the batch-of-8 conditions use the first n images; the rest only t1 / eval
    print(f"{n_all} validation images, {nb} batches of 8 ({n_all - n} left over)")
    spectra = fine_structure.Spectra()
    ctx = [Image(im, spectra, hr_floor) for im in images]
    hst_sig_mv = 1e3 * float(np.median([c.sig_v for c in ctx]))
    lr_all = torch.stack([im["lr"] for im in images])[:, None]
    real = torch.stack([CROP(im["hst"][None])[0] for im in images])
    cond = torch.stack([CROP(im["hsc_hr"][None])[0] for im in images])
    saturation = float(to_physical(np.full((1, 768, 768), SATURATION_LOG), hr_floor)[0, 0, 0])
    lr_recal = recal_batches(config, args.recal_from, args.recal_n, lr_all)
    write(top / "hst.csv", [{"image": c.name, "sig_v": c.sig_v, "sig_njy": c.sig_njy,
                             "n_hst5": len(c.cat5), "lr_max": c.lr_max,
                             **{f"hst_{k}": v for k, v in c.hst_lattice.items()}} for c in ctx])
    base = [list(range(8 * b, 8 * b + 8)) for b in range(nb)]
    singles = [[i] for i in range(n_all)]
    tail = [[i] for i in range(n, n_all)]
    idx = np.arange(n)
    K, R = args.draws, args.shuffles

    def process(path, out):
        t_start = time.time()
        out.mkdir(parents=True, exist_ok=True)
        gen = make_generator(config).to(device)
        disc = PatchGAN(2).to(device)
        step = -1
        if not args.random_weights:
            state = load_state(Path(path), config)  # refuses another generator / other floors
            gen.load_state_dict(state["gen"])
            disc.load_state_dict(state["patch_gan"])
            step = int(state.get("step", -1))
            del state
        set_mode(disc, True, False)
        set_mode(gen, False, False)
        record_shapes(gen, lr_all[:8], device)
        rng = np.random.default_rng(0)

        def redeal():
            """Every image keeps its batch position; each column of positions is permuted."""
            table = np.array(base)
            for j in range(8):
                table[:, j] = table[rng.permutation(nb), j]
            return table.tolist()

        def chunks(order):
            return [list(map(int, order[8 * b : 8 * b + 8])) for b in range(nb)]

        per_image, per_source, per_batch, summary = [], [], [], []
        cells, q_of, groups_of = {}, {}, {}

        def record(name, sr, batches, note=""):
            """Measure one condition (sr: (N, 600, 600) v units, NaN rows skipped)."""
            t0 = time.time()
            acc = fine_structure.Accumulator(spectra)
            judged = batches if len(batches[0]) == 8 else base
            logit, brows = judge(disc, sr, real, cond, judged, device)
            rows, sources, cell = [], [], np.zeros((n_all, 24, 24), np.float32)
            for i in range(n_all):
                if torch.isnan(sr[i, 0, 0]):
                    continue
                row, src, cell[i], sr_njy = ctx[i].measure(sr[i].numpy(), hr_floor)
                acc.add(ctx[i].sources, sr_njy, saturation * ctx[i].njy)
                rows.append({"condition": name, "step": step, "image": ctx[i].name, "index": i,
                             **row, "fake_logit": logit[i], "lr_max": ctx[i].lr_max})
                sources.extend({"condition": name, **s} for s in src)
            per_image.extend(rows)
            per_source.extend(sources)
            for r in brows:
                qs = [x["q"] for x in rows if x["index"] in r["members"]]
                per_batch.append({"condition": name, "batch": r["batch"], "adv": r["adv"],
                                  "d_loss": r["d_loss"], "q_mean": float(np.mean(qs)),
                                  "q_min": float(np.min(qs)), "q_max": float(np.max(qs)),
                                  "members": " ".join(str(i) for i in r["members"])})
            fine = acc.result()
            q = np.full(n_all, np.nan)
            for x in rows:
                q[x["index"]] = x["q"]
            q_of[name], cells[name], groups_of[name] = q, cell, judged
            bright = [s for s in sources if s["hst_snr"] > 10]
            size = np.array([s["ln_size"] for s in bright], dtype=float)
            ratio = np.array([s["sr_flux"] / s["hst_flux"] for s in bright], dtype=float)

            def med(key):
                return float(np.nanmedian([x[key] for x in rows]))

            adv = np.array([r["adv"] for r in brows])
            qf = q[np.isfinite(q)]
            s = {
                "checkpoint": Path(path).name, "step": step, "condition": name, "note": note,
                "n_images": len(rows),
                "q_median": med("q"), "q_p16": float(np.percentile(qf, 16)),
                "q_p84": float(np.percentile(qf, 84)),
                "smooth_share": float(np.mean(qf < SMOOTH_Q)), "noisy_share": float(np.mean(qf > 1.3)),
                "q_within_batch_icc": icc(q, judged),
                "q_hf_median": med("q_hf"), "dsky_median": med("dsky"),
                **{f"a{p}_median": med(f"a{p}") for p in PERIODS}, "a_le48_median": med("a_le48"),
                "lattice_over_hst": med("a_le48") / hst_sig_mv,
                "false5_per_image": float(np.mean([x["n_false5"] for x in rows])),
                "sr5_per_image": float(np.mean([x["n_sr5"] for x in rows])),
                "hst5_per_image": float(np.mean([x["n_hst5"] for x in rows])),
                "miss5_share": float(np.sum([x["n_miss5"] for x in rows])
                                     / max(np.sum([x["n_hst5"] for x in rows]), 1)),
                "ln_size_median": float(np.nanmedian(size)) if np.isfinite(size).any() else np.nan,
                "matched_share": float(np.mean(np.isfinite(size))) if len(size) else np.nan,
                "flux_ratio_median": float(np.nanmedian(ratio)) if len(ratio) else np.nan,
                "T_band": fine["T_band"], "T_band_lo": fine["T_band_lo"],
                "T_band_hi": fine["T_band_hi"], "R_band": fine["R_band"], "k50": fine["k50"],
                "saturated_fraction": fine["saturated_fraction"],
                "blown_fraction": fine["blown_fraction"],
                "blown_or_saturated": fine["saturated_fraction"] + fine["blown_fraction"],
                "l1": float(np.mean([x["l1"] for x in rows])),
                "seg_l1": float(np.nanmean([x["seg_l1"] for x in rows])),
                "adv_mean": float(adv.mean()) if len(adv) else np.nan,
                "adv_ge_3p5_share": float((adv >= 3.5).mean()) if len(adv) else np.nan,
            }
            s["score"], s["gates_failed"] = selection(s)
            s["seconds"] = time.time() - t0
            summary.append(s)
            print(f"  {name:14s} q {s['q_median']:.2f} [{s['q_p16']:.2f}, {s['q_p84']:.2f}] smooth "
                  f"{s['smooth_share']:.2f} icc {s['q_within_batch_icc']:.2f} | a24 {s['a24_median']:.1f} "
                  f"a48 {s['a48_median']:.1f} mv | false {s['false5_per_image']:.1f}/img size "
                  f"{s['ln_size_median']:+.3f} flux {s['flux_ratio_median']:.2f} | T {s['T_band']:.3f} "
                  f"R {s['R_band']:.2f} blown {s['blown_fraction']:.3f} | adv {s['adv_mean']:.2f} | "
                  f"score {s['score']:.3f} {s['gates_failed']} ({s['seconds']:.0f} s)")
            if args.save_arrays:
                np.save(out / f"sr_{name}.npy", sr[: args.save_arrays].numpy().astype(np.float16))

        audit, swap_rows, same = [], [], float("nan")
        # ---- train mode, batches of 8
        set_mode(gen, True, True)
        draws8, draws1 = [], []
        for k in range(1 if args.light else K):
            sr = run(gen, lr_all, base, 1000 * (k + 1), device)
            record(f"t8_k{k}", sr, base, "train mode, batch 8, dropout draw")
            draws8.append(sr)
        if not args.light:
            for r in range(1, R + 1):
                batches = redeal()
                record(f"t8_r{r}", run(gen, lr_all, batches, 1000, device), batches,
                       "as t8_k0 (same dropout masks), other batch-mates")
            order_n = np.argsort([len(c.cat5) for c in ctx[:n]], kind="stable")
            order_l = np.argsort([c.lr_max for c in ctx[:n]], kind="stable")
            for label, order in (("nsrc", order_n), ("lrmax", order_l)):
                batches = chunks(order)
                record(f"t8_sort_{label}", run(gen, lr_all, batches, 1000, device), batches,
                       f"batches of images sorted by {label}")
            audit += bn_audit(gen, lr_all, base, device, "train b8 vs stored")
            set_mode(gen, True, False)
            record("t8_nd", run(gen, lr_all, base, None, device), base, "batch 8, dropout off")

            # ---- one image at a time exchanged between a smooth and an ordinary batch
            q0 = q_of["t8_k0"]
            bq = np.array([np.mean(q0[b]) for b in base])
            smooth = [int(i) for i in np.argsort(bq)[:3] if bq[i] < 0.75]
            calm = [int(i) for i in np.argsort(np.abs(bq - np.median(bq))) if i not in smooth]
            set_mode(gen, True, True)
            for s_, c_ in zip(smooth, calm[: len(smooth)], strict=False):
                for j in range(8):
                    for tag, host, guest in (("into_calm", c_, s_), ("out_of_smooth", s_, c_)):
                        b = list(base[host])
                        b[j] = base[guest][j]
                        sr = run(gen, lr_all, [b], 1000, device)
                        qs = [ctx[i].measure(sr[i].numpy(), hr_floor)[0]["q"] for i in b]
                        before = [q0[i] for k, i in enumerate(base[host]) if k != j]
                        swap_rows.append({
                            "smooth_batch": s_, "calm_batch": c_, "test": tag, "position": j,
                            "image_from_smooth_batch": ctx[base[s_][j]].name,
                            "image_from_calm_batch": ctx[base[c_][j]].name,
                            "q_moved": qs[j],
                            "q_others_after": float(np.mean(qs[:j] + qs[j + 1 :])),
                            "q_others_before": float(np.mean(before))})

        # ---- train mode at batch size 1
        set_mode(gen, True, True)
        for k in range(1 if args.light else K):
            sr = run(gen, lr_all, singles, [i + 1000 * k for i in range(n_all)], device)  # sweep.py's seeds
            record(f"t1_k{k}", sr, singles, "train mode, batch 1, dropout draw")
            draws1.append(sr)
        if not args.light:
            set_mode(gen, True, False)
            record("t1_nd", run(gen, lr_all, singles, None, device), singles, "batch 1, dropout off")

        # ---- eval mode
        set_mode(gen, False, False)
        sr_ev = run(gen, lr_all, base + tail, None, device)
        record("ev", sr_ev, base, "eval mode, stored running statistics")
        audit += bn_audit(gen, lr_all, base, device, "eval vs stored")
        same = float((run(gen, lr_all, singles[:8], None, device)[:8] - sr_ev[:8]).abs().max())
        for label, drop in (("ev_rn", False),) if args.light else (("ev_rd", True), ("ev_rn", False)):
            g2 = recalibrated(gen, lr_recal, drop, device)
            set_mode(g2, False, False)
            record(label, run(g2, lr_all, base + tail, None, device), base,
                   f"eval mode, statistics re-measured over {8 * len(lr_recal)} LR cutouts, dropout "
                   + ("on" if drop else "off"))
            audit += bn_audit(g2, lr_all, base, device, f"eval vs {label}")
            del g2

        # ---- stacks of the K draws
        if K > 1 and not args.light:
            for tag, draws, batches in (("t8", draws8, base), ("t1", draws1, singles)):
                stacked = stack_draws(draws, hr_floor)
                record(f"{tag}_med", stacked["median"], batches, f"median of {K} draws")
                record(f"{tag}_mean", stacked["mean"], batches, f"mean of {K} draws")

        write(out / "per_image.csv", per_image)
        write(out / "summary.csv", summary)
        write(out / "batches.csv", per_batch)
        write(out / "bn_audit.csv", audit)
        settings = {**vars(args), "checkpoint": str(path), "step": step, "n_images": n_all,
                    "seconds": time.time() - t_start}
        (out / "settings.json").write_text(json.dumps(settings, indent=1))
        if args.light:
            print(f"{path}: done in {time.time() - t_start:.0f} s -> {out}")
            return summary
        write(out / "sources.csv", per_source)
        write(out / "swap.csv", swap_rows)
        np.savez_compressed(out / "cells24.npz", **cells)

        # ---- the comparisons that decide between the readings
        L = []

        def say(text=""):
            print(text)
            L.append(text)

        S = {s["condition"]: s for s in summary}
        say(f"checkpoint {path} (step {step}); {n_all} images; eval output at batch 1 vs batch 8 "
            f"differs by at most {same:.1e} v")
        say("HST control (no SR): lattice a24 median "
            f"{np.median([c.hst_lattice['a24'] for c in ctx]):.1f} mv, a48 "
            f"{np.median([c.hst_lattice['a48'] for c in ctx]):.1f} mv; sky sigma median {hst_sig_mv:.0f} mv")
        say("\n1. Is the sky-noise state a property of the batch? (train mode, batch 8)")
        say(f"   within-batch intraclass correlation of q: {S['t8_k0']['q_within_batch_icc']:.2f} "
            f"(1 = batch-wide, 0 = per image); smooth share (q < {SMOOTH_Q}) "
            f"{S['t8_k0']['smooth_share']:.3f}; batches with adversarial loss >= 3.5: "
            f"{S['t8_k0']['adv_ge_3p5_share']:.3f}")
        drop_sd = np.nanstd(np.stack([q_of[f"t8_k{k}"][idx] for k in range(K)]), axis=0)
        mate = np.stack([q0[idx]] + [q_of[f"t8_r{r}"][idx] for r in range(1, R + 1)])
        mate_sd = np.nanstd(mate, axis=0)
        say(f"   scatter of one image's q: over {K} dropout draws (same batch) median "
            f"{np.median(drop_sd):.3f}, p95 {np.percentile(drop_sd, 95):.3f}; over {R + 1} sets of "
            f"batch-mates (same dropout mask) median {np.median(mate_sd):.3f}, p95 "
            f"{np.percentile(mate_sd, 95):.3f}; between images {np.nanstd(q0[idx]):.3f}")
        flips = [int(np.sum((q0[idx] < SMOOTH_Q) != (q_of[f"t8_r{r}"][idx] < SMOOTH_Q)))
                 for r in range(1, R + 1)]
        ever = int(np.sum((mate < SMOOTH_Q).any(axis=0)))
        always = int(np.sum((mate < SMOOTH_Q).all(axis=0)))
        say(f"   images whose state (q < {SMOOTH_Q}) changes when only the batch-mates change: {flips} "
            f"of {n} per re-deal; smooth in at least one of the {R + 1} compositions: {ever}, in all: {always}")
        for r in range(1, R + 1):
            qr = q_of[f"t8_r{r}"]
            mates = np.full(n_all, np.nan)
            for b in groups_of[f"t8_r{r}"]:
                for i in b:
                    mates[i] = np.mean([qr[j] for j in b if j != i])
            say(f"   re-deal {r}: corr(q, own q in the base batches) {corr(qr[idx], q0[idx]):+.2f}; "
                f"corr(q, mean q of its new batch-mates) {corr(qr[idx], mates[idx]):+.2f}")
        for label in ("nsrc", "lrmax"):
            qm = np.array([r["q_mean"] for r in per_batch if r["condition"] == f"t8_sort_{label}"])
            rank = np.argsort(np.argsort(qm)).astype(float)
            say(f"   batches sorted by {label}: q_mean of the lowest / middle / highest batch "
                f"{qm[0]:.2f} / {qm[len(qm) // 2]:.2f} / {qm[-1]:.2f}; rank correlation of q_mean with "
                f"batch order {corr(rank, np.arange(len(qm), dtype=float)):+.2f}")
        if swap_rows:
            say("   one-image exchanges (swap.csv): largest change of the 7 unmoved images' mean q")
            for tag in ("into_calm", "out_of_smooth"):
                rows = [r for r in swap_rows if r["test"] == tag]
                d = [r["q_others_after"] - r["q_others_before"] for r in rows]
                k = int(np.argmax(np.abs(d)))
                verb = "joins the ordinary batch" if tag == "into_calm" else "leaves the smooth batch"
                say(f"     {tag}: {d[k]:+.2f} when {rows[k]['image_from_smooth_batch']} {verb} "
                    f"(median |change| over the {len(d)} exchanges {np.median(np.abs(d)):.2f})")
        else:
            say("   no batch with mean q < 0.75 in t8_k0: the exchange test was not run")
        say("\n2. Does the mode change the image? (medians over images; paired with t8_k0)")
        keys = ("q", "q_hf", "dsky", "a24", "a48", "n_false5", "l1")
        table = {c: {x["index"]: x for x in per_image if x["condition"] == c} for c in S}
        for c in ("t8_nd", "t1_k0", "t1_nd", "ev", "ev_rd", "ev_rn", "t8_med", "t1_med"):
            if c not in table:
                continue
            parts = []
            for key in keys:
                d = [table[c][i][key] - table["t8_k0"][i][key] for i in idx if i in table[c]]
                parts.append(f"{key} {np.median(d):+.3f}")
            gross = sum(1 for i in idx if i in table[c]
                        and abs(table[c][i]["q"] - table["t8_k0"][i]["q"]) > 0.3)
            say(f"   {c:7s} - t8_k0: " + ", ".join(parts) + f"; images with |dq| > 0.3: {gross}; "
                f"T {S[c]['T_band']:.3f} vs {S['t8_k0']['T_band']:.3f}; size "
                f"{S[c]['ln_size_median']:+.3f} vs {S['t8_k0']['ln_size_median']:+.3f}; "
                f"blown+saturated {S[c]['blown_or_saturated']:.3f}; score {S[c]['score']:.3f} "
                f"{S[c]['gates_failed']}")
        say("\n3. Is the grid pattern redrawn per pass? mean correlation of the folded 24 px cells")
        pairs = [("t8_k0", "t8_k1", "two dropout draws, same batch"),
                 ("t8_k0", "t8_r1", "same dropout mask, other batch-mates"),
                 ("t8_k0", "t1_k0", "batch 8 vs batch 1"),
                 ("t1_k0", "t1_k1", "two dropout draws, batch 1"),
                 ("t8_k0", "ev", "train mode vs eval"),
                 ("ev", "ev_rn", "eval, stored vs re-measured statistics")]
        for a, b, text in pairs:
            if a in cells and b in cells:
                r = [np.corrcoef(cells[a][i].ravel(), cells[b][i].ravel())[0, 1] for i in idx
                     if cells[a][i].std() > 0 and cells[b][i].std() > 0]
                say(f"   {text}: {np.mean(r):+.2f} (n = {len(r)})")
        if K > 1:
            say(f"   a24 single draw {S['t8_k0']['a24_median']:.1f} mv, median of {K} draws "
                f"{S['t8_med']['a24_median']:.1f} mv (independent cells would give "
                f"{S['t8_k0']['a24_median'] / np.sqrt(K):.1f}); batch 1: "
                f"{S['t1_k0']['a24_median']:.1f} -> {S['t1_med']['a24_median']:.1f} mv")
        say("\n4. BatchNorm bookkeeping (bn_audit.csv): variance of the layer input / running "
            "variance, median over channels (1 = the statistics describe what the layer sees)")
        for label in dict.fromkeys(r["stats"] for r in audit):
            rows = [r for r in audit if r["stats"] == label]
            say(f"   {label}: " + ", ".join(f"{short(r['layer'])} {r['var_ratio_median']:.2f}" for r in rows))
        rows = [r for r in audit if r["stats"] == "train b8 vs stored"]
        say("   scatter of the batch mean between batches of 8, in running sigmas (median over "
            "channels): " + ", ".join(f"{short(r['layer'])} {r['batch_mean_scatter_median']:.2f}" for r in rows))
        (out / "contrasts.txt").write_text("\n".join(L) + "\n")
        print(f"{path}: done in {time.time() - t_start:.0f} s -> {out}")
        return summary

    for path in args.checkpoint:
        sub = top / Path(path).stem if len(args.checkpoint) > 1 else top
        if (sub / "summary.csv").exists():
            print(f"{path}: {sub / 'summary.csv'} exists, skipped")
            continue
        rows = process(path, sub)
        if len(args.checkpoint) > 1:
            write(top / "all_summary.csv", rows, mode="a")


if __name__ == "__main__":
    main()
