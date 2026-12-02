"""Score saved checkpoints of the noise-separation runs, and of their control, on the run's fixed
validation set: false and missed sources, grid amplitude, source sizes and fluxes, and how much an
image changes with its batch-mates and with the inference mode.

The measurements are Stage 1's: mode_matrix.py must sit next to this file, and its functions are
imported, not copied, so the shared columns compare directly with lux_results_2026-11-28. New here:
  - both normalisations: the networks are built with the config's [MODEL] norm
  - a run trained with [NOISE] outputs a clean image. Every mode is measured clean (what the model
    produces), and the main modes also with noise added (what its discriminator saw; this is what
    compares like with like with a run that paints its own noise)
  - where the false sources are (false_sources.csv): on HST-blank sky or beside a real source,
    how bright, and whether the LSST input has a bump there
  - completeness, flux and size of the HST sources by brightness
  - how much the image changes between two dropout draws, two sets of batch-mates, batch 8 and
    batch 1, train and eval mode (pairs.csv)

Conditions (name: what it is)
  t8_k0, t8_k1   train mode, batches of 8 in name order (what Comet shows), two dropout draws
  t8_r1          as t8_k0 (same dropout masks) with other batch-mates
  t8_nd, t1_nd   dropout off at batch 8 / batch 1 (batch norm only: with instance norm both are ev)
  t1_k0, t1_k1   train mode at batch size 1 (sweep.py / mosaic.py default), two dropout draws
  ev             eval mode (predict.py default; with instance norm: dropout off, nothing else)
  ev_rn          eval mode after re-measuring the running statistics (batch norm only)
  <mode>+sky     [NOISE] runs: that output plus its own target's sky noise, as in training
  t1_k0+tpl      [NOISE] runs: plus template noise at the run's default level (predict.py --noise hst)
  noise_sky      [NOISE] runs: the sky noise alone on an empty image (what the noise itself brings)
  ref_clean, ref+sky   [NOISE] runs: no model at all. A perfect stand-in prediction (the HST target
                 with its far-sky noise removed, sources untouched), bare and with sky noise: what
                 every measure here gives when nothing is wrong, and whether the checkpoint's
                 discriminator accepts a perfect image. (Their fine-structure T is not a ceiling:
                 the stand-in keeps the target's own noise inside sources, which T counts as
                 reproduced structure, so it comes out above 1.)
--light keeps t8_k0, t1_k0, ev (and t8_k0+sky, t1_k0+sky, noise_sky): for sweeping checkpoints.

Per checkpoint, in <out>/<file stem>/: summary.csv (one row per
condition), per_image.csv, sources.csv, false_sources.csv, batches.csv, pairs.csv, bn_audit.csv
(batch norm), scorecard.txt (the tables to read first), settings.json, and for pictures
sr_<condition>.npy (the first --save-arrays images of t8_k0, t1_k0, ev and t1_k0+sky, float16)
with first_hst.npy / first_cond.npy / first_seg.npy / first_names.txt in <out>.
Every summary row is also appended to <out>/all_summary.csv. A checkpoint whose summary.csv exists
is skipped, so a pre-empted job can be resubmitted.

Nothing here trains or writes into a run's directories: checkpoints, pairs and the run's cached
noise template are only read.

Run on Lux from the repo root of the branch that has the [NOISE] source = sky patch, with this file
and mode_matrix.py next to train.py:
  uv run python score_stage2.py --config neo/configs/lux_neo_relu_floor_cleand_d4_sky_in.ini \
      --checkpoint $NEO_DATA/checkpoints/lux_cosmosweb_i_neo_relu_floor_cleand_d4_sky_in/step_00300000.pt \
      --out $NEO_DATA/diagnostics/stage2/sky_in
or all runs on the two GPUs of one node: sbatch score_stage2.sbatch (SWEEP=1 for every checkpoint).
Time on a V100 node: about 25 s per condition (298 images): 4-6 min per checkpoint, --light 2-3 min.
"""

import argparse
import configparser
import json
import time
from pathlib import Path

import numpy as np
import sep
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

try:
    import mode_matrix as mm
except ImportError as exc:  # the Stage 1 script is the measurement library
    raise SystemExit(f"score_stage2.py needs mode_matrix.py next to it ({exc})") from exc

from neo.data import floors
from neo.eval import fine_structure, stars
from neo.eval.postprocess import HR_SIZE, to_physical
from neo.eval.sweep import SATURATION_LOG, load_images, load_state
from neo.models.norm import norm_name
from neo.models.registry import make_discriminator, make_generator
from neo.noise import NoiseModel

CROP = mm.CROP
BINS = ((0, 10), (10, 20), (20, 50), (50, np.inf))  # aperture S/N of the HST source
BIN_NAMES = ("lt10", "10_20", "20_50", "ge50")
BIN_TEXT = ("S/N < 10", "S/N 10-20", "S/N 20-50", "S/N >= 50")
# a clean output has no sky noise by design: the two sky-noise gates of Stage 1 do not apply to it
GATES_CLEAN = tuple(g for g in mm.GATES if g[0] not in ("smooth_share", "q_median"))
KEPT = ("t8_k0", "t1_k0", "ev", "t1_k0+sky")  # conditions whose first images are saved for pictures
NOISE_SEED = 777  # + image index: every mode and checkpoint gets the same noise draw per image
BUMP_PX = 18  # 3 x 3 LSST pixels on the HR grid


# ------------------------------------------------------------------ noise
@torch.no_grad()
def noised(noise, sr, real, seg, kind, device):
    """sr (N, 600, 600, v units) with noise added, image by image, and the mean share of the noise
    variance that was real sky. kind: "sky" = the image's own target's sky noise, exactly as
    training built the discriminator's input (neo/pix2pix.py _disc_step); "tpl" = template noise
    at the run's default sigma (predict.py --noise hst); "blank" = sky noise on an empty image."""
    out = torch.full_like(sr, float("nan"))
    share = []
    for i in range(len(sr)):
        if torch.isnan(sr[i, 0, 0]):
            continue
        torch.manual_seed(NOISE_SEED + i)
        s = sr[i][None, None].to(device)
        r, g = real[i][None, None].to(device), seg[i][None, None].to(device)
        if kind == "blank":
            s = noise.to_log(torch.zeros_like(s))
        if kind == "tpl":
            n = noise.add_noise(s, noise.sigma_default)
        else:
            n = noise.add_noise(s, noise.target_sigma(r, g), r, g)
            share.append(noise.transplant_fraction)
        out[i] = n[0, 0].float().cpu()
    return out, (float(np.mean(share)) if share else float("nan"))


@torch.no_grad()
def perfect(noise, real, seg, device):
    """A perfect stand-in prediction per image, (N, 600, 600) v units: the HST target minus its
    far-sky noise field (neo.noise.NoiseModel.sky_field), so sources and their surroundings are
    the target's own and the sky away from them is its smooth local level."""
    out = torch.empty_like(real)
    for i in range(len(real)):
        lin = noise.to_linear(real[i][None, None].to(device))
        field, _ = noise.sky_field(lin, seg[i][None, None].to(device))
        out[i] = noise.to_log(lin - field)[0, 0].float().cpu()
    return out


# ------------------------------------------------------------------ new measurements
def lr_bumps(cond_v, lr_floor, sky):
    """(S/N of the LSST input on the HR grid, each pixel the maximum over the 3 x 3 LSST pixels
    around it; share of the HST-blank sky at >= 2; at >= 3). Pure noise gives 0.19 and 0.012."""
    lin = floors.unscale(np.asarray(cond_v, dtype=np.float64), lr_floor)
    med, sig = np.median(lin), mm.robust_sigma(lin)
    snr = (ndimage.maximum_filter(lin, size=BUMP_PX, mode="nearest") - med) / max(sig, 1e-12)
    blank = snr[sky]
    if not blank.size:
        return snr.astype(np.float32), np.nan, np.nan
    return snr.astype(np.float32), float((blank >= 2).mean()), float((blank >= 3).mean())


def false_sources(c, sr_njy, bump):
    """One row per SR source at 5 HST sky sigma with no HST 3-sigma source within MATCH_PX
    (Stage 1's n_false5, same calls): where it is and how bright."""
    data = np.ascontiguousarray(sr_njy - np.median(sr_njy[c.sky]))
    s5 = c.keep(mm.catalogue(data, 5 * c.sig_njy), c.star_mask)
    lone = mm.near(s5, c.cat3) < 0
    if not lone.any():
        return []
    f = s5[lone]
    flux = sep.sum_circle(data, f["x"], f["y"], mm.APERTURE_PX)[0]
    noise = c.sig_njy * np.sqrt(np.pi) * mm.APERTURE_PX
    yi = np.clip(np.rint(f["y"]).astype(int), 0, HR_SIZE - 1)
    xi = np.clip(np.rint(f["x"]).astype(int), 0, HR_SIZE - 1)
    if len(c.cat5):
        dist = cKDTree(np.c_[c.cat5["x"], c.cat5["y"]]).query(np.c_[f["x"], f["y"]])[0]
    else:
        dist = np.full(len(f), 999.0)
    return [
        {
            "image": c.name,
            "x": float(f["x"][k]),
            "y": float(f["y"][k]),
            "peak_sigma": float(f["peak"][k] / c.sig_njy),
            "npix": int(f["npix"][k]),
            "aperture_snr": float(flux[k] / noise),
            "on_blank_sky": bool(c.sky[yi[k], xi[k]]),
            "lsst_bump_snr": float(bump[yi[k], xi[k]]),
            "px_to_hst5": float(dist[k]),
        }
        for k in range(len(f))
    ]


def by_brightness(sources):
    """{match_<bin>, flux_<bin>, size_<bin>, n_<bin>}: share of HST 5-sigma sources with a mutual
    SR 5-sigma match, median SR / HST aperture flux, median ln(size ratio), per HST S/N bin."""
    snr = np.array([s["hst_snr"] for s in sources], dtype=float)
    size = np.array([s["ln_size"] for s in sources], dtype=float)
    hst = np.array([s["hst_flux"] for s in sources], dtype=float)
    ratio = np.array([s["sr_flux"] for s in sources], dtype=float) / np.where(hst != 0, hst, np.nan)
    out = {}
    for (lo, hi), name in zip(BINS, BIN_NAMES, strict=True):
        m = (snr >= lo) & (snr < hi)
        out[f"n_{name}"] = int(m.sum())
        out[f"match_{name}"] = float(np.isfinite(size[m]).mean()) if m.any() else np.nan
        out[f"flux_{name}"] = float(np.nanmedian(ratio[m])) if m.any() else np.nan
        ok = m & np.isfinite(size)
        out[f"size_{name}"] = float(np.median(size[ok])) if ok.any() else np.nan
    return out


def change(a, b, ctx, src_a, src_b):
    """How much the same images differ between two conditions: rms of the pixel difference on the
    HST-blank sky and on the segmap's source pixels (1e-3 v), median and 95th percentile over
    images; and for the HST sources with S/N > 10 the scatter of ln(flux a / flux b)."""
    sky, src = [], []
    for i, c in enumerate(ctx):
        if torch.isnan(a[i, 0, 0]) or torch.isnan(b[i, 0, 0]):
            continue
        d = (a[i] - b[i]).numpy().astype(np.float64)
        if c.sky.any():
            sky.append(1e3 * np.sqrt(np.mean(d[c.sky] ** 2)))
        if c.seg.any():
            src.append(1e3 * np.sqrt(np.mean(d[c.seg] ** 2)))
    out = {
        "n_images": len(sky),
        "sky_rms_mv_median": float(np.median(sky)) if sky else np.nan,
        "sky_rms_mv_p95": float(np.percentile(sky, 95)) if sky else np.nan,
        "src_rms_mv_median": float(np.median(src)) if src else np.nan,
        "src_rms_mv_p95": float(np.percentile(src, 95)) if src else np.nan,
        "max_abs_v": float(np.nanmax((a - b).abs().numpy())),
    }
    fa = {(s["image"], s["x"], s["y"]): s for s in src_a}
    ln = []
    for s in src_b:
        t = fa.get((s["image"], s["x"], s["y"]))
        if t is not None and s["hst_snr"] > 10 and s["sr_flux"] > 0 and t["sr_flux"] > 0:
            ln.append(np.log(t["sr_flux"] / s["sr_flux"]))
    out["n_sources"] = len(ln)
    out["ln_flux_scatter"] = float(mm.robust_sigma(np.array(ln))) if len(ln) > 2 else np.nan
    out["ln_flux_median"] = float(np.median(ln)) if ln else np.nan
    return out


# ------------------------------------------------------------------ main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True, help="the run's training .ini")
    p.add_argument("--checkpoint", required=True, nargs="+",
                   help="step_*.pt / latest.pt of that run; each gets <out>/<file stem>/")
    p.add_argument("--out", required=True)
    p.add_argument("--light", action="store_true", help="the sweep conditions only (module docstring)")
    p.add_argument("--limit", type=int, help="first N validation images by name (default: all)")
    p.add_argument("--save-arrays", type=int, default=None,
                   help="first N SR images kept for pictures (default 8, with --light 0)")
    p.add_argument("--no-stars", action="store_true", help="skip the Gaia star masks")
    p.add_argument("--device", default="auto")
    p.add_argument("--random-weights", action="store_true", help=argparse.SUPPRESS)  # dry run
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    config = configparser.ConfigParser()
    assert config.read(args.config), args.config
    top = Path(args.out)
    top.mkdir(parents=True, exist_ok=True)
    fl = floors.floors(config)
    hr_floor, lr_floor = fl["hr_floor"], fl["lr_floor"]
    norm = norm_name(config)
    batch_norm = norm == "batch"
    run_name = config.get("IDENTIFIER", "identifier", fallback="").strip().strip('"')
    # the run's own cached template: never measured here (neo/noise.py from_config, measure=False)
    noise = NoiseModel.from_config(config, device, measure=False) if NoiseModel.enabled(config) else None
    keep = (0 if args.light else 8) if args.save_arrays is None else args.save_arrays
    print(f"run {run_name}: norm {norm}, noise separation {'on' if noise else 'off'}, device {device}")

    star_opts = None
    if not args.no_stars:
        star_opts = {"hst_epoch": stars.HST_EPOCH, "lsst_epoch": stars.LSST_EPOCH,
                     "radius_arcsec": stars.MIN_RADIUS_ARCSEC}
    images = load_images(config, args.limit, star_opts)  # sweep.py: filename order, val dataset class
    n_all = len(images)
    nb = n_all // 8
    n = nb * 8  # the batch-of-8 conditions use the first n images; the rest only t1 / eval
    print(f"{n_all} validation images, {nb} batches of 8 ({n_all - n} left over)")
    spectra = fine_structure.Spectra()
    ctx = [mm.Image(im, spectra, hr_floor) for im in images]
    hst_sig_mv = 1e3 * float(np.median([c.sig_v for c in ctx]))
    lr_all = torch.stack([im["lr"] for im in images])[:, None]
    real = torch.stack([CROP(im["hst"][None])[0] for im in images])
    cond = torch.stack([CROP(im["hsc_hr"][None])[0] for im in images])
    seg = torch.stack([CROP(im["seg"][None])[0] for im in images])
    saturation = float(to_physical(np.full((1, 768, 768), SATURATION_LOG), hr_floor)[0, 0, 0])
    bumps, base2, base3 = [], [], []
    for i, c in enumerate(ctx):
        bump, b2, b3 = lr_bumps(cond[i].numpy(), lr_floor, c.sky)
        bumps.append(bump)
        base2.append(b2)
        base3.append(b3)
    sky_bump2, sky_bump3 = float(np.nanmean(base2)), float(np.nanmean(base3))
    mm.write(top / "hst.csv", [{"image": c.name, "sig_v": c.sig_v, "sig_njy": c.sig_njy,
                                "n_hst5": len(c.cat5), "n_hst3": len(c.cat3), "lr_max": c.lr_max,
                                "sky_share": float(c.sky.mean()), "lsst_bump2_share": base2[i],
                                **{f"hst_{k}": v for k, v in c.hst_lattice.items()}}
                               for i, c in enumerate(ctx)])
    if keep:
        np.save(top / "first_hst.npy", real[:keep].numpy().astype(np.float16))
        np.save(top / "first_cond.npy", cond[:keep].numpy().astype(np.float16))
        np.save(top / "first_seg.npy", (seg[:keep] > 0).numpy())
        (top / "first_names.txt").write_text("\n".join(c.name for c in ctx[:keep]) + "\n")
    base = [list(range(8 * b, 8 * b + 8)) for b in range(nb)]
    singles = [[i] for i in range(n_all)]
    tail = [[i] for i in range(n, n_all)]
    lr_recal = mm.recal_batches(config, "val", 0, lr_all)
    ref = perfect(noise, real, seg, device) if noise is not None and not args.light else None

    def process(path, out):
        t_start = time.time()
        out.mkdir(parents=True, exist_ok=True)
        gen = make_generator(config).to(device)
        disc = make_discriminator(config).to(device)
        if noise is not None:
            noise.attach(gen)  # [NOISE] source = learned: this checkpoint's own noise layer
        step = -1
        if not args.random_weights:
            state = load_state(Path(path), config)  # refuses another generator / norm / floors
            gen.load_state_dict(state["gen"])
            disc.load_state_dict(state["patch_gan"])
            step = int(state.get("step", -1))
            del state
        mm.set_mode(disc, True, False)
        rng = np.random.default_rng(0)
        per_image, per_batch, summary, false_all = [], [], [], []
        arrays, sources_of = {}, {}

        def record(name, sr, batches, note, kind, judge=True):
            """Measure one condition. sr: (N, 600, 600) v units, NaN rows skipped. kind: clean (a
            [NOISE] run's output), noisy (an output with noise in it, painted or added) or noise."""
            t0 = time.time()
            acc = fine_structure.Accumulator(spectra)
            judged = batches if len(batches[0]) == 8 else base
            logit, brows = np.full(n_all, np.nan), []
            if judge:
                logit, brows = mm.judge(disc, sr, real, cond, judged, device)
            rows, sources, false_rows = [], [], []
            for i in range(n_all):
                if torch.isnan(sr[i, 0, 0]):
                    continue
                row, src, _, sr_njy = ctx[i].measure(sr[i].numpy(), hr_floor)
                acc.add(ctx[i].sources, sr_njy, saturation * ctx[i].njy)
                lone = false_sources(ctx[i], sr_njy, bumps[i])
                assert len(lone) == row["n_false5"], (name, ctx[i].name, len(lone), row["n_false5"])
                row["n_falsesky5"] = sum(1 for x in lone if x["on_blank_sky"])
                row["n_falsebright5"] = sum(1 for x in lone if x["aperture_snr"] >= 10)
                rows.append({"condition": name, "step": step, "image": ctx[i].name, "index": i,
                             **row, "fake_logit": logit[i], "lr_max": ctx[i].lr_max})
                sources.extend({"condition": name, **s} for s in src)
                false_rows.extend({"condition": name, **x} for x in lone)
            per_image.extend(rows)
            false_all.extend(false_rows)
            sources_of[name] = sources
            for r in brows:
                per_batch.append({"condition": name, "batch": r["batch"], "adv": r["adv"],
                                  "d_loss": r["d_loss"],
                                  "members": " ".join(str(i) for i in r["members"])})
            fine = acc.result()
            q = np.full(n_all, np.nan)
            for x in rows:
                q[x["index"]] = x["q"]
            bright = [s for s in sources if s["hst_snr"] > 10]
            size = np.array([s["ln_size"] for s in bright], dtype=float)
            ratio = np.array([s["sr_flux"] / s["hst_flux"] for s in bright], dtype=float)

            def col(key):
                return np.array([x[key] for x in rows], dtype=float)

            def med(key):
                return float(np.nanmedian(col(key)))

            adv = np.array([r["adv"] for r in brows])
            dls = np.array([r["d_loss"] for r in brows])
            qf = q[np.isfinite(q)]
            blank = [x for x in false_rows if x["on_blank_sky"]]
            s = {
                "run": run_name, "norm": norm, "noise_run": int(noise is not None), "kind": kind,
                "checkpoint": Path(path).name, "step": step, "condition": name, "note": note,
                "n_images": len(rows),
                "q_median": med("q"), "q_p16": float(np.percentile(qf, 16)),
                "q_p84": float(np.percentile(qf, 84)),
                "smooth_share": float(np.mean(qf < mm.SMOOTH_Q)), "noisy_share": float(np.mean(qf > 1.3)),
                "q_within_batch_icc": mm.icc(q, judged) if nb > 1 else np.nan,
                "q_hf_median": med("q_hf"), "dsky_median": med("dsky"),
                "dsky_p05": float(np.percentile(col("dsky"), 5)),
                "dsky_p95": float(np.percentile(col("dsky"), 95)),
                **{f"a{p}_median": med(f"a{p}") for p in mm.PERIODS}, "a_le48_median": med("a_le48"),
                "lattice_over_hst": med("a_le48") / hst_sig_mv,
                "a24_over_hst": med("a24") / hst_sig_mv,
                "false5_per_image": float(col("n_false5").mean()),
                "false5_median": med("n_false5"),
                "false5_p95": float(np.percentile(col("n_false5"), 95)),
                "false5_max": float(col("n_false5").max()),
                "false5_ge10_share": float((col("n_false5") >= 10).mean()),
                "falsesky5_per_image": float(col("n_falsesky5").mean()),
                "falsesky5_median": med("n_falsesky5"),
                "falsebright5_per_image": float(col("n_falsebright5").mean()),
                "falsesky_on_bump2": float(np.mean([x["lsst_bump_snr"] >= 2 for x in blank])) if blank else np.nan,
                "falsesky_on_bump3": float(np.mean([x["lsst_bump_snr"] >= 3 for x in blank])) if blank else np.nan,
                "sky_on_bump2": sky_bump2, "sky_on_bump3": sky_bump3,
                "sr5_per_image": float(col("n_sr5").mean()),
                "hst5_per_image": float(col("n_hst5").mean()),
                "miss5_share": float(col("n_miss5").sum() / max(col("n_hst5").sum(), 1)),
                "ln_size_median": float(np.nanmedian(size)) if np.isfinite(size).any() else np.nan,
                "matched_share": float(np.mean(np.isfinite(size))) if len(size) else np.nan,
                "flux_ratio_median": float(np.nanmedian(ratio)) if len(ratio) else np.nan,
                **by_brightness(sources),
                "T_band": fine["T_band"], "T_band_lo": fine["T_band_lo"],
                "T_band_hi": fine["T_band_hi"], "R_band": fine["R_band"], "k50": fine["k50"],
                "saturated_fraction": fine["saturated_fraction"],
                "blown_fraction": fine["blown_fraction"],
                "blown_or_saturated": fine["saturated_fraction"] + fine["blown_fraction"],
                "l1": float(col("l1").mean()), "seg_l1": float(np.nanmean(col("seg_l1"))),
                "adv_mean": float(adv.mean()) if len(adv) else np.nan,
                "adv_ge_3p5_share": float((adv >= 3.5).mean()) if len(adv) else np.nan,
                "d_loss_mean": float(dls.mean()) if len(dls) else np.nan,
            }
            gates = mm.GATES if kind == "noisy" else GATES_CLEAN
            failed = [k for k, lo, hi in gates if not (np.isfinite(s[k]) and lo <= s[k] <= hi)]
            s["score"] = s["T_band"] if not failed and kind != "noise" else float("nan")
            s["gates_failed"] = " ".join(failed)
            s["seconds"] = time.time() - t0
            summary.append(s)
            print(f"  {name:11s} q {s['q_median']:.2f} | a24 {s['a24_median']:5.1f} mv | false "
                  f"{s['false5_per_image']:5.1f}/img (median {s['false5_median']:.0f}; blank sky "
                  f"{s['falsesky5_per_image']:.1f}) missed {s['miss5_share']:.2f} | size "
                  f"{s['ln_size_median']:+.3f} flux {s['flux_ratio_median']:.2f} | T {s['T_band']:.3f} "
                  f"blown {s['blown_fraction']:.3f} | L1 {s['l1']:.4f} adv {s['adv_mean']:.2f} "
                  f"({s['seconds']:.0f} s)", flush=True)
            if keep and name in KEPT:
                np.save(out / f"sr_{name}.npy", sr[:keep].numpy().astype(np.float16))

        def base_condition(name, sr, batches, note):
            """A generator pass: clean for a [NOISE] run (the discriminator never saw it bare)."""
            arrays[name] = sr
            if noise is None:
                record(name, sr, batches, note, "noisy")
            else:
                record(name, sr, batches, note, "clean", judge=False)

        def noisy_condition(of, kind="sky"):
            sr, share = noised(noise, arrays[of], real, seg, kind, device)
            what = {"sky": "its own target's sky noise, as in training",
                    "tpl": "template noise at the default sigma (predict.py --noise hst)"}[kind]
            record(f"{of}+{kind}", sr, base if of.startswith("t8") else singles,
                   f"{of} plus {what}; real-sky share of the noise {share:.4f}", "noisy")

        # ---- train mode, batches of 8
        mm.set_mode(gen, True, True)
        base_condition("t8_k0", mm.run(gen, lr_all, base, 1000, device), base,
                       "train mode, batch 8, dropout draw")
        if not args.light:
            base_condition("t8_k1", mm.run(gen, lr_all, base, 2000, device), base,
                           "train mode, batch 8, another dropout draw")
            table = np.array(base)
            for j in range(8):  # every image keeps its batch position, hence its dropout mask
                table[:, j] = table[rng.permutation(nb), j]
            mates = table.tolist()
            base_condition("t8_r1", mm.run(gen, lr_all, mates, 1000, device), mates,
                           "as t8_k0 (same dropout masks), other batch-mates")
            if batch_norm:
                mm.set_mode(gen, True, False)
                base_condition("t8_nd", mm.run(gen, lr_all, base, None, device), base,
                               "batch 8, dropout off")
        # ---- train mode at batch size 1
        mm.set_mode(gen, True, True)
        base_condition("t1_k0", mm.run(gen, lr_all, singles, list(range(n_all)), device), singles,
                       "train mode, batch 1, dropout draw")  # sweep.py's seeds
        if not args.light:
            base_condition("t1_k1", mm.run(gen, lr_all, singles, [i + 1000 for i in range(n_all)],
                                           device), singles, "train mode, batch 1, another dropout draw")
            if batch_norm:
                mm.set_mode(gen, True, False)
                base_condition("t1_nd", mm.run(gen, lr_all, singles, None, device), singles,
                               "batch 1, dropout off")
        # ---- eval mode
        mm.set_mode(gen, False, False)
        sr_ev = mm.run(gen, lr_all, base + tail, None, device)
        base_condition("ev", sr_ev, base, "eval mode" + (", stored running statistics" if batch_norm
                                                         else " (instance norm: dropout off)"))
        k8 = min(8, n_all)
        same = float((mm.run(gen, lr_all, singles[:k8], None, device)[:k8] - sr_ev[:k8]).abs().max())
        audit = []
        if batch_norm and not args.light:
            mm.record_shapes(gen, lr_all[:8], device)
            audit += mm.bn_audit(gen, lr_all, base, device, "eval vs stored")
            g2 = mm.recalibrated(gen, lr_recal, False, device)
            mm.set_mode(g2, False, False)
            base_condition("ev_rn", mm.run(g2, lr_all, base + tail, None, device), base,
                           f"eval mode, statistics re-measured over {8 * len(lr_recal)} validation "
                           "LR cutouts, dropout off")
            del g2
        # ---- with noise added ([NOISE] runs)
        if noise is not None:
            for of in ("t8_k0", "t1_k0") if args.light else ("t8_k0", "t1_k0", "ev"):
                noisy_condition(of)
            if not args.light:
                noisy_condition("t1_k0", "tpl")
            sr, share = noised(noise, real, real, seg, "blank", device)
            record("noise_sky", sr, singles, "the sky noise alone on an empty image; real-sky "
                   f"share {share:.4f}", "noise", judge=False)
        if ref is not None:
            record("ref_clean", ref, singles, "no model: the HST target without its far-sky noise "
                   "(a perfect clean prediction)", "clean", judge=False)
            sr, share = noised(noise, ref, real, seg, "sky", device)
            record("ref+sky", sr, singles, "no model: the perfect stand-in plus its target's sky "
                   "noise, judged by this checkpoint's discriminator", "noisy")

        # ---- how much the image changes between conditions
        pairs = []
        wanted = [("t8_k0", "t8_k1", "two dropout draws, batch 8"),
                  ("t1_k0", "t1_k1", "two dropout draws, batch 1"),
                  ("t8_k0", "t8_r1", "other batch-mates, same dropout masks"),
                  ("t8_nd", "t1_nd", "batch 8 against batch 1, dropout off"),
                  ("t1_nd", "ev", "batch 1 against eval mode, dropout off"),
                  ("ev", "ev_rn", "eval mode, stored against re-measured statistics"),
                  ("t8_k0", "t1_k0", "batch 8 against batch 1 (other dropout masks too)"),
                  ("t1_k0", "ev", "batch 1 with dropout against eval mode")]
        for a, b, text in wanted:
            if a in arrays and b in arrays:
                pairs.append({"a": a, "b": b, "what": text,
                              **change(arrays[a], arrays[b], ctx, sources_of[a], sources_of[b])})

        mm.write(out / "per_image.csv", per_image)
        mm.write(out / "summary.csv", summary)
        mm.write(out / "batches.csv", per_batch)
        mm.write(out / "false_sources.csv", false_all)
        mm.write(out / "pairs.csv", pairs)
        mm.write(out / "bn_audit.csv", audit)
        if not args.light:
            mm.write(out / "sources.csv", [s for rows in sources_of.values() for s in rows])
        settings = {**vars(args), "checkpoint": str(path), "step": step, "n_images": n_all,
                    "run": run_name, "norm": norm, "noise": noise is not None,
                    "hst_sky_sigma_mv": hst_sig_mv, "eval_batch1_vs_batch8_max_abs_v": same,
                    "seconds": time.time() - t_start}
        (out / "settings.json").write_text(json.dumps(settings, indent=1))

        # ---- the tables to read first
        L = []

        def say(text=""):
            print(text)
            L.append(text)

        S = {s["condition"]: s for s in summary}
        say(f"{run_name}, {Path(path).name} (step {step}); norm {norm}; noise separation "
            f"{'on' if noise else 'off'}; {n_all} validation images; HST sky sigma {hst_sig_mv:.0f} mv")
        say(f"eval output of the same image at batch 1 and in a batch of 8 differs by at most {same:.1e} v")
        say("\nA. As trained (train mode, batches of 8): compare with the run's Comet validation curves")
        say(f"   L1 {S['t8_k0']['l1']:.4f}, segmap L1 {S['t8_k0']['seg_l1']:.4f}"
            + (f"; with its target's noise: adversarial {S['t8_k0+sky']['adv_mean']:.2f}, "
               f"discriminator loss {S['t8_k0+sky']['d_loss_mean']:.2f}, sky noise / HST "
               f"{S['t8_k0+sky']['q_median']:.2f}" if "t8_k0+sky" in S
               else f"; adversarial {S['t8_k0']['adv_mean']:.2f}, discriminator loss "
               f"{S['t8_k0']['d_loss_mean']:.2f}"))
        head = (f"   {'':11s} {'sky noise':>9s} {'grid 24px':>10s} {'false 5-sigma per image':>32s} "
                f"{'missed':>6s} {'size':>7s} {'flux':>5s} {'fine T':>6s} {'blown':>6s}")
        sub = (f"   {'condition':11s} {'/ HST':>9s} {'mv (/HST)':>10s} {'mean (median) blank / bright':>32s} "
               f"{'share':>6s} {'ln':>7s} {'ratio':>5s} {'':>6s} {'+ sat':>6s}")

        def line(c):
            s = S[c]
            fine = "     -" if c.startswith("ref") else f"{s['T_band']:6.3f}"  # module docstring
            return (f"   {c:11s} {s['q_median']:9.2f} {s['a24_median']:5.1f} ({s['a24_over_hst']:.2f}) "
                    f"{s['false5_per_image']:8.1f} ({s['false5_median']:3.0f}) {s['falsesky5_per_image']:6.1f} /"
                    f"{s['falsebright5_per_image']:5.1f}     {s['miss5_share']:6.2f} {s['ln_size_median']:+7.3f} "
                    f"{s['flux_ratio_median']:5.2f} {fine} {s['blown_or_saturated']:6.3f}")

        say("\nB. The output in each mode" + (" (clean: no noise added)" if noise else ""))
        say(head)
        say(sub)
        for c in ("t8_k0", "t8_nd", "t1_k0", "t1_nd", "ev", "ev_rn", "ref_clean"):
            if c in S:
                say(line(c))
        say("   false = SR source at 5 HST sky sigma with no HST 3-sigma source within 5 px; blank = "
            "of those, on HST-blank sky; bright = aperture S/N >= 10")
        if noise is not None:
            say("\nC. With noise added (like for like with a run that paints its own noise)")
            say(head)
            say(sub)
            for c in ("t8_k0+sky", "t1_k0+sky", "ev+sky", "t1_k0+tpl", "ref+sky", "noise_sky"):
                if c in S:
                    say(line(c))
            say("   noise_sky is the noise alone: its false sources are what the added noise brings")
            if "ref+sky" in S:
                say("   ref_clean / ref+sky use no model: a perfect prediction (the HST target without its "
                    "far-sky noise), bare and with sky noise. They show what each column gives when nothing is "
                    "wrong.")
                say(f"   this checkpoint's discriminator on the perfect image plus noise: adversarial "
                    f"{S['ref+sky']['adv_mean']:.2f} (its own generator's output plus noise: "
                    f"{S['t8_k0+sky']['adv_mean']:.2f}; 0.69 = cannot tell from real)")
        say("\nD. HST sources by brightness: share matched / SR flux over HST flux / ln size ratio")
        say(f"   {'condition':11s} " + " ".join(f"{b:>22s}" for b in BIN_TEXT))
        for c in ("t8_k0", "t1_k0", "ev", "ref_clean", "t1_k0+sky", "ref+sky"):
            if c in S:
                s = S[c]
                say(f"   {c:11s} " + " ".join(
                    f"{s[f'match_{b}']:6.2f} /{s[f'flux_{b}']:5.2f} /{s[f'size_{b}']:+6.2f}"
                    for b in BIN_NAMES))
        say("   sources per bin: " + ", ".join(
            f"{text}: {S['t1_k0'][f'n_{b}']}" for b, text in zip(BIN_NAMES, BIN_TEXT, strict=True)))
        say("\nE. False sources on HST-blank sky that sit on a bump of the LSST input "
            f"(blank sky as a whole: {sky_bump2:.2f} at >= 2 sigma, {sky_bump3:.3f} at >= 3 sigma)")
        for c in ("t8_k0", "t1_k0", "ev", "t1_k0+sky", "ref+sky", "noise_sky"):
            if c in S:
                say(f"   {c:11s} {S[c]['falsesky_on_bump2']:.2f} at >= 2 sigma, "
                    f"{S[c]['falsesky_on_bump3']:.2f} at >= 3 sigma "
                    f"(n = {S[c]['falsesky5_per_image'] * S[c]['n_images']:.0f})")
        if pairs:
            say("\nF. How much the same image changes (rms difference in mv: sky / source pixels, median "
                f"over images [95th percentile]; HST sky sigma is {hst_sig_mv:.0f} mv)")
            for p in pairs:
                say(f"   {p['what']:50s} {p['sky_rms_mv_median']:6.2f} [{p['sky_rms_mv_p95']:6.2f}] / "
                    f"{p['src_rms_mv_median']:6.2f} [{p['src_rms_mv_p95']:6.2f}]   flux scatter of S/N > 10 "
                    f"sources {p['ln_flux_scatter']:.3f} (median shift {p['ln_flux_median']:+.3f})")
        if audit:
            say("\nG. BatchNorm in eval mode: variance of each layer's input over its stored running "
                "variance (1 = the stored statistics describe what the layer sees)")
            say("   " + ", ".join(f"{mm.short(r['layer'])} {r['var_ratio_median']:.2f}" for r in audit))
        (out / "scorecard.txt").write_text("\n".join(L) + "\n")
        print(f"{path}: done in {time.time() - t_start:.0f} s -> {out}", flush=True)
        return summary

    for path in args.checkpoint:
        sub = top / Path(path).stem
        if (sub / "summary.csv").exists():
            print(f"{path}: {sub / 'summary.csv'} exists, skipped")
            continue
        rows = process(path, sub)
        mm.write(top / "all_summary.csv", rows, mode="a")


if __name__ == "__main__":
    main()
