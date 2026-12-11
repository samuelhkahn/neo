# NEO: Photometric Super-Resolution for Improving Galaxy Morphological Measurements using Conditional Generative Adversarial Networks

**Astronomical image super-resolution using conditional GANs**

NEO enhances ground-based telescope imagery to approach space-based resolution using a Pix2Pix conditional GAN architecture. It was developed to translate images from the Hyper Suprime-Cam (HSC) on the Subaru Telescope to match the resolution of the Hubble Space Telescope (HST), achieving a **6x super-resolution** factor.

---

## Overview

Ground-based telescopes are limited by atmospheric seeing, producing images with lower spatial resolution compared to space-based observatories. NEO bridges this gap by learning the mapping from low-resolution (HSC) to high-resolution (HST) astronomical images using deep learning.

### Key Features

- **6x Super-Resolution**: Upscales 128x128 ground-based images to 768x768 space-quality resolution
- **U-Net Generator**: Encoder-decoder architecture with skip connections for preserving spatial information
- **Sub-Pixel Convolution**: PixelShuffle upsampling (3x then 2x) for artifact-free resolution enhancement
- **PatchGAN Discriminator**: Classifies image patches as real/fake to encourage high-frequency detail
- **Multi-Component Loss Function**: Combines 4 complementary loss terms for physically meaningful outputs

### Loss Function Components

| Loss | Purpose | Description |
|------|---------|-------------|
| **BCE Adversarial** | Realism | PatchGAN discriminator ensures generated images look realistic |
| **L1 Reconstruction** | Pixel accuracy | Direct pixel-wise comparison with ground truth |
| **VGG-19 Perceptual** | Feature similarity | Multi-scale feature matching using pretrained VGG-19 |
| **Segmentation-Masked L1** | Source emphasis | Weighted reconstruction that prioritizes detected astronomical sources |

> **Note:** A wavelet scattering loss (via Kymatio) is implemented in the codebase but was set to zero (`lambda_scattering = 0.0`) in the final experiments and is not part of the published loss function.

---

## Project Structure

```
neo/
├── __init__.py              # Package metadata and version
├── pix2pix.py               # Pix2Pix GAN: training/validation logic, loss computation
├── log_figure.py            # Comet ML figure logging utilities
├── models/
│   ├── __init__.py           # Model exports
│   ├── generator.py          # U-Net generator with PixelShuffle upsampling
│   ├── patchgan.py           # PatchGAN discriminator
│   ├── down_sample_conv.py   # Strided conv blocks (encoder + discriminator)
│   ├── up_sample_conv.py     # Transpose conv blocks (decoder)
│   ├── vgg19.py              # VGG-19 feature extractor
│   └── vgg19_loss.py         # VGG perceptual loss module
├── data/
│   ├── __init__.py           # Data exports
│   ├── extract_sample.py     # Extract paired HSC/HST cutouts via WCS alignment
│   ├── filter_samples.py     # Quality-filter cutouts by log-intensity range
│   ├── dataset.py            # HST/HSC paired FITS dataset with transforms
│   └── collate_fn.py         # Batch collation with NaN/Inf filtering
└── configs/
    └── example.ini           # Example training configuration

train.py                      # Main training entry point
requirements.txt              # Python dependencies
```

---

## Results

We evaluate NEO on paired HSC/HST observations in the COSMOS field. NEO super-resolves ground-based HSC images (i-band, 0.168"/px, PSF FWHM ~1.3") to match space-based HST resolution (F814W, 0.03"/px, PSF FWHM ~0.09"), trained on ~1.5M cutout pairs with a 20% validation split.

### Morphological Parameter Recovery

We measure galaxy morphological parameters on NEO outputs and compare against HST ground truth. NEO substantially reduces systematic biases relative to the original HSC images across both single-exposure and mosaic settings. Bold indicates better performance.

**Metrics:**
- **B&#772;** (Mean Relative Bias): B&#772;<sub>p</sub> = (M<sub>p,X</sub> - M<sub>p,HST</sub>) / M<sub>p,HST</sub> — fractional deviation from HST ground truth (closer to 0 is better). Used for R<sub>e</sub>, FWHM, and C<sub>75/25</sub>.
- **B&#772;<sub>q</sub>** (Absolute Bias): B<sub>q</sub> = M<sub>q,X</sub> - M<sub>q,HST</sub> — direct difference for axis ratio (closer to 0 is better).
- **S** (Orientation Similarity): S = 1 - |Sc(u&#770;<sub>NEO</sub>, u&#770;<sub>HST</sub>)| — cosine similarity between galaxy orientation unit vectors (closer to 0 is better).

**Parameters:** R<sub>e</sub> = effective radius (galaxy size), FWHM = full-width at half-maximum, q = axis ratio (ellipticity), C<sub>75/25</sub> = concentration (ratio of radii enclosing 75% and 25% of light).

| Source | Mode | B&#772;<sub>R<sub>e</sub></sub> | B&#772;<sub>FWHM</sub> | B&#772;<sub>q</sub> | B&#772;<sub>C<sub>75/25</sub></sub> | S (Orientation) |
|--------|------|---|---|---|---|---|
| **NEO** | single | **0.04 &pm; 0.30** | **-0.02 &pm; 0.06** | **0.03 &pm; 0.04** | **8.70 &pm; 0.11 &times;10<sup>-3</sup>** | **5.60 &pm; 0.10 &times;10<sup>-4</sup>** |
| **NEO** | mosaic | **0.11 &pm; 0.15** | **0.04 &pm; 0.05** | **0.03 &pm; 0.04** | **0.09 &pm; 0.11** | **1.54 &pm; 0.06 &times;10<sup>-3</sup>** |
| HSC | single | 0.72 &pm; 0.18 | 0.82 &pm; 0.05 | 0.11 &pm; 0.14 | -0.20 &pm; 0.11 | 6.6 &pm; 0.17 &times;10<sup>-3</sup> |
| HSC | mosaic | 0.65 &pm; 0.98 | 0.13 &pm; 0.24 | 0.11 &pm; 0.14 | 0.11 &pm; 0.11 | 0.01 &pm; 0.18 |

### PSF Recovery

The NEO effective PSF (ePSF) closely approximates the HST ePSF structure, reproducing both the central core and diffraction spikes. Encircled energy differences are within 5% at a 4-pixel radius.

---

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended, 16GB+ VRAM)
- FITS image data (HST and HSC paired cutouts)

### Setup

```bash
# Clone the repository
git clone <repo-url> neo
cd neo

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Environment Variables

Set your Comet ML API key for experiment tracking:

```bash
export COMET_ML_ASTRO_API_KEY="your-api-key-here"
```

---

## Usage

### Data Preparation

Before training, you need to generate paired HSC/HST cutouts from the full mosaic images. Two scripts in `neo/data/` handle this:

1. **Extract cutouts** (`neo/data/extract_sample.py`): Randomly samples pixel coordinates in the HSC mosaic, validates each location against an HST/HSC overlap mask (ensuring full coverage in both surveys), then uses WCS coordinate transforms to extract the corresponding HST cutout at the same sky position. Writes paired FITS files with matching filenames.

   ```bash
   python neo/data/extract_sample.py
   ```

   Before running, update the paths in `main()` to point to your HSC mosaic, HST mosaic, and overlap mask FITS files. The overlap mask can be generated with `get_hst_hsc_mask.py` (in the repository root), which uses `reproject_interp` to project the HST footprint onto the HSC pixel grid.

2. **Filter cutouts** (`neo/data/filter_samples.py`): Quality-filters the extracted samples by computing `log(sum of pixels)` on each HST cutout and keeping only those within a specified range (default: 2 < log(sum) < 7). This discards near-empty background cutouts and overly bright/saturated ones. Accepted pairs are copied to `filtered/` subdirectories.

   ```bash
   python neo/data/filter_samples.py
   ```

3. **Split into train/val**: Organize the filtered cutouts into train and validation directories. File names must match between HST and HSC directories.

   ```
   data/
   ├── hst_train/       # HST training cutouts (600x600 FITS)
   ├── hsc_train/       # HSC training cutouts (100x100 FITS)
   ├── hst_val/         # HST validation cutouts
   └── hsc_val/         # HSC validation cutouts
   ```

### Training

1. **Create a configuration file** (see `neo/configs/example.ini` for a template):

   ```ini
   [DEFAULT]
   hst_path_train = /path/to/hst_train
   hsc_path_train = /path/to/hsc_train
   hst_path_val = /path/to/hst_val
   hsc_path_val = /path/to/hsc_val
   ```

2. **Run training**:

   ```bash
   python train.py neo/configs/example.ini
   ```

   With PyTorch 2.6 or later, set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` before training a new model. `torchlayers.build`, which sets up the new generator, reloads it with `torch.load`, and since PyTorch 2.6 `torch.load` refuses whole pickled modules by default.

3. **Monitor training** on Comet ML. The following metrics are logged:
   - Generator / Discriminator loss (train + validation)
   - VGG perceptual loss
   - L1 reconstruction loss
   - Segmentation-weighted reconstruction loss
   - Visual comparisons (HSC input, generated SR, ground truth HST, residuals)

### Model Checkpoints

Checkpoints are saved to the `models/` directory at the interval specified by `save_steps` in the config:

- `gen_pix2pixsr_<model_name>_checkpoint_<step>.pt` — Generator
- `patchgan_pix2pixsr_<model_name>_checkpoint_<step>.pt` — Discriminator

These files hold whole pickled modules. Load your own with `torch.load(path, weights_only=False)`, which PyTorch 2.6 and later require for them, and only load files you trust.

### Inference with the trained model from the paper

The generator used in the paper is archived with this release on Zenodo as `neo_generator_step500000_state_dict.pt` (training step 500,000; see [Citation](#citation)). It is a plain PyTorch `state_dict` for `neo.models.Pix2PixGenerator`:

```python
import numpy as np
import torch
from neo.models import Pix2PixGenerator

gen = Pix2PixGenerator(in_channels=1, out_channels=1)
with torch.no_grad():
    gen.eval()
    gen(torch.zeros(1, 1, 128, 128), identity_map=True)  # torchlayers creates the sub-pixel convolutions on the first call
state = torch.load("neo_generator_step500000_state_dict.pt", map_location="cpu", weights_only=True)
gen.load_state_dict(state)
gen.train()  # the paper's images were made in training mode (see the notes below)


def super_resolve(hsc, a=1000.0):
    """100x100 HSC i-band cutout -> 600x600 image at 0.028"/px, in the pixel units of the HST F814W training cutouts."""
    x = np.clip(hsc, 0, np.percentile(hsc, 99.999))
    x = np.log10(a * x + 1) / np.log10(a + 1) - 1        # DS9 log scaling, shifted down by 1
    x = np.pad(x.astype(np.float32), 14, mode="reflect")  # 128x128 input
    with torch.no_grad():
        y = gen(torch.from_numpy(x)[None, None], identity_map=True)
    y = y[0, 0, 84:684, 84:684].double().numpy()         # central 600x600 of the 768x768 output
    return ((a + 1) ** (y + 1) - 1) / a                   # undo the scaling
```

Notes:

- **Training mode.** The paper's images were made with the generator in training mode, as in pix2pix. None of the original inference scripts switched it out of that mode, and rerunning it in training mode reproduces the paper's stored outputs. Batch normalisation then uses the statistics of the input batch (one cutout per batch for the cutout results, two windows per batch for the mosaics), and the dropout in the first three decoder blocks stays on. Two calls on the same cutout therefore differ slightly, by about 0.02 to 0.03 rms in the scaled units. In eval mode the generator uses its running batch-norm statistics, and its images differ from the paper's by two to three times as much.
- **Decoder activation.** `UpSampleConv` creates a ReLU but does not apply it. The model was trained and used that way, and applying the ReLU moves the output far from the paper's images.

---

## Data Processing Pipeline

### Intensity Scaling

NEO uses **DS9 logarithmic scaling** (the default and recommended transform) to normalize astronomical image intensities:

```
scaled = log10(a * x + 1) / log10(a + 1)
```

where `a = 1000`. This compresses the large dynamic range of astronomical images while preserving both bright sources and faint extended emission.

### Image Preprocessing

1. **Load** FITS cutouts from paired HST/HSC directories
2. **Augment** with random horizontal/vertical flips
3. **Center crop** to 600x600 (HST) and 100x100 (HSC)
4. **Apply** DS9 intensity scaling
5. **Pad** with reflective padding to 768x768 (HST) and 128x128 (HSC)
6. **Extract** source segmentation maps using SEP (Source Extractor Python)

### Collation & Filtering

The custom `collate_fn` filters out:
- Corrupted FITS files (returns `None`)
- Images with NaN or Inf pixel values
- Images with unexpected spatial dimensions

---

## Architecture Details

### Generator (U-Net + PixelShuffle)

```
Input (1, 128, 128)
  │
  ├─ Encoder: 7 DownSampleConv blocks
  │   C64 → C128 → C256 → C512 → C512 → C512 → C512
  │   (each halves spatial dimensions via stride-2 conv)
  │
  ├─ Decoder: 7 UpSampleConv blocks with skip connections
  │   CD512 → CD512 → CD512 → C256 → C128 → C64 → C32
  │   (each doubles spatial dimensions via transpose conv)
  │   (first 3 use 50% dropout for regularization)
  │
  ├─ PixelShuffle: 3x then 2x upsampling (128 → 384 → 768)
  │
  └─ Final: 1x1 Conv → Tanh
Output (1, 768, 768)
```

### Discriminator (PatchGAN)

```
Input: concat(image, condition) → (2, 600, 600)
  │
  ├─ 4 DownSampleConv blocks: C64 → C128 → C256 → C512
  │
  └─ 1x1 Conv → spatial logit map
Output: (1, H', W') patch predictions
```

---

## Configuration Reference

All training hyperparameters are set via an INI config file. See `neo/configs/example.ini` for a complete example.

| Section | Key | Description | Default |
|---------|-----|-------------|---------|
| `DEFAULT` | `hst_path_train` | Path to HST training FITS directory | `/path/to/hst/train` |
| `DEFAULT` | `hsc_path_train` | Path to HSC training FITS directory | `/path/to/hsc/train` |
| `DEFAULT` | `hst_path_val` | Path to HST validation FITS directory | `/path/to/hst/val` |
| `DEFAULT` | `hsc_path_val` | Path to HSC validation FITS directory | `/path/to/hsc/val` |
| `HST_DIM` | `hst_dim` | HST image dimension (before padding) | `600` |
| `HSC_DIM` | `hsc_dim` | HSC image dimension (before padding) | `100` |
| `BATCH_SIZE` | `batch_size` | Training batch size | `8` |
| `GAN_STEPS` | `gan_steps` | Total training steps | `2000000` |
| `SAVE_STEPS` | `save_steps` | Checkpoint save frequency | `25000` |
| `DISPLAY_STEPS` | `display_steps` | Logging/visualization frequency | `25` |
| `LR` | `lr` | Generator learning rate | `0.0002` |
| `DISC_LR` | `disc_lr` | Discriminator learning rate | `0.00002` |
| `LAMBDA_RECON` | `lambda_recon` | L1 reconstruction loss weight | `200` |
| `LAMBDA_SEGMAP` | `lambda_segmap` | Segmentation-masked L1 weight | `200` |
| `LAMBDA_VGG` | `lambda_vgg` | VGG perceptual loss weight | `1` |
| `LAMBDA_SCATTERING` | `lambda_scattering` | Scattering loss weight (set to 0 in final experiments) | `0.0` |
| `LAMBDA_ADV` | `lambda_adv` | Adversarial loss weight | `1` |
| `DISC_UPDATE_FREQ` | `disc_update_freq` | Steps between discriminator updates | `1` |
| `GEN_UPDATE_FREQ` | `gen_update_freq` | Steps between generator updates | `1` |
| `DATA_AUG` | `data_aug` | Enable data augmentation | `False` |
| `VGG_LOSS_WEIGHTS` | `vgg_loss_weights` | Per-VGG-layer loss weights | `[0.0,1.0,1.0,0.0,0.0]` |

---

## Dependencies

Core requirements:

- **PyTorch** (>= 1.9) — Deep learning framework
- **torchvision** — VGG-19 pretrained model, image transforms
- **torchlayers** — PixelShuffle convolution modules
- **kymatio** — Wavelet scattering transform
- **comet-ml** — Experiment tracking and visualization
- **astropy** — FITS file I/O and image normalization
- **sep** — Source Extractor (Python) for segmentation maps
- **scikit-image** — Gaussian filtering
- **scikit-learn** — Min-max scaling
- **opencv-python** — Image resizing utilities
- **matplotlib** — Figure generation for logging
- **reproject** — HST footprint on the HSC pixel grid (`get_hst_hsc_mask.py`)

---

## Citation

If you use this code or the trained model, please cite the paper:

> Kahn, S., Hausen, R., Bretonnière, H., Drakos, N. E., & Robertson, B. E. (2026). Neo: Photometric Super-Resolution for Improving Galaxy Morphological Measurements using Conditional Generative Adversarial Networks. *The Astrophysical Journal*, accepted.

Release v1.0.0 of this repository and the trained generator are archived on Zenodo. The paper's Data Availability section gives the DOI.

---

## License

This project is licensed under the terms of the MIT license.
