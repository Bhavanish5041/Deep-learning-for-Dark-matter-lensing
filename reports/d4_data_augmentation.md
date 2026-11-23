# D4 Dihedral Data Augmentation for Strong Gravitational Lens Finding

**Repository:** `~/strong-lens-finding`  
**Module:** [`src/data/augmentation.py`](file:///home/bhavanish/strong-lens-finding/src/data/augmentation.py)  
**Tests:** [`tests/test_augmentation.py`](file:///home/bhavanish/strong-lens-finding/tests/test_augmentation.py)  
**Status:** Implemented, tested, and integrated into dataset and training pipelines.

---

## 1. Physical & Astronomical Rationale

In wide-field astronomical imaging surveys like the Subaru Hyper Suprime-Cam (HSC) Strategic Program, strong gravitational lens systems do not possess a preferred celestial orientation:
- **Isotropy of Cosmic Alignments:** Deflector galaxy orientations (major axis position angles) and external cosmological tidal shear vectors are distributed isotropically on the celestial sphere.
- **Instrument Rotator Arbitrariness:** The telescope roll angle and instrument field rotator position at the time of exposure are arbitrary relative to the morphology of any specific background lensed source.
- **Physical Invariance:** The optical and gravitational physics governing image formation (light deflection, magnification, surface brightness conservation) are invariant under 2D spatial rotations and coordinate parity inversions (reflections).

Consequently, observing a strong lens system rotated by $90^\circ, 180^\circ, 270^\circ$ or reflected across an axis produces a physically valid, plausible realization of strong gravitational lensing.

---

## 2. Mathematical Definition of the Eight $D_4$ Transformations

The dihedral group of order 8, denoted $\mathbb{D}_4$, is the symmetry group of the square. It consists of 4 pure rotations and 4 reflections:

$$\mathbb{D}_4 = \langle r, s \mid r^4 = e, \; s^2 = e, \; srs = r^{-1} \rangle$$

where $r$ is a $90^\circ$ counter-clockwise rotation and $s$ is a horizontal reflection.

In our discrete pixel cutout representation of shape $(C, H, W)$ on a grid $(y, x)$:

| Index | Transformation Name | Group Element | Coordinate Mapping $(y, x) \to$ | PyTorch Implementation (dims `[-2, -1]`) |
| :---: | :--- | :---: | :---: | :--- |
| **0** | **Identity** | $e$ | $(y, x)$ | `tensor.clone()` |
| **1** | **Rotation 90° CCW** | $r$ | $(-x, y)$ | `torch.rot90(tensor, k=1, dims=[-2, -1])` |
| **2** | **Rotation 180°** | $r^2$ | $(-y, -x)$ | `torch.rot90(tensor, k=2, dims=[-2, -1])` |
| **3** | **Rotation 270° CCW** | $r^3$ | $(x, -y)$ | `torch.rot90(tensor, k=3, dims=[-2, -1])` |
| **4** | **Horizontal Reflection** | $s$ | $(y, -x)$ | `torch.flip(tensor, dims=[-1])` |
| **5** | **Diagonal Reflection** | $s \cdot r$ | $(x, y)$ | `torch.rot90(torch.flip(tensor, dims=[-1]), k=1, dims=[-2, -1])` |
| **6** | **Vertical Reflection** | $s \cdot r^2$ | $(-y, x)$ | `torch.flip(tensor, dims=[-2])` |
| **7** | **Anti-Diagonal Reflection**| $s \cdot r^3$ | $(-x, -y)$ | `torch.rot90(torch.flip(tensor, dims=[-1]), k=3, dims=[-2, -1])` |

---

## 3. Implementation Guarantees & Constraints

### 1. Zero Interpolation or Flux Blurring
All operations in [`apply_d4_transform`](file:///home/bhavanish/strong-lens-finding/src/data/augmentation.py#L58-L157) are strictly discrete index permutations. No bilinear, bicubic, or spline interpolation is performed. Every pixel flux value in the raw astronomical cutout is preserved identically, ensuring that noise characteristics, point spread functions (PSF), and photon flux distributions remain uncorrupted.

### 2. Multi-Band Coherence Across Five Channels
A strong lens is characterized by sharp chromatic contrasts (e.g. red elliptical deflector galaxy vs. blue star-forming lensed arcs). Every sample is a 5-channel tensor `(5, 128, 128)`:
- `Channel 0`: HSC-G (475 nm)
- `Channel 1`: HSC-R (620 nm)
- `Channel 2`: HSC-I (770 nm)
- `Channel 3`: HSC-Z (890 nm)
- `Channel 4`: HSC-Y (980 nm)

The transformation index $k \in \{0, \dots, 7\}$ is sampled **once per candidate**, and applied simultaneously across all 5 channels along spatial dimensions `[-2, -1]`. Chromatic alignment, multi-band centroid overlap, and color gradients are 100% preserved.

### 3. Strict Split Isolation & Data Leakage Prevention
Data augmentation is applied **exclusively to the training split**:
- [`StrongLensDataset`](file:///home/bhavanish/strong-lens-finding/src/data/dataset.py#L42-L130) enforces split protection at the runtime level. Attempting to initialize validation or test datasets with `augment_d4=True` or passing an explicit transform immediately raises a `ValueError`.
- [`get_lens_dataloaders`](file:///home/bhavanish/strong-lens-finding/src/data/dataset.py#L204-L260) sets `augment_d4=False` and `transform=None` for both validation and test loaders.
- No transformed copies of validation or test candidates ever exist in memory or on disk.

### 4. On-the-Fly Dynamic Execution
Transformations are computed dynamically in-memory when `__getitem__` is invoked by the PyTorch DataLoader. No duplicate FITS or PNG files are created on disk, preserving storage and directory hygiene.

### 5. Deterministic Reproducibility
[`D4Transform`](file:///home/bhavanish/strong-lens-finding/src/data/augmentation.py#L173-L244) accepts an optional `seed` parameter, creating an isolated pseudo-random generator (`random.Random(seed)`). Seeding the transform guarantees identical augmentation sequences across runs, independent of global random state or multi-threading.

---

## 4. Training Views vs. Physical Candidates

> [!IMPORTANT]
> **Data Augmentation Multiplies Views, NOT Physical Systems:**  
> It is vital to distinguish between **augmented training views** and **independent astrophysical lens systems**:
> - Training split contains **7 real SuGOHI Grade B lens candidates** and **175 candidate negatives**.
> - With 8-fold $\mathbb{D}_4$ symmetry, the training pool provides:
>   - $7 \times 8 = 56$ distinct spatial orientations of positive lenses.
>   - $175 \times 8 = 1,400$ distinct spatial orientations of candidate negatives.
> - While this $8\times$ view multiplication encourages convolutional feature extractors to learn rotation- and reflection-invariant filters, **the number of independent physical lens galaxies remains strictly 7**.

---

## 5. Scientific Limitations of Small Sample Size ($N_{\text{pos}} = 7$)

While $\mathbb{D}_4$ augmentation prevents convolutional kernels from overfitting to the arbitrary sky orientation of the 7 positive candidates, it **cannot overcome the fundamental statistical limitations** of a 7-candidate training pool:

1. **Parameter Space Deficit:**  
   Strong lensing depends on a high-dimensional astrophysical parameter space:
   - Deflector velocity dispersion $\sigma_v$ and total halo mass ($M_{200}$).
   - Deflector profile ellipticity ($q$) and core radius ($r_c$).
   - External tidal shear magnitude ($\gamma_{\text{ext}}$) and convergence ($\kappa_{\text{ext}}$).
   - Lens redshift ($z_l$) and source redshift ($z_s$).
   - Background source morphology (clumpy starbursts, exponential disks, dual nuclei, AGN).  
   Seven real systems sample only 7 discrete points in this continuous space. Rotations and reflections do not generate new mass ratios, different Einstein radii, or varied source morphologies.

2. **Deflector Galaxy Idiosyncrasy:**  
   The neural network may still memorize specific un-lensed features of the 7 deflector galaxies (such as peculiar companion galaxies, tidal tails, stellar halos, or distinct color anomalies) rather than generic lensing arcs.

3. **Validation & Test Granularity:**  
   Because validation ($N_{\text{pos}} = 2$) and test ($N_{\text{pos}} = 1$) datasets **must never be augmented**, model evaluation remains subject to the discrete step sizes documented in the baseline audit ($50\%$ recall step size on validation, $100\%$ recall step size on test).

---

## 6. How to Configure and Use

### In Python Code

```python
from src.data.dataset import StrongLensDataset, get_lens_dataloaders
from src.data.augmentation import D4Transform

# 1. Dataset-level configuration
train_ds = StrongLensDataset(
    manifest="data/manifests/splits/train_manifest.csv",
    augment_d4=True,      # Enable D4 dihedral augmentation
    augment_seed=42,      # Fixed seed for reproducibility
)

# 2. DataLoader helper configuration
train_loader, val_loader, test_loader, normalizer = get_lens_dataloaders(
    manifest_path="data/manifests/dataset_manifest.csv",
    batch_size=16,
    augment_train=True,   # Only train_loader receives augmentation
    augment_seed=42,
)

# 3. Direct transform usage
transform = D4Transform(p=1.0, seed=42)
augmented_tensor = transform(image_tensor)  # shape (5, 128, 128)
```

### In CLI Training

```bash
# Baseline execution without augmentation (default)
.venv/bin/python src/training/train_cnn_baseline.py --epochs 10

# Baseline execution WITH on-the-fly D4 dihedral augmentation
.venv/bin/python src/training/train_cnn_baseline.py --epochs 10 --augment-d4 --seed 42
```
