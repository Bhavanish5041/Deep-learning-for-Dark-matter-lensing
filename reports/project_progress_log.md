# Project Progress Log: Strong Gravitational Lens Finding in Wide-Field Surveys

**Branch:** `feat/wide-field-lens-finding`  
**Last Updated:** 2026-12-03  

This is a living log tracking all datasets, code modules, bug fixes, test runs, and benchmark experiments completed in this repository.

---

## 1. Repository & Environment Setup
- Created development branch `feat/wide-field-lens-finding`.
- Set up Python 3.12 virtual environment `.venv/` from `requirements.txt` (with CPU-only PyTorch).
- Cloned `ML4SCI/DeepLense` into `external/DeepLense/` as a git-ignored reference codebase for Equivariant CNNs, Vision Transformers, and Domain Adaptation.
- Updated `.gitignore` to exclude `external/`, `data/euclid_eclipse/raw/`, `data/euclid_eclipse/images/`, and `data/legacy_survey/images/`.
- Fixed missing `typing` imports (`Union` in `src/data/crossmatch_negatives.py` and `Optional` in `tests/test_fits_loader.py`); verified **163 passing baseline tests** via `.venv/bin/pytest -q`.

---

## 2. Multi-Survey Data Acquisition & Curation

| Survey / Catalog | Location | Contents & Counts | Status |
| :--- | :--- | :--- | :--- |
| **HSC-SSP PDR3 (Pilot)** | `data/images/{positive,negative}/` | 260 cutouts (10 Grade B pos + 250 co-located neg, 5 bands `G,R,I,Z,Y`) | Existing baseline |
| **SuGOHI Full Public Catalog** | `data/raw/sugohi_full_public.csv` | 3,961 lines (Grades A, B, C) | Downloaded |
| **KiDS DR4 Lens Catalog** | `data/raw/kids_lens_catalog.csv` | 268 high-quality KiDS strong lens candidates | Placed in `data/raw/` |
| **DESI Legacy Survey DR10** | `data/legacy_survey/images/` | **2,412** validated `(3, 128, 128)` `grz` FITS cubes (`1,174 pos + 1,238 neg`; 2 truncated files removed) | Downloaded & validated |
| **Euclid DR1 ECLIPSE** | `data/euclid_eclipse/` | **17,652** `colour_images` JPEGs (`6,073` Grade A + `8,999` Grade B + `2,580` Grade X), plus `9,010` Grade C, `catalogue_part_01/02` FITS, `ECLIPSE_object_catalogue.csv`, `dr1_catalogue_15072_master.csv`, and `eclipse_dr1_catalogue_key_v20261103.csv` | Downloaded, extracted & split |

---

## 3. Pipeline Engineering & Bug Fixes

### New Modules Added
- `src/data/download_legacy_cutouts.py` — Stdlib-only, resumable, multi-threaded DESI Legacy Survey DR10 (`ls-dr10`, `grz`) FITS cutout downloader with header validation and manifest logging.
- `src/data/build_survey_manifests.py` — Spatially grouped, zero-leakage `train / val / test` split builder:
  - Legacy Survey DR10 grouped by $0.5^\circ \times 0.5^\circ$ RA/Dec `spatial_block`.
  - Euclid ECLIPSE DR1 grouped by Euclid `tile_group` (Grade A/B = `1`, Grade X = `0`).
- `src/data/survey_dataset.py` — Unified `SurveyCutoutDataset` and `get_survey_dataloaders` supporting both multi-band FITS cubes (`Legacy`) and RGB JPEGs (`ECLIPSE`), with `ChannelAsinhNormalizer` (MAD-asinh + percentile minmax), symmetric `128×128` center-padding, and strict `val`/`test` augmentation guards.
- `src/training/train_legacy_baseline.py` — Training and evaluation pipeline logging ROC-AUC, PR-AUC, F1, confusion matrix, and ranked test false positives.
- `src/training/audit_legacy_bias.py` — Bias audit script evaluating co-located SXDS-only negatives, magnitude-matched subsets (`17.0 ≤ mag_i ≤ 21.5`), `mag_i` correlation, and FP/FN visual montages (`reports/figures/legacy_false_positives_audit.png`).
- `src/models/equivariant_cnn.py` — Pure-PyTorch exact $D_4$-equivariant residual CNN (`D4EquivariantResNet`: `D4LiftingConv2d`, `D4GroupConv2d`, `D4ResNetBlock`, group max-pooling), supporting 3-band Legacy/ECLIPSE and 5-band HSC cutouts.
- `notebooks/train_eclipse_colab.ipynb` — Google Colab T4 GPU notebook unpacking `eclipse_colab_bundle.tar.gz` (`413 MB`, 17,652 ECLIPSE cutouts + manifest) to local Colab SSD and benchmarking `CompactResNet + D4`, `ResNet18Baseline + D4`, and `D4EquivariantResNet` (`base_channels=16`).
- `tests/test_survey_manifests.py`, `tests/test_survey_dataset.py`, & `tests/test_equivariant_cnn.py` — **7 passing tests** verifying zero spatial/tile leakage, dataset/normalizer behavior, and exact $D_4$ invariance across all 8 dihedral elements (`atol=1e-4`).

### Pipeline Fixes Applied (2026-12-03)
1. **Normalizer Class Sampling Fix (`src/data/survey_dataset.py`):** Fixed `get_survey_dataloaders` to randomly sample (seeded) across all training classes when fitting `ChannelAsinhNormalizer`, instead of taking the first 500 unshuffled rows (which were all positive lenses).
2. **Object-Balanced Spatial Group Splitting (`src/data/build_survey_manifests.py`):** Updated `assign_group_splits` to balance object counts (~70/15/15) across spatial groups rather than splitting by raw group count, fixing the skewed `81.2%`-positive Legacy test split:
   - **Legacy Survey DR10 (`2,412`):** `train = 1,683 (835 pos / 848 neg)` | `val = 366 (162 pos / 204 neg)` | `test = 363 (175 pos / 188 neg)`
   - **Euclid ECLIPSE DR1 (`17,652`):** `train = 12,354 (10,546 pos / 1,808 neg)` | `val = 2,649 (2,253 pos / 396 neg)` | `test = 2,649 (2,273 pos / 376 neg)`

---

## 4. Benchmark Experiments & Audit Results

### A. HSC-SSP PDR3 Pilot (`182 train / 40 val / 38 test`; $N_{\text{pos,test}} = 1$)
| Model | Params | Best Val Loss | Test ROC-AUC* | Test Pos Rank | Artifact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `CompactResNet` | 702,433 | 0.23775 (Ep 5) | 0.2162 | 30 / 38 | `reports/cnn_baseline_test_metrics.json` |
| `CompactResNet + D4` | 702,433 | 0.23546 (Ep 3) | 0.0541 | 36 / 38 | `reports/cnn_baseline_d4_metrics.json` |
| `ResNet18Baseline` | 11,183,297 | **0.22301** (Ep 4) | **0.8108** | **8 / 38** | `reports/resnet18_baseline_test_metrics.json` |

*\*Note: With $N_{\text{pos,test}} = 1$, test ROC-AUC reflects the rank of a single positive object.*

### B. DESI Legacy Survey DR10 (`grz` FITS)
| Run | Split | Params | Best Val Loss | Test ROC-AUC | Test PR-AUC | Test F1 | Confusion Matrix (TP/FP/FN/TN) | Artifact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `CompactResNet + D4` *(pre-fix skewed split)* | `1865 / 329 / 218` (`81.2%` pos test) | 702,433 | 0.23629 (Ep 7) | 0.9760 | 0.9946* | 0.9598 | `167 / 4 / 10 / 37` | `reports/legacy_bias_audit.json` |
| `ResNet18 + D4` *(pre-fix skewed split)* | `1865 / 329 / 218` (`81.2%` pos test) | 11,183,297 | 0.2719 (Ep 5) | 0.9467 | 0.9860* | 0.9422 | `163 / 6 / 14 / 35` | `reports/legacy_resnet18_d4_metrics.json` |
| **`CompactResNet + D4` (Balanced Split + Fixed Norm)** | **`1683 / 366 / 363` (`48.2%` pos test)** | **702,433** | **0.2236 (Ep 2)** | **0.9459** | **0.9315** | **0.8639** | **`146 / 17 / 29 / 171`** | `reports/legacy_compact_resnet_d4_metrics.json` |
| **`D4EquivariantResNet` (Balanced Split, No Aug)** | `1683 / 366 / 363` (`48.2%` pos test) | 347,305 | 0.3085 (Ep 5) | 0.9008 | 0.9020 | 0.8164 | `149 / 41 / 26 / 147` | `reports/legacy_d4_equivariant_metrics.json` |

- **Bias Audit Findings (`reports/legacy_bias_audit.json`):** On magnitude-matched (`17.0 ≤ mag_i ≤ 21.5`) and co-located SXDS-only subsets, `CompactResNet + D4` maintained `0.9683` and `0.9824` ROC-AUC respectively (`0` FPs on co-located SXDS negatives), with low negative-only magnitude correlation (`-0.265` Compact, `-0.0887` ResNet-18).

---

## 5. Pending Next Steps
- [x] **Option A:** Port a DeepLense-inspired exact $D_4$-equivariant CNN (`D4EquivariantResNet`) into `src/models/equivariant_cnn.py`, verify exact $D_4$ invariance (`tests/test_equivariant_cnn.py`), and benchmark on the balanced Legacy Survey split.
- [x] **Option B:** Package Euclid ECLIPSE (`17,652` images → `data/euclid_eclipse/eclipse_colab_bundle.tar.gz`, `413 MB`) and create a Google Colab T4 GPU training notebook (`notebooks/train_eclipse_colab.ipynb`) to evaluate against the `2,580` Grade X hard negatives.
- [ ] **Phase 2–4 Simulation & Domain Adaptation:** Complete Sérsic + clumpy source injection + PSF convolution in `src/simulation/`, then benchmark Unsupervised Domain Adaptation (DANN/MMD) and completeness vs. $\theta_E$.
- [ ] **Cross-Survey Evaluation & Contaminant Taxonomy:** Evaluate Euclid $\leftrightarrow$ Legacy/HSC transfer and categorize false-positive morphologies.
