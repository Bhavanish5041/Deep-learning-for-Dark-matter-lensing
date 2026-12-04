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
- `src/training/analyze_eclipse_results.py` — ECLIPSE threshold sweep (`0.50–0.90`) and physical completeness/contaminant audit joining predictions with `dr1_catalogue_15072_master.csv` ($\theta_E$) and `eclipse_dr1_catalogue_key_v20261103.csv` ($z_l$).
- `src/training/evaluate_cross_survey.py` — Zero-shot cross-survey transfer benchmark across all 6 Legacy DR10 $\leftrightarrow$ Euclid ECLIPSE DR1 pairs.
- `src/models/domain_adaptation.py` — Unsupervised Domain Adaptation (`GradientReversalLayer`, multi-kernel RBF `mmd_rbf_loss`, `DomainAdaptiveClassifier`), verified with 3 tests in `tests/test_domain_adaptation.py`.
- `src/training/train_domain_adaptation.py` — Controlled 10″×10″ FOV-alignment + UDA (DANN+MMD) cross-survey training & evaluation pipeline.
- `src/training/search_eclipse_grade_c.py` — Blind scoring & ranking of all `9,010` ECLIPSE Grade C ("possible lens") cutouts using `D4EquivariantResNet`.
- `src/models/lens_vit.py` — Compact Convolutional Vision Transformer (`LensViT`, `642,114` params) with convolutional tokenizer, multi-head self-attention, attention pooling, and MC-Dropout uncertainty estimation (`tests/test_lens_vit.py`: `2 passed`).
- `src/training/evaluate_uncertainty.py` — MC-Dropout epistemic uncertainty triage evaluation across Legacy DR10 and ECLIPSE DR1 (`reports/mc_dropout_uncertainty.json`).
- Full test suite verified: `.venv/bin/pytest tests -q` → **`173 passed`** (`16.39s`) + **`2 passed`** in `tests/test_lens_vit.py`.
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
| **`LensViT + D4` (Balanced Split + Fixed Norm)** | **`1683 / 366 / 363` (`48.2%` pos test)** | **642,114** | **0.2377 (Ep 10)** | **0.9703** | **0.9686** | **0.8982** | **`150 / 9 / 25 / 179`** | `reports/legacy_lens_vit_d4_metrics.json` |

- **Bias Audit Findings (`reports/legacy_bias_audit.json`):** On magnitude-matched (`17.0 ≤ mag_i ≤ 21.5`) and co-located SXDS-only subsets, `CompactResNet + D4` maintained `0.9683` and `0.9824` ROC-AUC respectively (`0` FPs on co-located SXDS negatives), with low negative-only magnitude correlation (`-0.265` Compact, `-0.0887` ResNet-18).

### C. Euclid DR1 ECLIPSE (`12,354 train / 2,649 val / 2,649 test`; `2,273 Grade A/B` vs. `376 Grade X` hard negatives, T4 GPU)
| Model | Params | Best Val Loss (Epoch) | Test ROC-AUC | Test PR-AUC | Test F1 | Confusion Matrix (TP/FP/FN/TN) | Artifact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `CompactResNet + D4` | 702,433 | 0.36849 (Ep 5) | 0.7726 | 0.9449 | 0.9231 | `2197 / 290 / 76 / 86` | `reports/eclipse_compact_resnet_d4_metrics.json` |
| `ResNet18Baseline + D4` | 11,183,297 | 0.39289 (Ep 8) | 0.8128 | 0.9594 | 0.9149 | `2079 / 193 / 194 / 183` | `reports/eclipse_resnet18_d4_metrics.json` |
| **`D4EquivariantResNet` (`base=16`, No Aug)** | **1,386,833** | **0.29776 (Ep 13)** | **0.8981** | **0.9808** | **0.9251** | **`2076 / 139 / 197 / 237`** | `reports/eclipse_d4_equivariant_metrics.json` |
| `LensViT + D4` (Conv-Attention, Scratch) | 642,114 | 0.45727 (Ep 6) | 0.7365 | 0.9390 | 0.9038 | `2094 / 267 / 179 / 109` | `reports/eclipse_lens_vit_d4_metrics.json` |

- **Key Finding:** On real morphological contaminants (Grade X systems that fooled 5 ECLIPSE ML networks + Space Warps), **`D4EquivariantResNet` decisively outperformed both standard CNNs**, achieving `0.8981` ROC-AUC (`+0.1255` over `CompactResNet+D4`, `+0.0853` over `ResNet-18+D4`) and cutting Grade X false positives from `290` down to `139` with `8×` fewer parameters than `ResNet-18`.
- **Scientific & Threshold Analysis (`reports/eclipse_scientific_analysis.json`, `reports/figures/eclipse_contaminant_and_completeness.png`):**
  - Raising threshold $\tau$ from `0.50 → 0.90` on `D4EquivariantResNet` cuts Grade X FPR from `37.0%` (`139/376`) down to **`14.6%` (`55/376`)** at `96.9%` precision (`76.4%` recall).
  - **Grade A vs. B:** `97.4%` recall on Grade A (`median P = 0.9963`) vs. `87.1%` on Grade B at $\tau=0.50$.
  - **Completeness vs. $\theta_E$:** Monotonically increases from `85.9%` ($\theta_E < 0.6''$) to `97.2%` ($\theta_E > 1.6''$) at $\tau=0.50$.
  - **Completeness vs. $z_l$:** Peaks at $z_l \in [0.3, 0.5]$ (`96.5%`) and drops to `83.2%` for $z_l > 1.0$.

### D. Zero-Shot Cross-Survey Transfer (`reports/cross_survey_transfer_metrics.json`, `reports/figures/cross_survey_transfer.png`)
| Transfer Direction | Model | Test ROC-AUC | Test PR-AUC | Test F1 |
| :--- | :--- | :---: | :---: | :---: |
| **Ground $\rightarrow$ Space** (`Legacy → ECLIPSE`, `n=2,649`) | `CompactResNet+D4` | 0.5996 | 0.8885 | 0.9178 |
| **Ground $\rightarrow$ Space** (`Legacy → ECLIPSE`, `n=2,649`) | `ResNet18+D4` | 0.5768 | 0.8809 | 0.9205 |
| **Ground $\rightarrow$ Space** (`Legacy → ECLIPSE`, `n=2,649`) | **`D4EquivariantResNet`** | **0.6086** | **0.8983** | **0.9236** |
| **Space $\rightarrow$ Ground** (`ECLIPSE → Legacy`, `n=363`) | `CompactResNet+D4` | 0.3160 | 0.4073 | 0.0000 |
| **Space $\rightarrow$ Ground** (`ECLIPSE → Legacy`, `n=363`) | `ResNet18+D4` | 0.2545 | 0.3483 | 0.0000 |
| **Space $\rightarrow$ Ground** (`ECLIPSE → Legacy`, `n=363`) | `D4EquivariantResNet` | 0.2880 | 0.4273 | 0.0000 |

- **Key Finding:** Zero-shot transfer collapses severely across surveys (`0.58–0.61` Ground $\rightarrow$ Space; `0.25–0.32` Space $\rightarrow$ Ground) due to pixel-scale mismatch (`0.262''/px` vs `0.10''/px`), `14px` zero-padding borders on ECLIPSE `100×100` cutouts, atmospheric PSF blur, and flux-stretch differences—quantitatively motivating **Unsupervised Domain Adaptation** and **angular-scale alignment**.

### E. FOV Alignment + Unsupervised Domain Adaptation (DANN + MMD, `CompactResNet+D4`, 6 Epochs, `reports/domain_adaptation_results.json`)
| Transfer Direction | Method | Target Test ROC-AUC | Target Test PR-AUC |
| :--- | :--- | :---: | :---: |
| **Space $\rightarrow$ Ground** (`ECLIPSE → Legacy`, `n=363`) | Raw Zero-Shot | 0.3160 | 0.4073 |
| **Space $\rightarrow$ Ground** (`ECLIPSE → Legacy`, `n=363`) | 10″×10″ FOV Alignment Only | 0.3705 | 0.3978 |
| **Space $\rightarrow$ Ground** (`ECLIPSE → Legacy`, `n=363`) | **FOV Alignment + UDA (DANN + MMD)** | **0.8157** (`+0.500`) | **0.7895** (`+0.382`) |
| **Ground $\rightarrow$ Space** (`Legacy → ECLIPSE`, `n=2,649`) | 10″×10″ FOV Alignment Only | 0.5346 | 0.8566 |
| **Ground $\rightarrow$ Space** (`Legacy → ECLIPSE`, `n=2,649`) | FOV Alignment + UDA (DANN + MMD) | 0.5630 (`+0.028`) | 0.8708 |

- **Key Finding:** Using **zero target labels**, DANN + MMD on 10″×10″ FOV-aligned cutouts recovered **Space $\rightarrow$ Ground** transfer from `0.3160 → 0.8157` ROC-AUC (`+0.500`), while `Legacy → ECLIPSE` saw a smaller `+0.028` UDA gain because ECLIPSE's Grade X negatives are hard morphological look-alikes absent from Legacy's field-galaxy negatives.

### F. ECLIPSE Grade C Candidate Search (`9,010` Systems, `reports/eclipse_grade_c_summary.json`)
- Scored all `9,010` unconfirmed Grade C cutouts with `D4EquivariantResNet`: **`3,114`** scored $\ge 0.90$, **`4,340`** $\ge 0.75$, and **`5,537`** $\ge 0.50$ (`median P = 0.7185`; correlation with ECLIPSE `Ensemble_score` = `0.3742`).
- Top candidates (`EUCL-DR1-L015562`, `EUCL-DR1-L023978`, `EUCL-DR1-L017578`, `EUCL-DR1-L005506`) all scored `P > 0.9995` with independent `Ensemble_score > 0.96` and `SWC_score > 0.999` (montage saved to `reports/figures/eclipse_top_grade_c_candidates.png`).

### G. MC-Dropout Uncertainty Triage (`LensViT`, 10 Passes, `reports/mc_dropout_uncertainty.json`)
- **Legacy DR10 (`n=363`):** Epistemic uncertainty (`std_prob`) on errors (`0.0672`) is **$3.45\times$ higher** than on correct predictions (`0.0195`); retaining the most confident 80% raises accuracy from **`86.78% → 93.45%`** (`+6.67%`).
- **ECLIPSE DR1 (`n=2,649`):** Epistemic uncertainty on errors (`0.0409`) exceeds correct predictions (`0.0342`); retaining the most confident 80% raises accuracy from **`83.65% → 86.93%`** (`+3.27%`).

---

## 5. Pending Next Steps
- [x] **Option A:** Port a DeepLense-inspired exact $D_4$-equivariant CNN (`D4EquivariantResNet`) into `src/models/equivariant_cnn.py`, verify exact $D_4$ invariance (`tests/test_equivariant_cnn.py`), and benchmark on the balanced Legacy Survey split.
- [x] **Option B:** Package Euclid ECLIPSE (`17,652` images → `data/euclid_eclipse/eclipse_colab_bundle.tar.gz`, `413 MB`) and create a Google Colab T4 GPU training notebook (`notebooks/train_eclipse_colab.ipynb`) to evaluate against the `2,580` Grade X hard negatives.
- [ ] **Phase 2–4 Simulation & Domain Adaptation:** Complete Sérsic + clumpy source injection + PSF convolution in `src/simulation/`, then benchmark Unsupervised Domain Adaptation (DANN/MMD) and completeness vs. $\theta_E$.
- [ ] **Cross-Survey Evaluation & Contaminant Taxonomy:** Evaluate Euclid $\leftrightarrow$ Legacy/HSC transfer and categorize false-positive morphologies.
