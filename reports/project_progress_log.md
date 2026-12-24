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
- `src/data/query_legacy_field_catalog.py` & `src/data/download_legacy_shards.py` — NOIRLab Data Lab TAP query building a 50,000-galaxy stratified Legacy DR10 field catalog (`data/legacy_survey/manifests/legacy_field_50k_catalog.csv`, 30″ exclusion buffer) and resumable `5,000`-cutout `.tar.gz` shard downloader.
- `src/simulation/lens_injector.py` & `src/training/evaluate_synthetic_completeness.py` — Phases 2–4 synthetic injection (clumpy Sérsic sources + Gaussian PSF + sky/shot noise into held-out Legacy DR10 test negatives) and $C(\theta_E)$ completeness evaluation (`tests/test_lens_injector.py`: `2 passed`).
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

### H. Synthetic Lens Injection Completeness $C(\theta_E)$ on Legacy DR10 (`n=500`, `reports/legacy_synthetic_completeness.json`, `reports/figures/legacy_completeness_vs_theta_e.png`)
- **Overall Completeness ($\tau=0.50$ across $\theta_E \in [0.3'', 2.5'']$):**
  - `D4EquivariantResNet`: **`21.2%`** (peaks at **`31.0%`** in `1.2″–1.6″`, drops to `12.0%` in `0.3″–0.6″` and `16.0%` in `1.6″–2.5″`).
  - `CompactResNet+D4`: **`8.2%`** (`17.0%` when injected into bright `mag_i ≤ 20.5` hosts only).
  - `LensViT+D4`: **`4.4%`** (`11.0%` when injected into bright `mag_i ≤ 20.5` hosts only).
- **Critical Diagnostic Finding:** Even though `LensViT+D4` (`0.9703` AUC) and `CompactResNet+D4` (`0.9459` AUC) topped the curated Legacy DR10 test split, synthetic injection proved they relied heavily on **deflector brightness shortcuts** (`Real POS center max = 0.0976` vs `Real NEG = 0.0237`), whereas `D4EquivariantResNet` generalized **2.6–4.8× better** to ray-traced arcs independent of host brightness.

### I. Independent External Validation (`reports/external_validation_results.json`, `30″` Exclusion Buffer)
| External Catalog (Unseen Sample) | `CompactResNet+D4` Recall@0.50 | `D4EquivariantResNet` Recall@0.50 | `LensViT+D4` Recall@0.50 |
| :--- | :---: | :---: | :---: |
| **KiDS DR4 HQ** (`n=45`, Petrillo+19 / Li+20/21) | 75.6% (`med P=0.944`) | 77.8% (`med P=0.975`) | **80.0%** (`med P=0.977`) |
| **KiDS 2026 Grade A/B** (`n=49`, SSL+Active Learning) | 77.5% (`med P=0.995`) | **85.7%** (`93.9%@0.25`) | 79.6% (`med P=0.962`) |
| **DESI Single Fiber** (`n=49`, Spectroscopic Selection) | 85.7% (`med P=0.997`) | **91.8%** (`95.9%@0.25`) | 73.5% (`med P=0.978`) |

- **Key Finding:** `D4EquivariantResNet` achieved the highest recall on both **KiDS 2026 Grade A/B (`85.7%`)** and spectroscopically selected **DESI Single Fiber (`91.8%`)** candidates, confirming strong generalization beyond SuGOHI-selected lenses.

### J. Pillar 1: Realistic All-Sky Field-Galaxy Evaluation (`14,684` Galaxies, `reports/legacy_field_evaluation.json`)
Evaluated on Shards `000–002` (`14,684` stratified `ls_dr10.tractor` galaxies across `17.5–22.5` mag and `DEV/SER/EXP/REX`):
| Model | Curated Legacy Test AUC | Field FPR ($\tau=0.50$) | Field FPR ($\tau=0.95$) | `DEV` Elliptical FPR ($\tau=0.50$) | Bayes Prec ($0.1\%$ prev) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LensViT+D4` | 0.9703 | 66.6% (`9,780/14,684`) | 48.5% | 77.3% | 0.13% |
| `CompactResNet+D4` | 0.9459 | 74.0% (`10,867/14,684`) | 56.8% | 85.5% | 0.11% |
| `D4EquivariantResNet` | 0.9008 | 82.1% (`12,052/14,684`) | 66.4% | 90.1% | 0.10% |

- **Smoking-Gun Discovery Finding:** Despite `0.90–0.97` ROC-AUC on curated splits, all 3 models suffered **66.6%–82.1% FPR** on all-sky field galaxies (peaking at **77%–90% FPR on `DEV` ellipticals**), yielding **0.10%–0.13% Bayes precision** at $0.1\%$ prevalence. This proves the models learned **"bright elliptical (`DEV`) = lens"** from the curated XMM-LSS negative pool rather than genuine lensing arcs, and motivates retraining with all-sky `DEV/SER` field negatives (`Shard 000+001` train/val, `Shard 002` held-out test).

### K. Retraining `CompactResNet+D4` With All-Sky Field Negatives (`reports/legacy_field_retrained_metrics.json`)
Trained on `835` SuGOHI positives + `3,500` `Shard 000` field negatives (`val`: `162` pos + `1,000` `Shard 001` neg), evaluated on `175` unseen test lenses + **`9,741` unseen `Shard 002+003` field galaxies** (`1:56` imbalance, **ROC-AUC = `0.9045`**):
| Threshold ($\tau$) | Test Lens TPR | Unseen Field FPR (Before → After) | Bayes Prec ($0.1\%$ prev) |
| :---: | :---: | :---: | :---: |
| `0.50` | **92.0%** (was 83.4%) | `74.0%` → **`26.7%`** | `0.11%` → **`0.34%`** |
| `0.90` | **76.0%** (was 64.6%) | `61.3%` → **`11.4%`** | `0.11%` → **`0.66%`** |
| `0.95` | **63.4%** (was 57.7%) | `56.8%` → **`7.28%`** | `0.10%` → **`0.86%`** |

- **Key Takeaway:** Replacing XMM-LSS negatives with all-sky `DEV/SER/EXP/REX` field negatives cut unseen field FPR by **~8×** at $\tau=0.95$ (`56.8% → 7.28%`) and boosted Bayes discovery precision **~8.6×** (`0.10% → 0.86%`) while simultaneously increasing lens recall.

### L. Pillar 2 & 3 Re-Evaluation of Field-Trained `CompactResNet+D4` (`reports/legacy_field_trained_pillars.json`)
Evaluated `models/legacy_compact_field_trained.pt` (with its exact `Shard 000 + pos_train` `ChannelAsinhNormalizer`) on the 500 Pillar 2 synthetic injections and the cached Pillar 3 external catalogs:
- **Pillar 2 Synthetic Completeness ($n=500$, $\tau=0.50$):** Dropped from `8.2%` (`0.082`) → **`3.4%`** (`0.034`; `2.4%` at $\tau=0.75$), peaking at `9.0%` in `0.3-0.6"` and `1.0%–4.0%` for `0.6-2.5"`. Because the model was trained only on `835` real SuGOHI lenses + `3,500` real field negatives (and zero synthetic injections), suppressing random-galaxy false positives made it conservative on faint injected arcs around normal field galaxies.
- **Pillar 3 Unseen External Catalog Recall ($\tau=0.50$ / $\tau=0.25$):**
  - **KiDS DR4 HQ (`n=45`):** `57.8%` / `60.0%` (`median_p = 0.6673`, down from `75.6%` / `82.2%` before field-negative training)
  - **KiDS 2026 Grade A/B (`n=49`):** `71.4%` / `79.6%` (`median_p = 0.8751`, down from `77.6%` / `85.7%`)
  - **DESI Single Fiber (`n=49`):** `65.3%` / `73.5%` (`median_p = 0.7554`, down from `85.7%` / `87.8%`)
  - **Interpretation:** Pre-retraining external recall (`76%–86%`) was inflated by the `74.0%` random-sky FPR (`median_p = 0.94–0.997` on almost everything). After cutting field FPR to `26.7%` at $\tau=0.50$, external recall reflects genuine arc-driven detection (`58%–71%`) rather than bright-galaxy over-triggering.

### M. Full 8-Shard Unseen Evaluation (`39,167` Galaxies, `reports/legacy_all_unseen_shards_eval.json`)
Evaluated `models/legacy_compact_field_trained.pt` across all 8 unseen shards (`002..009`, `39,167` field galaxies + `175` unseen SuGOHI test lenses, **ROC-AUC = `0.9051`**):
- **`tau = 0.50`:** `TPR = 92.0%` | `FPR = 26.73%` (`10,469` FPs) | `Bayes Prec (0.1%) = 0.34%`
- **`tau = 0.90`:** `TPR = 76.0%` | `FPR = 11.21%` (`4,391` FPs) | `Bayes Prec (0.1%) = 0.67%`
- **`tau = 0.95`:** `TPR = 63.4%` | `FPR = 7.01%` (`2,746` FPs) | `Bayes Prec (0.1%) = 0.90%`
- Per-shard FPR remained consistent across all 8 shards (`6.51%–7.77%` at $\tau=0.95$), and the top-50 field candidates were saved to `reports/legacy_all_unseen_top50_candidates.csv`. Prepared `src/training/train_legacy_10shard_gpu.py` and `notebooks/train_legacy_10shard_colab.ipynb` for full 10-shard Colab T4 GPU retraining (`Shards 000–006` + synthetic positives).

---

## 5. Pivoted Roadmap: Proving Real-World Discovery (Scientific Validation)
Frozen architecture/positive-dataset expansion; next work focuses on validating real survey discovery rather than curated discrimination:
- [x] **Pillar 1 (Realistic Field-Galaxy Evaluation):** Built 50k stratified Legacy DR10 field catalog, downloaded 3 shards (`14,684` galaxies), and measured true survey FPR & Bayes-adjusted discovery precision (`reports/legacy_field_evaluation.json`), exposing the `DEV`-elliptical / magnitude shortcut (`66.6%–82.1%` field FPR).
- [x] **Pillar 2 (Synthetic Lens Injection Phases 2–4):** Extended `src/simulation/` with `lens_injector.py` (clumpy Sérsic sources, PSF convolution, shot/sky noise) and evaluated $C(\theta_E)$ on 500 injections into held-out Legacy DR10 test negatives (`reports/legacy_synthetic_completeness.json`).
- [x] **Pillar 3 (Independent External Validation):** Cross-matched (`30″` buffer) and evaluated Legacy models on unseen **KiDS DR4 HQ** (`n=45`), **KiDS 2026 Grade A/B** (`n=49`), and **DESI Single Fiber** (`n=49`) candidates (`reports/external_validation_results.json`).
- [ ] **Pillar 4 (Targeted Follow-Ups):** Compare `D4EquivariantResNet` on ECLIPSE 8-bit JPEGs vs. calibrated Euclid FITS, and add target-domain probability calibration (prior correction / temperature scaling) to `ECLIPSE → Legacy` UDA.
