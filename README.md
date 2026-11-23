# Strong Lens Finding Pipeline

Automated data pipeline, validation suite, and catalogue cross-matching for finding strong gravitational lenses in Subaru Hyper Suprime-Cam (HSC) survey data.

---

## 1. Repository Layout

```text
├── data/
│   ├── coordinates/
│   │   └── positive_10.txt             # Initial pilot coordinates (RA, Dec)
│   ├── images/
│   │   └── positive/                   # Pilot cutout FITS files (50 images: 10 objects x 5 bands)
│   │       ├── pilot_grid.png          # 10-candidate multi-band & RGB visualization
│   │       └── manifest.csv            # Local synchronized positive manifest
│   ├── manifests/
│   │   ├── positive_manifest.csv       # Unified positive candidate manifest
│   │   ├── negative_candidates.csv     # Cleaned negative candidate pool (1 excluded lens)
│   │   └── fits_validation.csv         # Complete Astropy FITS validation report
│   ├── queries/
│   │   ├── pilot_colocated_negatives.sql # SQL query for co-located negatives in pilot tracts
│   │   └── full_survey_negatives.sql     # SQL query for stratified full-survey negative sampling
│   ├── raw/
│   │   ├── 1067711.csv.gz              # Raw negative field galaxy catalog (1,000 objects)
│   │   └── sugohi_grade_A_B_candidates.csv # Full SuGOHI candidate catalogue (1,206 candidates)
│   └── positive_metadata.csv           # Synchronized positive metadata manifest
├── data-access-tools/                  # HSC data release access utilities (PDR2/PDR3/DR4)
├── src/
│   └── data/
│       ├── __init__.py                 # Core package exports
│       ├── build_manifest.py           # Unified manifest builder with ambiguity checks
│       ├── crossmatch_negatives.py     # Negative pool cross-matching & lens exclusion
│       ├── sample_negatives.py         # Co-located sampling, spatial buffers & spatial block splits
│       └── validate_fits.py            # Astropy-based FITS image integrity validator
├── tests/
│   ├── __init__.py
│   ├── test_catalogue_matching.py      # Cross-matching, threshold, and ambiguity tests
│   ├── test_coordinate_parsing.py      # Filename coordinate and band parsing tests
│   ├── test_duplicate_handling.py      # Duplicate coordinates and ID validation tests
│   ├── test_fits_validation.py         # Real and synthetic FITS integrity tests
│   ├── test_missing_filters.py         # Filter completeness (G, R, I) tests
│   └── test_negative_sampling.py       # Co-located sampling, spatial buffers & block split tests
├── generate_manifest.py                # Root wrapper for build_manifest
├── inspect_candidates.py               # Quick candidate cutout inspection script
├── visualize_lenses.py                 # Multi-band + Lupton RGB composite visualization script
└── README.md
```

---

## 2. Dataset Provenance

### Positive Candidates (SuGOHI)
- **Catalogue**: Sub-sample from `data/raw/sugohi_grade_A_B_candidates.csv` (1,206 total: 110 Grade A, 1,096 Grade B) discovered by the Subaru Gravitational Optical High-resolution Image survey (SuGOHI; Sonnenfeld et al., Wong et al., Jaelani et al.).
- **Cutouts**: 10 pilot Grade B lens candidates downloaded from Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP) Public Data Release 3 (PDR3) across five optical bands (`HSC-G`, `HSC-R`, `HSC-I`, `HSC-Z`, `HSC-Y`).
- **Pixel Scale**: 0.168 arcsec/pixel (~$20.16'' \times 20.16''$ field of view).

### Negative Candidates (HSC-SSP Field Galaxies)
- **Catalogue**: `data/raw/1067711.csv.gz` containing 1,000 galaxies selected from HSC Wide photometric queries in celestial bounding box $\alpha \in [28.61^\circ, 33.52^\circ]$, $\delta \in [-7.23^\circ, -5.95^\circ]$.
- **Cross-matching & Filtering**: Cross-matched against the entire 1,206-object SuGOHI catalogue. One candidate (`object_id=36411727713161194`) matched SuGOHI Grade B lens `020039-061751` at an angular separation of $0.0373''$ and was strictly excluded. The cleaned pool contains **999 candidate negatives**.

---

## 3. Negative Sampling Strategy & Spatial Grouping

### The Field-Selection & Magnitude Bias Problem
- The 10 pilot positive cutouts originate from the **SXDS / Strip 82** region ($\alpha \in [0.07^\circ, 2.03^\circ]$, $\delta \in [-0.36^\circ, +2.17^\circ]$).
- The `1067711.csv.gz` negative pool was sampled from the **XMM-LSS** region ($\alpha \in [28.61^\circ, 33.52^\circ]$, $\delta \in [-7.23^\circ, -5.95^\circ]$).
- The deflectors in SuGOHI are massive early-type galaxies with median $i \sim 19.86$ mag ($90\%$ between 18.59 and 21.08 mag), whereas `1067711.csv.gz` has median $i \sim 22.14$ mag ($>2$ magnitudes fainter).
- Training directly on geographically and photometrically mismatched datasets causes models to learn observing conditions, dust extinction, and flux thresholds rather than gravitational lensing features.

### Mitigations Implemented:
1. **Co-located Sampling**:
   - Negative candidates for the pilot are sampled directly from the same HSC tracts (`9226, 9227, 9469, 9470, 9713`) in the same celestial bounding box ($\alpha \in [0.0^\circ, 2.5^\circ], \delta \in [-0.6^\circ, +2.5^\circ]$).
   - See [data/queries/pilot_colocated_negatives.sql](file:///home/bhavanish/strong-lens-finding/data/queries/pilot_colocated_negatives.sql).
2. **Deflector Magnitude & Morphology Matching**:
   - Imposes $17.0 \le i_{\text{cmodel}} \le 21.5$ and extended galaxy criteria (`i_extendedness_value = 1`, `cmodel_flag = False`).
3. **Spatial Buffer Exclusion ($30''$)**:
   - Any candidate galaxy within $30.0''$ of a known SuGOHI lens is excluded to prevent cutout overlap and cluster/group light contamination.
4. **Spatial Block Splits (Zero Spatial Leakage)**:
   - For pilot: Grouped by tract (Train: 9469, 9470; Val: 9226, 9227; Test: 9713).
   - For full survey: Grouped by field (Train: Spring Equatorial; Val: Fall XMM-LSS/VVDS; Test: Fall SXDS & Northern HECTOMAP).
   - **All final test images are real HSC cutouts** (no synthetic or augmented test data).

---

## 4. Reproducible Commands

All commands should be executed from the repository root using the virtual environment:

### Run Automated Test Suite
```bash
PYTHONPATH=. .venv/bin/python -m unittest discover tests -v
```

### Validate FITS Image Integrity
Validates all FITS cutouts for readability, 2D science dimensions, finite-pixel fraction, non-zero variance, and filter headers, writing results to `data/manifests/fits_validation.csv`:
```bash
PYTHONPATH=. .venv/bin/python src/data/validate_fits.py --dir data/images/positive --out data/manifests/fits_validation.csv
```

### Build Positive Candidate Manifest
Builds one-row-per-object manifest linking cutouts with SuGOHI annotations:
```bash
PYTHONPATH=. .venv/bin/python src/data/build_manifest.py --images-dir data/images/positive --catalog data/raw/sugohi_grade_A_B_candidates.csv --out data/manifests/positive_manifest.csv
```
*(Alternatively: `.venv/bin/python generate_manifest.py`)*

### Cross-Match and Filter Negative Pool
Validates `data/raw/1067711.csv.gz`, cross-matches against SuGOHI with a $2.0''$ threshold, excludes confirmed lenses, and writes `data/manifests/negative_candidates.csv`:
```bash
PYTHONPATH=. .venv/bin/python src/data/crossmatch_negatives.py --neg-csv data/raw/1067711.csv.gz --sugohi-csv data/raw/sugohi_grade_A_B_candidates.csv --out data/manifests/negative_candidates.csv --threshold 2.0
```

### Negative Sampling & Spatial Splits Inspection
Inspects SuGOHI sky field distributions and demonstrates spatial block cross-validation splits:
```bash
PYTHONPATH=. .venv/bin/python src/data/sample_negatives.py --demo-split
```

### Generate Lens Visualizations
Renders multi-band grayscale panels ($g, r, i$) alongside a false-color Lupton RGB composite ($i$-$r$-$g$) with catalogue annotations:
```bash
.venv/bin/python visualize_lenses.py --folder data/images/positive --output data/images/positive/pilot_grid.png
```

---

## 5. Known Limitations & Methodological Details

1. **Candidate Negatives vs. Guaranteed Non-Lenses**:
   - Astronomical catalogues report positive detections, not proofs of absence.
   - SuGOHI is incomplete for faint, low-surface-brightness counter-images, high contrast deflector/source ratios, and systems with sub-arcsecond Einstein radii ($\theta_E \lesssim 0.5''$).
   - Field galaxies without a SuGOHI match must be treated as **candidate negatives**, not ground-truth non-lenses.
2. **Cutout Dimension Variations**:
   - 9 out of 10 pilot objects have dimensions $(120, 120)$ pixels ($20.16'' \times 20.16''$).
   - Candidate `lens_9470_1.281368_0.755044` has dimensions $(121, 120)$ pixels ($20.33'' \times 20.16''$) due to HSC coadd boundary pixel-grid snapping. Preprocessing pipelines must resize or center-crop images prior to model ingestion.
3. **Pilot Sample Scope**:
   - The current positive image cutouts represent a pilot validation sample of 10 Grade B candidates (50 FITS files). Scaling to full training will require downloading cutouts for remaining Grade A and B candidates.
