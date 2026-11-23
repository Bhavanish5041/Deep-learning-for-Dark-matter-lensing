# Interactive Research Website: Strong Gravitational Lens Finding in HSC-SSP

**Project Title:** Finding the Invisible — Deep Learning for Strong Gravitational Lens Discovery in HSC-SSP Survey Data  
**Repository Directory:** `~/strong-lens-finding/web`  
**Target Audience:** Scientific research review, academic meetings, and presentation demonstrations.

---

## 1. Overview

This directory contains a scientific research project website built to showcase our strong gravitational lens finding pipeline on the 1,400 deg² Subaru Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP PDR3).

### Key Website Sections:
1. **Hero**: Editorial masthead featuring authentic Subaru HSC 5-band Lupton RGB cutouts (`000728+012233` and `000328-002157`).
2. **The Scientific Problem**: Physical principles of General Relativity, spacetime curvature, geodesic deflection, cosmological applications ($H_0$ cosmography, dark matter mapping), and an **original interactive SVG gravitational lensing schematic**.
3. **Subaru HSC Dataset**: Breakdown of 1,300 FITS cutouts across 260 candidates (10 confirmed SuGOHI lenses vs. 250 candidate negatives), 5 optical bands ($g, r, i, z, y$), and actual project cutout panels.
4. **Data Processing Pipeline**: 6-step interactive workflow detailing multi-extension FITS ingestion, symmetric center padding ($128 \times 128$), non-linear $\operatorname{asinh}$ flux transformation, zero-leakage min-max normalization, and 5-channel tensor construction.
5. **Experimental Methodology**: Candidate-level split visualization (182 train, 40 val, 38 test), data leakage prevention, and class-weighting ($\text{pos\_weight} = 25.0$).
6. **Model Experiments**: Interactive architecture flowcharts and specifications for:
   - `CompactResNet` (702,433 parameters, custom lightweight baseline)
   - `CompactResNet + D4` (702,433 parameters, on-the-fly dihedral group symmetry)
   - `ResNet-18` (11,183,297 parameters, 5-channel deep residual network from scratch)
7. **Empirical Results & Analysis**: Exact metrics comparison table, interactive plot viewer (loss curves, confusion matrix, candidate scatter plots), and **mandatory scientific qualification on $N_{\text{pos}} = 1$ test set granularity**.
8. **Synthetic Lens Injection (Planned Work)**: Mathematical composition equation ($\text{Real HSC} + \text{Sérsic Source} + \text{SIE} + \text{Shear} + \text{Empirical PSF} = \text{Synthetic Cutout}$) with Phase 1 validated physics module (`src/simulation/lens_physics.py`).
9. **Research Roadmap**: 6 concrete next milestones for Phase 2 and Phase 3.
10. **Academic References & Stack**: Full peer-reviewed citations (Sonnenfeld 2018, 2020; Aihara 2022; Birrer 2021; Lupton 2004; He 2016).

---

## 2. Technical Stack

- **Framework:** [React 19](https://react.dev/) + [TypeScript](https://www.typescriptlang.org/)
- **Build Tool:** [Vite 8](https://vitejs.dev/)
- **Styling:** [Tailwind CSS v4](https://tailwindcss.com/) with custom editorial dark astronomy design tokens
- **Typography:** Newsreader (editorial serif headings), Plus Jakarta Sans (clean sans-serif body), JetBrains Mono (astronomical coordinates & code)
- **Icons:** [Lucide React](https://lucide.dev/)
- **Assets:** Authentic project figures stored in `public/figures/` (zero remote network API dependencies; 100% offline-ready).

---

## 3. Quick Start: Local Launch Instructions

From the repository root:

```bash
# Navigate to the frontend directory
cd web

# Install dependencies (only required the first time)
npm install

# Start the Vite local development server
npm run dev
```

The application will be live at:
```
http://localhost:5173/
```

### Production Build & Preview

To compile an optimized production bundle:

```bash
# Typecheck and build static production bundle
npm run build

# Preview the production build locally
npm run preview
```

---

## 4. Scientific Integrity & Data Verification

- **Zero Fabricated Results:** All numbers, loss values, epochs, candidate rankings, and ROC-AUC / PR-AUC values are loaded from ground-truth project JSON artifacts (`reports/cnn_baseline_test_metrics.json`, `reports/cnn_baseline_d4_metrics.json`, and `reports/resnet18_baseline_test_metrics.json`).
- **No Test-Snooping Claims:** The website explicitly communicates that because $N_{\text{pos}} = 1$ in the test set, ROC-AUC is mathematically tied to the rank of that single sample and does not constitute statistically significant evidence of superior cosmological discovery.
- **Planned Work Clearly Labeled:** Section 8 explicitly marks synthetic lens generation as planned Phase 2 research, noting that Phase 1 analytical physics (`src/simulation/lens_physics.py`) is complete and validated against 163 backend tests.
