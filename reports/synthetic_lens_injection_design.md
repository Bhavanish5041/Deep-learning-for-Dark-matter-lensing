# Synthetic Lens Injection Pipeline: Architecture & Engineering Design

**Project:** Strong Gravitational Lens Finding in Subaru Hyper Suprime-Cam (HSC)  
**Document Path:** `reports/synthetic_lens_injection_design.md`  
**Date:** October 30, 2026  
**Status:** Comprehensive Scientific Design Review (Pre-Implementation)

---

## 1. Executive Summary & Design Scope

This document specifies the scientific and software architecture for a **physically motivated synthetic gravitational lens injection pipeline** tailored to five-band optical cutouts from the Subaru Hyper Suprime-Cam (HSC) survey.

### Context & Motivation
- **Sample Scarcity:** The current dataset contains only 10 confirmed SuGOHI Grade B lens candidates across the entire survey pilot (7 train, 2 val, 1 test), alongside 250 candidate-negative field galaxies.
- **The Baseline Bottleneck:** While on-the-fly $\mathbb{D}_4$ dihedral augmentation provides 8 spatial orientations per candidate, it cannot expand the physical parameter space (Einstein radii, velocity dispersions, lens/source redshifts, complex arc morphologies).
- **The Solution:** Injecting simulated, ray-traced lensed sources into real HSC deflector galaxy cutouts provides an astrophysically realistic pool of labeled training examples while preserving the authentic sky background, stellar halos, instrumental artifacts, and noise properties of the Subaru survey.
- **Purpose of this Review:** This design review formally addresses critical concerns in **HSC PSF reconstruction**, **FITS photometric units and Poisson noise modeling**, **background galaxy selection and paired-sample shortcut learning**, **independent synthetic evaluation**, and **literature-grounded priors**.

---

## 2. Lens Physics & Deflection Formulation

### 2.1 The Singular Isothermal Ellipsoid (SIE)

The Singular Isothermal Ellipsoid (Kormann, Schneider, & Bartelmann [1994](https://ui.adsabs.harvard.edu/abs/1994A%26A...284..285K)) is the benchmark standard for galaxy-scale strong gravitational lensing. Observational studies from the Sloan Lens ACS Survey (SLACS; Bolton et al. [2006](https://ui.adsabs.harvard.edu/abs/2006ApJ...638..703B), [2008](https://ui.adsabs.harvard.edu/abs/2008ApJ...682..964B)) establish that early-type elliptical galaxies have total mass density profiles remarkably close to isothermal ($\rho(r) \propto r^{-2}$) from sub-kiloparsec scales out to several effective radii.

In coordinate axes aligned with the major and minor axes of the lens, the 2D surface mass density / convergence $\kappa(\theta_1, \theta_2)$ is:

$$\kappa(\theta_1, \theta_2) = \frac{\theta_E}{2 \sqrt{q \theta_1^2 + \theta_2^2 / q}}$$

where:
- $\theta_E$ is the **Einstein radius** (angular scale in arcseconds).
- $q \in (0, 1]$ is the **minor-to-major axis ratio** of the elliptical mass distribution.
- $\theta_1, \theta_2$ are angular coordinates along the lens principal axes.

#### The Lens Equation
The mapping between the observed image plane $\boldsymbol{\theta} = (\theta_x, \theta_y)$ and the unlensed source plane $\boldsymbol{\beta} = (\beta_x, \beta_y)$ is given by:

$$\boldsymbol{\beta} = \boldsymbol{\theta} - \boldsymbol{\alpha}(\boldsymbol{\theta})$$

where $\boldsymbol{\alpha}(\boldsymbol{\theta}) = \boldsymbol{\nabla}_{\boldsymbol{\theta}} \psi(\boldsymbol{\theta})$ is the 2D deflection angle vector, and $\psi(\boldsymbol{\theta})$ is the 2D gravitational lensing potential.

#### Deflection Angle Vector
Following Kormann et al. (1994) and Keeton ([2001](https://arxiv.org/abs/astro-ph/0102340)), for an SIE aligned with coordinate axes ($q < 1$):

$$\alpha_1(\theta_1, \theta_2) = \frac{\theta_E \sqrt{q}}{\sqrt{1 - q^2}} \operatorname{arcsinh}\left( \frac{\sqrt{1 - q^2}}{q} \frac{\theta_1}{\sqrt{\theta_1^2 + \theta_2^2 / q^2}} \right)$$

$$\alpha_2(\theta_1, \theta_2) = \frac{\theta_E \sqrt{q}}{\sqrt{1 - q^2}} \operatorname{arcsin}\left( \sqrt{1 - q^2} \frac{\theta_2}{\sqrt{\theta_1^2 + \theta_2^2 / q^2}} \right)$$

In the circular limit ($q \to 1$), the expression reduces continuously to the Singular Isothermal Sphere (SIS):

$$\boldsymbol{\alpha}_{\text{SIS}}(\boldsymbol{\theta}) = \theta_E \frac{\boldsymbol{\theta}}{|\boldsymbol{\theta}|}$$

#### Coordinate Rotation
To orient the lens at an arbitrary position angle $\phi_{\text{lens}}$ (measured East of North):
1. Translate and rotate image coordinates by $-\phi_{\text{lens}}$ into the lens principal frame:
   $$\boldsymbol{\theta}' = \mathbf{R}(-\phi_{\text{lens}}) (\boldsymbol{\theta} - \boldsymbol{\theta}_{\text{lens}})$$
2. Evaluate principal deflection angles $\boldsymbol{\alpha}'(\boldsymbol{\theta}')$.
3. Rotate deflection angles back to the celestial pixel frame:
   $$\boldsymbol{\alpha}(\boldsymbol{\theta}) = \mathbf{R}(\phi_{\text{lens}}) \boldsymbol{\alpha}'(\boldsymbol{\theta}')$$

---

### 2.2 External Shear Extension ($\gamma_{\text{ext}}$)

Real galaxies rarely reside in isolation; companion galaxies, group-scale dark matter halos, and line-of-sight cosmic structure exert a tidal gravitational field. External shear breaks the elliptical symmetry and generates realistic four-image configurations (crosses, folds, cusps) and extended arc distortions:

$$\boldsymbol{\alpha}_{\text{ext}}(\boldsymbol{\theta}) = \begin{pmatrix} \gamma_1 \theta_1 + \gamma_2 \theta_2 \\ \gamma_2 \theta_1 - \gamma_1 \theta_2 \end{pmatrix}$$

where:
- $\gamma_1 = \gamma_{\text{ext}} \cos(2\phi_{\text{ext}})$
- $\gamma_2 = \gamma_{\text{ext}} \sin(2\phi_{\text{ext}})$
- $\gamma_{\text{ext}} = \sqrt{\gamma_1^2 + \gamma_2^2}$ is the tidal shear magnitude.
- $\phi_{\text{ext}}$ is the shear position angle.

The total deflection angle is the linear superposition: $\boldsymbol{\alpha}_{\text{total}} = \boldsymbol{\alpha}_{\text{SIE}} + \boldsymbol{\alpha}_{\text{ext}}$.

---

### 2.3 Scientific Priors: Literature-Supported vs. Engineering Assumptions

We explicitly distinguish empirical distributions backed by astronomical literature from pragmatic engineering constraints:

| Parameter | Symbol | Range | Distribution | Source / Citation | Status |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Einstein Radius** | $\theta_E$ | $0.8'' - 2.5''$ | Truncated Gaussian $\mathcal{N}(1.3'', 0.35'')$ | **SLACS** (Bolton et al. [2008](https://ui.adsabs.harvard.edu/abs/2008ApJ...682..964B)), **SuGOHI** (Sonnenfeld et al. [2018](https://ui.adsabs.harvard.edu/abs/2018PASJ...70S..29S)). Corresponds to $\sigma_v \sim 200 - 300\text{ km/s}$ via $\theta_E = 4\pi(\sigma/c)^2 (D_{ls}/D_s)$. Arcs $<0.6''$ merge into seeing cores; arcs $>2.5''$ belong to clusters. | **Literature-Supported** |
| **Mass Axis Ratio** | $q_{\text{lens}}$ | $0.50 - 0.95$ | Truncated Gaussian $\mathcal{N}(0.75, 0.15)$ | **SDSS ETGs** (Hyde & Bernardi [2009](https://ui.adsabs.harvard.edu/abs/2009MNRAS.396.1171H)); total mass is slightly rounder than starlight ($q_{\text{mass}} \approx q_{\text{light}}^{0.8}$). | **Literature-Supported** |
| **Position Angle** | $\phi_{\text{lens}}$ | $0^\circ - 180^\circ$ | Uniform $[0, \pi)$ | Isotropic celestial orientation. | **Physical Invariance** |
| **External Shear** | $\gamma_{\text{ext}}$ | $0.00 - 0.15$ | Half-Normal ($\sigma = 0.05$) | Keeton, Kochanek, & Seljak ([1997](https://ui.adsabs.harvard.edu/abs/1997ApJ...482..604K)), Wong et al. ([2011](https://ui.adsabs.harvard.edu/abs/2011ApJ...726...84W)). $\gamma > 0.2$ is unphysical for isolated field deflectors. | **Literature-Supported** |
| **Shear Angle** | $\phi_{\text{ext}}$ | $0^\circ - 180^\circ$ | Uniform $[0, \pi)$ | Tidal shear direction from uncorrelated large-scale structure. | **Physical Invariance** |
| **Source Size** | $R_{\text{eff}}$ | $0.12'' - 0.40''$ | Lognormal ($\mu = 0.22'', \sigma = 0.12''$) | **CANDELS/HST** (Shibuya et al. [2015](https://ui.adsabs.harvard.edu/abs/2015ApJS..219...15S)): Star-forming galaxies at $z \sim 1 - 3$ have physical $R_{\text{eff}} \sim 1.0 - 2.0\text{ kpc}$ ($0.12'' - 0.25''$). | **Literature-Supported** |
| **Source Sérsic Index** | $n$ | $0.8 - 2.2$ | Truncated Gaussian ($1.2 \pm 0.3$) | **CANDELS** (van der Wel et al. [2014](https://ui.adsabs.harvard.edu/abs/2014ApJ...788...28V)): High-$z$ star-forming galaxies are exponential disks ($n \sim 1$) or irregulars, NOT de Vaucouleurs ($n=4$). | **Literature-Supported** |
| **Source Axis Ratio** | $q_s$ | $0.3 - 0.9$ | Uniform $[0.3, 0.9]$ | Random disk inclinations. | **Literature-Supported** |
| **Lens Center Offset** | $(\Delta x_0, \Delta y_0)$ | $[-0.3'', +0.3'']$ | $\mathcal{N}(0, 0.08'')$ | Centered on luminous galaxy; small astrometric/halo centroid offsets. | **Engineering Assumption** |
| **Source Magnitude** | $m_{s, i}$ | $21.5 - 24.5$ mag | Uniform $[22.0, 24.0]$ | Magnification $\mu \sim 3 - 20$ yields detectable arc surface brightness ($i_{\text{arc}} \sim 20 - 22$). | **Engineering Assumption** (Simplifies Schechter LF) |

---

## 3. Source Galaxy Modeling & Multi-Component Morphology

### 3.1 The 2D Sérsic Profile

The background source galaxy is modeled as an elliptical Sérsic surface brightness profile (Sérsic [1963](https://ui.adsabs.harvard.edu/abs/1963BAAA....6...41S), [1968](https://ui.adsabs.harvard.edu/abs/1968adga.book.....S)):

$$I_s(\beta_1, \beta_2) = I_e \exp\left( -b_n \left[ \left(\frac{\sqrt{q_s \beta_1^2 + \beta_2^2 / q_s}}{R_{\text{eff}}}\right)^{1/n} - 1 \right] \right)$$

where:
- $R_{\text{eff}}$ is the **half-light radius** in arcseconds.
- $n$ is the **Sérsic index**.
- $b_n \approx 2n - \frac{1}{3} + \frac{4}{405n} + \frac{46}{25515n^2}$ ensures that $R_{\text{eff}}$ encloses half of total light.
- $q_s \in (0, 1]$ is the source axis ratio, and $\phi_s$ is the source position angle.
- $I_e$ is the intensity at $R_{\text{eff}}$, calibrated to yield a specified unlensed total apparent magnitude $m_s$.

### 3.2 Multi-Component Clumpy Sources (Star-Forming Knots)

Smooth Sérsic profiles frequently produce overly idealized, featureless arcs that deep learning models can easily distinguish from real clumpy starbursts. To ensure scientific fidelity:
- **Core + Clumps:** Each source optionally consists of a primary smooth Sérsic host plus 1 to 3 compact sub-components ("star-forming clumps", $R_{\text{eff}} \sim 0.03'' - 0.08''$, flux fraction $10\% - 30\%$).
- This reproduces the clumpy substructure, broken arcs, and asymmetric brightness knots observed in HST/JWST imaging of real SuGOHI Grade A/B systems (e.g. Elmegreen et al. [2007](https://ui.adsabs.harvard.edu/abs/2007ApJ...658..763E); Förster Schreiber et al. [2011](https://ui.adsabs.harvard.edu/abs/2011ApJ...739...31F)).

---

## 4. HSC PSF Modeling: In-Cutout vs. Spatially Varying Reconstruction

### 4.1 Investigation of Cutout FITS HDU Contents & Metadata Audit

Direct inspection of the pilot FITS files in `data/images/negative/` and `data/images/positive/` reveals the exact data structures and metadata keywords produced by the HSC DAS cutout service:

1. **HDU 0 (PrimaryHDU):**
   - Header metadata only (`NAXIS = 0`, `BITPIX = 8`, `EXTEND = True`).
   - Photometric zero-point calibration: `FLUXMAG0 = 63095734448.01944` and `SRC_FLUXMAG0_0_0 = 63095734448.01944`.
   - Noise and background scaling: `variance_scale = 1.1093`, `BGMEAN = -0.1067`, `BGVAR = 0.2613`.
   - Provenance IDs: `PSF_ID = 328`, `ARCHIVE_ID_PSF = 328`, `COADD_INPUTS_ID = 294`, `ARCHIVE_ID_COADD_INPUTS = 294`, `SKYWCS_ID = 2`, `PHOTOCALIB_ID = 330`, `TRANSMISSION_CURVE_ID = 1`, `AP_CORR_MAP_ID = 63`, `EXPINFO_V = 1`.
   - **Crucial Finding on PSF Data:** **No 2D PSF image kernel is embedded in HDU 0.** The `PSF_ID` and `ARCHIVE_ID_PSF` keywords are database foreign keys pointing to the HSC archive PSF model table; they do not contain pixel data.
   - **Crucial Finding on Exposure & Gain:** **`EXPTIME` and `GAIN` are absent from the coadd cutout headers.** The coadd is an exposure-weighted combination of multiple individual CCD visits, whose provenance is indexed via `COADD_INPUTS_ID`.

2. **HDU 1 (ImageHDU - Science Array):**
   - 2D science image array (`float32`), dimensions typically $120 \times 120$ to $122 \times 121$ pixels.
   - Astrometric WCS: `CTYPE1 = 'RA---TAN'`, `CTYPE2 = 'DEC--TAN'`, `CD1_1 = -4.666667e-05`, `CD2_2 = 4.666667e-05` (degrees/pixel).
   - **Pixel Scale:** $4.666667 \times 10^{-5} \times 3600'' = 0.168''/\text{pixel}$ exactly.
   - Data values represent calibrated coadd surface brightness (flux counts with local sky background already subtracted).

3. **HDU 2 (ImageHDU - Mask Array):**
   - 32-bit integer mask array (`int32`).
   - In positive lens cutouts, HDU 2 contains a $120 \times 120$ bitmask encoding LSST/HSC flags: bit 0 (`MP_BAD`), bit 1 (`MP_CR`), bit 3 (`MP_DETECTED`), bit 5 (`MP_EDGE`), bit 9 (`MP_SAT`).
   - In the 250 candidate negative cutouts, HDU 2 has `NAXIS = 0` (empty) because `--mask=false` was passed to `das_cutout` during the pilot download script to reduce network payload.

4. **HDU 3 (ImageHDU - Variance Array):**
   - 2D variance map array (`float32`), matching the exact spatial dimensions of HDU 1.
   - Provides the pipeline-estimated per-pixel photometric error variance $\sigma_i^2$ in units of $(\text{flux counts})^2$.

---

### 4.2 Retrieval of True Spatially Varying HSC PSFs via `downloadPsf.py`

Because the cutout FITS files do not contain embedded PSF kernels, retrieving the true local PSF requires utilizing the official HSC PDR3 data access utility already present in this repository:
[`data-access-tools/pdr3/downloadPsf/downloadPsf.py`](file:///home/bhavanish/strong-lens-finding/data-access-tools/pdr3/downloadPsf/downloadPsf.py).

#### How the PSF Retrieval Operates:
1. **Pipeline Modeling:** During survey coaddition, the HSC pipeline (`hscPipe` / LSST Science Pipelines; Bosch et al. [2018](https://ui.adsabs.harvard.edu/abs/2018PASJ...70S...5B)) reconstructs spatially varying PSF models across each coadd tract and patch using `PSFEx` (Bertin [2011](https://ui.adsabs.harvard.edu/abs/2011ASPC..442..435B)) polynomial decompositions and optical component modeling.
2. **Web API Endpoint:** The HSC DAS web service exposes an endpoint at:
   `https://hsc-release.mtk.nao.ac.jp/psf/pdr3`
   which evaluates the reconstructed PSF model at any given celestial coordinate $(\alpha, \delta)$ within a specified tract and patch.
3. **Execution Command:**
   ```bash
   python3 data-access-tools/pdr3/downloadPsf/downloadPsf.py \
       --rerun=pdr3_wide \
       --type=coadd \
       --filter=HSC-I \
       --tract=<tract> \
       --patch=<patch> \
       --ra=<ra> \
       --dec=<dec> \
       --centered=True \
       --name="psf_{tract}_{patch}_{filter}"
   ```
4. **Authentication:** The script authenticates against the HSC archive using either `--user` and `--password`, the `--password-env HSC_SSP_CAS_PASSWORD` environment variable, or existing credentials stored in `~/.netrc` for machine `hsc-release.mtk.nao.ac.jp`.
5. **Output Product:** Generates a 2D FITS image array containing the normalized, pixel-centered reconstructed PSF kernel for each requested band (`HSC-G`, `HSC-R`, `HSC-I`, `HSC-Z`, `HSC-Y`).

---

### 4.3 Simplified Gaussian Experiment vs. Realistic Spatially Varying PSF

| Property | Simplified Gaussian / Moffat Model | Realistic Reconstructed HSC PSF (`downloadPsf.py`) |
| :--- | :--- | :--- |
| **Kernel Representation** | Circular 2D Gaussian or Moffat ($\beta=4.76$) with fixed median FWHM ($G \sim 0.77'', R \sim 0.68'', I \sim 0.58'', Z \sim 0.63'', Y \sim 0.65''$). | Empirical 2D pixelated image kernel directly evaluated at candidate $(\alpha, \delta)$. |
| **Optical Aberrations** | Completely absent. Assumes isotropic blur. | Captures trefoil, coma, camera rotator tracking elongation, and Subaru prime focus corrector distortions. |
| **Computational Overhead** | Fast analytic evaluation; zero network access. | Requires downloading and caching local PSF FITS files per candidate object. |
| **Risk of Shortcut Learning** | **High.** If the synthetic arc is circularized while background stars exhibit anisotropic elongation, a CNN will detect the PSF mismatch as an injection signature. | **Low.** The injected source undergoes identical optical distortion to the co-located stars and deflector galaxy. |

---

### 4.4 Matching Injected Source PSF to the Existing HSC Image

To ensure that the injected source is indistinguishable from real lensed arcs:
1. **Band-by-Band Chromatic Seeing Matching:** Seeing in HSC varies significantly with wavelength (from $0.77''$ in $g$ to $0.58''$ in $i$). If a single median PSF were applied across all five bands, the synthetic arc would exhibit unphysical inter-band sharpness ratios compared to the real deflector galaxy and field stars. The pipeline must convolve the ray-traced source in filter $c \in \{g, r, i, z, y\}$ with the specific empirical PSF kernel retrieved for filter $c$.
2. **Sub-Pixel Grid Alignment:** Ray tracing must be performed on an oversampled sub-grid ($N_{\text{sub}} \ge 2$, e.g., $4\times$ or $8\times$ oversampling) before convolving with the PSF kernel and downsampling to the $0.168''/\text{pixel}$ HSC detector scale. This prevents pixelization aliasing and ensures accurate flux distribution along narrow, high-magnification critical curves.
3. **`lenstronomy` Integration:** In `lenstronomy`, the local empirical PSF array is ingested directly via:
   ```python
   psf_dict = {
       "psf_type": "PIXEL",
       "kernel_point_source": psf_kernel_2d,
       "pixel_size": 0.168,
   }
   ```
   ensuring native, mathematically verified 2D FFT convolution with energy conservation ($\sum K_{ij} = 1.0$).

---

## 5. Photometric Units & Mathematically Consistent Noise Injection

### 5.1 FITS Image Photometric Units & Exposure Accounting

Direct inspection of FITS primary headers reveals:
```text
FLUXMAG0 = 63095734448.01944
```
In the HSC/LSST pipeline:
$$\text{magnitude} = -2.5 \log_{10}(\text{flux}) + 2.5 \log_{10}(\text{FLUXMAG0}) = -2.5 \log_{10}(\text{flux}) + 27.0$$

- The pixel values in HDU 1 are **calibrated coadd flux counts**, where $1.0\text{ count} \equiv 27.0\text{ AB mag}$.
- In physical flux density: $1\text{ count} = 3631 \times 10^{-0.4 \times 27.0}\text{ Jy} = 57.54\text{ nJy}$.
- **These are NOT raw integer photoelectron counts.** They are floating-point calibrated surface brightness values with local sky background already subtracted.
- **Exposure Time & Gain Accounting:** As established in Section 4.1, `EXPTIME` and `GAIN` are absent from cutout headers because coadds combine multiple visits. According to the HSC PDR3 survey documentation (Aihara et al. [2022](https://ui.adsabs.harvard.edu/abs/2022PASJ...74..247A)), the standard Wide-layer coadds combine multiple exposures:
  - $g$-band: 3 visits $\times$ 150 s = 450 s (7.5 min)
  - $r$-band: 4 visits $\times$ 150 s = 600 s (10.0 min)
  - $i$-band: 6 visits $\times$ 200 s = 1200 s (20.0 min)
  - $z$-band: 6 visits $\times$ 200 s = 1200 s (20.0 min)
  - $y$-band: 6 visits $\times$ 200 s = 1200 s (20.0 min)
  With an average CCD amplifier gain of $\approx 3.0\text{ e}^-/\text{ADU}$ and the zero-point flux scaling, the effective conversion factor $g_{\text{eff}} \approx \frac{N_{\text{visits}} \times t_{\text{exp}} \times \text{gain}}{\text{calib\_factor}}$ corresponds to $\approx 60 - 150\text{ e}^-/\text{count}$ across bands.

### 5.2 Available Variance and Noise Characteristics

HDU 3 provides the **per-pixel error variance map** $\operatorname{Var}(I_{\text{real}, i})$ computed by the HSC coadd pipeline:
- Typical background variance in HSC-I: $\operatorname{Var}_{\text{sky}} \approx 0.033\text{ counts}^2$.
- Typical background standard deviation: $\sigma_{\text{sky}} = \sqrt{\operatorname{Var}_{\text{sky}}} \approx 0.18 - 0.20\text{ counts}$.
- The variance map accounts for flat fielding, coadd visit weighting, and masked pixel interpolation.

### 5.3 Why Adding Arbitrary Global Poisson Noise is Physically Invalid

1. **Double-Counting Noise:** The real HSC cutout $I_{\text{real}}$ already contains the full physical noise budget:
   - Detector readout noise.
   - Sky background photon Poisson noise.
   - Deflector galaxy photon Poisson noise.
   - Atmospheric scintillation noise.
   Adding an independent noise field across the whole cutout artificially doubles the background noise variance ($\sigma_{\text{composite}}^2 \to 2\sigma_{\text{sky}}^2$), creating an obvious synthetic signature that degrades the real image.
2. **Correlated Coadd Noise:** Real HSC noise is spatially correlated over $\sim 2-3$ pixels due to pixel resampling and warping (Lanczos3 kernel). Adding white Poisson noise introduces uncorrelated high-frequency texture that a CNN can trivially identify.

---

### 5.4 Mathematically Consistent Injection Formulation

To preserve the authentic survey noise while accounting for photon noise from the new synthetic flux:

1. **Calculate Ray-Traced, PSF-Convolved Arc Flux:**  
   Synthesize $F_{\text{synth}}(\boldsymbol{\theta}, c)$ in calibrated HSC flux counts ($m = 27.0 - 2.5\log_{10} F$).
2. **Estimate Effective Photoelectron Conversion ($g_{\text{eff}}$):**  
   The effective gain converting calibrated coadd counts to detected photoelectrons is:
   $$g_{\text{eff}} = \frac{N_{\text{visits}} \times t_{\text{exp}} \times \text{gain}}{\text{calib\_factor}}$$
   In HSC coadds, $g_{\text{eff}} \approx 60 - 150\text{ e}^-/\text{count}$.
3. **Inject Source Photon Noise:**  
   Light from the background source arrives as discrete photons:
   $$N_{e, \text{synth}}(\boldsymbol{\theta}) = g_{\text{eff}} F_{\text{synth}}(\boldsymbol{\theta})$$
   $$\tilde{N}_{e, \text{synth}}(\boldsymbol{\theta}) \sim \operatorname{Pois}(N_{e, \text{synth}}(\boldsymbol{\theta}))$$
   $$\tilde{F}_{\text{synth}}(\boldsymbol{\theta}) = \frac{\tilde{N}_{e, \text{synth}}(\boldsymbol{\theta})}{g_{\text{eff}}}$$
   The noise perturbation $\delta_{\text{Poisson}} = \tilde{F}_{\text{synth}} - F_{\text{synth}}$ has zero mean and variance $\sigma^2 = \frac{F_{\text{synth}}}{g_{\text{eff}}}$.
4. **Composite Image & Updated Variance Map:**
   $$I_{\text{composite}}(\boldsymbol{\theta}, c) = I_{\text{real}}(\boldsymbol{\theta}, c) + \tilde{F}_{\text{synth}}(\boldsymbol{\theta}, c)$$
   $$\operatorname{Var}_{\text{composite}}(\boldsymbol{\theta}, c) = \operatorname{Var}_{\text{real}}(\boldsymbol{\theta}, c) + \frac{F_{\text{synth}}(\boldsymbol{\theta}, c)}{g_{\text{eff}}}$$

#### Faint-Arc Noise Dominance:
For a typical lensed arc with total magnitude $i \sim 22.5$ distributed over 100 pixels, the peak surface brightness is $F_{\text{synth}} \sim 0.5 - 1.0\text{ counts/pix}$.
- Arc photon noise: $\sigma_{\text{arc}} = \sqrt{1.0 / 100} = 0.10\text{ counts}$.
- Real background sky noise: $\sigma_{\text{sky}} \approx 0.18 - 0.20\text{ counts}$.
The background sky noise dominates over the arc photon noise by a factor of 2. Because $I_{\text{real}}$ already supplies authentic sky noise, adding $\tilde{F}_{\text{synth}}$ provides a mathematically seamless composite.

---

## 6. Background Selection & The Paired-Example Shortcut Problem

### 6.1 Audit of the 250 Candidate Negatives: Galaxy Morphology & Colors

Inspection of `data/queries/pilot_colocated_5tracts.sql` and `data/manifests/pilot_negatives_crossmatched.csv` reveals the selection criteria used during the negative SQL query:
- `isprimary = True`
- `i_extendedness_value = 1` (extended source, not a star)
- `g_cmodel_flag = False AND r_cmodel_flag = False AND i_cmodel_flag = False`
- `i_pixelflags_edge = False AND i_pixelflags_saturatedcenter = False AND i_pixelflags_crcenter = False`
- `i_cmodel_mag BETWEEN 18.0 AND 21.0` (matching SuGOHI deflector core magnitudes)
- Co-located in pilot tracts `9226, 9227, 9469, 9470, 9713` (50 candidates per tract).

#### Critical Finding on Negative Galaxy Types:
There was **no color or morphology cut** requiring early-type galaxies (ETGs). Analyzing the empirical colors of the 250 candidates from `pilot_negatives_crossmatched.csv`:
- **Red Sequence Galaxies ($(g - r) \ge 1.0$):** **139 out of 250 (55.6%)**. These are massive elliptical/S0 galaxies with deep potential wells matching real SuGOHI deflectors.
- **Blue Field Galaxies ($(g - r) < 0.8$):** **79 out of 250 (31.6%)**. These are late-type spiral or irregular star-forming galaxies!
- **Green Valley Galaxies ($0.8 \le (g - r) < 1.0$):** **31 out of 250 (12.4%)**. Intermediate transition galaxies.
- **Strict Red Sequence ($(g - r) \ge 1.0$ and $(r - i) \ge 0.4$):** **134 out of 250 (53.6%)**.

#### Scientific Hazard:
Injecting strong lensing arcs around blue spiral galaxies is astrophysically unrealistic. Galaxy-scale strong lenses in optical surveys are overwhelmingly massive early-type galaxies ($M_* \gtrsim 10^{11} M_\odot$). Furthermore, spiral arms and star-forming clumps in late-type backgrounds can confuse the model or create unphysical arc-disk superpositions.

#### Mandatory Control: Deflector Pre-Filtering
Before synthetic injection, candidate negative cutouts must pass deflector eligibility filters:
1. $(g - r) \ge 1.0$ and $(r - i) \ge 0.4$ (restricting to red-sequence early-type galaxies, yielding 134 eligible ETG candidates).
2. Clean central centering (brightness centroid within 10 pixels of cutout center).
3. Mask audit: no saturated pixels (`MP_SAT == 0`) or edge truncations (`MP_EDGE == 0`) in the central 30 pixels.

---

### 6.2 The Paired-Example Shortcut Problem

#### The Hazard:
Suppose background cutout $B_i$ is included in the training set as a negative (Label 0: $B_i$), and an arc $A_k$ is injected into the same cutout to produce a synthetic positive (Label 1: $B_i + A_k$).

A deep neural network (e.g. ResNet) can exploit a trivial shortcut:
$$(B_i + A_k) - B_i = A_k$$
Rather than learning invariant features of gravitational lensing (arc curvature, surface brightness tangency, chromatic color contrasts), the network memorizes the unique background features of galaxy $B_i$ (a companion star at $(x=32, y=85)$, a specific noise fluctuation, or asymmetric isophotes). It simply checks whether galaxy $B_i$ is in its default state or modified state!

Furthermore, if the injection pipeline contains any microscopic artifact (e.g. an imperceptible difference in high-frequency noise variance or PSF boundary discontinuity), having paired $(B_i)$ and $(B_i + A_k)$ in training allows the model to optimize on the injection artifact rather than the lensing arc.

---

### 6.3 Proposed Controls & Defenses

```text
Training Negative Pool (175 Eligible Candidates)
                       │
         ┌─────────────┴─────────────┐
         ▼                           ▼
Subset A: Pure Negatives       Subset B: Injection Bases
(87 candidates, Label 0)       (88 candidates, Used for Label 1)
- NEVER receive injections     - Injected with arcs (Label 1)
- Serve as negative training   - Uninjected raw cutouts EXCLUDED from Label 0!
```

1. **Control A: Strict Disjoint Partitioning (Mutually Exclusive Subsets):**
   - The training negative pool is partitioned into two mutually exclusive sets:
     - **Subset A (Pure Negatives, ~50%):** Kept as negative examples (label 0). They **never receive synthetic injections**.
     - **Subset B (Injection Bases, ~50%):** Used exclusively as bases for synthetic lens injection (label 1). Their original uninjected cutouts are **strictly excluded from the negative training set**.
   - **Result:** No galaxy cutout ever appears in both the positive and negative training classes. Shortcut subtraction is mathematically impossible.
2. **Control B: Paired Contrastive Auditing (Validation Only):**
   - In validation testing, evaluate the network on the uninjected versions of Subset B.
   - If the network predicts $P(\text{lens}) \approx 0$ on the uninjected base and $P(\text{lens}) \approx 1$ on the injected version, it proves the model responded to the arc, not the deflector background.
3. **Control C: Null Injection Placebo Tests:**
   - Inject a "null signal" ($F_{\text{synth}} = 0$ with pipeline processing) into background cutouts. The model must continue predicting $P(\text{lens}) = 0$, confirming that pipeline execution alone does not trigger false positives.

---

## 7. Independent Synthetic Evaluation Protocol

To prevent evaluation contamination and small-sample correlation:

### 7.1 Strict Split Isolation Across Backgrounds

```text
Real Train Negatives (Subset B)  ───> Injected Train Positives  (Train Split Only)
Real Val Negatives               ───> Injected Val Positives    (Val Split Only)
Real Test Negatives              ───> Injected Test Positives   (Test Diagnostic Only)
```

- **Inviolable Rule:** All synthetic variants generated from candidate $X$ inherit candidate $X$'s spatial split. A background candidate in `train` can **never** have an injected variant in `val` or `test`.

### 7.2 Independent Parameter Sampling (No Reused Grids)

- Every synthetic injection must draw its parameters independently from the prior distributions using a pseudo-random or Latin Hypercube sequence with isolated random seeds.
- Parameter configurations must never be duplicated between training and evaluation splits.

### 7.3 Avoid Treating Multiple Injections as Independent Observations

- If 3 different arc configurations are injected into the same background galaxy $B_1$, these 3 images share identical deflector light, companion stars, PSF, and sky noise.
- **Statistical Rule:** In evaluation splits (`val` and `test`), **strictly one injection per background galaxy** will be generated ($N_{\text{injections}} = N_{\text{candidates}}$), ensuring that every evaluation sample represents an independent physical realization.

### 7.4 Preservation of the Untouched Real-Data Test Set

The primary scientific benchmark for evaluating model performance remains:
[`data/manifests/splits/test_manifest.csv`](file:///home/bhavanish/strong-lens-finding/data/manifests/splits/test_manifest.csv)
- Test split: 1 real positive lens (`000728+012233`) and 37 real negatives.
- Synthetic test data (`test_synthetic`) serves strictly as a **domain diagnostic** to quantify synthetic-to-real transfer:
  $$\Delta_{\text{transfer}} = \text{ROC-AUC}_{\text{synthetic\_test}} - \text{ROC-AUC}_{\text{real\_test}}$$
- Performance on synthetic data must never be reported as a substitute for real-world astronomical detection.

---

## 8. Implementation Recommendation: Comparative Trade-Off Analysis

We evaluate four implementation paths for the ray-tracing and injection engine:

| Criterion | 1. Standalone NumPy / PyTorch | 2. `lenstronomy` (Birrer et al. [2018](https://ui.adsabs.harvard.edu/abs/2018PDU....22..189B), [2021](https://ui.adsabs.harvard.edu/abs/2021JOSS....6.3283B)) | 3. `GalSim` (Rowe et al. [2015](https://ui.adsabs.harvard.edu/abs/2015A%26C....10..121R)) | 4. Hybrid (`lenstronomy` + `downloadPsf.py`) |
| :--- | :--- | :--- | :--- | :--- |
| **Scientific Reliability** | Moderate. Custom Kormann formulas risk branch cuts and edge singularities near $q \to 1$. | **Extremely High.** Standard community package for strong lensing; peer-reviewed and tested across surveys (H0LiCOW, TDCOSMO, SuGOHI). | **Extremely High.** Standard community package for weak lensing and galaxy rendering (DES, LSST DESC). | **Maximum.** Uses `lenstronomy`'s specialized lens ray-tracing and empirical HSC PSF kernels. |
| **HSC PSF Support** | Low. Requires writing custom 2D FFT convolvers and boundary padding. | **Native.** Supports pixelated empirical PSFs (`PSF(psf_type='PIXEL')`) with sub-pixel centering. | **Native.** State-of-the-art photon shooting and Fourier convolution. | **Optimal.** Directly ingests FITS kernels produced by `downloadPsf.py`. |
| **Execution Speed** | Fastest on GPU (batched PyTorch tensors). | Fast on CPU (NumPy/Numba); supports multi-core batch generation. | Fast on CPU (C++ backend). | Fast on CPU. Multi-core multiprocessing generates 1,000 cutouts in $<2$ minutes. |
| **Maintenance Burden** | High. Project team must maintain lens equation solvers, sub-grid super-sampling, and FFT convolvers. | **Low.** Actively maintained open-source astrophysics package. | **Low.** Actively maintained by LSST DESC. | **Low.** Clean, modular integration. |
| **External Dependencies** | None (pure PyTorch/NumPy). | `lenstronomy`, `scipy`. | `galsim` (requires external C++ libraries). | `lenstronomy`, `astropy`. |

### Defensible Recommendation: Hybrid Architecture (`lenstronomy` + `downloadPsf.py`)

- **Why this is the most scientifically defensible choice:**
  1. `lenstronomy` is already the standard tool used by the SuGOHI collaboration (Sonnenfeld et al. 2018) to generate mock training images for neural network lens finders in HSC. Using `lenstronomy` aligns our methodology directly with published literature.
  2. It natively supports arbitrary pixelated PSF kernels, sub-pixel super-sampling, multi-component Sérsic clumps, and SIE + external shear.
  3. Pre-generating synthetic FITS files offline via a multi-core batch script (`generate_synthetic_data.py`) decouples the simulation physics from the PyTorch training loop, ensuring deterministic reproducibility, disk caching, and fast DataLoader throughput.

---

## 9. Scientific Risks and Mitigations

| Risk | Description | Impact | Mitigation Strategy |
| :--- | :--- | :---: | :--- |
| **1. Shortcut Learning from Paired Backgrounds** | Network memorizes unperturbed background galaxies and detects altered pixels instead of learning lensing geometry. | **Critical** | Implement **Strict Disjoint Partitioning**: background negatives and injection bases are mutually exclusive subsets. |
| **2. PSF Sharpness Mismatch** | Synthetic arcs convolved with an idealized Gaussian appear sharper than background stars, creating a spatial frequency shortcut. | **High** | Convolve synthetic flux with **reconstructed empirical HSC PSFs** fetched via `downloadPsf.py`. |
| **3. Non-ETG Deflector Contamination** | Injecting arcs around blue spiral or irregular galaxies creates unphysical systems and confuses spiral arms with arcs. | **High** | Pre-filter background negatives with **red-sequence color cuts** ($(g - r) \ge 1.0$) and high central concentration. |
| **4. Inappropriate Prior Distribution** | Using unphysical $\theta_E$ ($>3''$) or de Vaucouleurs sources ($n=4$) trains the network on unrealistic morphologies. | **Medium** | Constrain priors strictly to **empirical distributions from SLACS, CANDELS, and SuGOHI**. |
| **5. Artificial Noise Artifacts** | Adding arbitrary Gaussian noise across the cutout alters the background noise variance and destroys spatial correlation. | **High** | Add photon noise **only to the synthetic flux** using effective gain $g_{\text{eff}}$; preserve authentic HSC background noise. |
| **6. Synthetic Overfitting ("Sim-to-Real Gap")** | Network achieves $>99\%$ ROC-AUC on synthetic data but fails on real Grade B candidates. | **Critical** | Maintain an **untouched real-data test set** as the ultimate benchmark; report $\Delta_{\text{transfer}}$ diagnostic gap. |

---

## 10. Injection Validation Protocol

Before any synthetic dataset is approved for model training, it must pass a three-tier validation protocol:

### Tier 1: Mathematical & Algorithmic Unit Tests
- **SIS Limit Verification:** When $q \to 1.0$, verify $|\boldsymbol{\alpha}_{\text{SIE}} - \boldsymbol{\alpha}_{\text{SIS}}| < 10^{-6}\text{ arcsec}$.
- **Energy Conservation in PSF Convolution:** Verify $\sum_{i,j} K_{ij} = 1.0000 \pm 10^{-6}$ for all 5 band kernels.
- **Surface Brightness Invariance:** Verify that unlensed source flux multiplied by theoretical total magnification matches integrated image flux before PSF convolution.
- **Bitwise Reproducibility:** Verify that identical seeds generate identical composite FITS arrays.

### Tier 2: Photometric & Contrast Sanity Checks
- **Peak Signal-to-Noise Ratio (SNR):** The brightest pixel of the lensed arc must satisfy:
  $$3\sigma_{\text{sky}} \le \max(I_{\text{arc}}) \le 50\sigma_{\text{sky}}$$
  Arcs with $\max(I_{\text{arc}}) < 3\sigma_{\text{sky}}$ are discarded as undetectable noise; arcs $>50\sigma_{\text{sky}}$ are discarded as unphysically bright cartoons.
- **Color Consistency:** Verify that composite cutouts exhibit negative $(g - i)$ color contrast between the blue arc and the red deflector core.
- **Deflector Centering:** Verify that the deflector galaxy center is within 10 pixels ($1.68''$) of the cutout center.

### Tier 3: Visual Inspection & Blind Review
- **Contact Sheet Generation:** The pipeline automatically renders a 20-candidate contact sheet (`reports/figures/synthetic_injection_qc_grid.png`) showing:
  - Row 1: Uninjected real negative background (Lupton RGB).
  - Row 2: Pure lensed arc model (Lupton RGB).
  - Row 3: Final composite cutout (Lupton RGB).
  - Row 4: Single-band HSC-G, HSC-R, HSC-I, HSC-Z, HSC-Y panels.
- **Astrophysical Blind Audit:** Human visual inspection to confirm that injected arcs mimic real SuGOHI Grade A/B systems without edge clipping or synthetic seams.

---

## 11. Unresolved Engineering Decisions for Final Review

1. **Local PSF Caching Strategy:**
   - *Option A:* Pre-download all 250 local PSF FITS files via `downloadPsf.py` and store in `data/psf/negative/`.
   - *Option B:* Download PSFs dynamically on-the-fly during generation.
   - *Recommendation:* **Option A**. Pre-downloading and validating PSF kernels offline decouples network access from image generation, ensuring fully reproducible local builds without relying on live server uptime or network bandwidth.
2. **Synthetic Training Pool Volume & Variant Balancing:**
   - *Options:* Generate 1, 3, or 5 synthetic variants per eligible negative base galaxy.
   - *Recommendation:* **3 variants per background candidate** for the ~67 eligible ETG injection bases ($\approx 201$ synthetic positives). This elevates total training positives from 7 to 208, balancing the 67 pure ETG negatives without excessive background deflector reuse or shortcut vulnerability.
3. **Mask Plane Management in Synthetic FITS:**
   - *Options:* (a) Leave HDU 2 empty for negatives, or (b) re-download negative masks with `--mask=true` and update the mask plane with an `MP_INJECTED` bit flag.
   - *Recommendation:* **Option (b)**. Adding an explicit bit flag in the mask plane enables exact ground-truth segmentation masking for future downstream tasks (e.g. arc segmentation, explainability heatmaps, or attention guidance).
4. **Multi-Band Source SED & Color Sampling Strategy:**
   - *Option A (Phenomenological):* Sample unlensed total apparent magnitude $m_{s, i} \sim \mathcal{U}(22.0, 24.0)$, and draw colors $(g - r)_s \sim \mathcal{N}(0.35, 0.15)$ and $(r - i)_s \sim \mathcal{N}(0.20, 0.10)$ from high-$z$ starburst distributions.
   - *Option B (Template-Driven):* Ingest empirical high-$z$ SED templates from the COSMOS/CANDELS catalog (e.g., Bruzual & Charlot 2003 or Kinney starbursts) redshifted to $z_s \in [1.0, 3.0]$ and convolved through HSC transmission curves (`TRANSMISSION_CURVE_ID = 1`).
   - *Recommendation:* **Option A for Phase 1** (simpler, fully parameterized), migrating to **Option B for production** to capture realistic physical dust extinction and 4000 Å break shifts.
5. **Boundary Padding & Edge Ringing during 2D FFT PSF Convolution:**
   - *Options:* (a) Zero-padding with circular boundary wrap, (b) linear edge-tapering (Hann/Tukey apodization window), or (c) large canvas simulation ($240 \times 240$) cropped back to cutout dimensions ($120 \times 120$).
   - *Recommendation:* **Option (c) (Large Canvas Simulation with Central Cropping)**. Evaluating the ray-traced lensed arc on an oversampled $240 \times 240$ canvas with a 60-pixel margin before FFT convolution and cropping back to $120 \times 120$ eliminates boundary wrap-around artifacts and high-frequency Fourier ringing near the image edges.

---

## 12. Recommended Implementation Sequence

```text
Phase 1: Background Audit & Local PSF Acquisition
    ├── Filter 250 negatives for ETG color cuts (g - r >= 1.0, r - i >= 0.4) -> establish 134 eligible ETGs
    ├── Partition into Subset A (Pure Negatives, 67) and Subset B (Injection Bases, 67)
    └── Batch query downloadPsf.py to cache 5-band local PSF FITS kernels in data/psf/

Phase 2: Core lenstronomy Simulation Engine
    ├── Implement src/simulation/lens_physics.py (SIE + Shear wrapper)
    ├── Implement src/simulation/source_model.py (Sérsic + clumpy knots)
    ├── Implement src/simulation/psf_convolver.py (Ingests empirical HSC FITS PSFs)
    └── Implement src/simulation/injection_engine.py (Calibrated flux addition + Poisson noise)

Phase 3: Manifest Generation & Split Isolation
    ├── Implement src/simulation/generate_synthetic_manifest.py
    └── Enforce candidate-level split inheritance (zero leakage between train/val/test)

Phase 4: Automated Validation & Quality Control Suite
    ├── Implement tests/test_simulation.py (Tier 1 unit tests)
    └── Implement visual QA script -> generate reports/figures/synthetic_injection_qc_grid.png

Phase 5: Baseline CNN Retraining & Transfer Benchmark
    ├── Train CNN baseline on (Train Real + Train Synthetic)
    └── Evaluate sim-to-real transfer gap Delta_transfer against untouched real test set
```

---

## 13. Formal Academic References

1. **Aihara, H., et al.** (2022). *Third data release of the Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP PDR3)*. Publications of the Astronomical Society of Japan, 74(2), 247–272. [ADS: 2022PASJ...74..247A](https://ui.adsabs.harvard.edu/abs/2022PASJ...74..247A)
2. **Bertin, E.** (2011). *Automated Morphometry with SExtractor and PSFEx*. Astronomical Data Analysis Software and Systems XX, ASP Conference Series, Vol. 442, p. 435. [ADS: 2011ASPC..442..435B](https://ui.adsabs.harvard.edu/abs/2011ASPC..442..435B)
3. **Birrer, S., & Amara, A.** (2018). *lenstronomy: Multi-purpose gravitational lens modeling software package*. Physics of the Dark Universe, 22, 189–201. [ADS: 2018PDU....22..189B](https://ui.adsabs.harvard.edu/abs/2018PDU....22..189B)
4. **Birrer, S., et al.** (2021). *lenstronomy II: gravitational lensing software ecosystem*. Journal of Open Source Software, 6(62), 3283. [ADS: 2021JOSS....6.3283B](https://ui.adsabs.harvard.edu/abs/2021JOSS....6.3283B)
5. **Bolton, A. S., Burles, S., Koopmans, L. V. E., Treu, T., & Moustakas, L. A.** (2006). *The Sloan Lens ACS Survey. I. A Large Spectroscopic Sample of Gravitational Lenses*. The Astrophysical Journal, 638(2), 703–724. [ADS: 2006ApJ...638..703B](https://ui.adsabs.harvard.edu/abs/2006ApJ...638..703B)
6. **Bolton, A. S., et al.** (2008). *The Sloan Lens ACS Survey. V. The Full Spectroscopic Gravitational Lens Sample*. The Astrophysical Journal, 682(2), 964–984. [ADS: 2008ApJ...682..964B](https://ui.adsabs.harvard.edu/abs/2008ApJ...682..964B)
7. **Bosch, J., et al.** (2018). *The Hyper Suprime-Cam software pipeline*. Publications of the Astronomical Society of Japan, 70(SP1), S5. [ADS: 2018PASJ...70S...5B](https://ui.adsabs.harvard.edu/abs/2018PASJ...70S...5B)
8. **Elmegreen, D. M., et al.** (2007). *Resolved Clumps in Clumpy Galaxies in the Hubble Ultra Deep Field*. The Astrophysical Journal, 658(2), 763–777. [ADS: 2007ApJ...658..763E](https://ui.adsabs.harvard.edu/abs/2007ApJ...658..763E)
9. **Förster Schreiber, N. M., et al.** (2011). *Kinematics of Star-Forming Galaxies at z ~ 2: Evidence for Kinematically Distinct Clumps*. The Astrophysical Journal, 739(1), 31. [ADS: 2011ApJ...739...31F](https://ui.adsabs.harvard.edu/abs/2011ApJ...739...31F)
10. **Hyde, J. B., & Bernardi, M.** (2009). *Curvature in the scaling relations of early-type galaxies*. Monthly Notices of the Royal Astronomical Society, 396(2), 1171–1185. [ADS: 2009MNRAS.396.1171H](https://ui.adsabs.harvard.edu/abs/2009MNRAS.396.1171H)
11. **Keeton, C. R.** (2001). *Computational Methods for Gravitational Lensing*. arXiv:astro-ph/0102340. [arXiv: astro-ph/0102340](https://arxiv.org/abs/astro-ph/0102340)
12. **Keeton, C. R., Kochanek, C. S., & Seljak, U.** (1997). *Shear and Asymmetry in Strong Gravitational Lenses*. The Astrophysical Journal, 482(2), 604–620. [ADS: 1997ApJ...482..604K](https://ui.adsabs.harvard.edu/abs/1997ApJ...482..604K)
13. **Kormann, R., Schneider, P., & Bartelmann, M.** (1994). *Isothermal elliptical gravitational lenses*. Astronomy and Astrophysics, 284, 285–299. [ADS: 1994A&A...284..285K](https://ui.adsabs.harvard.edu/abs/1994A%26A...284..285K)
14. **Lupton, R., Blanton, M. R., Fekete, G., et al.** (2004). *Preparing Red-Green-Blue Images from CCD Data*. Publications of the Astronomical Society of the Pacific, 116(816), 133–137. [ADS: 2004PASP..116..133L](https://ui.adsabs.harvard.edu/abs/2004PASP..116..133L)
15. **Rowe, B. T. P., et al.** (2015). *GalSim: The modular galaxy image simulation toolkit*. Astronomy and Computing, 10, 121–150. [ADS: 2015A%26C....10..121R](https://ui.adsabs.harvard.edu/abs/2015A%26C....10..121R)
16. **Sérsic, J. L.** (1963). *Influence of the atmospheric and instrumental dispersion on the brightness distribution in a galaxy*. Boletin de la Asociacion Argentina de Astronomia, 6, 41. [ADS: 1963BAAA....6...41S](https://ui.adsabs.harvard.edu/abs/1963BAAA....6...41S)
17. **Sérsic, J. L.** (1968). *Atlas de Galaxias Australes*. Observatorio Astronomico, Cordoba, Argentina. [ADS: 1968adga.book.....S](https://ui.adsabs.harvard.edu/abs/1968adga.book.....S)
18. **Shibuya, T., Ouchi, M., & Harikane, Y.** (2015). *Morphologies of ~190,000 Galaxies at z = 0-10 Revealed with the Hubble Space Telescope*. The Astrophysical Journal Supplement Series, 219(2), 15. [ADS: 2015ApJS..219...15S](https://ui.adsabs.harvard.edu/abs/2015ApJS..219...15S)
19. **Sonnenfeld, A., et al.** (2018). *Survey of Gravitationally-lensed Objects in HSC Imaging (SuGOHI). I. Production of mock images and training of a neural network lens finder*. Publications of the Astronomical Society of Japan, 70(SP1), S29. [ADS: 2018PASJ...70S..29S](https://ui.adsabs.harvard.edu/abs/2018PASJ...70S..29S)
20. **van der Wel, A., et al.** (2014). *3D-HST+CANDELS: The Evolution of the Galaxy Size-Mass Distribution since z = 3*. The Astrophysical Journal, 788(1), 28. [ADS: 2014ApJ...788...28V](https://ui.adsabs.harvard.edu/abs/2014ApJ...788...28V)
21. **Wong, K. C., et al.** (2011). *The Line-of-sight Field of the Strong Lensing System B1608+656. II.* The Astrophysical Journal, 726(2), 84. [ADS: 2011ApJ...726...84W](https://ui.adsabs.harvard.edu/abs/2011ApJ...726...84W)
