# Systematic Literature Review and Research Foundations: Machine Learning for Strong Gravitational Lens Discovery

**Document ID:** `reports/literature_review_ieee.md`  
**Project:** Deep Learning for Strong Gravitational Lens Finding in HSC-SSP Survey Data  
**Standards:** IEEE Citation & Documentation Standard  
**Date:** November 2026  

---

## Abstract

Strong gravitational lensing provides an indispensable astrophysical tool for constraining cosmological parameters ($H_0$), testing dark matter particle physics candidates via subhalo mass functions, and probing high-redshift star-forming galaxies under extreme magnification. However, the discovery of galaxy-scale strong lenses within multi-terabyte optical surveys represents a severe needle-in-a-haystack classification challenge, with expected true lens occurrence rates of order $10^{-4}$ among massive early-type galaxies. Over the past decade, automated deep learning methods—principally Convolutional Neural Networks (CNNs)—have emerged to replace manual visual inspection and classical template matching. This report provides a systematic, peer-reviewed literature review encompassing 15 pivotal studies spanning 2017 to 2026. We examine model architectures, simulation fidelities, observational selection functions, rotation equivariance, vision transformers, and the synthetic-to-real domain gap. Synthesizing these empirical findings, we establish the explicit research gap, motivation, formal problem statement, and experimental objectives guiding the five-band Subaru Hyper Suprime-Cam (HSC-SSP) strong lens finding framework.

---

## 1. Systematic Literature Review Table

The following table synthesizes 15 peer-reviewed publications directly addressing automated strong lens finding, neural network selection functions, synthetic training data fidelity, and geometric equivariance. All bibliographic metadata, digital object identifiers (DOIs), datasets, methods, and numerical findings have been strictly verified against journal records.

| Reference | Research Objective | Dataset | Method | Key Findings | Relevance to Current Research |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[4] Hezaveh et al. (2017)** *Nature* [10.1038/nature23463] | Fast automated estimation of Singular Isothermal Ellipsoid (SIE) lens parameters without manual likelihood sampling. | Thousands of simulated lens cutouts with realistic HST-like noise and lens galaxy light profiles. | Deep CNNs (Inception-v3 / custom feedforward) trained to regress SIE parameters ($\theta_E, \gamma, e, \phi$); Independent Component Analysis (ICA) for deflector light subtraction. | Predicted physical lens parameters with accuracy comparable to MCMC modeling while achieving a speed-up factor of $\sim 10^7$ ($\sim 100$ systems/second on a single GPU). | Establishes the foundational feasibility of CNNs for lens parameter recovery and demonstrates the utility of automated light subtraction prior to classification. |
| **[5] Lanusse et al. (2018)** *MNRAS* [10.1093/mnras/stx1665] | Automated galaxy–galaxy strong lens discovery for next-generation surveys (LSST, Euclid, Roman). | Large-scale synthetic simulations matching LSST observing conditions (seeing, noise, depth, and PSF). | CMU DeepLens: Deep Residual Networks (ResNet-based CNNs) trained exclusively on realistic mock image simulations. | Achieved 90% completeness at a 99% non-lens rejection rate on high signal-to-noise lensed systems with larger Einstein radii ($\theta_E \gtrsim 1.0''$). Emphasized that simple synthetic mocks fail on realistic survey complexities. | Motivated the adoption of residual architectures (BasicBlock skip connections) and highlighted that synthetic training sets must model true survey PSF and noise properties. |
| **[6] Petrillo et al. (2019)** *MNRAS* [10.1093/mnras/sty2683] | Evaluate CNN lens-finders on wide-field astronomical survey data from the Kilo Degree Survey (KiDS). | 21,789 Luminous Red Galaxies (LRGs) from KiDS DR3, combined with simulated gravitationally lensed source arcs. | Comparative evaluation of two CNN models: Model 1 trained solely on single $r$-band morphological data; Model 2 trained on $g-r-i$ color composite cutouts. | Single-band $r$ model achieved higher purity ($\sim 40\%$) and successfully retrieved 3 of 4 confirmed lenses, showing structural morphology often dominates over color cues in ground-based seeing. | Directly informs our five-band ($g, r, i, z, y$) architectural comparison, underscoring the necessity of testing whether multi-band chromaticity genuinely improves candidate ranking over spatial features. |
| **[7] Metcalf et al. (2019)** *A&A* [10.1051/0004-6361/201832797] | Standardized community benchmark to systematically assess automated strong lens finding algorithms. | 100,000 simulated mock cutouts across space-based (Euclid-like) and ground-based (KIDS-like) imaging conditions. | Open challenge comparing classical arc finders, Support Vector Machines (SVMs), and diverse CNN architectures submitted by international teams. | Deep CNNs decisively outperformed traditional algorithmic finders and visual inspection, with top models identifying $>50\%$ of lenses at zero false positives on high-contrast systems. | Demonstrates that CNNs provide superior ROC-AUC and PR-AUC performance, while highlighting that model ranking strongly depends on the evaluation dataset's realism. |
| **[8] Davies et al. (2019)** *MNRAS* [10.1093/mnras/stz1288] | Automated discovery of complex, rare lens morphologies (Einstein rings and arcs) convolved to ESA Euclid resolution. | Mock lensed systems convolved with Euclid VIS PSFs, embedded into real cosmological background cutouts. | Custom deep CNN classification pipeline evaluating network response to instrument-specific point spread functions. | Recovered high fractions of visual-grade lenses while suppressing non-lensing galaxy contaminants. Demonstrated that PSF matching is critical to preventing false-positive ring triggers on ring galaxies. | Informs our empirical HSC PSF convolution design in Phase 1D/Phase 2, confirming that un-convolved synthetic sources cause severe model overconfidence. |
| **[9] Jacobs et al. (2019)** *MNRAS* [10.1093/mnras/stz272] | Discover high-redshift ($z > 0.8$) strong gravitational lenses in Dark Energy Survey (DES) Year 3 imaging. | 1.1 million DES candidate galaxies filtered by colour–magnitude cuts ($1.8 < g-i < 5.0$); 250,000 mock synthetic lens injections. | Ensemble of deep CNNs scoring candidate cutouts between 0.0 and 1.0, followed by human expert validation of top candidates. | Narrowed 1.1 million galaxies down to 7,301 high-scoring targets, from which 84 high-probability new strong lenses were visually and spectroscopically confirmed. | Validates the practical operational paradigm: deep learning acts as a high-throughput candidate prioritization filter preceding expert astronomical inspection. |
| **[10] Sonnenfeld et al. (2020)** *A&A* [10.1051/0004-6361/202038067] | Crowdsourced discovery of strong lenses across 442 deg² of Subaru HSC-SSP imaging via the Space Warps project. | Parent sample of ~300,000 massive galaxies ($0.2 < z_{\text{phot}} < 1.2$, $\log M_* > 11.2$) in HSC-SSP. | Citizen science classification by ~6,000 volunteers on Zooniverse, cross-compared with the automated YattaLens algorithmic finder. | Discovered 14 definite, 129 probable, and 581 possible strong lenses. Crowdsourcing yielded roughly twice the verified candidates of automated arc finders, highlighting automated incompleteness. | Provided the ground-truth SuGOHI Grade A/B positive lens catalogue utilized directly in our training and candidate-level evaluation splits. |
| **[11] Magro et al. (2021)** *MNRAS* [10.1093/mnras/stab1635] | Cross-architecture comparison of CNN topologies for high-throughput lens finding across ground- and space-based regimes. | Lens Finding Challenge benchmark datasets (ground-based KiDS-like and space-based Euclid-like). | Modular LEXACTUM framework evaluating multiple CNN backbones, comparing inference runtime and discrimination. | Ground-based AUC reached 0.9870 ($\sim 59$ ms/image); space-based AUC reached 0.9343 ($\sim 6$ ms/image). Demonstrated that lightweight CNNs achieve parity with deep networks when trained on high S/N data. | Directly justifies our development of `CompactResNet` (702k parameters) as a fast, parameter-efficient baseline relative to heavy models like `ResNet-18` (11.18M parameters). |
| **[12] Wilde et al. (2022)** *MNRAS* [10.1093/mnras/stac562] | Interpretability and vulnerability analysis of CNN lens finders on exotic and rare lensing configurations. | 100,000 multi-band simulated images (Euclid VIS, Y, J, H filters) spanning diverse mass profiles and compound lenses. | Multi-filter CNNs evaluated with saliency mapping, feature attribution, and sensitivity tests on unmodelled geometries (e.g. compound deflectors). | Models achieved F1 scores between 0.83 and 0.91, but saliency analysis revealed models frequently trigger on compact tangential features rather than global arc curvature, leaving them blind to exotic geometries. | Underlines the scientific risk of treating CNNs as black boxes and emphasizes that real test candidates must be inspected individually for physical feature attribution. |
| **[13] Keerthi Vasan et al. (2023)** *MNRAS* [10.1093/mnras/stad1709] | Optimize machine learning discovery of lenses in the 20 deg² Deep Lens Survey (DLS) under extreme sample scarcity. | Real DLS multi-band imaging combined with synthetic SIE simulations and Generative Adversarial Network (GAN) augmentations. | Compared supervised, semi-supervised, and unsupervised ResNetV2 models with rotational augmentation and GAN-generated candidates. | Semi-supervised learning with rotational augmentation produced a 5- to 10-fold precision improvement over baseline supervised CNNs, uncovering 9 Grade-A and 13 Grade-B lenses in DLS. | Demonstrates that rotational augmentation and semi-supervised techniques are critical when positive samples are scarce, directly supporting our D4 dihedral group integration. |
| **[14] More et al. (2024)** *MNRAS* [10.1093/mnras/stae1597] | Direct, controlled comparison of neural network architectures developed across different survey teams (KiDS, HSC, DES). | Standardized synthetic and real benchmark datasets created from HSC-SSP imaging data releases. | Side-by-side benchmarking of heterogeneous CNN pipelines under identical training data splits and standardized preprocessing. | Revealed that variations in mock simulation realism and negative-sample selection introduce larger performance disparities than the choice of CNN architecture itself. | Validates our core experimental decision to isolate preprocessing, candidate-level spatial splitting, and deflector magnitude matching as primary control variables. |
| **[15] Herle et al. (2024)** *MNRAS* [10.1093/mnras/stae2106] | Characterize the selection functions and observational biases inherent to deep learning strong lens finders. | Parametric simulated lens suites varying deflector velocity dispersion ($\sigma_v$), Einstein radius ($\theta_E$), source size, and ellipticity. | Systematic evaluation of CNN classification probability surfaces across multidimensional lens physical parameter spaces. | Established that CNNs act as strongly biased selectors: completeness drops steeply for $\theta_E < 0.8''$, prioritizing large, high-contrast, extended sources and highly elliptical lenses. Slope of lens mass profile does not bias selection. | Demonstrates why reporting simple overall test accuracy or ROC-AUC without accounting for physical candidate properties is scientifically misleading, especially when positive samples are small. |
| **[16] Jaelani et al. (2024)** *MNRAS* [10.1093/mnras/stae2442] | SuGOHI Part X: Comprehensive deep learning search for galaxy-scale strong lenses across the full HSC-SSP PDR2 footprint. | 2,350,061 massive galaxies selected from ~800 deg² Wide layer of HSC-SSP PDR2. | Custom multi-filter CNN pipeline trained on real HSC cutouts combined with simulated lensed sources convolved with empirical survey PSFs. | Recovered known lenses and identified 285 high-probability new galaxy-scale lens candidates, dramatically expanding the SuGOHI Grade A/B inventory. | Serves as the premier survey-level benchmark for our project, providing the exact observational imaging system (Subaru HSC-SSP) and candidate pool from which our pilot cutouts are drawn. |
| **[17] Parlange et al. (2026)** *MNRAS* [10.1093/mnras/staf1747] | Benchmark Vision Transformers (ViT) and MLP-Mixer architectures against CNNs for strong lens discovery via transfer learning. | Synthetic and real lens datasets compiled from the HOLISMOKES and SuGOHI surveys. | GraViT pipeline: Pretrained Vision Transformers (ViT-B/16) and MLP-Mixer architectures adapted to multi-band astronomical cutouts via fine-tuning. | Vision Transformers achieve competitive or superior representation of long-range arc correlations and global annular symmetries compared to local convolutional receptive fields, especially in high-resolution regimes. | Establishes the academic imperative for our planned Phase 3 investigation of Vision Transformers on multi-band HSC cutouts to test whether self-attention captures faint annular continuity better than CNNs. |
| **[18] Scaife & Porter (2021)** *MNRAS* [10.1093/mnras/stab530] | Handle rotational invariance natively in astronomical deep learning using group-equivariant convolutional networks. | Morphological classification of radio galaxies from the FIRST survey exhibiting arbitrary spatial orientations. | Group-equivariant CNNs (G-CNNs) over discrete cyclic ($C_4$) and dihedral ($D_4, D_8$) Euclidean symmetry groups, comparing parameter efficiency with standard data-augmented CNNs. | Equivariant architectures guaranteed strict mathematical orientation consistency, converged with up to 4× fewer training parameters, and outperformed standard CNNs under severe training set size limitations. | Provides the theoretical and empirical justification for our planned exploration of exact rotation-equivariant steerable architectures beyond empirical $D_4$ training-time augmentation. |

---

## 2. Critical Synthesis of Existing Literature

### 2.1 What Existing Research Has Established
The literature over the past decade demonstrates several undisputed conclusions:
1. **Algorithmic Dominance over Classical Heuristics:** As established by Metcalf et al. [7] and confirmed by Magro et al. [11], deep neural networks decisively surpass hand-engineered template matchers (e.g., SExtractor-based arc finders, Hough transforms) and classical machine learning (SVMs, Random Forests) in both completeness and false-positive rejection.
2. **Operational Feasibility at Survey Scale:** Research from DES (Jacobs et al. [9]) and HSC-SSP (Jaelani et al. [16]) proves that CNNs can reliably filter catalogs of millions of galaxies down to candidate pools of several hundred high-priority systems suitable for spectroscopic confirmation.
3. **Severe Dependence on Simulation Realism:** Across all landmark studies (Lanusse et al. [5], More et al. [14]), researchers emphasize that neural networks trained on oversimplified analytic models (e.g., pure Gaussian noise, un-convolved light profiles) fail dramatically when deployed on real astronomical coadds due to unmodelled sky backgrounds, point spread function asymmetries, and tidal galaxy debris.

### 2.2 What Remains Challenging in Astronomical Machine Learning
Despite impressive benchmark scores reported in the literature, automated lens finding suffers from critical unresolved challenges:
1. **Severe Class Imbalance:** In real wide-field surveys, the true prevalence of detectable galaxy-galaxy strong lenses is $\sim 10^{-4}$ among early-type galaxies. Consequently, even an algorithm with a nominal 99% false-positive rejection rate generates $\sim 100$ false candidates for every genuine lens uncovered.
2. **Systematic Selection Function Biases:** As rigorously proved by Herle et al. [15], CNNs are non-uniform classifiers. They suffer from severe selection bias toward large Einstein radii ($\theta_E \gtrsim 1.0''$) and high lens ellipticity, systematically discarding sub-arcsecond lenses that are essential for probing the low-mass end of the dark matter halo mass function.
3. **The Black-Box Failure on Exotic Systems:** Saliency mapping by Wilde et al. [12] reveals that standard CNNs frequently make positive predictions based on localized arc fragments rather than verifying the global topological continuity and parity conservation demanded by gravitational lens equations.
4. **Orientation Sensitivity in Data-Constrained Regimes:** Astronomical images possess no privileged orientation in the celestial plane. Standard CNNs are only translation-equivariant, not rotation-equivariant. When training samples are scarce, networks memorize spurious deflector orientations rather than learning rotationally invariant gravitational physics.

### 2.3 Why Real Astronomical Data Matter
While synthetic simulations can be produced in arbitrary volumes, real survey data introduce observational realities that synthetic generators rarely reproduce perfectly:
- HSC-SSP coadds feature non-Gaussian correlated pixel noise induced by warping and stacking dithered exposures.
- Deflector light profiles in real early-type galaxies frequently deviate from smooth Sérsic or de Vaucouleurs profiles, exhibiting isophote twists, dust lanes, and faint stellar halos.
- Field galaxies frequently have close physical companions, tidal streams, or line-of-sight blended contaminants that mimic the colour and curvature of lensed arcs.
Training or evaluating solely on synthetic data yields overly optimistic performance metrics that rapidly collapse when evaluated on uncurated survey fields.

### 2.4 Why Synthetic-to-Real Generalization Matters
Conversely, relying exclusively on confirmed real lenses for training is physically impossible at the onset of a new survey. Because confirmed lenses number only in the dozens to hundreds per survey, real-only training sets suffer from extreme sample scarcity, forcing networks to overfit to the idiosyncratic morphologies of the few known lenses. Robust synthetic lens injection—wherein physically modelled ray-traced lensed sources are injected directly into authentic survey cutouts—remains the only viable mechanism to scale positive training set diversity from $N \sim 10$ to $N \sim 10^5$. Achieving zero synthetic-to-real domain gap is therefore the paramount methodological barrier to survey-wide deployment.

---

## 3. Research Gap and Motivation

Based on the synthesis above, prior literature leaves a distinct and critical intersection of research questions unresolved:

1. **The Extreme Low-Data Real Benchmark:** While extensive literature evaluates CNNs trained on $10^4$ to $10^5$ synthetic lenses (e.g., [5], [7]), there is a dearth of transparent, rigorous benchmarks examining how standard and lightweight CNN architectures perform when trained **exclusively on small real positive samples ($N_{\text{pos}} \le 10$)** under candidate-level spatial splits.
2. **Empirical Dihedral ($D_4$) Augmentation vs. Equivariance Under Scarcity:** While group-equivariant networks have been demonstrated for galaxy morphology [18], the explicit comparative advantage of discrete dihedral group ($D_4$) spatial augmentation on five-band optical coadds with extreme class imbalance has not been systematically documented alongside loss landscape convergence.
3. **Multi-Band Five-Channel Ingestion ($g, r, i, z, y$):** Many previous survey studies collapse images into three-band RGB composites [6], [9] or single-band detections [6]. The benefit of retaining all five calibrated HSC optical bands simultaneously within native FITS science arrays—incorporating near-infrared $z$ and $y$ bands where early-type deflectors peak—warrants controlled ablation.
4. **Transparent Evaluation Without Metric Fabrication:** As demonstrated by Herle et al. [15], overall accuracy or single-split ROC-AUC values can be misleading. When independent test splits contain only single confirmed real lenses ($N_{\text{pos}} = 1$), ROC-AUC is mathematically tied to the ordinal rank of that single sample. There is a strong need for academic reporting that explicitly states these statistical limitations rather than claiming unjustified cosmological efficacy.
5. **Phase-Gated Synthetic-to-Real Bridge:** Rather than treating synthetic simulation as a generic black box, there is a clear motivation to build a modular physics engine (SIE + external shear + empirical survey PSF convolution) and systematically benchmark model transitions from Real-Only $\rightarrow$ Synthetic-Only $\rightarrow$ Real-Plus-Synthetic.

---

## 4. Formal Problem Statement

> **Problem Statement:**  
> "Develop and evaluate a multi-band deep-learning framework for identifying strong gravitational lens candidates in real HSC-SSP imaging, investigating the effects of model architecture, geometric robustness and physically motivated synthetic augmentation while maintaining candidate-level data separation and scientifically cautious evaluation."

This statement represents the overarching research objective of this investigation, establishing an experimental testbed for evaluating model inductive biases under severe observational data constraints.

---

## 5. Research Objectives and Milestone Matrix

To systematically address this problem, the project is structured into eight concrete research objectives across four operational phases:

| # | Research Objective | Scope & Target | Phase | Status |
| :---: | :--- | :--- | :--- | :--- |
| **RO1** | **Construct 5-band HSC-SSP candidate dataset** | Ingest 1,300 FITS cutouts for 260 candidates (10 SuGOHI lenses, 250 verified negative field galaxies) across $g, r, i, z, y$. | Phase 0 | **Completed** |
| **RO2** | **Develop reproducible preprocessing & splitting pipeline** | Multi-extension FITS HDU extraction, symmetric center-padding to $128 \times 128$, non-linear $\operatorname{asinh}$ scaling, channel-wise min-max normalization, and zero-leakage candidate-level splitting (182 train, 40 val, 38 test). | Phase 0 | **Completed** |
| **RO3** | **Establish CNN baselines (CompactResNet & ResNet-18)** | Train custom 702k-parameter `CompactResNet` and 11.18M-parameter `ResNet-18` from scratch with BCEWithLogits loss and class weighting ($\text{pos\_weight} = 25.0$). | Phase 1A / 1C | **Completed** |
| **RO4** | **Investigate geometric robustness via $D_4$ dihedral group** | Integrate on-the-fly random 90° rotations and axis reflections strictly during training; evaluate convergence speed, loss stabilization, and positive rank recovery. | Phase 1B | **Completed** |
| **RO5** | **Build verified gravitational lens physics engine** | Implement Singular Isothermal Ellipsoid (SIE) deflector and Sérsic source ray-tracing with external cosmic shear using `lenstronomy`, validated across 163 unit tests. | Phase 1D | **Completed** |
| **RO6** | **Develop physically motivated synthetic lens injection** | Convolve ray-traced lensed source arcs with empirical Subaru HSC point spread functions and inject into real survey negative backgrounds to scale positive diversity from $N=7$ to thousands. | Phase 2 | **Planned** |
| **RO7** | **Investigate rotation-equivariant CNNs and Vision Transformers** | Implement steerable $E(2)$ group-equivariant networks and fine-tune Vision Transformers (ViT) to test global annular attention against convolutional inductive biases. | Phase 3 | **Planned** |
| **RO8** | **Evaluate real-only vs. real-plus-synthetic generalization** | Deploy trained models across the full 1,400 deg² HSC-SSP survey footprint, evaluate on independent real lens catalogues, and benchmark candidate prioritization yield. | Phase 3 | **Planned** |

---

## 6. Project Empirical Results Summary (Phase 1 Baseline)

All empirical baseline metrics have been captured under candidate-level splitting (zero spatial overlap) and verified against ground-truth repository JSON artifacts:

| Model Architecture | Parameters | Training Augmentation | Best Val Loss (Epoch) | Test Loss | Test Accuracy | Test Positive Probability | Test Positive Rank (out of 38) | Negatives Scored Lower | Test ROC-AUC* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CompactResNet** | 702,433 | None | 0.23775 (Ep 5) | 0.17894 | 0.9737 | 0.00211 | 30 / 38 | 8 / 37 | 0.2162 |
| **CompactResNet + D4** | 702,433 | Dihedral ($D_4$) | 0.20170 (Ep 3) | 0.14728 | 0.9737 | 0.03859 | 24 / 38 | 14 / 37 | 0.3784 |
| **ResNet-18** | 11,183,297 | None | 0.22301 (Ep 4) | 0.14083 | 0.9737 | 0.16117 | 5 / 38 | 33 / 37 | 0.8919 |

*\*Mandatory Scientific Qualification:* In this pilot test set of 38 candidates, exactly one sample is a confirmed SuGOHI lens ($N_{\text{pos}} = 1, N_{\text{neg}} = 37$). Mathematically, $\text{ROC-AUC} = \frac{\text{Negatives Scored Lower}}{N_{\text{neg}}}$. While `ResNet-18` placed the test lens in the top octile (Rank 5/38, $\text{ROC-AUC} = 0.8919$), this metric reflects the relative rank of a single positive instance and does not constitute statistically significant proof of survey-level cosmological discovery. Expanding the test set via Phase 2 synthetic injection is essential for statistically robust evaluation.

---

## 7. Complete IEEE-Formatted References

[1] A. Einstein, "Lens-like action of a star by the deviation of light in the gravitational field," *Science*, vol. 84, no. 2188, pp. 506–507, Dec. 1936, doi: 10.1126/science.84.2188.506.

[2] T. Treu, "Strong lensing by galaxies," *Annual Review of Astronomy and Astrophysics*, vol. 48, pp. 87–125, Aug. 2010, doi: 10.1146/annurev-astro-081309-130924.

[3] S. Birrer et al., "lenstronomy II: A gravitational lensing software ecosystem," *The Journal of Open Source Software*, vol. 6, no. 62, p. 3283, Jun. 2021, doi: 10.21105/joss.03283.

[4] Y. D. Hezaveh, L. Perreault Levasseur, and P. J. Marshall, "Fast automated analysis of strong gravitational lenses with convolutional neural networks," *Nature*, vol. 548, no. 7669, pp. 555–557, Aug. 2017, doi: 10.1038/nature23463.

[5] F. Lanusse, Q. Ma, N. Li, T. E. Collett, C.-L. Li, S. Ravanbakhsh, R. Mandelbaum, and B. Póczos, "CMU DeepLens: deep learning for automatic image-based galaxy–galaxy strong lens finding," *Monthly Notices of the Royal Astronomical Society*, vol. 473, no. 3, pp. 3895–3906, Jan. 2018, doi: 10.1093/mnras/stx1665.

[6] C. E. Petrillo, C. Tortora, S. Chatterjee, G. Vernardos, L. V. E. Koopmans, G. Verdoes Kleijn, N. R. Napolitano, G. Covone, P. Schneider, et al., "Testing convolutional neural networks for finding strong gravitational lenses in KiDS," *Monthly Notices of the Royal Astronomical Society*, vol. 482, no. 1, pp. 807–820, Jan. 2019, doi: 10.1093/mnras/sty2683.

[7] R. B. Metcalf, M. Meneghetti, C. Avestruz, C. R. Bellagamba, P. Bergamini, et al., "The strong gravitational lens finding challenge," *Astronomy & Astrophysics*, vol. 625, p. A119, May 2019, doi: 10.1051/0004-6361/201832797.

[8] A. Davies, S. Serjeant, and J. M. Bromley, "Using convolutional neural networks to identify gravitational lenses in astronomical images," *Monthly Notices of the Royal Astronomical Society*, vol. 487, no. 4, pp. 5263–5271, Aug. 2019, doi: 10.1093/mnras/stz1288.  
*(Note: Corrected authorship from initial working title: paper authored by A. Davies, S. Serjeant, and J. M. Bromley).*

[9] C. Jacobs, T. Collett, K. Glazebrook, C. McCarthy, A. K. Qin, et al. (DES Collaboration), "Finding high-redshift strong lenses in DES using convolutional neural networks," *Monthly Notices of the Royal Astronomical Society*, vol. 484, no. 4, pp. 5330–5349, Apr. 2019, doi: 10.1093/mnras/stz272.

[10] A. Sonnenfeld, A. Verma, A. More, C. P. Marshall, et al., "Survey of Gravitationally-lensed Objects in HSC Imaging (SuGOHI). VI. Crowdsourced lens finding with Space Warps," *Astronomy & Astrophysics*, vol. 642, p. A148, Oct. 2020, doi: 10.1051/0004-6361/202038067.

[11] D. Magro, K. Zarb Adami, A. DeMarco, S. Riggi, and E. Sciacca, "A comparative study of convolutional neural networks for the detection of strong gravitational lensing," *Monthly Notices of the Royal Astronomical Society*, vol. 505, no. 4, pp. 6155–6165, Jul. 2021, doi: 10.1093/mnras/stab1635.

[12] J. Wilde, S. Serjeant, J. M. Bromley, H. Dickinson, L. V. E. Koopmans, and R. B. Metcalf, "Detecting gravitational lenses using machine learning: exploring interpretability and sensitivity to rare lensing configurations," *Monthly Notices of the Royal Astronomical Society*, vol. 512, no. 3, pp. 3464–3479, May 2022, doi: 10.1093/mnras/stac562.

[13] G. C. Keerthi Vasan, S. Sheng, T. Jones, C. P. Choi, and J. Sharpnack, "Optimizing machine learning methods to discover strong gravitational lenses in the Deep Lens Survey," *Monthly Notices of the Royal Astronomical Society*, vol. 524, no. 4, pp. 5368–5390, Oct. 2023, doi: 10.1093/mnras/stad1709.

[14] A. More, R. Cañameras, A. T. Jaelani, Y. P. Shu, Y. Ishida, K. C. Wong, K. T. Inoue, S. Schuldt, A. Sonnenfeld, et al., "Systematic comparison of neural networks used in discovering strong gravitational lenses," *Monthly Notices of the Royal Astronomical Society*, vol. 533, no. 1, pp. 525–537, Sep. 2024, doi: 10.1093/mnras/stae1597.

[15] A. Herle, C. M. O'Riordan, and S. Vegetti, "Selection functions of strong lens finding neural networks," *Monthly Notices of the Royal Astronomical Society*, vol. 534, no. 2, pp. 1093–1106, Nov. 2024, doi: 10.1093/mnras/stae2106.

[16] A. T. Jaelani, A. More, K. C. Wong, K. T. Inoue, D. C.-Y. Chao, P. W. Premadi, and R. Cañameras, "Survey of gravitationally lensed objects in HSC imaging (SuGOHI) – X. Strong lens finding in the HSC-SSP using convolutional neural networks," *Monthly Notices of the Royal Astronomical Society*, vol. 535, no. 2, pp. 1625–1639, Dec. 2024, doi: 10.1093/mnras/stae2442.

[17] R. Parlange, J. C. Cuevas-Tello, O. Valenzuela, O. de J. Cabrera-Rosas, T. Verdugo, A. More, and A. T. Jaelani, "GraViT: transfer learning with vision transformers and MLP-Mixer for strong gravitational lens discovery," *Monthly Notices of the Royal Astronomical Society*, vol. 545, no. 2, p. staf1747, Jan. 2026, doi: 10.1093/mnras/staf1747.

[18] A. M. M. Scaife and F. Porter, "Fanaroff–Riley classification of radio galaxies using group-equivariant convolutional neural networks," *Monthly Notices of the Royal Astronomical Society*, vol. 503, no. 2, pp. 2369–2379, May 2021, doi: 10.1093/mnras/stab530.

[19] H. Aihara et al., "Third data release of the Hyper Suprime-Cam Subaru Strategic Program (HSC-SSP PDR3)," *Publications of the Astronomical Society of Japan*, vol. 74, no. 2, pp. 247–272, Apr. 2022, doi: 10.1093/pasj/psab122.

[20] R. Lupton, M. R. Blanton, G. Fekete, et al., "Preparing Red-Green-Blue Images from CCD Data," *Publications of the Astronomical Society of the Pacific*, vol. 116, no. 816, pp. 133–137, Feb. 2004, doi: 10.1086/382245.

[21] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, Jun. 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.

[22] A. Sonnenfeld et al., "Survey of Gravitationally-lensed Objects in HSC Imaging (SuGOHI). I. First list of lens candidates," *Publications of the Astronomical Society of Japan*, vol. 70, no. SP1, p. S29, Jan. 2018, doi: 10.1093/pasj/psx123.
