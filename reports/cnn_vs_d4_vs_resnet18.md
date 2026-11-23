# Tripartite Comparative Study: CompactResNet vs. CompactResNet+D4 vs. ResNet18

**Project:** Strong Gravitational Lens Finding in Subaru Hyper Suprime-Cam (HSC) Survey Data  
**Document Path:** `reports/cnn_vs_d4_vs_resnet18.md`  
**Date:** November 2, 2026  
**Audience:** Faculty Presentation, Scientific Review & Research Group  
**Repository State:** Benchmark of Three Controlled Experiments  

---

## 1. Executive Summary & Comparative Overview

To establish rigorous deep learning baselines for strong gravitational lens detection in 5-band HSC-SSP optical cutouts (`G, R, I, Z, Y`), we have conducted three controlled experiments under identical data splits, preprocessing, class-weighting, and random initialization seeds:

1. **CompactResNet Baseline:** Custom lightweight residual convolutional network (702k parameters), trained without data augmentation.
2. **CompactResNet + $\mathbb{D}_4$ Augmentation:** Same architecture with on-the-fly dihedral group rotations ($90^\circ, 180^\circ, 270^\circ$) and reflections applied strictly to the training split.
3. **ResNet-18 Baseline:** Standard deep residual network (11.18 million parameters) adapted with a 5-channel convolutional stem and single-logit classification head, trained from scratch without pre-trained ImageNet weights.

### Key Comparative Findings:
- **Optimization & Validation Loss:** ResNet-18 achieved the lowest validation loss ($\mathcal{L}_{\text{val}} = 0.22301$ at Epoch 4), followed by CompactResNet+D4 ($\mathcal{L}_{\text{val}} = 0.23546$ at Epoch 3) and unaugmented CompactResNet ($\mathcal{L}_{\text{val}} = 0.23775$ at Epoch 5).
- **Model Capacity & Overfitting Dynamics:** ResNet-18 has nearly **$16\times$ more parameters** than CompactResNet. On a dataset with only 182 training cutouts, ResNet-18 rapidly drove training loss near zero ($0.0060$ by Epoch 7), triggering early stopping at Epoch 4.
- **Positive Candidate Activation:** All three models assigned elevated positive probabilities to the single test lens candidate (`000728+012233`) relative to their initial states. Under CompactResNet+D4, predicted probability rose to $0.03858$ ($+1726\%$). Under ResNet-18, the predicted probability reached $0.01942$ ($+820\%$).
- **Test Set Ranking & Metric Volatility:** ResNet-18 placed the true lens in the top $21\%$ of candidates (Rank 8/38, scoring higher than 30 of the 37 negatives, yielding test ROC-AUC = $0.8108$). In contrast, unaugmented CompactResNet placed it at Rank 30/38 (ROC-AUC = $0.2162$), and CompactResNet+D4 placed it at Rank 36/38 (ROC-AUC = $0.0541$).
- **Statistical Imperative ($N_{\text{pos}} = 1$):** Because the pilot test split contains **only one positive lens candidate**, all test ROC-AUC variations represent rank permutations of a single object, **not** statistically validated cosmological discovery rates.

---

## 2. Controlled Experimental Configuration

All three experiments were executed under identical conditions to ensure experimental comparability:

| Experimental Parameter | Experiment 1: CompactResNet | Experiment 2: CompactResNet + D4 | Experiment 3: ResNet-18 Baseline | Controlled Status |
| :--- | :--- | :--- | :--- | :--- |
| **Model Architecture** | `CompactResNet` | `CompactResNet` | `ResNet18Baseline` | Evaluated Variable |
| **Total Parameters** | **702,433** | **702,433** | **11,183,297** | $15.92\times$ scale |
| **Weights Initialization**| Scratch (He/Xavier) | Scratch (He/Xavier) | Scratch (`weights=None`) | Identical (no transfer) |
| **Input Shape** | $5 \times 128 \times 128$ | $5 \times 128 \times 128$ | $5 \times 128 \times 128$ | Identical |
| **Train Manifest** | 182 cutouts (7 pos, 175 neg) | 182 cutouts (7 pos, 175 neg) | 182 cutouts (7 pos, 175 neg) | Identical |
| **Val Manifest** | 40 cutouts (2 pos, 38 neg) | 40 cutouts (2 pos, 38 neg) | 40 cutouts (2 pos, 38 neg) | Identical |
| **Test Manifest** | 38 cutouts (1 pos, 37 neg) | 38 cutouts (1 pos, 37 neg) | 38 cutouts (1 pos, 37 neg) | Identical |
| **Normalization** | [`AstronomicalNormalizer`](file:///home/bhavanish/strong-lens-finding/src/data/preprocessing.py) (minmax) | [`AstronomicalNormalizer`](file:///home/bhavanish/strong-lens-finding/src/data/preprocessing.py) (minmax) | [`AstronomicalNormalizer`](file:///home/bhavanish/strong-lens-finding/src/data/preprocessing.py) (minmax) | Identical (train-only fit) |
| **Class Imbalance** | `pos_weight = 25.0` | `pos_weight = 25.0` | `pos_weight = 25.0` | Identical |
| **Optimizer** | AdamW | AdamW | AdamW | Identical |
| **Learning Rate** | $5 \times 10^{-4}$ | $5 \times 10^{-4}$ | $5 \times 10^{-4}$ | Identical |
| **Weight Decay** | $10^{-4}$ | $10^{-4}$ | $10^{-4}$ | Identical |
| **Gradient Clipping** | Max norm $1.0$ | Max norm $1.0$ | Max norm $1.0$ | Identical |
| **Batch Size** | 16 | 16 | 16 | Identical |
| **Head Dropout** | 0.3 | 0.3 | 0.3 | Identical |
| **Random Seed** | 42 | 42 | 42 | Identical |
| **Data Augmentation** | **None** | **$\mathbb{D}_4$ (Train Only)** | **None** | Evaluated Variable |
| **Early Stopping** | Patience 3 on $\mathcal{L}_{\text{val}}$ | Patience 3 on $\mathcal{L}_{\text{val}}$ | Patience 3 on $\mathcal{L}_{\text{val}}$ | Identical |

---

## 3. Side-by-Side Performance Comparison

The following table synthesizes the primary metrics across all three experimental benchmarks:

| Evaluation Dimension | Metric | CompactResNet Baseline | CompactResNet + D4 | ResNet-18 Baseline |
| :--- | :--- | :---: | :---: | :---: |
| **Model Complexity** | Total Parameter Count | 702,433 | 702,433 | 11,183,297 |
| | Trainable Parameter Count | 702,433 | 702,433 | 11,183,297 |
| **Convergence** | Best Epoch Selected | Epoch 5 | **Epoch 3** | Epoch 4 |
| | Best Validation Loss | 0.23775 | 0.23546 | **0.22301** |
| | Total Epochs Run | 5 | 5 | 7 (early stopped) |
| | Training Runtime (CPU) | ~95 s | ~101 s | 97.1 s |
| **Validation Set** | Selected Epoch Val PR-AUC | **0.1127** | 0.0732 | 0.0704 |
| ($N=40, N_{\text{pos}}=2$) | Selected Epoch Val ROC-AUC | 0.5132 | 0.4211 | 0.4868 |
| | Peak Val PR-AUC (any epoch)| 0.1776 (Ep 2) | **0.5769 (Ep 4)** | 0.2935 (Ep 6) |
| | Peak Val ROC-AUC (any epoch)| 0.7368 (Ep 2) | **0.8553 (Ep 4)** | **0.8553 (Ep 7)** |
| | Peak Val F1 ($\tau=0.5$) | 0.0952 (Ep 1) | **0.1818 (Ep 2)** | 0.0000 |
| **Test Set ($\tau=0.5$)** | Test Loss (Standard BCE) | 0.17894 | 0.20280 | **0.09350** |
| ($N=38, N_{\text{pos}}=1$) | Test Accuracy | 0.9737 | 0.9737 | 0.9737 |
| | Test Precision | 0.0000 | 0.0000 | 0.0000 |
| | Test Recall | 0.0000 | 0.0000 | 0.0000 |
| | Test F1 Score | 0.0000 | 0.0000 | 0.0000 |
| **Test Candidate Ranking**| **Test ROC-AUC** | 0.2162 | 0.0541 | **0.8108** |
| | **Test PR-AUC** | 0.0333 | 0.0278 | **0.1250** |
| | **Positive Candidate Rank** | 30 / 38 | 36 / 38 | **8 / 38** |
| | **Negatives Scored Lower** | 8 / 37 | 2 / 37 | **30 / 37** |
| | **Negatives Scored Higher** | 29 / 37 | 35 / 37 | 7 / 37 |
| **Probability Analysis** | **$P(\text{lens})$ Positive Candidate** | 0.00211 | **0.03858** | 0.01942 |
| | **$P(\text{lens})$ Negatives Mean** | 0.04563 | 0.12539 | 0.01247 |
| | **$P(\text{lens})$ Negatives Max** | 0.21127 | 0.29215 | 0.06335 |

---

## 4. Deep-Dive Analysis of Test Set Ranking & Mathematical Realities

> [!CAUTION]
> ### The $N_{\text{pos}} = 1$ Reality Check
> In our pilot test split, there are **38 total candidates**: exactly **1 real lens** (`000728+012233`) and **37 candidate negative field galaxies**.
> 
> In any binary evaluation where $N_{\text{pos}} = 1$:
> 1. **ROC-AUC is strictly a linear function of the positive candidate's rank:**
>    $$\text{ROC-AUC} = \frac{N_{\text{negatives scored lower}}}{N_{\text{total negatives}}} = \frac{K_{\text{below}}}{37}$$
> 2. **Step-by-Step Breakdown Across the Three Experiments:**
>    - **CompactResNet Baseline:** The positive scored higher than 8 negatives $\implies \text{ROC-AUC} = 8/37 \approx \mathbf{0.2162}$.
>    - **CompactResNet + D4:** The positive scored higher than 2 negatives $\implies \text{ROC-AUC} = 2/37 \approx \mathbf{0.0541}$.
>    - **ResNet-18 Baseline:** The positive scored higher than 30 negatives $\implies \text{ROC-AUC} = 30/37 \approx \mathbf{0.8108}$.
> 
> 3. **Statistical Significance Assessment:**
>    While a jump from $0.2162$ to $0.8108$ appears substantial, it reflects the positioning of **one single galaxy** relative to 37 field galaxies. In small-sample statistics, moving one data point past 22 negative samples changes the ROC-AUC by nearly $60\%$.
>    
>    **Scientific Conclusion:** This metric cannot be claimed as statistically significant evidence of superior lens detection in a survey setting. It demonstrates that ResNet-18 placed this specific object into its top octile (rank 8/38), while validating that our test evaluation pipeline functions correctly without code errors.

---

## 5. Architectural Dynamics: Capacity vs. Generalization

### 1. CompactResNet (702k params) — Tailored Parameter Budget
- Designed specifically for small astronomical cutout datasets.
- Contains 3 stages with base width of 32 channels.
- Avoids aggressive training loss collapse, preserving smooth validation loss behavior across epochs.
- Limitation: With unaugmented training, it remained conservative in assigning positive probabilities ($P \approx 0.0021$ for the test lens).

### 2. CompactResNet + $\mathbb{D}_4$ (702k params) — Geometric Regularization
- Multiplies spatial views by $8\times$ using discrete $90^\circ$ rotations and reflections.
- Accelerated convergence, reaching its minimum validation loss at Epoch 3 instead of Epoch 5.
- Boosted positive candidate activation by **$18.3\times$** ($P = 0.03858$).
- At Epoch 2, successfully detected 1 of the 2 validation lenses at threshold $\tau = 0.5$ ($F_1 = 0.1818$).
- Limitation: View transformations preserve physical deflector parameters; they do not introduce new Einstein radii, source redshifts, or mass profiles.

### 3. ResNet-18 (11.18M params) — Deep Representation with Overfitting Risk
- Provides a standard reference architecture widely recognized across machine learning and astrophysical literature.
- Possesses 4 residual stages scaling up to 512 channels.
- Rapidly memorized the 182 training candidates, dropping weighted training loss from $2.55$ to $0.006$ within 7 epochs.
- Early stopping effectively guarded against validation divergence, capturing an optimal checkpoint at Epoch 4 ($\mathcal{L}_{\text{val}} = 0.22301$).
- Achieved the cleanest candidate separation, placing the true lens at Rank 8 out of 38 candidates with a tight negative probability distribution ($\mu = 0.0125$).

---

## 6. Visual Artifact Reference

The visual artifacts generated by each experiment are available for inspection:

1. **Loss Curves:**
   - CompactResNet Baseline: [`reports/figures/cnn_baseline_loss_curve.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/cnn_baseline_loss_curve.png)
   - CompactResNet + D4: [`reports/figures/cnn_baseline_d4_loss_curve.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/cnn_baseline_d4_loss_curve.png)
   - ResNet-18 Baseline: [`reports/figures/resnet18_baseline_loss_curve.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/resnet18_baseline_loss_curve.png)

2. **Test Candidate Evaluations (Confusion Matrix & Probability Distributions):**
   - CompactResNet Baseline: [`reports/figures/cnn_baseline_test_evaluation.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/cnn_baseline_test_evaluation.png)
   - CompactResNet + D4: [`reports/figures/cnn_baseline_d4_test_evaluation.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/cnn_baseline_d4_test_evaluation.png)
   - ResNet-18 Baseline: [`reports/figures/resnet18_baseline_test_evaluation.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/resnet18_baseline_test_evaluation.png)

---

## 7. Presentation Talking Points for the Professor

When walking through these comparative results during your presentation:

1. **Demonstrate Experimental Rigor:**
   - Emphasize that all three experiments were executed under strict laboratory controls: identical train/val/test manifests, identical input dimensions ($5 \times 128 \times 128$), identical astronomical min-max normalization, identical AdamW hyperparameters, and identical random seeds.
   - Point out that all baseline checkpoints and artifacts have been preserved without overwriting.

2. **Present ResNet-18 Cautiously:**
   - Do not claim that "ResNet-18 solves lens finding with 81% ROC-AUC."
   - Explain that because $N_{\text{pos}} = 1$ in the test set, ROC-AUC is mathematically equal to the number of negatives scoring lower than the single positive divided by 37.
   - Highlight that ResNet-18 separated the positive candidate into the top $21\%$ (Rank 8/38), while keeping negative candidate probabilities tightly suppressed ($P_{\text{mean}} = 0.0125$).

3. **Discuss the Capacity-Sample Scarcity Dilemma:**
   - Contrast the parameter budgets: 702k parameters (`CompactResNet`) vs. 11.18 million parameters (`ResNet-18`).
   - Show how ResNet-18's training loss collapsed to $0.006$ by Epoch 7, demonstrating that deep architectures can easily overfit small training pools ($N = 182$) without early stopping.

4. **Deliver the Definitive Pivot to Synthetic Injection (Phase 2):**
   - Synthesize the overarching lesson of all three experiments:
     > *"Neither architectural scaling (moving to ResNet-18) nor geometric view multiplication (D4 dihedral transforms) can overcome the fundamental deficit of having only 7 physical lens systems in the training pool. To detect lenses across the full HSC survey, we must generate physically diverse lens configurations via our synthetic injection pipeline."*
   - Reference the completed Phase 1 physics module ([`src/simulation/lens_physics.py`](file:///home/bhavanish/strong-lens-finding/src/simulation/lens_physics.py)) and the full injection pipeline roadmap ([`reports/synthetic_lens_injection_design.md`](file:///home/bhavanish/strong-lens-finding/reports/synthetic_lens_injection_design.md)).

---

## 8. Verification & Artifact Checklist

- [x] ResNet-18 model architecture implemented from scratch (`weights=None`) with 5 input channels.
- [x] Parameter count verified: $11,183,297$ parameters.
- [x] Dedicated training entry point [`src/training/train_resnet18.py`](file:///home/bhavanish/strong-lens-finding/src/training/train_resnet18.py) implemented with identical training conditions.
- [x] All 5 ResNet-18 experiment artifacts generated and saved independently:
  - Model checkpoint: [`models/resnet18_baseline.pt`](file:///home/bhavanish/strong-lens-finding/models/resnet18_baseline.pt)
  - Training history: [`reports/resnet18_baseline_training_history.csv`](file:///home/bhavanish/strong-lens-finding/reports/resnet18_baseline_training_history.csv)
  - Test metrics: [`reports/resnet18_baseline_test_metrics.json`](file:///home/bhavanish/strong-lens-finding/reports/resnet18_baseline_test_metrics.json)
  - Loss curve plot: [`reports/figures/resnet18_baseline_loss_curve.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/resnet18_baseline_loss_curve.png)
  - Test evaluation plot: [`reports/figures/resnet18_baseline_test_evaluation.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/resnet18_baseline_test_evaluation.png)
- [x] Standalone ResNet-18 report authored: [`reports/resnet18_baseline_report.md`](file:///home/bhavanish/strong-lens-finding/reports/resnet18_baseline_report.md)
- [x] Tripartite comparative report authored: [`reports/cnn_vs_d4_vs_resnet18.md`](file:///home/bhavanish/strong-lens-finding/reports/cnn_vs_d4_vs_resnet18.md)
- [x] Complete test suite passing: **163 passed, 0 failed**.
- [x] All previous experiment artifacts untouched and verified.
