# ResNet-18 Baseline Experiment Report: Strong Gravitational Lens Finding

**Project:** Strong Gravitational Lens Finding in Subaru Hyper Suprime-Cam (HSC) Survey Data  
**Document Path:** `reports/resnet18_baseline_report.md`  
**Date:** November 2, 2026  
**Audience:** Research Group & Faculty Review  
**Repository State:** Experiment 3 (ResNet18 Baseline)  

---

## 1. Executive Summary

As the third benchmark in our strong gravitational lens detection study, we adapted the standard **ResNet-18** architecture for five-band optical cutouts (`HSC-G`, `HSC-R`, `HSC-I`, `HSC-Z`, `HSC-Y`) and trained it strictly from scratch (`weights=None`) without ImageNet transfer learning.

This experiment evaluates how an industry-standard deep residual network (11.18 million parameters) performs on a sample-constrained astronomical dataset (182 training candidates, 7 positive lenses) relative to our domain-customized `CompactResNet` (~702k parameters).

### Headline Results:
1. **Convergence & Early Stopping:** ResNet18 achieved its minimum validation loss at **Epoch 4** ($\mathcal{L}_{\text{val}} = 0.22301$), resetting patience before early stopping terminated optimization after Epoch 7.
2. **Rapid Training Loss Collapse:** Driven by high model capacity (11,183,297 parameters vs. 182 training cutouts), training loss decreased from $2.54995$ to $0.00604$ by Epoch 7, reflecting rapid parameter fitting.
3. **Validation Performance at Best Checkpoint:** At Epoch 4, validation ROC-AUC was $0.4868$ and Average Precision (PR-AUC) was $0.0704$. Peak validation PR-AUC occurred at Epoch 6 ($0.2935$, with ROC-AUC $0.7105$).
4. **Test Candidate Confidence & Ranking:** The single test lens candidate (`000728+012233`) was assigned a predicted probability of $P(\text{lens}) = 0.019418$, ranking **8th out of 38** test candidates (placing higher than 30 of the 37 negative candidates).
5. **Test Ranking Metrics:** Resulting test ROC-AUC is $0.8108$ ($30 / 37$) and Average Precision is $0.1250$.
6. **Threshold Limitations:** In all 38 test candidates, the maximum predicted probability was $0.063345 < 0.5$. Consequently, at decision threshold $\tau = 0.5$, test recall and precision are $0.0$, yielding an accuracy of $97.37\%$ ($37 / 38$ true negatives).

---

## 2. Model Architecture & Parameters

The model is defined in [`src/models/resnet18_baseline.py`](file:///home/bhavanish/strong-lens-finding/src/models/resnet18_baseline.py):

- **Backbone:** Standard `torchvision.models.resnet18(weights=None)` initialized from scratch.
- **Input Channels:** First convolution modified from 3 (RGB) to 5 channels (`HSC-G`, `HSC-R`, `HSC-I`, `HSC-Z`, `HSC-Y`):
  $$\text{conv1}: \text{Conv2d}(5, 64, \text{kernel\_size}=7, \text{stride}=2, \text{padding}=3, \text{bias}=\text{False})$$
  Weights initialized using Kaiming normal distribution (`fan_out`, `relu`).
- **Residual Stages:** Four standard stages of 2 BasicBlocks each:
  - Stage 1: 64 channels (output $32 \times 32$)
  - Stage 2: 128 channels (output $16 \times 16$, stride 2)
  - Stage 3: 256 channels (output $8 \times 8$, stride 2)
  - Stage 4: 512 channels (output $4 \times 4$, stride 2)
- **Classification Head:** 
  $$\text{avgpool} \to \text{Dropout}(p=0.3) \to \text{Linear}(512, 1)$$
  Weights initialized via Xavier uniform distribution; outputs raw scalar logits compatible with `BCEWithLogitsLoss`.

### Parameter Breakdown:
- **Total Parameters:** $11,183,297$
- **Trainable Parameters:** $11,183,297$
- **Ratio to CompactResNet:** $\frac{11,183,297}{702,433} \approx 15.92\times$

---

## 3. Experimental Configuration & Protocol

To ensure strict comparability with the standard CNN baseline, all non-architectural variables were held identical:

| Experimental Variable | Configuration |
| :--- | :--- |
| **Train Manifest** | [`data/manifests/splits/train_manifest.csv`](file:///home/bhavanish/strong-lens-finding/data/manifests/splits/train_manifest.csv) (182 candidates: 7 pos, 175 neg) |
| **Validation Manifest** | [`data/manifests/splits/val_manifest.csv`](file:///home/bhavanish/strong-lens-finding/data/manifests/splits/val_manifest.csv) (40 candidates: 2 pos, 38 neg) |
| **Test Manifest** | [`data/manifests/splits/test_manifest.csv`](file:///home/bhavanish/strong-lens-finding/data/manifests/splits/test_manifest.csv) (38 candidates: 1 pos, 37 neg) |
| **Input Shape** | $5 \times 128 \times 128$ (symmetric center-padded) |
| **Normalization** | [`AstronomicalNormalizer`](file:///home/bhavanish/strong-lens-finding/src/data/preprocessing.py) (`mode="minmax"`), fit strictly on train split |
| **Imbalance Handling** | `class_weighted` ($\text{pos\_weight} = 175 / 7 = 25.0$) |
| **Optimizer** | AdamW ($\text{lr} = 5 \times 10^{-4}, \text{weight\_decay} = 10^{-4}$) |
| **Gradient Clipping** | Max norm $1.0$ |
| **Learning Rate Schedule**| `ReduceLROnPlateau` ($\text{factor} = 0.5, \text{patience} = 2$) |
| **Batch Size** | 16 |
| **Max Epochs** | 10 |
| **Early Stopping** | Patience = 3, $\Delta_{\min} = 10^{-4}$ on validation loss |
| **Random Seed** | 42 |
| **Data Augmentation** | None (`augment_d4=False`) |
| **Compute Device** | CPU (`num_workers=0` deterministic execution) |

### Execution Command:
```bash
.venv/bin/python src/training/train_resnet18.py \
  --train-manifest data/manifests/splits/train_manifest.csv \
  --val-manifest data/manifests/splits/val_manifest.csv \
  --test-manifest data/manifests/splits/test_manifest.csv \
  --model-out models/resnet18_baseline.pt \
  --history-out reports/resnet18_baseline_training_history.csv \
  --metrics-out reports/resnet18_baseline_test_metrics.json \
  --loss-plot reports/figures/resnet18_baseline_loss_curve.png \
  --test-plot reports/figures/resnet18_baseline_test_evaluation.png \
  --epochs 10 \
  --patience 3 \
  --batch-size 16 \
  --lr 5e-4 \
  --weight-decay 1e-4 \
  --clip-grad-norm 1.0 \
  --dropout 0.3 \
  --imbalance-strategy class_weighted \
  --seed 42
```
- **Runtime:** $97.10\text{ seconds}$ on CPU.

---

## 4. Training History & Early Stopping

The model trained for 7 epochs before early stopping triggered:

| Epoch | Train Loss (Weighted) | Val Loss (Standard) | Val PR-AUC | Val ROC-AUC | Val F1 ($\tau=0.5$) | LR | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 2.54995 | 0.50431 | 0.0467 | 0.2105 | 0.0000 | $5.0 \times 10^{-4}$ | Checkpoint |
| **2** | 3.66328 | 0.36602 | 0.2024 | 0.6316 | 0.0000 | $5.0 \times 10^{-4}$ | Checkpoint |
| **3** | 0.83742 | 0.24778 | 0.1422 | 0.7368 | 0.0000 | $5.0 \times 10^{-4}$ | Checkpoint |
| **4** | **0.53822** | **0.22301** | **0.0704** | **0.4868** | **0.0000** | **$5.0 \times 10^{-4}$** | **BEST CHECKPOINT (*)** |
| **5** | 0.11064 | 0.52207 | 0.0794 | 0.5526 | 0.0000 | $5.0 \times 10^{-4}$ | Patience 1/3 |
| **6** | 0.80924 | 0.26096 | 0.2935 | 0.7105 | 0.0000 | $5.0 \times 10^{-4}$ | Patience 2/3 |
| **7** | 0.00604 | 0.32989 | 0.2111 | 0.8553 | 0.0000 | $5.0 \times 10^{-4}$ | Patience 3/3 (Early Stop) |

- **Best Validation Loss:** $\mathcal{L}_{\text{val}} = 0.22301$ at **Epoch 4**.
- Saved checkpoint: [`models/resnet18_baseline.pt`](file:///home/bhavanish/strong-lens-finding/models/resnet18_baseline.pt).
- History log: [`reports/resnet18_baseline_training_history.csv`](file:///home/bhavanish/strong-lens-finding/reports/resnet18_baseline_training_history.csv).
- Loss curve plot: [`reports/figures/resnet18_baseline_loss_curve.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/resnet18_baseline_loss_curve.png).

---

## 5. Test Set Evaluation & Positive Candidate Ranking

The best checkpoint (Epoch 4) was evaluated on the independent test set ($N=38$ candidates: 1 positive lens, 37 negative field galaxies).

### Test Metrics ($\tau = 0.5$):
- **Test Loss:** $0.09350$
- **Confusion Matrix:**
  $$\begin{pmatrix} \text{TN} & \text{FP} \\ \text{FN} & \text{TP} \end{pmatrix} = \begin{pmatrix} 37 & 0 \\ 1 & 0 \end{pmatrix}$$
- **Accuracy:** $97.37\%$ ($37 / 38$)
- **Precision:** $0.0000$
- **Recall:** $0.0000$
- **F1 Score:** $0.0000$
- **ROC-AUC:** $0.8108$
- **Average Precision (PR-AUC):** $0.1250$

### Detailed Candidate Ranking:
- **Positive Candidate ID:** `000728+012233` (RA: $1.867624^\circ$, Dec: $+1.376035^\circ$, SuGOHI Grade B)
- **Predicted Logit:** $-3.92193$
- **Predicted Probability:** $P(\text{lens}) = 0.019418$
- **Rank (Descending, 1 = highest probability):** **8th out of 38**
- **Rank (Ascending, 1 = lowest probability):** 31st out of 38
- **Negative Candidates Scored Below Positive:** **30 out of 37**
- **Negative Candidates Scored Above Positive:** 7 out of 37

### Negative Distribution Profile:
- **Mean $P(\text{lens})$:** $0.012469$
- **Median $P(\text{lens})$:** $0.008290$
- **Minimum $P(\text{lens})$:** $0.000501$
- **Maximum $P(\text{lens})$:** $0.063345$

Saved artifacts:
- Test metrics JSON: [`reports/resnet18_baseline_test_metrics.json`](file:///home/bhavanish/strong-lens-finding/reports/resnet18_baseline_test_metrics.json)
- Test evaluation plot: [`reports/figures/resnet18_baseline_test_evaluation.png`](file:///home/bhavanish/strong-lens-finding/reports/figures/resnet18_baseline_test_evaluation.png)

---

## 6. Scientific Interpretation & Critical Statistical Notice

> [!CAUTION]
> ### Mandatory Statistical Uncertainty Notice
> The test set contains **EXACTLY 1 positive lens candidate** (`000728+012233`) and 37 candidate negatives.
>
> 1. **Mathematical Determinism of ROC-AUC:**
>    $$\text{ROC-AUC} = \frac{\sum_{j=1}^{37} \mathbb{I}(P_{\text{pos}} > P_{\text{neg}, j})}{37} = \frac{30}{37} \approx 0.81081$$
>    The test ROC-AUC of $0.8108$ does **not** signify that ResNet-18 has achieved an 81% generalizable discovery rate. It indicates that against this specific small sample of 37 negatives, the single positive candidate scored higher than 30 of them.
> 2. **Extreme Metric Granularity:**
>    A ranking change against just 4 negative candidates alters ROC-AUC by over $10\%$.
> 3. **Absence of Calibrated Discovery Threshold:**
>    Because all probabilities remained below $0.07$, standard operating thresholds ($\tau = 0.5$) identify zero lenses. Threshold adjustment on this test split is strictly disallowed to prevent test snooping.

### Model Behavior & Overfitting Characteristics:
1. **Capacity vs. Sample Scarcity:** ResNet18 possesses 11.18 million parameters, compared to 182 training cutouts (a ratio of ~61,400 parameters per candidate). This allowed the network to drive training loss near zero ($0.0060$) by Epoch 7.
2. **Early Stopping Protection:** Early stopping halted training at Epoch 4 before catastrophic over-fitting diverged validation error ($\mathcal{L}_{\text{val}}$ rose to $0.522$ in Epoch 5).
3. **Discriminative Ordering:** Despite training from scratch, ResNet18's deep 18-layer representation placed the true lens in the top $21\%$ of candidates (rank 8/38), outperforming the raw unaugmented CompactResNet's ranking (rank 30/38).

---

## 7. Conclusions & Next Steps

1. **Architecture Feasibility:** ResNet-18 is fully compatible with 5-band astronomical FITS tensors when initialized from scratch with adapted first-layer convolutions.
2. **The Capacity Dilemma:** The 11.18M parameter model is severely parameter-heavy for $N_{\text{pos}} = 7$ real lenses. It requires strict early stopping and regularization.
3. **The Unavoidable Need for Synthetic Lensing:** This experiment reinforces our central scientific conclusion: expanding neural network depth or capacity cannot substitute for astrophysical sample diversity. High-fidelity synthetic lens injection remains the indispensable path forward.
