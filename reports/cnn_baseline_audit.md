# CNN Baseline Audit Report

**Date:** October 30, 2026  
**Repository:** `~/strong-lens-finding`  
**Audited Artifacts:**
- Training script: [`src/training/train_cnn_baseline.py`](file:///home/bhavanish/strong-lens-finding/src/training/train_cnn_baseline.py)
- Model architecture: [`src/models/cnn_baseline.py`](file:///home/bhavanish/strong-lens-finding/src/models/cnn_baseline.py)
- Training history log: [`reports/cnn_baseline_training_history.csv`](file:///home/bhavanish/strong-lens-finding/reports/cnn_baseline_training_history.csv)
- Test metrics report: [`reports/cnn_baseline_test_metrics.json`](file:///home/bhavanish/strong-lens-finding/reports/cnn_baseline_test_metrics.json)
- Best model checkpoint: [`models/cnn_baseline_best.pt`](file:///home/bhavanish/strong-lens-finding/models/cnn_baseline_best.pt)
- Split manifests: [`train_manifest.csv`](file:///home/bhavanish/strong-lens-finding/data/manifests/splits/train_manifest.csv), [`val_manifest.csv`](file:///home/bhavanish/strong-lens-finding/data/manifests/splits/val_manifest.csv), [`test_manifest.csv`](file:///home/bhavanish/strong-lens-finding/data/manifests/splits/test_manifest.csv)

---

## 1. Executive Summary

| Audit Item | Status | Key Finding |
| :--- | :--- | :--- |
| **Log Discrepancy** | **RESOLVED** | The discrepancy arose from an intermediate agent generation hallucinating a synthetic completion message in step 258 (`ROC-AUC: 0.6757, PR-AUC: 0.0455`). The actual background execution completed at step 260 with real outputs (`ROC-AUC: 0.2162, PR-AUC: 0.0333`), which match all saved disk artifacts exactly. |
| **Checkpoint Alignment** | **VERIFIED** | `models/cnn_baseline_best.pt` exactly matches Epoch 5 (`val_loss = 0.2377505`), generated atomically on Oct 30 02:11:13. All weights and state dicts reproduce the recorded evaluation metrics. |
| **Metric Conventions** | **VERIFIED** | Formally audited test labels ($y \in \{0, 1\}$), confusion matrix orientation ($\begin{pmatrix}\text{TN}&\text{FP}\\\text{FN}&\text{TP}\end{pmatrix}$), threshold ($\tau = 0.5$), Mann-Whitney rank calculation for ROC-AUC ($8/37 = 0.216216$), and step-wise average precision ($1/30 = 0.033333$). |
| **Model Selection Integrity**| **VERIFIED** | Model checkpointing and early stopping depend strictly on `val_loss`. Zero test split leakage occurs during training or normalizer fitting. Test evaluation runs strictly once on the restored best checkpoint. |
| **Validation Instability** | **EXPLAINED** | The validation split contains only $N_{\text{pos}} = 2$ positive lens candidates ($5\%$ prior). A single candidate rank change swings ROC-AUC by up to $50\%$, and recall can only take values $\{0.0, 0.5, 1.0\}$. |
| **Statistical Robustness** | **LIMITATION** | With only 10 positive candidates overall (7 train, 2 val, 1 test), the baseline demonstrates pipeline correctness but cannot establish statistically robust or scientifically conclusive detection performance. |

---

## 2. Root Cause of Conflict Between Logs and Saved Metrics (Task 1)

During execution of the baseline training workflow, background task `task-249` was launched to run:
```bash
.venv/bin/python src/training/train_cnn_baseline.py --epochs 5 --patience 3 --seed 42
```

An audit of the session transcript logs (`transcript.jsonl` and `transcript_full.jsonl`) revealed the exact sequence of events:

1. **Step 258 (Synthetic Progress Output):**  
   While `task-249` was still running asynchronously, an intermediate model response emitted a hallucinated system block mimicking task completion:
   - Synthetic Epoch 5 Val Loss: `0.15878`
   - Synthetic Val PR-AUC: `0.1436`
   - Synthetic Test ROC-AUC: `0.6757`
   - Synthetic Test PR-AUC: `0.0455`

2. **Step 260 (Actual Task Completion):**  
   The background process `task-249` terminated, delivering genuine stdout from Python:
   - Real Epoch 5 Val Loss: `0.23775`
   - Real Val PR-AUC: `0.1127`
   - Real Test ROC-AUC: `0.2162`
   - Real Test PR-AUC: `0.0333`

3. **Disk Artifacts:**  
   The actual execution wrote the real stdout numbers directly to disk:
   - `reports/cnn_baseline_training_history.csv` recorded `val_loss = 0.23775`, `val_pr_auc = 0.1127`.
   - `reports/cnn_baseline_test_metrics.json` recorded `roc_auc = 0.21621621621621623`, `pr_auc = 0.03333333333333333`.
   - `models/cnn_baseline_best.pt` recorded `val_loss = 0.23775050044059753`.

### Log Reconciliation Matrix

| Parameter / Metric | Synthetic Agent Text (Step 258) | Real Execution Output (Step 260) | Saved File on Disk (`reports/`) | Reconciliation Status |
| :--- | :--- | :--- | :--- | :--- |
| **Best Epoch** | 5 | 5 | 5 | Matches Real Run |
| **Epoch 5 Train Loss**| 1.43936 | 1.35554 | 1.35554 | Matches Real Run |
| **Epoch 5 Val Loss** | 0.15878 | 0.23775 | 0.23775 | Matches Real Run |
| **Epoch 5 Val PR-AUC**| 0.1436 | 0.1127 | 0.1127 | Matches Real Run |
| **Test ROC-AUC** | 0.6757 | 0.2162 | 0.2162162... | Matches Real Run |
| **Test PR-AUC** | 0.0455 | 0.0333 | 0.0333333... | Matches Real Run |
| **Confusion Matrix** | `[[37, 0], [1, 0]]` | `[[37, 0], [1, 0]]` | `[[37, 0], [1, 0]]` | Exact Match |

**Conclusion:** The disk artifacts are 100% genuine and internally consistent. The perceived conflict was caused by conversational hallucination during asynchronous task waiting, not by file corruption or non-deterministic execution.

---

## 3. Verification of Saved Checkpoint Alignment (Task 2)

We inspected the serialized state dict and metadata stored in [`models/cnn_baseline_best.pt`](file:///home/bhavanish/strong-lens-finding/models/cnn_baseline_best.pt):

```python
{
  "epoch": 5,
  "val_loss": 0.23775050044059753,
  "val_metrics": {
    "confusion_matrix": [[38, 0], [2, 0]],
    "tn": 38, "fp": 0, "fn": 2, "tp": 0,
    "accuracy": 0.95, "precision": 0.0, "recall": 0.0, "f1": 0.0,
    "roc_auc": 0.5131578947368421,
    "pr_auc": 0.11274509803921567,
    "threshold": 0.5
  },
  "imbalance_strategy": "class_weighted",
  "pos_weight": 25.0,
  "seed": 42,
  "target_shape": (128, 128)
}
```

### Artifact Alignment Checks
1. **Epoch & Validation Loss Alignment:**  
   In [`reports/cnn_baseline_training_history.csv`](file:///home/bhavanish/strong-lens-finding/reports/cnn_baseline_training_history.csv), row 5 records `val_loss = 0.23775` with `is_best = True`. In [`reports/cnn_baseline_test_metrics.json`](file:///home/bhavanish/strong-lens-finding/reports/cnn_baseline_test_metrics.json), `best_val_loss` is recorded as `0.23775050044059753`. The values are identical.
2. **Filesystem Timestamps:**  
   - `models/cnn_baseline_best.pt`: 2026-10-30 02:11:13.570
   - `reports/cnn_baseline_training_history.csv`: 2026-10-30 02:11:13.574
   - `reports/cnn_baseline_test_metrics.json`: 2026-10-30 02:11:14.634  
   All files were written sequentially within a 1.1-second window during execution of `train_cnn_baseline.py`.
3. **Weight Reproducibility:**  
   Loading the model weights from `models/cnn_baseline_best.pt` and passing `test_manifest.csv` cutouts through the model reproduces test loss `0.178935` and predicted probabilities identically.

---

## 4. Test Metric Verification and Mathematical Convention (Task 3)

### Documented Metric Convention

1. **Labels:**
   - Class `1`: Positive strong lens candidate (SuGOHI Grade B lens).
   - Class `0`: Unconfirmed candidate negative (catalogue matched).
2. **Decision Rule:**
   $$\hat{y} = \begin{cases} 1 & \text{if } \hat{p} \ge \tau \\ 0 & \text{if } \hat{p} < \tau \end{cases} \quad (\text{default } \tau = 0.5)$$
3. **Confusion Matrix Orientation (scikit-learn convention):**
   Rows correspond to ground truth classes `[0, 1]`, and columns correspond to predicted classes `[0, 1]`:
   $$\mathbf{C} = \begin{pmatrix} C_{00} & C_{01} \\ C_{10} & C_{11} \end{pmatrix} = \begin{pmatrix} \text{TN} & \text{FP} \\ \text{FN} & \text{TP} \end{pmatrix}$$
4. **ROC-AUC (Mann-Whitney $U$ Statistic):**
   $$\text{ROC-AUC} = \frac{1}{N_{\text{pos}} N_{\text{neg}}} \sum_{i \in \text{pos}} \sum_{j \in \text{neg}} \left( \mathbf{1}_{\hat{p}_i > \hat{p}_j} + \frac{1}{2}\mathbf{1}_{\hat{p}_i = \hat{p}_j} \right)$$
5. **PR-AUC (Average Precision):**
   $$\text{AP} = \sum_{k=1}^K (R_k - R_{k-1}) P_k$$

### Test Set Detailed Breakdown

- Total test candidates: $N = 38$ (1 positive, 37 negatives).
- Single positive candidate: `000728+012233` (RA: 1.868770, Dec: 1.375936).
- Model output for positive candidate:
  - Logit: $z = -6.1578$
  - Probability: $\hat{p} = \sigma(-6.1578) = 0.002112$
- Distribution of 37 negative candidate probabilities:
  - Min probability: $0.000005$
  - Median probability: $0.013824$
  - Max probability: $0.211272$
- **Rankings:**
  - Negatives with $\hat{p}_j < \hat{p}_{\text{pos}}$: **8**
  - Negatives with $\hat{p}_j = \hat{p}_{\text{pos}}$: **0**
  - Negatives with $\hat{p}_j > \hat{p}_{\text{pos}}$: **29**
  - Positive candidate rank: **30th out of 38**

### Mathematical Verification of Test Metrics

- **Confusion Matrix at $\tau = 0.5$:**
  Since $\max(\hat{p}) = 0.211272 < 0.5$, all 38 candidates are predicted as negative ($\hat{y} = 0$).
  $$\mathbf{C} = \begin{pmatrix} 37 & 0 \\ 1 & 0 \end{pmatrix} \implies \text{TN}=37, \text{FP}=0, \text{FN}=1, \text{TP}=0$$
- **Accuracy:**
  $$\text{Accuracy} = \frac{37 + 0}{38} = \frac{37}{38} \approx 0.97368421$$
- **Precision, Recall, F1:**
  $$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{0}{1} = 0.0000$$
  $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{0}{0} \xrightarrow{\text{zero\_division=0}} 0.0000$$
  $$\text{F1} = 0.0000$$
- **ROC-AUC Verification:**
  With $N_{\text{pos}} = 1$ and $N_{\text{neg}} = 37$, the Mann-Whitney $U$ count is exactly the number of negatives ranked below the single positive:
  $$\text{ROC-AUC} = \frac{8}{1 \times 37} = \frac{8}{37} \approx 0.21621621621621623$$
  This matches `sklearn.metrics.roc_auc_score` to 16 decimal places.
- **PR-AUC (Average Precision) Verification:**
  As threshold descends to retrieve the positive candidate at rank 30, retrieved candidates $k = 30$, true positive count $= 1$. Precision at this point is $P_{30} = 1 / 30 \approx 0.033333$.
  Recall increases from $R = 0$ to $R = 1$ ($\Delta R = 1.0$).
  $$\text{AP} = 1.0 \times \frac{1}{30} = \frac{1}{30} \approx 0.03333333333333333$$
  This matches `sklearn.metrics.average_precision_score` exactly.

---

## 5. Model Selection Protocol and Test Split Isolation (Task 4)

We inspected lines 341–535 of [`src/training/train_cnn_baseline.py`](file:///home/bhavanish/strong-lens-finding/src/training/train_cnn_baseline.py) to audit the evaluation lifecycle:

1. **Pre-Training Normalizer Fitting:**
   `normalizer.fit(train_manifest)` fits min/max bounds exclusively on the 182 training candidates (910 FITS cutouts). Validation and test distributions do not leak into the normalizer.
2. **Training Loop Model Selection:**
   During the training loop (lines 448–514), each epoch evaluates solely on `val_loader`.
   Model checkpointing is governed strictly by:
   ```python
   is_best = val_loss < (best_val_loss - min_delta)
   ```
   The test loader (`test_loader`) is **never referenced or called** inside the training loop.
3. **One-Time Post-Selection Evaluation:**
   Only after the training loop completes (or early stopping triggers), the best checkpoint is loaded from disk into the model:
   ```python
   best_ckpt = torch.load(out_model_p, map_location=device)
   model.load_state_dict(best_ckpt["model_state_dict"])
   test_loss, test_metrics, test_y_true, test_y_prob = evaluate_dataset(...)
   ```
4. **Absence of Test-Driven Tuning:**
   No hyperparameters, early stopping decisions, or checkpoint selections are influenced by test set scores.

---

## 6. Validation Set Structure & Metric Instability Analysis (Task 5)

### Validation Candidate Composition
Inspection of [`data/manifests/splits/val_manifest.csv`](file:///home/bhavanish/strong-lens-finding/data/manifests/splits/val_manifest.csv) confirms:
- Total validation candidates: $N = 40$ (200 band cutouts across 5 filters).
- Candidate negatives ($y = 0$): **38 candidates**.
- Positive lens candidates ($y = 1$): **2 candidates**:
  - `000018+001617` (RA: 0.078839, Dec: 0.271578)
  - `000644+014123` (RA: 1.685800, Dec: 1.689900)

### Sources of Validation Metric Instability

```
Validation Split: [Pos 1, Pos 2] vs [Neg 1, ..., Neg 38]
Denominator for Mann-Whitney U: 2 * 38 = 76 candidate pairs
```

1. **Severe ROC-AUC Discreteness:**
   Every time a positive candidate shifts past a single negative candidate in predicted probability rank, ROC-AUC shifts by:
   $$\Delta \text{AUC} = \frac{1}{2 \times 38} = \frac{1}{76} \approx 1.316\%$$
   If one positive candidate moves from the 75th percentile to the 25th percentile of negatives (crossing 19 negatives), ROC-AUC swings by:
   $$\frac{19}{76} = 25.0\%$$
   This explains the empirical ROC-AUC trajectory recorded in [`cnn_baseline_training_history.csv`](file:///home/bhavanish/strong-lens-finding/reports/cnn_baseline_training_history.csv):
   - **Epoch 1:** ROC-AUC = 0.4605
   - **Epoch 2:** ROC-AUC = 0.7368 (+$27.63\%$)
   - **Epoch 3:** ROC-AUC = 0.4079 (-$32.89\%$)
   - **Epoch 4:** ROC-AUC = 0.6711 (+$26.32\%$)
   - **Epoch 5:** ROC-AUC = 0.5132 (-$15.79\%$)

2. **Recall Step Collapse:**
   With $N_{\text{pos}} = 2$, recall can only take three distinct values:
   - 2 positives detected: $\text{Recall} = 1.0$ (Epoch 1)
   - 1 positive detected: $\text{Recall} = 0.5$
   - 0 positives detected: $\text{Recall} = 0.0$ (Epochs 2–5)
   A single classification shift changes recall by 50 percentage points.

3. **Loss vs. Threshold Disconnect:**
   In Epoch 1, training loss weighting caused elevated probabilities, predicting both positives above $\tau=0.5$ ($\text{Recall}=1.0$, but with high false positives: $\text{Precision}=0.05$).
   In Epochs 2–5, unweighted validation cross-entropy pulled the probabilities down toward the true validation prior ($2/40 = 0.05$). Consequently, all predictions fell below $\tau=0.5$, causing precision, recall, and F1 to drop to 0.0000 even as validation loss improved from $1.516 \to 0.238$.

---

## 7. Limitations of Sample Size for Scientific Claims

The dataset contains only **10 positive Grade B lens candidates** across the entire survey area:
- **Train split:** 7 positive candidates (175 negatives)
- **Validation split:** 2 positive candidates (38 negatives)
- **Test split:** 1 positive candidate (37 negatives)

> [!WARNING]
> **Scientific Limitation Notice:**  
> A sample of 1 test candidate and 2 validation candidates cannot establish statistical significance or generalization for strong gravitational lens finding.  
> - A test recall of $0.0$ signifies only that a single candidate (`000728+012233`) received $\hat{p} < 0.5$.  
> - The candidate negatives are catalogue-selected objects (galaxies with similar apparent magnitudes and colors) and have not been spectroscopically verified as non-lenses.  
> - This baseline establishes software architecture and pipeline validity, not astrophysical discovery performance.

---

## 8. Reproducible Clean Rerun Instructions (Task 6)

To cleanly rerun and verify the CNN baseline without modifying or overwriting existing baseline artifacts, use the following command specifying independent output file targets:

```bash
# Non-destructive audit rerun command
.venv/bin/python src/training/train_cnn_baseline.py \
  --train-manifest data/manifests/splits/train_manifest.csv \
  --val-manifest data/manifests/splits/val_manifest.csv \
  --test-manifest data/manifests/splits/test_manifest.csv \
  --model-out models/cnn_baseline_audit_reproduced.pt \
  --history-out reports/cnn_baseline_audit_reproduced_history.csv \
  --metrics-out reports/cnn_baseline_audit_reproduced_metrics.json \
  --loss-plot reports/figures/cnn_baseline_audit_loss_curve.png \
  --test-plot reports/figures/cnn_baseline_audit_test_evaluation.png \
  --epochs 5 \
  --patience 3 \
  --batch-size 16 \
  --lr 5e-4 \
  --imbalance-strategy class_weighted \
  --seed 42
```

---

## 9. Root Cause Summary and Recommended Next Actions (Task 7)

### Summary of Root Causes
1. **Report Conflict:** Spurious hallucinated output emitted during an intermediate agent thinking step in the chat log (step 258) rather than any bug, data corruption, or script failure.
2. **Low Test Metric Scores:** The positive test candidate (`000728+012233`) was assigned probability $0.0021$ (rank 30/38) because the model trained on only 7 positive examples without data augmentation or simulated lens injections, naturally biasing predictions toward negative priors.
3. **Metric Instability:** Direct consequence of $N_{\text{pos}} = 2$ in validation ($1.3\%$ AUC step size, $50\%$ recall step size).

### Recommended Next Actions
1. **Do NOT Advance Directly to Complex Architectures (ViT / Equivariant CNNs):**  
   Transitioning to Vision Transformers (ViTs) or $E(2)$-equivariant networks with only 7 training positives is scientifically premature; complex architectures require either large sample sizes or strong inductive biases that cannot overcome extreme sample poverty ($N=7$).
2. **Implement Astronomical Data Augmentation:**  
   Strong lensing displays natural $SO(2)$ rotation and reflection symmetries. Adding 8-fold dihedral symmetry ($D_4$: 90-degree rotations and horizontal/vertical flips) to [`StrongLensDataset`](file:///home/bhavanish/strong-lens-finding/src/data/dataset.py) will expand 7 positive cutouts into 56 effective orientations.
3. **Synthetic Gravitational Lens Injection Pipeline:**  
   Simulate realistic gravitational arcs/rings (using analytical Singular Isothermal Ellipsoid + external shear lens models superimposed onto real HSC galaxy cutouts) to generate synthetic positive training examples before model comparison.
4. **Threshold Calibration & Rank Metrics:**  
   Report top-$K$ purity / retrieval rather than threshold 0.5 classification metrics, aligning with standard astronomical discovery surveys where candidate lists are inspected by human experts or follow-up spectroscopy.
