# Hybrid quantum–classical lens finding: research plan

## Question

Can a small variational quantum circuit (8 qubits), used as the classification head on features from our trained lens finders, match a classical head with the **same number of parameters**? And does building the D4 rotation/flip symmetry into the **quantum circuit** help, as it did for the classical D4EquivariantResNet?

## Why this angle

- Quantum ML for astronomy so far reports parity with classical methods rather than an advantage. For example, a quantum-kernel SVM for galaxy morphology matched the classical SVM's ROC-AUC (0.946) on 40k galaxies (Hassanshahi et al., 2023).
- Symmetry-aware quantum networks (equivariant QNNs) have been benchmarked against classical networks with matched parameter counts, but only on toy datasets (Dong et al., 2023, arXiv:2311.18744).
- Equivariant classical networks already help on lensing (Cheeramvelil, Toomey & Gleyzer, NeurIPS 2023 ML4PS workshop), and our own D4EquivariantResNet was the strongest model on Euclid look-alikes.
- We found no published QNN applied to strong-lens *finding* on real survey data. This needs a proper literature check before submission.

Our contribution would be the first matched-parameter comparison of generic and symmetry-aware quantum heads against classical heads on real survey lens candidates, evaluated on hard negatives (Euclid Grade X) and on noise robustness.

## Hypotheses

- **H1 (parity):** the generic 8-qubit head reaches ROC-AUC within 0.01 of a parameter-matched classical MLP on frozen features.
- **H2 (symmetry):** the D4-symmetric quantum head reaches similar ROC-AUC with fewer parameters than the generic quantum head, and is exactly invariant to image rotation/flip.
- **H3 (robustness):** with about 1,000 shots and 1% depolarizing noise per layer, the quantum heads lose less than 0.02 ROC-AUC.

Each may turn out false; a clear negative result is still publishable if the comparison is fair.

## Design (implemented)

| Component | Detail |
|---|---|
| Backbones (frozen) | `eclipse_d4_equivariant.pt` (64 channels × 8 orientations) and `eclipse_compact_resnet_d4.pt` (128 features) |
| Data | Euclid ECLIPSE: 12,354 train / 2,649 val / 2,649 test (2,273 Grade A/B lenses vs 376 Grade X look-alikes) |
| `qnn_generic` | features → linear map → 8 angles per layer (data re-uploading) → RY + CZ-ring layers → ⟨Z⟩ → linear readout |
| `qnn_d4` | qubit *g* ← shared projection of the features of orientation *g*; shared RY angle, CZ on every pair, symmetric observables → output invariant to any permutation of the 8 orientations, hence to rotating/flipping the image |
| Classical controls | `logreg`; `mlp_matched` (same parameter count as `qnn_generic`); `mlp_d4` (shared per-orientation MLP, same parameter count as `qnn_d4`); plus the backbone's own trained classifier |
| Simulator | Our own real-amplitude statevector simulator in PyTorch (RY + CZ keep the state real), exact and differentiable on GPU; unit-tested against dense matrices |
| Training | Adam, BCE with class weighting, early stopping on validation loss, 3 seeds, mean ± std |
| Robustness | Finite shots (100 / 1,000 / 10,000) and global depolarizing noise (0.1% / 1% / 5% per layer) applied at test time |
| Invariance check | Rotate/flip real test images through the backbone and confirm the `qnn_d4` logit does not change |

## How to run

1. Train the ECLIPSE checkpoints, as already done in `notebooks/train_eclipse_colab.ipynb`.
2. Open `notebooks/quantum_head_colab.ipynb` on a GPU runtime and run all cells.
3. Results are written to `reports/eclipse_quantum_head_*.json`.
4. `PYTHONPATH=. python3 -m pytest tests/test_quantum_layers.py` runs the simulator and head tests.

## What to report

- A table of ROC-AUC, PR-AUC, F1, false positives on Grade X, and parameter count for every head (mean ± std over seeds).
- ROC-AUC against shots and against depolarizing strength for both quantum heads.
- The maximum logit change under the 8 D4 transforms (it should be about 1e-6 for `qnn_d4`).
- An optional ablation over circuit depth L ∈ {1, 2, 4, 6}.

## Honest limitations

- This is a **simulation**: no quantum hardware is used, and simulating 8 qubits classically is cheap, so this tests *learning behaviour*, not speed.
- The quantum part is only the head; the CNN backbone does most of the work. Any difference between heads will be small, so seeds and matched parameters matter.
- The noise models are simplified: global depolarizing noise, and shot noise on ⟨Z⟩ marginals.
- Next step, if results are promising: run the trained `qnn_d4` circuit on a real device through a cloud provider (for example IBM Quantum via Qiskit, or PennyLane). The circuit uses only RY and CZ gates, which most hardware supports natively or with few decompositions.

## References

- M. H. Hassanshahi, M. Jastrzebski, S. Malik, O. Lahav, "A quantum-enhanced support vector machine for galaxy classification," arXiv:2306.00881, 2023.
- Z. Dong *et al.*, "Z2×Z2 equivariant quantum neural networks: benchmarking against classical neural networks," arXiv:2311.18744, 2023.
- G. J. Cheeramvelil, M. Toomey, S. Gleyzer, "Equivariant neural networks for signatures of dark matter morphology in strong lensing data," NeurIPS 2023 Workshop on Machine Learning and the Physical Sciences.
- M. Comajoan Cara *et al.*, "Quantum vision transformers for quark–gluon classification," Axioms, 2024 (arXiv:2405.10284).
- A. Pérez-Salinas *et al.*, "Data re-uploading for a universal quantum classifier," Quantum, vol. 4, p. 226, 2020.
- L. Schatzki *et al.*, "Theoretical guarantees for permutation-equivariant quantum neural networks," npj Quantum Information, 2024.
