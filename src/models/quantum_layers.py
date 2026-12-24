"""Variational quantum circuit (VQC) heads for strong-lens classification.

Research question
-----------------
Can a small, simulated quantum circuit acting on features from our trained
lens finders match a classical head with the same number of parameters, and
does building the D4 rotation/flip symmetry into the *quantum* circuit help,
as it did for the classical D4EquivariantResNet?

Design
------
* Hybrid, not end-to-end quantum: a trained CNN backbone (frozen) turns a
  128x128 cutout into a feature vector; only the head is quantum. This keeps
  the qubit count at 8, which is realistic for today's simulators and devices.
* Real-amplitude circuits: every gate is RY (real rotation) or CZ (diagonal
  +/-1), so the state vector stays real. That lets one implementation run on
  both NumPy (for tests) and PyTorch (for training with autograd on GPU),
  with no quantum library required. RY + CZ ansatze are universal for real
  amplitudes and are widely used in variational QML.
* Two heads:
    - GenericQuantumHead: features -> learned linear map -> n angles ->
      data re-uploading layers of RY + CZ ring -> <Z_i> -> linear readout.
    - D4OrbitQuantumHead: uses the D4EquivariantResNet's 8 orientation
      responses (one per group element) as 8 qubits. Encoding weights are
      shared across qubits and the trainable layer is permutation-symmetric
      (shared RY angle, CZ on every pair, symmetric observables), so the
      output is exactly invariant to any reordering of the 8 orientations,
      and therefore to rotating or flipping the input image.

Simulation notes
----------------
State tensors have shape (B, 2, 2, ..., 2) with one axis per qubit; qubit q
is axis q+1 and |0> is index 0. <Z> = p(0) - p(1).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

try:  # torch is optional so the simulator can be unit-tested with NumPy alone
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:  # pragma: no cover - exercised only where torch is missing
    torch = None
    nn = None
    _HAS_TORCH = False


# ---------------------------------------------------------------- backend helpers
def _is_torch(x) -> bool:
    return _HAS_TORCH and isinstance(x, torch.Tensor)


def _const(arr: np.ndarray, like):
    """Move a NumPy constant onto the backend/device/dtype of `like`."""
    if _is_torch(like):
        return torch.as_tensor(arr, dtype=like.dtype, device=like.device)
    return arr.astype(like.dtype, copy=False)


def _moveaxis(x, src: int, dst: int):
    return torch.movedim(x, src, dst) if _is_torch(x) else np.moveaxis(x, src, dst)


def _stack(xs, axis: int):
    return torch.stack(xs, dim=axis) if _is_torch(xs[0]) else np.stack(xs, axis=axis)


def _cos(x):
    return torch.cos(x) if _is_torch(x) else np.cos(x)


def _sin(x):
    return torch.sin(x) if _is_torch(x) else np.sin(x)


# ---------------------------------------------------------------- simulator
def zero_state(batch: int, n_qubits: int, like=None):
    """|0...0> for a batch, on the backend of `like` (NumPy float64 if None)."""
    if like is not None and _is_torch(like):
        s = torch.zeros((batch,) + (2,) * n_qubits, dtype=like.dtype, device=like.device)
        s.view(batch, -1)[:, 0] = 1.0
        return s
    s = np.zeros((batch,) + (2,) * n_qubits, dtype=np.float64 if like is None else like.dtype)
    s.reshape(batch, -1)[:, 0] = 1.0
    return s


def apply_ry(state, qubit: int, theta):
    """RY(theta) = [[cos t/2, -sin t/2], [sin t/2, cos t/2]] on one qubit.

    `theta` is a scalar or a (B,) array (one angle per sample, e.g. data encoding).
    """
    b = state.shape[0]
    s = _moveaxis(state, qubit + 1, 1)
    shp = s.shape
    s = s.reshape(b, 2, -1)
    half = theta * 0.5
    c, sn = _cos(half), _sin(half)
    if getattr(c, "ndim", 0) == 1:  # per-sample angle
        c, sn = c.reshape(b, 1), sn.reshape(b, 1)
    a0, a1 = s[:, 0], s[:, 1]
    s = _stack([c * a0 - sn * a1, sn * a0 + c * a1], 1)
    return _moveaxis(s.reshape(shp), 1, qubit + 1)


def cz_sign_mask(n_qubits: int, edges: Sequence[tuple]) -> np.ndarray:
    """Diagonal of the product of CZ gates on `edges`, as a length-2^n vector of +/-1."""
    idx = np.arange(2 ** n_qubits)
    bits = (idx[:, None] >> (n_qubits - 1 - np.arange(n_qubits))[None, :]) & 1  # qubit 0 = most significant
    sign = np.ones(2 ** n_qubits)
    for a, b in edges:
        sign *= np.where((bits[:, a] & bits[:, b]) == 1, -1.0, 1.0)
    return sign


def apply_diag(state, sign_mask):
    b = state.shape[0]
    return (state.reshape(b, -1) * _const(sign_mask, state)).reshape(state.shape)


def z_matrix(n_qubits: int) -> np.ndarray:
    """(2^n, n) matrix whose column q holds the Z_q eigenvalue (+1 for |0>, -1 for |1>)."""
    idx = np.arange(2 ** n_qubits)
    bits = (idx[:, None] >> (n_qubits - 1 - np.arange(n_qubits))[None, :]) & 1
    return 1.0 - 2.0 * bits


def expect_z(state, n_qubits: int):
    """<Z_q> for every qubit: shape (B, n)."""
    b = state.shape[0]
    probs = state.reshape(b, -1) ** 2
    return probs @ _const(z_matrix(n_qubits), state)


def expect_zz_mean(state, n_qubits: int):
    """Mean over all qubit pairs of <Z_i Z_j>: shape (B,)."""
    b = state.shape[0]
    z = z_matrix(n_qubits)
    tot = z.sum(1)
    pair_mean = (tot ** 2 - n_qubits) / (n_qubits * (n_qubits - 1))  # sum_{i<j} z_i z_j / C(n,2)
    probs = state.reshape(b, -1) ** 2
    return probs @ _const(pair_mean, state)


def ring_edges(n: int):
    return [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]


def all_pairs(n: int):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


# ---------------------------------------------------------------- circuits (backend-agnostic)
def generic_circuit(angles, theta, n_qubits: int, ring_mask=None):
    """Data re-uploading circuit.

    angles: (L, B, n) per-sample encoding angles for each layer.
    theta:  (L, n) trainable rotation angles.
    Each layer: RY(angle) on every qubit, RY(theta) on every qubit, CZ ring.
    Returns <Z_q>, shape (B, n).
    """
    L, b = angles.shape[0], angles.shape[1]
    mask = cz_sign_mask(n_qubits, ring_edges(n_qubits)) if ring_mask is None else ring_mask
    state = zero_state(b, n_qubits, like=angles)
    for l in range(L):
        for q in range(n_qubits):
            state = apply_ry(state, q, angles[l, :, q])
            state = apply_ry(state, q, theta[l, q])
        state = apply_diag(state, mask)
    return expect_z(state, n_qubits)


def symmetric_circuit(angles, theta, n_qubits: int, full_mask=None):
    """Permutation-invariant circuit.

    angles: (L, B, n) encoding angles (qubit q <- orientation q).
    theta:  (L,) one shared trainable angle per layer.
    Each layer: RY(angle_q) on qubit q, RY(theta) on every qubit, CZ on every pair.
    Because every gate set is closed under qubit permutations, permuting the
    encoding angles across qubits leaves the outputs unchanged.
    Returns (mean <Z>, mean <ZZ>), each shape (B,).
    """
    L, b = angles.shape[0], angles.shape[1]
    mask = cz_sign_mask(n_qubits, all_pairs(n_qubits)) if full_mask is None else full_mask
    state = zero_state(b, n_qubits, like=angles)
    for l in range(L):
        for q in range(n_qubits):
            state = apply_ry(state, q, angles[l, :, q])
            state = apply_ry(state, q, theta[l])
        state = apply_diag(state, mask)
    z = expect_z(state, n_qubits)
    return z.mean(1) if not _is_torch(z) else z.mean(dim=1), expect_zz_mean(state, n_qubits)


# ---------------------------------------------------------------- noise models for robustness tests
def shot_noise(expect, shots: int, rng=None):
    """Replace exact <Z> in [-1, 1] by an estimate from `shots` measurements (binomial)."""
    if shots is None or shots <= 0:
        return expect
    if _is_torch(expect):
        p1 = ((1 - expect) / 2).clamp(0, 1)
        k = torch.distributions.Binomial(total_count=shots, probs=p1).sample()
        return 1 - 2 * k / shots
    rng = rng or np.random.default_rng()
    p1 = np.clip((1 - expect) / 2, 0, 1)
    return 1 - 2 * rng.binomial(shots, p1) / shots


def depolarize(expect, p: float, n_layers: int):
    """Global depolarizing channel of strength p after each layer shrinks every
    traceless expectation value by (1 - p) per layer."""
    return expect * (1.0 - p) ** n_layers


# ---------------------------------------------------------------- PyTorch modules
if _HAS_TORCH:

    class GenericQuantumHead(nn.Module):
        """features (B, F) -> Linear -> tanh -> n_qubits angles per layer -> VQC -> logit."""

        def __init__(self, in_dim: int, n_qubits: int = 8, n_layers: int = 4):
            super().__init__()
            self.n_qubits, self.n_layers = n_qubits, n_layers
            self.encode = nn.Linear(in_dim, n_qubits * n_layers)  # separate projection per re-upload
            self.theta = nn.Parameter(0.1 * torch.randn(n_layers, n_qubits))
            self.readout = nn.Linear(n_qubits, 1)
            self.register_buffer("ring", torch.as_tensor(cz_sign_mask(n_qubits, ring_edges(n_qubits)), dtype=torch.float32))
            self.noise = {"shots": 0, "depol": 0.0}

        def expectations(self, feats: torch.Tensor) -> torch.Tensor:
            b = feats.shape[0]
            ang = math.pi * torch.tanh(self.encode(feats)).view(b, self.n_layers, self.n_qubits).permute(1, 0, 2)
            z = generic_circuit(ang, self.theta, self.n_qubits, ring_mask=self.ring.to(ang.dtype))
            z = depolarize(z, self.noise["depol"], self.n_layers)
            return shot_noise(z, self.noise["shots"])

        def forward(self, feats: torch.Tensor) -> torch.Tensor:
            return self.readout(self.expectations(feats)).squeeze(-1)

    class D4OrbitQuantumHead(nn.Module):
        """Orientation features (B, C, 8) from D4EquivariantResNet -> 8 qubits -> logit.

        Qubit g receives a shared projection of the C features of orientation g,
        so rotating/flipping the image permutes the qubits; the permutation-
        invariant circuit then makes the logit exactly D4-invariant.
        """

        def __init__(self, channels: int, n_layers: int = 4, n_orient: int = 8):
            super().__init__()
            self.n_qubits, self.n_layers = n_orient, n_layers
            self.encode = nn.Linear(channels, n_layers)  # shared across the 8 qubits
            self.theta = nn.Parameter(0.1 * torch.randn(n_layers))
            self.readout = nn.Linear(2, 1)  # on (mean <Z>, mean <ZZ>)
            self.register_buffer("full", torch.as_tensor(cz_sign_mask(n_orient, all_pairs(n_orient)), dtype=torch.float32))
            self.noise = {"shots": 0, "depol": 0.0}

        def forward(self, orient_feats: torch.Tensor) -> torch.Tensor:
            # orient_feats: (B, C, 8) -> (B, 8, C) -> shared Linear -> (B, 8, L) -> (L, B, 8)
            ang = math.pi * torch.tanh(self.encode(orient_feats.transpose(1, 2))).permute(2, 0, 1)
            zm, zz = symmetric_circuit(ang, self.theta, self.n_qubits, full_mask=self.full.to(ang.dtype))
            zm = shot_noise(depolarize(zm, self.noise["depol"], self.n_layers), self.noise["shots"])
            zz = depolarize(zz, self.noise["depol"], self.n_layers)
            return self.readout(torch.stack([zm, zz], 1)).squeeze(-1)

    class MLPHead(nn.Module):
        """Classical baseline head; `hidden` is chosen to match a quantum head's parameter count."""

        def __init__(self, in_dim: int, hidden: int):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

        def forward(self, feats: torch.Tensor) -> torch.Tensor:
            return self.net(feats).squeeze(-1)

    class D4InvariantMLPHead(nn.Module):
        """Classical counterpart of D4OrbitQuantumHead: shared per-orientation MLP, then mean over orientations."""

        def __init__(self, channels: int, hidden: int):
            super().__init__()
            self.phi = nn.Sequential(nn.Linear(channels, hidden), nn.Tanh())
            self.out = nn.Linear(hidden, 1)

        def forward(self, orient_feats: torch.Tensor) -> torch.Tensor:
            return self.out(self.phi(orient_feats.transpose(1, 2)).mean(1)).squeeze(-1)

    def count_params(m: "nn.Module") -> int:
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    def matched_hidden(in_dim: int, target_params: int) -> int:
        """Hidden width h with in*h + h + h + 1 closest to target_params (MLPHead)."""
        return max(1, round((target_params - 1) / (in_dim + 2)))
