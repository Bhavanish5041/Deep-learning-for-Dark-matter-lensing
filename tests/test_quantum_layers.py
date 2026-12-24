"""Tests for the real-amplitude VQC simulator and the quantum lens-finding heads.

The simulator tests use NumPy only; the module tests run when PyTorch is installed.
"""
import itertools

import numpy as np
import pytest

from src.models import quantum_layers as ql


def dense_ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]])


def dense_op(n, q, gate):
    """Full 2^n x 2^n matrix for a 1-qubit gate on qubit q (qubit 0 = most significant)."""
    m = np.array([[1.0]])
    for k in range(n):
        m = np.kron(m, gate if k == q else np.eye(2))
    return m


def dense_cz(n, a, b):
    return np.diag(ql.cz_sign_mask(n, [(a, b)]))


def test_ry_matches_dense_matrix():
    rng = np.random.default_rng(0)
    n = 4
    psi = rng.normal(size=(3, 2 ** n)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    for q in range(n):
        th = rng.uniform(-np.pi, np.pi)
        out = ql.apply_ry(psi.reshape((3,) + (2,) * n), q, th).reshape(3, -1)
        ref = psi @ dense_op(n, q, dense_ry(th)).T
        np.testing.assert_allclose(out, ref, atol=1e-12)


def test_per_sample_ry_angles():
    rng = np.random.default_rng(1)
    n, b = 3, 5
    psi = rng.normal(size=(b, 2 ** n))
    th = rng.uniform(-3, 3, size=b)
    out = ql.apply_ry(psi.reshape((b,) + (2,) * n), 1, th).reshape(b, -1)
    for i in range(b):
        np.testing.assert_allclose(out[i], dense_op(n, 1, dense_ry(th[i])) @ psi[i], atol=1e-12)


def test_cz_and_expectations_match_dense():
    rng = np.random.default_rng(2)
    n = 4
    psi = rng.normal(size=(2, 2 ** n)); psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    out = ql.apply_diag(psi.reshape((2,) + (2,) * n), ql.cz_sign_mask(n, [(0, 2), (1, 3)])).reshape(2, -1)
    ref = psi @ (dense_cz(n, 0, 2) @ dense_cz(n, 1, 3)).T
    np.testing.assert_allclose(out, ref, atol=1e-12)
    z = ql.expect_z(psi.reshape((2,) + (2,) * n), n)
    Z = np.diag([1.0, -1.0])
    for q in range(n):
        Zq = dense_op(n, q, Z)
        np.testing.assert_allclose(z[:, q], np.einsum("bi,ij,bj->b", psi, Zq, psi), atol=1e-12)
    zz = ql.expect_zz_mean(psi.reshape((2,) + (2,) * n), n)
    ref_zz = np.mean([np.einsum("bi,ij,bj->b", psi, dense_op(n, i, Z) @ dense_op(n, j, Z), psi)
                      for i, j in itertools.combinations(range(n), 2)], axis=0)
    np.testing.assert_allclose(zz, ref_zz, atol=1e-12)


def test_circuits_preserve_norm_and_bounds():
    rng = np.random.default_rng(3)
    n, L, b = 8, 4, 6
    ang = rng.uniform(-np.pi, np.pi, size=(L, b, n))
    z = ql.generic_circuit(ang, rng.normal(size=(L, n)), n)
    assert z.shape == (b, n) and np.all(np.abs(z) <= 1 + 1e-12)
    zm, zz = ql.symmetric_circuit(ang, rng.normal(size=L), n)
    assert zm.shape == (b,) and zz.shape == (b,)
    assert np.all(np.abs(zm) <= 1 + 1e-12) and np.all(np.abs(zz) <= 1 + 1e-12)


def test_symmetric_circuit_is_permutation_invariant():
    """Rotating/flipping the image permutes the 8 D4 orientations; the circuit must not care."""
    rng = np.random.default_rng(4)
    n, L, b = 8, 4, 5
    ang = rng.uniform(-np.pi, np.pi, size=(L, b, n))
    th = rng.normal(size=L)
    zm0, zz0 = ql.symmetric_circuit(ang, th, n)
    for _ in range(10):
        perm = rng.permutation(n)
        zm, zz = ql.symmetric_circuit(ang[:, :, perm], th, n)
        np.testing.assert_allclose(zm, zm0, atol=1e-12)
        np.testing.assert_allclose(zz, zz0, atol=1e-12)


def test_generic_circuit_is_not_permutation_invariant():
    """Sanity check that the invariance above is a property of the symmetric design, not of all circuits."""
    rng = np.random.default_rng(5)
    n, L = 8, 3
    ang = rng.uniform(-np.pi, np.pi, size=(L, 4, n))
    th = rng.normal(size=(L, n))
    z0 = ql.generic_circuit(ang, th, n).sum(1)
    z1 = ql.generic_circuit(ang[:, :, rng.permutation(n)], th, n).sum(1)
    assert np.max(np.abs(z0 - z1)) > 1e-3


def test_noise_models():
    rng = np.random.default_rng(6)
    e = np.array([0.8, -0.3, 0.0])
    assert np.allclose(ql.depolarize(e, 0.0, 4), e)
    assert np.allclose(ql.depolarize(e, 0.1, 2), e * 0.81)
    est = np.mean([ql.shot_noise(e, 2000, rng) for _ in range(200)], axis=0)
    np.testing.assert_allclose(est, e, atol=0.01)


def test_torch_matches_numpy_and_backprops():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    n, L, b = 6, 3, 4
    ang = rng.uniform(-3, 3, size=(L, b, n)); th = rng.normal(size=(L, n))
    ref = ql.generic_circuit(ang, th, n)
    ta = torch.tensor(ang, dtype=torch.float64, requires_grad=True)
    tt = torch.tensor(th, dtype=torch.float64, requires_grad=True)
    out = ql.generic_circuit(ta, tt, n)
    np.testing.assert_allclose(out.detach().numpy(), ref, atol=1e-10)
    out.sum().backward()
    assert tt.grad is not None and torch.isfinite(tt.grad).all()
    # parameter-shift rule gives the exact gradient for an RY angle
    i = (1, 2); e = np.zeros_like(th); e[i] = np.pi / 2
    shift = 0.5 * (ql.generic_circuit(ang, th + e, n).sum() - ql.generic_circuit(ang, th - e, n).sum())
    assert abs(float(tt.grad[i]) - shift) < 1e-8


def test_heads_shapes_and_d4_invariance():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    g = ql.GenericQuantumHead(in_dim=64, n_qubits=8, n_layers=3)
    assert g(torch.randn(5, 64)).shape == (5,)
    d4 = ql.D4OrbitQuantumHead(channels=64, n_layers=3)
    x = torch.randn(5, 64, 8)
    base = d4(x)
    assert base.shape == (5,)
    for _ in range(8):
        perm = torch.randperm(8)
        assert torch.allclose(d4(x[:, :, perm]), base, atol=1e-5)
    mlp = ql.D4InvariantMLPHead(64, 4)
    assert torch.allclose(mlp(x[:, :, torch.randperm(8)]), mlp(x), atol=1e-6)


def test_end_to_end_with_equivariant_backbone():
    """Rotating the image must leave the D4 quantum head's logit unchanged."""
    torch = pytest.importorskip("torch")
    from src.models.equivariant_cnn import apply_d4_to_tensor, build_equivariant_cnn
    from src.training.train_quantum_head import backbone_features
    torch.manual_seed(1)
    model = build_equivariant_cnn(in_channels=3, base_channels=8, dropout=0.0).eval()
    head = ql.D4OrbitQuantumHead(channels=32, n_layers=2).eval()
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        base = head(backbone_features(model, "equivariant", x)["orient"])
        for k in range(8):
            out = head(backbone_features(model, "equivariant", apply_d4_to_tensor(x, k))["orient"])
            assert torch.allclose(out, base, atol=1e-4)
