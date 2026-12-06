"""Unit tests for Phases 2-3 synthetic lens injection engine."""

import numpy as np

from src.simulation.lens_injector import (
    inject_into_cutout,
    render_lensed_arcs,
    sample_random_lens_config,
)


def test_render_lensed_arcs_shape_flux_and_positivity():
    rng = np.random.default_rng(42)
    physics, source = sample_random_lens_config(theta_e=1.3, rng=rng)
    arcs = render_lensed_arcs(physics, source, shape=(128, 128), pixel_scale=0.262)

    assert arcs.shape == (3, 128, 128)
    assert arcs.dtype == np.float32
    assert np.isfinite(arcs).all()
    assert (arcs >= 0.0).all()
    # Gravitational lensing magnifies total flux (mu > 1) relative to unlensed band_fluxes
    for b, unlensed in enumerate(source.band_fluxes):
        assert float(arcs[b].sum()) > unlensed


def test_inject_into_cutout_preserves_shape_and_increases_signal():
    rng = np.random.default_rng(7)
    host = rng.normal(0.0, 0.01, size=(3, 128, 128)).astype(np.float32)
    physics, source = sample_random_lens_config(theta_e=1.5, rng=rng)
    arcs = render_lensed_arcs(physics, source, shape=(128, 128), pixel_scale=0.262)
    injected = inject_into_cutout(host, arcs, rng=rng, add_noise=True)

    assert injected.shape == (3, 128, 128)
    assert np.isfinite(injected).all()
    assert injected.sum() > host.sum()
