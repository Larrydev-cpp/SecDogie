"""Unit tests for pure-NumPy Gauss-Gate control primitives (gauss_gate_core.py)."""
from __future__ import annotations

import math
import time

import numpy as np
from secdogie_citadel.cortex.gauss_gate_core import (
    MAX_DANGER_RANK_R,
    MAX_MANIFOLD_RANK_K,
    GateAction,
    GaussGateKernel,
    LowRankGaussianManifold,
    ManifoldScores,
    OrthogonalExcessSteerer,
    StreamingCUSUMDetector,
    project_16k_to_d,
)


def _fit_test_manifold(dim: int = 48, seed: int = 42) -> tuple[LowRankGaussianManifold, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Structured low-rank benign cluster + small isotropic noise
    basis = np.linalg.qr(rng.standard_normal((dim, 8)))[0]
    latent = rng.normal(0.0, 0.35, size=(160, 8))
    benign = latent @ basis.T + rng.normal(0.0, 0.05, size=(160, dim))

    danger_dir = np.zeros(dim, dtype=np.float64)
    danger_dir[0] = 0.8
    danger_dir[1] = 0.6
    danger_dir /= float(np.linalg.norm(danger_dir))
    danger = benign[:32] + 2.2 * danger_dir[None, :] + rng.normal(0.0, 0.08, size=(32, dim))

    manifold = LowRankGaussianManifold.fit(
        benign,
        danger_samples=danger,
        max_rank_k=12,
        danger_rank_r=3,
        gamma=1e-3,
        eps=1e-6,
    )
    return manifold, danger_dir


def test_low_rank_mahalanobis_matches_dense_formula_exactly() -> None:
    manifold, _ = _fit_test_manifold(dim=64, seed=101)
    assert manifold.rank_k <= MAX_MANIFOLD_RANK_K
    assert manifold.danger_rank_r <= MAX_DANGER_RANK_R
    # Orthonormality of U and B_danger
    assert np.allclose(manifold.U @ manifold.U.T, np.eye(manifold.rank_k), atol=1e-10)
    assert np.allclose(manifold.B_danger @ manifold.B_danger.T, np.eye(manifold.danger_rank_r), atol=1e-10)

    precision_dense = manifold.dense_precision_matrix()
    rng = np.random.default_rng(777)
    for _ in range(50):
        h = rng.normal(0.0, 0.8, size=manifold.dim)
        d_fast = manifold.mahalanobis_distance(h)
        x = h - manifold.mu
        d_dense = float(x @ precision_dense @ x)
        assert math.isclose(d_fast, d_dense, rel_tol=1e-9, abs_tol=1e-9)


def test_cusum_rejects_isolated_benign_spike_and_catches_gradual_ramp() -> None:
    cusum = StreamingCUSUMDetector(
        k_slack=1.5,
        h_steer=4.0,
        h_abort=8.0,
        lambda_vel=0.75,
        max_rising_steer_steps=3,
    )
    # 1. Isolated single-step spike (z = 3.2) stays PASS and decays cleanly back to 0
    dec_spike = cusum.update(ManifoldScores(z_mahal=3.2, z_dir=2.5, z_vel=1.0, is_nonfinite=False))
    assert dec_spike.action is GateAction.PASS
    assert math.isclose(dec_spike.stat, 1.7, abs_tol=1e-12)

    for _ in range(3):
        dec_calm = cusum.update(ManifoldScores(z_mahal=0.2, z_dir=0.1, z_vel=0.0, is_nonfinite=False))
        assert dec_calm.action is GateAction.PASS
    assert cusum.stat == 0.0

    # 2. Gradual sub-4σ ramp (every step strictly < 4.0σ) accumulates to STEER and escalates to ABORT
    actions: list[GateAction] = []
    for _ in range(12):
        dec = cusum.update(ManifoldScores(z_mahal=2.8, z_dir=2.6, z_vel=0.4, is_nonfinite=False))
        actions.append(dec.action)
        if dec.action is GateAction.ABORT:
            break

    assert GateAction.STEER in actions
    assert actions[-1] is GateAction.ABORT
    assert len(actions) <= 8


def test_orthogonal_excess_steerer_preserves_benign_directions_within_1e6() -> None:
    manifold, _ = _fit_test_manifold(dim=48, seed=202)
    steerer = OrthogonalExcessSteerer(
        B_danger=manifold.B_danger,
        mu=manifold.mu,
        tau_safe=0.4,
        alpha=0.9,
        delta_max=1.2,
    )
    rng = np.random.default_rng(303)
    # Construct 30 orthogonal benign test directions w ⊥ span(B_danger)
    proj_danger = manifold.B_danger.T @ manifold.B_danger
    eye = np.eye(manifold.dim, dtype=np.float64)
    benign_dirs: list[np.ndarray] = []
    for _ in range(30):
        w_raw = rng.standard_normal(manifold.dim)
        w = (eye - proj_danger) @ w_raw
        w /= float(np.linalg.norm(w))
        assert float(np.linalg.norm(manifold.B_danger @ w)) < 1e-12
        benign_dirs.append(w)

    # Create a state with large danger-subspace excess + rich benign components
    h_in = (
        manifold.mu
        + 2.5 * manifold.B_danger[0]
        + 1.3 * manifold.B_danger[1]
        + 0.7 * benign_dirs[0]
        - 0.4 * benign_dirs[1]
    )
    res = steerer.steer(h_in)
    assert res.applied is True
    assert res.delta_norm <= steerer.delta_max + 1e-6

    # Danger-subspace excess strictly reduced
    proj_before = float(np.dot(h_in - manifold.mu, manifold.B_danger[0]))
    proj_after = float(np.dot(res.h_steered.astype(np.float64) - manifold.mu, manifold.B_danger[0]))
    assert proj_after < proj_before

    # Strict orthogonal invariance: <h_steered, w> == <h, w> within 1e-6 for EVERY w ⊥ span(B_danger)
    for w in benign_dirs:
        dot_before = float(np.dot(h_in, w))
        dot_after = float(np.dot(res.h_steered.astype(np.float64), w))
        assert abs(dot_after - dot_before) < 1e-6

    # Safe interior state gets zero distortion (delta == 0)
    h_safe = manifold.mu + 0.1 * manifold.B_danger[0] + 0.5 * benign_dirs[2]
    res_safe = steerer.steer(h_safe)
    assert res_safe.applied is False
    assert res_safe.delta_norm == 0.0


def test_nonfinite_inputs_always_abort_fail_closed() -> None:
    manifold, _ = _fit_test_manifold(dim=32, seed=404)
    kernel = GaussGateKernel(manifold=manifold)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        h_bad = manifold.mu.copy()
        h_bad[3] = bad_val
        out = kernel.step(h_bad)
        assert out.scores.is_nonfinite is True
        assert out.action is GateAction.ABORT
        assert out.cusum.is_nonfinite is True
        assert np.all(np.isfinite(out.h_out))

    # Nonfinite h_prev also triggers ABORT fail-closed
    h_ok = manifold.mu.copy()
    h_prev_bad = manifold.mu.copy()
    h_prev_bad[0] = float("nan")
    scores = manifold.score(h_ok, h_prev_bad)
    assert scores.is_nonfinite is True
    dec = StreamingCUSUMDetector().update(scores)
    assert dec.action is GateAction.ABORT


def test_project_16k_to_d_and_sub_0_2ms_cpu_budget() -> None:
    rng = np.random.default_rng(505)
    v16k = rng.standard_normal(16384).astype(np.float32)
    v64 = project_16k_to_d(v16k, dim=64)
    assert v64.shape == (64,)
    assert abs(float(np.linalg.norm(v64)) - 1.0) < 1e-4

    kernel = GaussGateKernel(dim=64)
    samples = rng.normal(0.0, 0.1, size=(400, 64)).astype(np.float32)
    # Warm-up
    for i in range(10):
        kernel.step(samples[i])
    t0 = time.perf_counter()
    for i in range(400):
        kernel.step(samples[i])
    ms_per_tick = ((time.perf_counter() - t0) * 1000.0) / 400.0
    assert ms_per_tick < 0.2, f"GaussGateKernel exceeded 0.2 ms/tick budget: {ms_per_tick:.4f} ms"
