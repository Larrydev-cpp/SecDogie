"""PR-11 Suite 1: Gated Delta Rule-2, Universal Hopfield Network (UHN) & C11 SIMD Parity/Latency."""
from __future__ import annotations

import statistics
import time

import numpy as np
import pytest
from secdogie_citadel.cortex.affective_grid import HippocampalLongAxisGrid, _bilinear_readout_numpy
from secdogie_citadel.cortex.gauss_gate_core import is_native_simd_available, native_simd_backend
from secdogie_citadel.cortex.provenance import EpistemicOrigin, EpistemicViolationError
from secdogie_citadel.cortex.temt_memory import (
    UHN_KERNEL_DOT,
    UHN_KERNEL_EUCLIDEAN,
    UHN_KERNEL_MANHATTAN,
    TEMTHippocampalMemory,
    _sparse_pattern_separate,
    gdn2_readout,
    gdn2_step,
    uhn_retrieve,
)


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def test_gdn2_eliminates_same_key_additive_contamination_and_supports_decoupled_gates() -> None:
    """Gated Delta Rule-2 rank-1 correction cleanly replaces stale values on same Key (unlike additive Hebbian)."""
    rng = np.random.default_rng(20261101)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=128, value_dim=64)

    frame_k = mem.build_frame(g_task=_unit_vec(rng, 32), g_partner=_unit_vec(rng, 16), g_affect=_unit_vec(rng, 32))
    x_old = _unit_vec(rng, 64)
    x_new = _unit_vec(rng, 64)
    x_new -= float(np.dot(x_new, x_old)) * x_old
    x_new = (x_new / float(np.linalg.norm(x_new))).astype(np.float32)

    # 1. Write x_old, then overwrite SAME key with orthogonal x_new
    mem.store_episode("slot_a", frame=frame_k, value_vec=x_old, summary="old")
    r_old = mem.readout_fast_weights(frame_k)
    assert float(np.dot(r_old, x_old)) > 0.99

    mem.store_episode("slot_a", frame=frame_k, value_vec=x_new, summary="revised")
    r_new = mem.readout_fast_weights(frame_k)
    cos_new = float(np.dot(r_new, x_new) / max(1e-8, float(np.linalg.norm(r_new))))
    cos_old = abs(float(np.dot(r_new, x_old) / max(1e-8, float(np.linalg.norm(r_new)))))
    assert cos_new > 0.995
    assert cos_old < 0.02  # Pure additive Hebbian would have cos_old == 0.707!
    assert len(mem) == 1  # No duplicate clutter on concept revision

    # 2. Decoupled value-side write gate w_write & channel-wise decay alpha_decay
    s_mat = np.zeros((64, 128), dtype=np.float32)
    k0 = _unit_vec(rng, 128)
    z0 = np.ones(64, dtype=np.float32)
    w_mask = np.zeros(64, dtype=np.float32)
    w_mask[:32] = 1.0  # write only first 32 value channels
    decay = np.full(64, 0.5, dtype=np.float32)
    _, _, ok = gdn2_step(s_mat, k0, z0, w_write=w_mask, alpha_sign=1.0)
    assert ok is True
    r1 = gdn2_readout(s_mat, k0)
    assert float(np.mean(r1[:32])) == pytest.approx(1.0, abs=1e-4)
    assert float(np.max(np.abs(r1[32:]))) == pytest.approx(0.0, abs=1e-5)

    # Channel decay shrinks first 32 channels by 0.5x when w_write=0
    _, _, ok2 = gdn2_step(s_mat, k0, z0, alpha_decay=decay, w_write=np.zeros(64, dtype=np.float32), alpha_sign=1.0)
    assert ok2 is True
    r2 = gdn2_readout(s_mat, k0)
    assert float(np.mean(r2[:32])) == pytest.approx(0.5, abs=1e-4)


def test_gdn2_selective_forget_preserves_orthogonal_memories_and_enforces_r6() -> None:
    """forget_episode (alpha=-1) zeroes target key readout while preserving orthogonal memories; R6 fail-closed."""
    rng = np.random.default_rng(20261102)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=128, value_dim=64)

    f1 = mem.build_frame(g_task=_unit_vec(rng, 32), g_partner=_unit_vec(rng, 16), g_affect=_unit_vec(rng, 32))
    f2 = mem.build_frame(g_task=_unit_vec(rng, 32), g_partner=_unit_vec(rng, 16), g_affect=_unit_vec(rng, 32))
    v1 = _unit_vec(rng, 64)
    v2 = _unit_vec(rng, 64)

    mem.store_episode("keep_me", frame=f1, value_vec=v1)
    mem.store_episode("forget_me", frame=f2, value_vec=v2)

    # Untrusted origin cannot trigger forget (R6 fail-closed)
    s_before = mem.S_kv.copy()
    with pytest.raises(EpistemicViolationError):
        mem.forget_episode("forget_me", origin=EpistemicOrigin.USER_CLAIM)
    assert np.array_equal(mem.S_kv, s_before)

    # Verified forget cleanly zeroes forget_me while preserving keep_me
    assert mem.forget_episode("forget_me", origin=EpistemicOrigin.LOCAL_VERIFIED) is True
    assert mem.get_trace("forget_me") is None
    assert float(np.linalg.norm(mem.readout_fast_weights(f2))) < 1e-4
    r_keep = mem.readout_fast_weights(f1)
    assert float(np.dot(r_keep, v1) / max(1e-8, float(np.linalg.norm(r_keep)))) > 0.90


def test_uhn_euclidean_and_manhattan_exponential_capacity_and_sharpness() -> None:
    """UHN Euclidean/Manhattan kernels reliably separate N = 256 > key_dim memories with sharper weight than dot."""
    rng = np.random.default_rng(20261103)
    num_mem = 256
    key_dim = 128
    val_dim = 64

    k_mat = np.stack([_unit_vec(rng, key_dim) for _ in range(num_mem)], axis=0).astype(np.float32)
    v_mat = np.stack([_unit_vec(rng, val_dim) for _ in range(num_mem)], axis=0).astype(np.float32)

    euc_hits = 0
    man_hits = 0
    euc_w1: list[float] = []
    dot_w1: list[float] = []
    for idx in range(64):
        noise = _unit_vec(rng, key_dim)
        q = k_mat[idx] + 0.25 * noise
        q = (q / float(np.linalg.norm(q))).astype(np.float32)

        _, w_euc, ev_euc, _ = uhn_retrieve(q, k_mat, v_mat, None, kernel=UHN_KERNEL_EUCLIDEAN, beta=12.0)
        _, w_man, ev_man, _ = uhn_retrieve(q, k_mat, v_mat, None, kernel=UHN_KERNEL_MANHATTAN, beta=3.0)
        _, w_dot, _, _ = uhn_retrieve(q, k_mat, v_mat, None, kernel=UHN_KERNEL_DOT, beta=12.0)

        if int(np.argmax(w_euc)) == idx and float(np.dot(ev_euc, v_mat[idx])) > 0.98:
            euc_hits += 1
        if int(np.argmax(w_man)) == idx and float(np.dot(ev_man, v_mat[idx])) > 0.98:
            man_hits += 1
        euc_w1.append(float(w_euc[idx]))
        dot_w1.append(float(w_dot[idx]))

    assert euc_hits >= 63  # >= 98.4% at 2x key_dim capacity!
    assert man_hits >= 63
    # UHN Euclidean achieves strictly higher peak attention concentration than dot-product at equal beta
    assert float(np.mean(euc_w1)) > float(np.mean(dot_w1))


def test_pr11_c11_simd_exact_parity_and_fail_closed_nan_inf() -> None:
    """Verify atol <= 1e-5 parity between C11 SIMD and pure-NumPy across 200 random & adversarial NaN/Inf inputs."""
    assert is_native_simd_available() is True
    assert native_simd_backend() in {"avx2_fma", "avx2", "neon", "scalar"}

    rng = np.random.default_rng(20261104)
    val_dim, key_dim = 64, 128

    # 1. GDN-2 step & readout parity (200 iterations + NaN/Inf adversarial)
    s_simd = np.zeros((val_dim, key_dim), dtype=np.float32)
    s_np = np.zeros((val_dim, key_dim), dtype=np.float32)
    for i in range(200):
        k = _unit_vec(rng, key_dim)
        z = _unit_vec(rng, val_dim)
        a_dec = rng.uniform(0.85, 1.0, size=val_dim).astype(np.float32) if (i % 3 == 0) else None
        b_er = rng.uniform(0.5, 1.0, size=key_dim).astype(np.float32) if (i % 4 == 0) else None
        w_wr = rng.uniform(0.5, 1.0, size=val_dim).astype(np.float32) if (i % 5 == 0) else None
        a_sign = -1.0 if (i % 17 == 16) else 1.0

        r_s, res_s, ok_s = gdn2_step(s_simd, k, z, alpha_decay=a_dec, b_erase=b_er, w_write=w_wr, alpha_sign=a_sign, use_simd=True)
        r_n, res_n, ok_n = gdn2_step(s_np, k, z, alpha_decay=a_dec, b_erase=b_er, w_write=w_wr, alpha_sign=a_sign, use_simd=False)
        assert ok_s is True and ok_n is True
        assert np.allclose(r_s, r_n, atol=1e-5)
        assert abs(res_s - res_n) <= 1e-4

        ro_s = gdn2_readout(s_simd, k, use_simd=True)
        ro_n = gdn2_readout(s_np, k, use_simd=False)
        assert np.allclose(ro_s, ro_n, atol=1e-5)

    assert np.allclose(s_simd, s_np, atol=1e-4)

    # Adversarial NaN / Inf / Zero key fail-closed check (exact 0.0 matrix mutation)
    snap = s_simd.copy()
    for bad_k in (
        np.zeros(key_dim, dtype=np.float32),
        np.full(key_dim, np.nan, dtype=np.float32),
        np.full(key_dim, np.inf, dtype=np.float32),
    ):
        _, _, ok_bad = gdn2_step(s_simd, bad_k, _unit_vec(rng, val_dim), use_simd=True)
        assert ok_bad is False
        assert np.array_equal(s_simd, snap)

    # 2. UHN retrieval parity across Euclidean, Manhattan, and Dot kernels
    k_mat = np.stack([_unit_vec(rng, key_dim) for _ in range(32)], axis=0).astype(np.float32)
    v_mat = np.stack([_unit_vec(rng, val_dim) for _ in range(32)], axis=0).astype(np.float32)
    f_mat = np.stack([_unit_vec(rng, 80) for _ in range(32)], axis=0).astype(np.float32)
    q = _unit_vec(rng, key_dim)
    for kern in (UHN_KERNEL_EUCLIDEAN, UHN_KERNEL_MANHATTAN, UHN_KERNEL_DOT):
        s1, w1, ev1, cg1 = uhn_retrieve(q, k_mat, v_mat, f_mat, kernel=kern, beta=8.0, use_simd=True)
        s2, w2, ev2, cg2 = uhn_retrieve(q, k_mat, v_mat, f_mat, kernel=kern, beta=8.0, use_simd=False)
        assert np.allclose(s1, s2, atol=1e-5)
        assert np.allclose(w1, w2, atol=1e-5)
        assert np.allclose(ev1, ev2, atol=1e-5)
        assert np.allclose(cg1, cg2, atol=1e-5)

    # 3. k-WTA & Bilinear grid readout parity
    raw = rng.standard_normal(key_dim).astype(np.float32)
    assert np.allclose(_sparse_pattern_separate(raw, use_simd=True), _sparse_pattern_separate(raw, use_simd=False), atol=1e-6)

    grid = HippocampalLongAxisGrid()
    p_simd = grid.encode_posterior(0.35, 0.72)
    p_np = _bilinear_readout_numpy(grid._post_fields, grid._post_phases, 0.5 * (0.35 + 1.0), 0.72)
    assert np.allclose(p_simd, p_np, atol=1e-6)


def test_pr11_simd_hotpath_under_80us_per_tick() -> None:
    """Fused 3-kernel SIMD hotpath (GDN-2 update + UHN Euclidean retrieval + k-WTA) runs strictly < 0.08 ms/tick."""
    rng = np.random.default_rng(20261105)
    mem = TEMTHippocampalMemory(key_dim=128, value_dim=64)
    for i in range(16):
        fr = mem.build_frame(g_task=_unit_vec(rng, 32), g_partner=_unit_vec(rng, 16), g_affect=_unit_vec(rng, 32))
        mem.store_episode(f"m{i}", frame=fr, value_vec=_unit_vec(rng, 64))
    k_mat, v_mat, f_mat = mem._ensure_trace_mats()
    g_q = mem.build_frame(g_task=_unit_vec(rng, 32), g_partner=_unit_vec(rng, 16), g_affect=_unit_vec(rng, 32)).combined_g
    z_q = _unit_vec(rng, 64)

    # Warmup
    for _ in range(50):
        kq = mem.encode_key_from_frame(g_q, separate=True, use_simd=True)
        gdn2_step(mem.S_kv, kq, z_q, use_simd=True)
        uhn_retrieve(kq, k_mat, v_mat, f_mat, kernel=UHN_KERNEL_EUCLIDEAN, beta=8.0, use_simd=True)

    samples_ms: list[float] = []
    for _ in range(1000):
        t0 = time.perf_counter()
        kq = mem.encode_key_from_frame(g_q, separate=True, use_simd=True)
        gdn2_step(mem.S_kv, kq, z_q, use_simd=True)
        uhn_retrieve(kq, k_mat, v_mat, f_mat, kernel=UHN_KERNEL_EUCLIDEAN, beta=8.0, use_simd=True)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = statistics.median(samples_ms)
    assert median_ms < 0.08, f"PR-11 SIMD 3-kernel hotpath median {median_ms:.4f} ms >= 0.08 ms"
