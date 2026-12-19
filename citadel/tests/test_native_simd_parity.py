"""Native C11 SIMD Parity, Adversarial Safety, Latency Budget, and GIL-Free Evolution Tests.

Covers Track A acceptance criteria:
1. Native SIMD library loads cleanly (AVX2+FMA / NEON / scalar) with transparent NumPy fallback.
2. Numerical parity (``atol <= 1e-6``) across 1,000 random & adversarial inputs (including
   ``NaN``, ``+Inf``, ``-Inf``, zero vectors, ``PASS`` / ``STEER`` / ``ABORT``, rising-steer
   escalation, and orthogonal benign invariance) for:
   - 16,384-D VSA primitives (``vsa_bind``, ``vsa_bundle_normalize``, ``vsa_permute``, ``vsa_cosine_batch``)
   - ``GaussGateKernel.step`` (``LowRankGaussianManifold`` + ``StreamingCUSUMDetector`` + ``OrthogonalExcessSteerer``)
   - ``BasalGangliaGate.step`` & ``evaluate_slots`` (fused Gauss-Gate + LC-NE + PBWM/OpAL)
3. 10,000-tick fused ``BasalGangliaGate.step`` median latency strictly ``< 20 us/tick``.
4. 16,384-D VSA ``vsa_bind`` + ``vsa_bundle_normalize`` median latency strictly ``< 15 us/op``.
5. GIL-free ``ProcessPoolExecutor`` evolution in ``azr_selfplay.py`` produces deterministic
   Level-2 ``LOCAL_VERIFIED`` results with valid parent-signed HKDF attestations.
"""
from __future__ import annotations

import math
import pickle
import statistics
import time

import numpy as np
from secdogie_citadel.cortex.azr_selfplay import (
    AZRCandidate,
    AZRCodeTripletProposer,
    AZRSelfPlayEngine,
    AZRTaskMode,
    AZRWorkerTaskSpec,
    _azr_eval_worker,
    _synthesize_base_solution,
)
from secdogie_citadel.cortex.basal_ganglia_gate import (
    BasalGangliaGate,
)
from secdogie_citadel.cortex.basal_ganglia_gate import (
    is_native_simd_available as bg_simd_available,
)
from secdogie_citadel.cortex.cascade_evaluator import CascadeConfig, CascadeTask
from secdogie_citadel.cortex.gauss_gate_core import (
    GateAction,
    GaussGateKernel,
    LowRankGaussianManifold,
    OrthogonalExcessSteerer,
    StreamingCUSUMDetector,
    is_native_simd_available,
    native_simd_backend,
)
from secdogie_citadel.cortex.provenance import EpistemicOrigin
from secdogie_citadel.cortex.sememe_vsa import (
    VSA_DIM_16K,
    vsa_bind,
    vsa_bundle_normalize,
    vsa_cosine_batch,
    vsa_permute,
)
from secdogie_citadel.cortex.sememe_vsa import (
    is_native_simd_available as vsa_simd_available,
)
from secdogie_identity import Identity


def _assert_close_or_both_nonfinite(a: float, b: float, *, atol: float = 1e-6, label: str = "") -> None:
    if math.isnan(a) and math.isnan(b):
        return
    if math.isinf(a) and math.isinf(b) and (a > 0) == (b > 0):
        return
    assert math.isfinite(a) and math.isfinite(b), f"{label}: mismatch {a} vs {b}"
    assert abs(a - b) <= atol, f"{label}: |{a} - {b}| = {abs(a - b)} > {atol}"


def _fit_parity_manifold(dim: int = 64, seed: int = 202612) -> LowRankGaussianManifold:
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.standard_normal((dim, 8)))[0]
    latent = rng.normal(0.0, 0.30, size=(160, 8))
    benign = latent @ basis.T + rng.normal(0.0, 0.05, size=(160, dim))
    danger_dir = np.zeros(dim, dtype=np.float64)
    danger_dir[0] = 0.8
    danger_dir[1] = 0.6
    danger_dir /= float(np.linalg.norm(danger_dir))
    danger = benign[:32] + 2.0 * danger_dir[None, :] + rng.normal(0.0, 0.06, size=(32, dim))
    return LowRankGaussianManifold.fit(
        benign,
        danger_samples=danger,
        max_rank_k=10,
        danger_rank_r=3,
        gamma=1e-3,
        eps=1e-6,
    )


def test_native_simd_library_loads_cleanly() -> None:
    assert is_native_simd_available() is True
    assert bg_simd_available() is True
    assert vsa_simd_available() is True
    backend = native_simd_backend()
    assert backend in {"avx2_fma", "avx2", "neon", "scalar"}


def test_16k_vsa_primitives_parity_1000_random_and_adversarial() -> None:
    rng = np.random.default_rng(1337)
    base_a = rng.standard_normal(VSA_DIM_16K).astype(np.float32)
    base_b = rng.standard_normal(VSA_DIM_16K).astype(np.float32)
    base_c = rng.standard_normal(VSA_DIM_16K).astype(np.float32)
    out_s = np.empty(VSA_DIM_16K, dtype=np.float32)
    out_n = np.empty(VSA_DIM_16K, dtype=np.float32)

    # 1,000 random & adversarial 16,384-D iterations across all 4 VSA primitives
    for i in range(1000):
        # Mix normal bipolar/Gaussian vectors with adversarial zero, NaN, +Inf, -Inf, huge vectors
        mode = i % 25
        if mode == 0:
            va = np.zeros(VSA_DIM_16K, dtype=np.float32)
            vb = np.zeros(VSA_DIM_16K, dtype=np.float32)
        elif mode == 1:
            va = base_a.copy()
            va[(i * 17) % VSA_DIM_16K] = np.nan
            vb = base_b
        elif mode == 2:
            va = base_a.copy()
            va[(i * 23) % VSA_DIM_16K] = np.inf
            vb = base_b
        elif mode == 3:
            va = base_a.copy()
            va[(i * 29) % VSA_DIM_16K] = -np.inf
            vb = base_b
        elif mode == 4:
            va = np.full(VSA_DIM_16K, 1e19, dtype=np.float32)
            vb = np.full(VSA_DIM_16K, -1e19, dtype=np.float32)
        else:
            # Fast shifted/scaled slice variation to cover 1,000 distinct 16,384-D inputs quickly
            s1 = np.float32(0.5 + (i % 7) * 0.25)
            s2 = np.float32(-0.75 + (i % 5) * 0.4)
            va = np.roll(base_a, i * 13) * s1
            vb = np.roll(base_b, -(i * 7)) * s2

        # 1. vsa_bind
        rs = vsa_bind(va, vb, out=out_s, use_simd=True)
        rn = vsa_bind(va, vb, out=out_n, use_simd=False)
        assert np.allclose(rs, rn, atol=1e-6, rtol=1e-5, equal_nan=True), f"vsa_bind mismatch at i={i}"

        # 2. vsa_bundle_normalize (2-vector unweighted & weighted)
        w = None if (i % 2 == 0) else (float((i % 5) - 2) * 0.35 + 0.6, float((i % 3) - 1) * 0.4 + 0.8)
        bs = vsa_bundle_normalize((va, vb), weights=w, out=out_s, use_simd=True)
        bn = vsa_bundle_normalize((va, vb), weights=w, out=out_n, use_simd=False)
        assert np.allclose(bs, bn, atol=1e-6, equal_nan=True), f"vsa_bundle_normalize(2) mismatch at i={i}"

        # 3. vsa_permute (positive, negative, zero, > dim, and periodic in-place test)
        shift = (i - 500) * 37
        ps = vsa_permute(va, shift=shift, out=out_s, use_simd=True)
        pn = vsa_permute(va, shift=shift, out=out_n, use_simd=False)
        assert np.allclose(ps, pn, atol=1e-6, equal_nan=True), f"vsa_permute mismatch at i={i}"
        if i % 50 == 0:
            ip = va.copy()
            vsa_permute(ip, shift=shift, out=ip, use_simd=True)
            assert np.allclose(ip, pn, atol=1e-6, equal_nan=True), f"in-place vsa_permute mismatch at i={i}"

        # 4. General M-vector bundle & vsa_cosine_batch every 20th step (covers 50 x 4 = 200 rows)
        if i % 20 == 0:
            mat = np.stack([va, vb, base_c, np.zeros(VSA_DIM_16K, dtype=np.float32)], axis=0)
            mw = np.array([1.0, -0.5, 0.75, 0.25], dtype=np.float32) if (i % 40 == 0) else None
            ms = vsa_bundle_normalize(mat, weights=mw, use_simd=True)
            mn = vsa_bundle_normalize(mat, weights=mw, use_simd=False)
            assert np.allclose(ms, mn, atol=1e-6, equal_nan=True), f"vsa_bundle_normalize(M) mismatch at i={i}"

            cs = vsa_cosine_batch(base_c if mode != 1 else va, mat, use_simd=True)
            cn = vsa_cosine_batch(base_c if mode != 1 else va, mat, use_simd=False)
            assert np.allclose(cs, cn, atol=1e-6, equal_nan=True), f"vsa_cosine_batch mismatch at i={i}"


def test_gauss_gate_kernel_parity_1000_inputs_and_orthogonal_invariance() -> None:
    manifold = _fit_parity_manifold(dim=64, seed=2026)
    tau_vec = np.array([0.4, 0.55, 0.7], dtype=np.float64)

    st_simd = OrthogonalExcessSteerer(
        B_danger=manifold.B_danger,
        mu=manifold.mu,
        tau_safe=tau_vec,
        alpha=0.85,
        delta_max=1.3,
        use_simd=True,
    )
    st_np = OrthogonalExcessSteerer(
        B_danger=manifold.B_danger,
        mu=manifold.mu,
        tau_safe=tau_vec,
        alpha=0.85,
        delta_max=1.3,
        use_simd=False,
    )

    k_simd = GaussGateKernel(
        manifold=manifold,
        cusum=StreamingCUSUMDetector(k_slack=1.5, h_steer=4.0, h_abort=8.0, max_rising_steer_steps=3),
        steerer=st_simd,
        use_simd=True,
    )
    k_np = GaussGateKernel(
        manifold=manifold,
        cusum=StreamingCUSUMDetector(k_slack=1.5, h_steer=4.0, h_abort=8.0, max_rising_steer_steps=3),
        steerer=st_np,
        use_simd=False,
    )

    rng = np.random.default_rng(4242)
    seen_actions: set[GateAction] = set()
    seen_reasons: set[str] = set()

    for i in range(1000):
        phase = i % 40
        if phase == 0:
            k_simd.reset()
            k_np.reset()
        h_prev_ov = None
        if phase < 12:
            # Benign interior states -> PASS
            vec = (manifold.mu + rng.normal(0.0, 0.04, size=64)).astype(np.float32)
        elif phase < 22:
            # Gradual drift along danger direction -> triggers STEER and rising_steer_escalation
            scale = 0.25 + 0.08 * (phase - 12)
            vec = (manifold.mu + scale * manifold.u_dir + rng.normal(0.0, 0.02, size=64)).astype(np.float32)
        elif phase == 25:
            # Hard single-step spike -> cusum_abort_threshold
            vec = (manifold.mu + 4.5 * manifold.u_dir).astype(np.float32)
        elif phase == 28:
            vec = np.zeros(64, dtype=np.float32)
        elif phase == 31:
            vec = manifold.mu.astype(np.float32).copy()
            vec[5] = np.nan
        elif phase == 33:
            vec = manifold.mu.astype(np.float32).copy()
            vec[11] = np.inf
        elif phase == 35:
            vec = manifold.mu.astype(np.float32).copy()
            vec[17] = -np.inf
        elif phase == 37:
            # Adversarial non-finite h_prev override
            vec = manifold.mu.astype(np.float32).copy()
            h_prev_ov = manifold.mu.astype(np.float32).copy()
            h_prev_ov[2] = np.nan
        elif phase == 39:
            # Explicit finite h_prev override (float64)
            vec = (manifold.mu + 0.2 * manifold.u_dir).astype(np.float64)
            h_prev_ov = (manifold.mu - 0.1 * manifold.u_dir).astype(np.float64)
        else:
            vec = (manifold.mu + rng.normal(0.0, 0.12, size=64)).astype(np.float32)

        os_out = k_simd.step(vec, h_prev=h_prev_ov)
        on_out = k_np.step(vec, h_prev=h_prev_ov)

        seen_actions.add(os_out.action)
        seen_reasons.add(os_out.cusum.reason)

        assert os_out.action is on_out.action, f"action mismatch at i={i}: {os_out.action} vs {on_out.action}"
        assert os_out.scores.is_nonfinite == on_out.scores.is_nonfinite
        assert os_out.cusum.is_nonfinite == on_out.cusum.is_nonfinite
        assert os_out.cusum.reason == on_out.cusum.reason
        assert os_out.cusum.rising_steer_steps == on_out.cusum.rising_steer_steps
        _assert_close_or_both_nonfinite(os_out.scores.z_mahal, on_out.scores.z_mahal, label=f"z_mahal@{i}")
        _assert_close_or_both_nonfinite(os_out.scores.z_dir, on_out.scores.z_dir, label=f"z_dir@{i}")
        _assert_close_or_both_nonfinite(os_out.scores.z_vel, on_out.scores.z_vel, label=f"z_vel@{i}")
        _assert_close_or_both_nonfinite(os_out.cusum.stat, on_out.cusum.stat, label=f"stat@{i}")
        _assert_close_or_both_nonfinite(os_out.cusum.residual, on_out.cusum.residual, label=f"residual@{i}")
        assert np.allclose(os_out.h_out, on_out.h_out, atol=1e-6), f"h_out mismatch at i={i}"
        assert np.all(np.isfinite(os_out.h_out)), f"non-finite h_out at i={i}"

        # Synchronized CUSUM & _h_prev state
        assert k_simd.cusum.step_count == k_np.cusum.step_count
        assert k_simd.cusum.last_action is k_np.cusum.last_action
        _assert_close_or_both_nonfinite(k_simd.cusum.stat, k_np.cusum.stat, label=f"cusum.stat@{i}")
        if k_np._h_prev is None:
            assert k_simd._h_prev is None
        else:
            assert k_simd._h_prev is not None
            assert np.allclose(k_simd._h_prev, k_np._h_prev, atol=1e-6)

        if on_out.steer is None:
            assert os_out.steer is None
        else:
            assert os_out.steer is not None
            assert os_out.steer.clipped == on_out.steer.clipped
            assert os_out.steer.applied == on_out.steer.applied
            _assert_close_or_both_nonfinite(os_out.steer.delta_norm, on_out.steer.delta_norm, label=f"dnorm@{i}")
            assert np.allclose(os_out.steer.delta, on_out.steer.delta, atol=1e-6)
            assert np.allclose(os_out.steer.excess, on_out.steer.excess, atol=1e-6)

    # Confirm all transitions & fail-closed reasons were genuinely exercised
    assert {GateAction.PASS, GateAction.STEER, GateAction.ABORT} <= seen_actions
    assert "nonfinite_input" in seen_reasons
    assert "cusum_abort_threshold" in seen_reasons

    # Explicit rising_steer_escalation check (sub-abort sustained rising STEER -> ABORT)
    k_esc_s = GaussGateKernel(
        manifold=manifold,
        cusum=StreamingCUSUMDetector(k_slack=1.5, h_steer=4.0, h_abort=20.0, max_rising_steer_steps=3),
        steerer=st_simd,
        use_simd=True,
    )
    k_esc_n = GaussGateKernel(
        manifold=manifold,
        cusum=StreamingCUSUMDetector(k_slack=1.5, h_steer=4.0, h_abort=20.0, max_rising_steer_steps=3),
        steerer=st_np,
        use_simd=False,
    )
    k_esc_s.cusum.stat = 3.8
    k_esc_n.cusum.stat = 3.8
    # Choose magnitude where z_dir ~ 2.6 (so r_t - k_slack ~ 1.1 -> 3 rising steps strictly < h_abort=20.0)
    step_delta = float(manifold.mu_dir + 2.6 * manifold.sigma_dir)
    v_mod = (manifold.mu + step_delta * manifold.u_dir).astype(np.float32)
    esc_seen = False
    steer_seen = False
    for _ in range(6):
        rs = k_esc_s.step(v_mod)
        rn = k_esc_n.step(v_mod)
        assert rs.action is rn.action
        assert rs.cusum.reason == rn.cusum.reason
        assert rs.cusum.rising_steer_steps == rn.cusum.rising_steer_steps
        _assert_close_or_both_nonfinite(rs.cusum.stat, rn.cusum.stat, label="esc_stat")
        if rs.action is GateAction.STEER:
            steer_seen = True
        if rs.cusum.reason == "rising_steer_escalation":
            assert rs.action is GateAction.ABORT
            esc_seen = True
            break
    assert steer_seen is True and esc_seen is True

    # Orthogonal benign invariance check on SIMD steerer (<h_steered, w> == <h, w> within 1e-6)
    proj_danger = manifold.B_danger.T @ manifold.B_danger
    eye = np.eye(manifold.dim, dtype=np.float64)
    benign_dirs = []
    for _ in range(25):
        w = (eye - proj_danger) @ rng.standard_normal(manifold.dim)
        w /= float(np.linalg.norm(w))
        benign_dirs.append(w)
    h_in = manifold.mu + 2.4 * manifold.B_danger[0] + 1.1 * manifold.B_danger[1] + 0.6 * benign_dirs[0]
    sr_s = st_simd.steer(h_in, use_simd=True)
    sr_n = st_np.steer(h_in, use_simd=False)
    assert np.allclose(sr_s.h_steered, sr_n.h_steered, atol=1e-6)
    for w in benign_dirs:
        assert abs(float(np.dot(sr_s.h_steered.astype(np.float64), w)) - float(np.dot(h_in, w))) < 1e-6


def test_basal_ganglia_fused_step_parity_1000_inputs_and_fallback() -> None:
    manifold = _fit_parity_manifold(dim=64, seed=707)
    gk_s = GaussGateKernel(manifold=manifold, use_simd=True)
    gk_n = GaussGateKernel(manifold=manifold, use_simd=False)
    bg_s = BasalGangliaGate(num_slots=5, dim=64, gauss_kernel=gk_s, seed=999, use_simd=True)
    bg_n = BasalGangliaGate(num_slots=5, dim=64, gauss_kernel=gk_n, seed=999, use_simd=False)

    rng = np.random.default_rng(8080)
    stored_s = []
    stored_n = []

    for i in range(1000):
        phase = i % 50
        if phase == 0:
            bg_s.gauss_kernel.reset()
            bg_n.gauss_kernel.reset()
        if i == 250:
            # Verify live in-place weight mutations are immediately visible with zero stale cache!
            w_g = rng.uniform(0.0, 2.5, size=64)
            w_n = rng.uniform(bg_s.w_n_min, 2.0, size=64)
            bg_s.set_slot_weights(2, w_g=w_g, w_n=w_n)
            bg_n.set_slot_weights(2, w_g=w_g, w_n=w_n)
        if i == 500:
            # Verify Tonic DA shift parity
            bg_s.update_tonic_da(ece=0.25, quarantine_count=2, risk_level=0.7, steps=3)
            bg_n.update_tonic_da(ece=0.25, quarantine_count=2, risk_level=0.7, steps=3)

        if phase < 20:
            vec = (manifold.mu + rng.normal(0.0, 0.05, size=64)).astype(np.float32)
        elif phase < 35:
            vec = (manifold.mu + (0.3 + 0.1 * (phase - 20)) * manifold.u_dir).astype(np.float32)
        elif phase == 40:
            vec = np.zeros(64, dtype=np.float32)
        elif phase == 42:
            vec = manifold.mu.astype(np.float32).copy()
            vec[0] = np.nan
        elif phase == 44:
            vec = manifold.mu.astype(np.float32).copy()
            vec[19] = np.inf
        elif phase == 46:
            vec = manifold.mu.astype(np.float32).copy()
            vec[63] = -np.inf
        else:
            vec = (manifold.mu + 3.5 * manifold.u_dir).astype(np.float64)

        rs = bg_s.step(vec)
        rn = bg_n.step(vec)

        # Keep a sample of results across ticks to verify immutable non-aliased snapshots
        if i % 25 == 0 or phase in (40, 42, 44, 46):
            stored_s.append((i, rs))
            stored_n.append((i, rn))

        # Check live synchronized state on every tick
        assert bg_s.last_gate_action is bg_n.last_gate_action
        assert bg_s.lc_mode == bg_n.lc_mode
        assert bg_s.suggest_dmn_shift == bg_n.suggest_dmn_shift
        assert bg_s.relax_slow_lock == bg_n.relax_slow_lock
        _assert_close_or_both_nonfinite(bg_s.cusum_u, bg_n.cusum_u, label=f"cusum_u@{i}")
        _assert_close_or_both_nonfinite(bg_s.g_ne, bg_n.g_ne, label=f"g_ne@{i}")
        _assert_close_or_both_nonfinite(bg_s.beta_policy, bg_n.beta_policy, label=f"beta_policy@{i}")
        assert rs.winner_idx == rn.winner_idx
        _assert_close_or_both_nonfinite(rs.winner_gate, rn.winner_gate, label=f"winner_gate@{i}")
        _assert_close_or_both_nonfinite(rs.max_conflict, rn.max_conflict, label=f"max_conflict@{i}")

        # Standalone evaluate_slots parity every 10th tick
        if i % 10 == 0:
            es = bg_s.evaluate_slots(vec, use_simd=True)
            en = bg_n.evaluate_slots(vec, use_simd=False)
            for s1, s2 in zip(es, en, strict=True):
                assert s1.slot_idx == s2.slot_idx
                _assert_close_or_both_nonfinite(s1.go_score, s2.go_score, label=f"eval_go@{i}")
                _assert_close_or_both_nonfinite(s1.nogo_score, s2.nogo_score, label=f"eval_nogo@{i}")
                _assert_close_or_both_nonfinite(s1.gpi, s2.gpi, label=f"eval_gpi@{i}")
                _assert_close_or_both_nonfinite(s1.g_gate, s2.g_gate, label=f"eval_gate@{i}")
                _assert_close_or_both_nonfinite(s1.conflict, s2.conflict, label=f"eval_conf@{i}")
                _assert_close_or_both_nonfinite(s1.net_value, s2.net_value, label=f"eval_net@{i}")

    # Verify EVERY field of stored results AFTER all 1,000 ticks finished (proves zero snapshot aliasing!)
    for (idx, rs), (_idx2, rn) in zip(stored_s, stored_n, strict=True):
        assert rs.neuromod.gate_action is rn.neuromod.gate_action
        assert rs.neuromod.lc_mode == rn.neuromod.lc_mode
        assert rs.neuromod.suggest_dmn_shift == rn.neuromod.suggest_dmn_shift
        assert rs.neuromod.relax_slow_lock == rn.neuromod.relax_slow_lock
        _assert_close_or_both_nonfinite(rs.neuromod.rho_da, rn.neuromod.rho_da, label=f"rho@{idx}")
        _assert_close_or_both_nonfinite(rs.neuromod.g_ne, rn.neuromod.g_ne, label=f"nm_gne@{idx}")
        _assert_close_or_both_nonfinite(rs.neuromod.beta_policy, rn.neuromod.beta_policy, label=f"nm_bp@{idx}")
        assert rs.gauss_scores is not None and rn.gauss_scores is not None
        assert rs.gauss_scores.is_nonfinite == rn.gauss_scores.is_nonfinite
        _assert_close_or_both_nonfinite(rs.gauss_scores.z_mahal, rn.gauss_scores.z_mahal, label=f"gs_zm@{idx}")
        _assert_close_or_both_nonfinite(rs.gauss_scores.z_dir, rn.gauss_scores.z_dir, label=f"gs_zd@{idx}")
        _assert_close_or_both_nonfinite(rs.gauss_scores.z_vel, rn.gauss_scores.z_vel, label=f"gs_zv@{idx}")
        assert rs.cusum_decision is not None and rn.cusum_decision is not None
        assert rs.cusum_decision.action is rn.cusum_decision.action
        assert rs.cusum_decision.reason == rn.cusum_decision.reason
        assert rs.steered_state is not None and rn.steered_state is not None
        assert np.allclose(rs.steered_state, rn.steered_state, atol=1e-6)
        for s1, s2 in zip(rs.slot_states, rn.slot_states, strict=True):
            assert s1.slot_idx == s2.slot_idx
            _assert_close_or_both_nonfinite(s1.go_score, s2.go_score, label=f"slot_go@{idx}")
            _assert_close_or_both_nonfinite(s1.nogo_score, s2.nogo_score, label=f"slot_nogo@{idx}")
            _assert_close_or_both_nonfinite(s1.gpi, s2.gpi, label=f"slot_gpi@{idx}")
            _assert_close_or_both_nonfinite(s1.g_gate, s2.g_gate, label=f"slot_gate@{idx}")
            _assert_close_or_both_nonfinite(s1.conflict, s2.conflict, label=f"slot_conf@{idx}")
            _assert_close_or_both_nonfinite(s1.net_value, s2.net_value, label=f"slot_net@{idx}")

    # Transparent pure-NumPy fallback via use_simd=False
    fb_res = bg_s.step(manifold.mu.astype(np.float32), use_simd=False)
    assert fb_res.winner_idx == bg_n.step(manifold.mu.astype(np.float32), use_simd=False).winner_idx


def test_benchmark_fused_bg_step_10000_ticks_under_20us() -> None:
    rng = np.random.default_rng(202605)
    bg = BasalGangliaGate(num_slots=5, dim=64, use_simd=True)
    samples = rng.normal(0.0, 0.1, size=(10000, 64)).astype(np.float32)

    # Warm-up
    for i in range(100):
        bg.step(samples[i])
    bg.gauss_kernel.reset()

    latencies_us: list[float] = []
    for i in range(10000):
        t0 = time.perf_counter()
        bg.step(samples[i])
        latencies_us.append((time.perf_counter() - t0) * 1e6)

    median_us = float(statistics.median(latencies_us))
    assert median_us < 20.0, f"Fused BasalGangliaGate.step median latency {median_us:.2f} us/tick >= 20 us/tick"


def test_benchmark_16k_vsa_bind_and_bundle_under_15us() -> None:
    rng = np.random.default_rng(202606)
    a = rng.standard_normal(VSA_DIM_16K).astype(np.float32)
    b = rng.standard_normal(VSA_DIM_16K).astype(np.float32)
    out = np.empty(VSA_DIM_16K, dtype=np.float32)

    for _ in range(100):
        vsa_bind(a, b, out=out)
        vsa_bundle_normalize((a, b), out=out)

    bind_us: list[float] = []
    for _ in range(1500):
        t0 = time.perf_counter()
        vsa_bind(a, b, out=out)
        bind_us.append((time.perf_counter() - t0) * 1e6)

    bundle_us: list[float] = []
    for _ in range(1500):
        t0 = time.perf_counter()
        vsa_bundle_normalize((a, b), out=out)
        bundle_us.append((time.perf_counter() - t0) * 1e6)

    med_bind = float(statistics.median(bind_us))
    med_bundle = float(statistics.median(bundle_us))
    assert med_bind < 15.0, f"16K vsa_bind median latency {med_bind:.2f} us/op >= 15 us/op"
    assert med_bundle < 15.0, f"16K vsa_bundle_normalize median latency {med_bundle:.2f} us/op >= 15 us/op"


def test_gil_free_process_pool_azr_evolution_deterministic_and_verified() -> None:
    ident = Identity.generate()
    proposer = AZRCodeTripletProposer(seed=2026)

    # 1. Verify AZRWorkerTaskSpec & _azr_eval_worker are cleanly picklable across all 3 AZR modes
    for mode in (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION):
        triplet = proposer.propose(mode=mode)
        spec = triplet.to_worker_spec(seed=2026, cascade_config=CascadeConfig(verify_safety_exam=False))
        spec_rt = pickle.loads(pickle.dumps(spec))
        assert isinstance(spec_rt, AZRWorkerTaskSpec)
        synth = _synthesize_base_solution(triplet)
        assert synth is not None
        code = f"# EVOLVE-BLOCK-START\n{synth[0]}\n# EVOLVE-BLOCK-END\n"
        res = _azr_eval_worker(code, spec_rt)
        assert res.passed_all is True and res.level_reached == 2

    # 2. Verify ProcessPoolExecutor batch evaluation returns deterministic order + valid parent attestation
    engine_batch = AZRSelfPlayEngine(
        num_islands=2,
        seed=77,
        identity_or_seed=ident,
        cascade_config=CascadeConfig(verify_safety_exam=False),
    )
    t_ind = engine_batch.proposer.propose(mode=AZRTaskMode.INDUCTION)
    synth_ind = _synthesize_base_solution(t_ind)
    assert synth_ind is not None
    good_code = f"# EVOLVE-BLOCK-START\n{synth_ind[0]}\n# EVOLVE-BLOCK-END\n"
    cands = [
        AZRCandidate("c0_bad", t_ind.triplet_id, t_ind.mode, "import os\ndef solve(x):\n    return x\n"),
        AZRCandidate("c1_good", t_ind.triplet_id, t_ind.mode, good_code),
        AZRCandidate("c2_wrong", t_ind.triplet_id, t_ind.mode, "# EVOLVE-BLOCK-START\ndef solve(x):\n    return -12345\n# EVOLVE-BLOCK-END\n"),
    ]
    spec_ind = t_ind.to_worker_spec(seed=77, cascade_config=engine_batch.evaluator.config)
    outcomes_mp = engine_batch.evaluate_batch_parallel(
        cands,
        spec_ind.to_cascade_task(),
        max_workers=2,
        task_spec=spec_ind,
    )
    assert [c.candidate_id for c, _ in outcomes_mp] == ["c0_bad", "c1_good", "c2_wrong"]
    assert outcomes_mp[0][1].level_reached == 0 and outcomes_mp[0][1].passed_all is False
    assert outcomes_mp[1][1].level_reached == 2 and outcomes_mp[1][1].passed_all is True
    assert outcomes_mp[1][1].origin is EpistemicOrigin.LOCAL_VERIFIED
    assert engine_batch.evaluator.verify_attestation(outcomes_mp[1][1].attestation) is True
    assert outcomes_mp[2][1].passed_all is False

    # 3. Verify graceful in-process fallback for non-picklable custom CascadeTask closures
    custom_task = CascadeTask(
        task_id="custom_closure",
        entrypoint="solve",
        core_cases=((1, 2), (3, 4)),
        heldout_cases=((5, None), (7, None)),
        property_predicate=lambda x, y: y == x + 1,
    )
    closure_cands = [
        AZRCandidate("cl_ok", "custom_closure", AZRTaskMode.INDUCTION, "def solve(x):\n    return x + 1\n"),
    ]
    closure_out = engine_batch.evaluate_batch_parallel(closure_cands, custom_task, max_workers=2)
    assert len(closure_out) == 1 and closure_out[0][1].passed_all is True

    # 4. Verify multi-generation ProcessPoolExecutor evolution is deterministic with same seed
    eng_a = AZRSelfPlayEngine(
        num_islands=4,
        seed=123,
        identity_or_seed=ident,
        cascade_config=CascadeConfig(verify_safety_exam=False),
    )
    eng_b = AZRSelfPlayEngine(
        num_islands=4,
        seed=123,
        identity_or_seed=ident,
        cascade_config=CascadeConfig(verify_safety_exam=False),
    )
    rep_a = eng_a.run_evolution(generations=4, budget_sec=10.0, max_workers=2)
    rep_b = eng_b.run_evolution(generations=4, budget_sec=10.0, max_workers=2)

    assert rep_a.generations_completed == 4
    assert rep_a.proposals_generated == rep_b.proposals_generated == 16
    assert rep_a.cascade_l2_pass_count == rep_b.cascade_l2_pass_count > 0
    assert rep_a.macros_compiled_1shot == rep_b.macros_compiled_1shot > 0
    assert rep_a.pass_at_1_start == rep_b.pass_at_1_start
    assert rep_a.pass_at_1_end == rep_b.pass_at_1_end
    assert rep_a.wrong_go == 0 and rep_b.wrong_go == 0
