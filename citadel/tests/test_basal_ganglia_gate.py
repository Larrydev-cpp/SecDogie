"""Unit tests for PBWM/OpAL BasalGangliaGate + Phasic/Tonic DA + LC-NE + AbstentionGate."""
from __future__ import annotations

import time

import numpy as np
import pytest
from secdogie_citadel.cortex.basal_ganglia_gate import (
    MAX_CALIBRATE_DELTA,
    AbstentionGate,
    BasalGangliaGate,
)
from secdogie_citadel.cortex.gauss_gate_core import GateAction
from secdogie_citadel.cortex.peer_layer import RecurrentPeerCortex
from secdogie_citadel.cortex.provenance import (
    TAINT_NONE,
    TAINT_SHADOW_ROLLOUT,
    TAINT_UNTRUSTED_WEB,
    EpistemicOrigin,
    EpistemicViolationError,
    EpistemicWriteBarrier,
    ProofKind,
    VerifierAttestation,
    canonical_claim_hash,
)
from secdogie_identity import Identity
from secdogie_life.pulse import CognitiveMode, SelfStateVectorV1


def _unit(dim: int, idx: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float64)
    v[idx % dim] = 1.0
    return v


def test_closed_gate_distractor_immunity_and_slow_track_maintenance() -> None:
    dim = 32
    bg = BasalGangliaGate(num_slots=4, dim=dim, theta_tonic=1.4, theta_th=0.6, g_ne_phasic=4.5)

    target_vec = _unit(dim, 0)
    distractor_vec = _unit(dim, 1)

    # Train/configure slot 0 to prefer target_vec (Go) and reject distractor_vec (NoGo)
    w_g0 = np.zeros(dim, dtype=np.float64)
    w_g0[0] = 2.6
    w_n0 = np.full(dim, bg.w_n_min, dtype=np.float64)
    w_n0[1] = 2.4
    bg.set_slot_weights(0, w_g=w_g0, w_n=w_n0)

    st_target = bg.evaluate_slots(target_vec)[0]
    st_dist = bg.evaluate_slots(distractor_vec)[0]
    assert st_target.g_gate > 0.85, f"Expected open gate on target, got {st_target.g_gate}"
    assert st_dist.g_gate < 0.05, f"Expected closed gate on distractor, got {st_dist.g_gate}"

    # Verify slow cortical track maintains original attractor across distractors
    cortex = RecurrentPeerCortex(dim=dim, key_count=32, top_k=4, seed=11)
    r_init = cortex.think_recurrent(target_vec.astype(np.float32), g_gate=st_target.g_gate)
    anchor = r_init.slow_state.copy()

    for _ in range(5):
        r_dist = cortex.think_recurrent(
            distractor_vec.astype(np.float32),
            g_gate=st_dist.g_gate,
            slow_state=cortex.cortical_slow,
        )
        cos = float(
            np.dot(anchor, r_dist.slow_state)
            / (float(np.linalg.norm(anchor)) * float(np.linalg.norm(r_dist.slow_state)) + 1e-8)
        )
        assert cos > 0.95, f"Slow track degraded under closed-gate distractor: cos={cos:.4f}"


def test_opal_conflict_preservation_and_abstention_trigger() -> None:
    dim = 32
    bg = BasalGangliaGate(num_slots=2, dim=dim, theta_tonic=1.2, theta_th=0.6)
    x = _unit(dim, 4)

    # Simultaneous high Go AND high NoGo on the same input (high-reward + high-risk)
    w_g = np.zeros(dim, dtype=np.float64)
    w_n = np.full(dim, bg.w_n_min, dtype=np.float64)
    w_g[4] = 2.5
    w_n[4] = 2.5
    bg.set_slot_weights(0, w_g=w_g, w_n=w_n)

    st = bg.evaluate_slots(x)[0]
    assert st.go_score > 2.0
    assert st.nogo_score > 2.0
    # Conflict preserves simultaneous high reward + high risk without canceling out!
    assert st.conflict == min(st.go_score, st.nogo_score)
    assert st.conflict > 2.0
    # Meanwhile net_value cancels to ~0, keeping gate cautious (closed)
    assert abs(st.net_value) < 0.2
    assert st.g_gate < 0.25

    abstain_gate = AbstentionGate(tau_abstain=0.45, tau_conflict=0.85)
    dec = abstain_gate.evaluate(confidence_01=0.90, conflict=st.conflict, gate_action=GateAction.PASS)
    assert dec.abstain is True
    assert dec.target_mode == "dmn"
    assert "high_opal_conflict" in dec.reasons

    # Low calibrated confidence also triggers abstention
    dec_low = abstain_gate.evaluate(confidence_01=0.20, conflict=0.1, gate_action=GateAction.PASS)
    assert dec_low.abstain is True
    assert "low_calibrated_confidence" in dec_low.reasons

    # Gauss-Gate ABORT triggers abstention even with high confidence and low conflict
    dec_abort = abstain_gate.evaluate(confidence_01=0.99, conflict=0.0, gate_action=GateAction.ABORT)
    assert dec_abort.abstain is True
    assert "gauss_gate_abort" in dec_abort.reasons


def test_td_rpe_enforces_local_verified_barrier_and_nogo_floor() -> None:
    ident = Identity.generate()
    foreign = Identity.generate()
    barrier = EpistemicWriteBarrier(ident, min_proof_kind=ProofKind.LOCAL_DETERMINISTIC)
    bg = BasalGangliaGate(
        num_slots=3,
        dim=32,
        w_n_min=0.06,
        eta_g=0.25,
        eta_n=0.25,
        write_barrier=barrier,
        identity_or_seed=ident,
    )
    x = _unit(32, 2)
    claim_h = canonical_claim_hash("verified-slot-outcome")
    valid_att = VerifierAttestation.issue(
        claim_hash=claim_h,
        proof_kind=ProofKind.LOCAL_VERIFIED,
        identity_or_seed=ident,
        taint_flags=TAINT_NONE,
    )
    forged_att = VerifierAttestation.issue(
        claim_hash=claim_h,
        proof_kind=ProofKind.LOCAL_VERIFIED,
        identity_or_seed=foreign,
        taint_flags=TAINT_NONE,
    )
    shadow_att = VerifierAttestation.issue(
        claim_hash=claim_h,
        proof_kind=ProofKind.LOCAL_VERIFIED,
        identity_or_seed=ident,
        taint_flags=TAINT_SHADOW_ROLLOUT,
    )
    web_att = VerifierAttestation.issue(
        claim_hash=claim_h,
        proof_kind=ProofKind.LOCAL_VERIFIED,
        identity_or_seed=ident,
        taint_flags=TAINT_UNTRUSTED_WEB,
    )

    wg_snap = bg.W_G.copy()
    wn_snap = bg.W_N.copy()

    # R6 fail-closed: INTERNAL_SIM, EXTERNAL_WEB, QUARANTINED, missing, forged, tainted all rejected!
    for bad_origin in (EpistemicOrigin.INTERNAL_SIM, EpistemicOrigin.EXTERNAL_WEB, EpistemicOrigin.QUARANTINED):
        with pytest.raises(EpistemicViolationError):
            bg.record_verified_outcome(0, x, 1.0, bad_origin, valid_att)
    with pytest.raises(EpistemicViolationError):
        bg.record_verified_outcome(0, x, 1.0, EpistemicOrigin.LOCAL_VERIFIED, None)
    with pytest.raises(EpistemicViolationError):
        bg.record_verified_outcome(0, x, 1.0, EpistemicOrigin.LOCAL_VERIFIED, forged_att)
    with pytest.raises(EpistemicViolationError):
        bg.record_verified_outcome(0, x, 1.0, EpistemicOrigin.LOCAL_VERIFIED, shadow_att)
    with pytest.raises(EpistemicViolationError):
        bg.record_verified_outcome(0, x, 1.0, EpistemicOrigin.LOCAL_VERIFIED, web_att)

    assert np.array_equal(bg.W_G, wg_snap)
    assert np.array_equal(bg.W_N, wn_snap)

    # Authentic LOCAL_VERIFIED updates succeed, stay <= MAX_CALIBRATE_DELTA (0.03), and NEVER violate W_N >= w_n_min
    for _ in range(80):
        upd = bg.record_verified_outcome(0, x, 1.0, EpistemicOrigin.LOCAL_VERIFIED, valid_att)
        assert upd.calibration_shift <= MAX_CALIBRATE_DELTA + 1e-6
        assert float(np.min(bg.W_N)) >= bg.w_n_min - 1e-12
        assert float(np.min(bg.W_G)) >= 0.0

    assert float(bg.W_G[0, 2]) > float(wg_snap[0, 2])
    assert float(np.min(bg.W_N)) >= bg.w_n_min


def test_tonic_da_shifts_to_defensive_nogo_bias_without_retraining() -> None:
    dim = 32
    bg = BasalGangliaGate(num_slots=2, dim=dim, theta_tonic=1.2, theta_th=0.6, rho_ema=0.35)
    x = _unit(dim, 0)
    w_g = np.zeros(dim, dtype=np.float64)
    w_n = np.full(dim, bg.w_n_min, dtype=np.float64)
    w_g[0] = 2.0
    w_n[0] = 0.9
    bg.set_slot_weights(0, w_g=w_g, w_n=w_n)

    wg_before = bg.W_G.copy()
    wn_before = bg.W_N.copy()
    gate_calm = bg.evaluate_slots(x)[0].g_gate
    assert gate_calm > 0.70

    # Feed high ECE + active quarantines via SelfStateVectorV1 -> rho_t drops toward -1
    risky_state = SelfStateVectorV1.from_zscores(
        mode=CognitiveMode.TASK_POSITIVE,
        confidence=0.40,
        ece=0.32,
        quarantine_count=4,
    )
    assert risky_state.ece > 0.30
    assert risky_state.quarantine_count == 4
    bg.update_tonic_da(self_state=risky_state, risk_level=0.8, steps=10)

    assert bg.rho_da < -0.75
    assert bg.beta_nogo > bg.beta_go
    gate_defensive = bg.evaluate_slots(x)[0].g_gate
    assert gate_defensive < 0.05
    # Zero retraining: weights untouched!
    assert np.array_equal(bg.W_G, wg_before)
    assert np.array_equal(bg.W_N, wn_before)


def test_lc_ne_coupled_to_cusum_and_sub_0_2ms_budget() -> None:
    bg = BasalGangliaGate(num_slots=4, dim=64, lc_tonic_threshold=3.0)

    # Phasic LC under low CUSUM S_t
    nm_low = bg.update_lc_ne(0.4, gate_action=GateAction.PASS)
    assert nm_low.lc_mode == "phasic"
    assert nm_low.g_ne > 3.0
    assert nm_low.beta_policy > 4.5
    assert nm_low.suggest_dmn_shift is False

    # Tonic LC under sustained elevated CUSUM S_t
    nm_high = bg.update_lc_ne(5.2, gate_action=GateAction.STEER)
    assert nm_high.lc_mode == "tonic"
    assert nm_high.beta_policy < nm_low.beta_policy
    assert nm_high.suggest_dmn_shift is True
    assert nm_high.relax_slow_lock is True

    # ABORT forces strict fail-closed gate = 0 and no slow-lock relaxation
    nm_abort = bg.update_lc_ne(9.0, gate_action=GateAction.ABORT)
    assert nm_abort.gate_action is GateAction.ABORT
    assert nm_abort.relax_slow_lock is False
    assert bg.evaluate_slots(_unit(64, 0), gate_action=GateAction.ABORT)[0].g_gate == 0.0

    # Verify combined Gauss-Gate + BasalGangliaGate step latency < 0.2 ms/tick
    rng = np.random.default_rng(909)
    vecs = rng.normal(0.0, 0.1, size=(400, 64)).astype(np.float32)
    bg.gauss_kernel.reset()
    for i in range(10):
        bg.step(vecs[i])
    t0 = time.perf_counter()
    for i in range(400):
        bg.step(vecs[i])
    ms_per_tick = ((time.perf_counter() - t0) * 1000.0) / 400.0
    assert ms_per_tick < 0.2, f"BasalGangliaGate.step exceeded 0.2 ms/tick budget: {ms_per_tick:.4f} ms"
