"""PR-10 Suite 2: TEM-t Factorized Key-Value Hippocampal Memory & Dual-Path PFC/EC Query."""
from __future__ import annotations

import numpy as np
import pytest
from secdogie_citadel.cortex.affective_grid import HippocampalLongAxisGrid
from secdogie_citadel.cortex.provenance import EpistemicOrigin, EpistemicViolationError
from secdogie_citadel.cortex.temt_memory import (
    PathIntegrator,
    TEMTHippocampalBridge,
    TEMTHippocampalMemory,
)


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def test_key_value_decoupling_opacity_and_r6_write_barrier() -> None:
    """Keys are sparse pattern-separated and opaque; non-LOCAL_VERIFIED writes fail-closed with 0.0 mutation."""
    rng = np.random.default_rng(20261001)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=64, value_dim=64)

    frame0 = mem.build_frame(
        g_task=_unit_vec(rng, 32),
        g_partner=_unit_vec(rng, 16),
        g_affect=_unit_vec(rng, 32),
        tick=1,
    )
    val0 = _unit_vec(rng, 64)
    trace0 = mem.store_episode(
        "verified_fact_0",
        frame=frame0,
        value_vec=val0,
        summary="Deterministic theorem witness",
        origin=EpistemicOrigin.LOCAL_VERIFIED,
    )

    # Sparse Dentate-Gyrus k-WTA pattern separation
    nnz = int(np.count_nonzero(trace0.key_k))
    assert 4 <= nnz < mem.key_dim
    assert float(np.linalg.norm(trace0.key_k)) == pytest.approx(1.0, abs=1e-5)

    # Bidirectional Hebbian association matrices populated
    assert float(np.linalg.norm(mem.W_sd)) > 0.5
    assert float(np.linalg.norm(mem.W_ds)) > 0.5
    assert np.allclose(mem.W_sd, mem.W_ds.T, atol=1e-6)
    assert np.allclose(mem.M_kv, np.outer(trace0.value_x, trace0.key_k), atol=1e-6)

    # Gershman (2025) Key Opacity: recall hit exposes Value but never raw Key vector
    res = mem.query_top_down_pfc(frame0, top_k=1)
    assert len(res.hits) == 1
    assert not hasattr(res.hits[0], "key_k")
    assert float(np.dot(res.hits[0].value_vec, val0)) > 0.99

    # R6 Fail-Closed Epistemic Isolation: untrusted origins blocked with exact 0.0 matrix mutation
    w_sd_before = mem.W_sd.copy()
    w_ds_before = mem.W_ds.copy()
    m_kv_before = mem.M_kv.copy()
    for bad_origin in (
        EpistemicOrigin.USER_CLAIM,
        EpistemicOrigin.INTERNAL_SIM,
        EpistemicOrigin.EXTERNAL_WEB,
        EpistemicOrigin.QUARANTINED,
    ):
        with pytest.raises(EpistemicViolationError):
            mem.store_episode(
                f"bad_{bad_origin.name}",
                frame=frame0,
                value_vec=_unit_vec(rng, 64),
                origin=bad_origin,
            )

    assert len(mem) == 1
    assert np.array_equal(mem.W_sd, w_sd_before)
    assert np.array_equal(mem.W_ds, w_ds_before)
    assert np.array_equal(mem.M_kv, m_kv_before)


def test_forgetting_as_retrieval_interference_and_feeling_of_knowing() -> None:
    """Colliding task Keys trigger Feeling-of-Knowing; adding affective/partner cue recovers intact Value."""
    rng = np.random.default_rng(20261002)
    grid = HippocampalLongAxisGrid()
    mem = TEMTHippocampalMemory(
        task_dim=32,
        partner_dim=16,
        affect_dim=grid.combined_dim,
        key_dim=64,
        value_dim=64,
        fok_sim_threshold=0.35,
        fok_margin_threshold=0.10,
    )

    shared_task = _unit_vec(rng, 32)
    shared_partner = _unit_vec(rng, 16)
    _, _, g_aff_calm = grid.encode_combined(valence_fast=0.75, arousal_fast=0.15, valence_slow=0.65, arousal_slow=0.20)
    _, _, g_aff_tense = grid.encode_combined(valence_fast=-0.80, arousal_fast=0.90, valence_slow=-0.60, arousal_slow=0.80)

    # Orthogonal Values for the two episodes sharing identical task coordinate
    val_a = _unit_vec(rng, 64)
    val_b = _unit_vec(rng, 64)
    val_b -= float(np.dot(val_b, val_a)) * val_a
    val_b = (val_b / float(np.linalg.norm(val_b))).astype(np.float32)

    frame_a = mem.build_frame(g_task=shared_task, g_partner=shared_partner, g_affect=g_aff_calm, tick=1)
    frame_b = mem.build_frame(g_task=shared_task, g_partner=shared_partner, g_affect=g_aff_tense, tick=2)
    mem.store_episode("ep_calm", frame=frame_a, value_vec=val_a, summary="Calm exploration witness")
    mem.store_episode("ep_tense", frame=frame_b, value_vec=val_b, summary="High-stakes invariant guard")

    # 1. Ambiguous query with ONLY shared_task + shared_partner (zero affective cue) -> Key collision / FOK!
    ambig_frame = mem.build_frame(g_task=shared_task, g_partner=shared_partner, g_affect=None, tick=3)
    ambig_res = mem.query_top_down_pfc(ambig_frame, top_k=2)
    assert ambig_res.max_key_similarity >= 0.35
    assert ambig_res.feeling_of_knowing is True
    assert ambig_res.forgetting_cause == "retrieval_interference"
    assert ambig_res.top1_top2_margin < mem.fok_margin_threshold

    # 2. Disambiguating with affective grid coordinate resolves interference — traces were NEVER erased!
    res_a = mem.query_top_down_pfc(frame_a, top_k=2)
    assert res_a.feeling_of_knowing is False
    assert res_a.forgetting_cause == "none"
    assert res_a.hits[0].concept_id == "ep_calm"
    assert float(np.dot(res_a.evoked_value, val_a)) > 0.90

    res_b = mem.query_top_down_pfc(frame_b, top_k=2)
    assert res_b.feeling_of_knowing is False
    assert res_b.forgetting_cause == "none"
    assert res_b.hits[0].concept_id == "ep_tense"
    assert float(np.dot(res_b.evoked_value, val_b)) > 0.90


def test_dual_path_pfc_top_down_and_ec_bottom_up_pattern_completion() -> None:
    """Verify PFC top-down recall (g -> x), EC bottom-up completion (x -> g via W_sd), and fused dual-path."""
    rng = np.random.default_rng(20261003)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=64, value_dim=64, attention_beta=10.0)

    episodes = []
    for i in range(4):
        f = mem.build_frame(
            g_task=_unit_vec(rng, 32),
            g_partner=_unit_vec(rng, 16),
            g_affect=_unit_vec(rng, 32),
            tick=i,
        )
        x = _unit_vec(rng, 64)
        mem.store_episode(f"concept_{i}", frame=f, value_vec=x, summary=f"Verified episode {i}")
        episodes.append((f, x))

    target_f, target_x = episodes[2]

    # Top-down PFC: structural reference frame evokes cortical Value
    pfc_res = mem.query_top_down_pfc(target_f, top_k=2)
    assert pfc_res.query_path == "pfc_top_down"
    assert pfc_res.hits[0].concept_id == "concept_2"
    assert float(np.dot(pfc_res.evoked_value, target_x)) > 0.95

    # Bottom-up EC: noisy sensory cue completes the structural reference frame via Hebbian W_sd
    noise = _unit_vec(rng, 64)
    noisy_x = target_x + 0.35 * noise
    noisy_x = (noisy_x / float(np.linalg.norm(noisy_x))).astype(np.float32)
    ec_res = mem.query_bottom_up_ec(noisy_x, top_k=2)
    assert ec_res.query_path == "ec_bottom_up"
    assert ec_res.hits[0].concept_id == "concept_2"
    assert float(np.dot(ec_res.completed_frame, target_f.combined_g)) > 0.90

    # Fused Dual-Path: combines weak/ambiguous PFC cue with crisp EC sensory cue
    weak_f = mem.build_frame(g_task=0.5 * episodes[0][0].g_task + 0.5 * target_f.g_task, g_partner=None, g_affect=None)
    dual_res = mem.query_dual_path(pfc_frame_g=weak_f, ec_sensory_x=noisy_x, pfc_weight=0.45, top_k=2)
    assert dual_res.query_path == "dual_path"
    assert dual_res.hits[0].concept_id == "concept_2"


def test_temt_path_integration_and_causal_bridge_equivalence() -> None:
    """Verify recursive orthogonal path integration and exact causal TEM-t Q/K vs V factorization."""
    pi_ab = PathIntegrator(dim=32, seed=77)
    pi_ba = PathIntegrator(dim=32, seed=77)

    wa = pi_ab.transition_matrix("act_alpha")
    assert np.allclose(wa.T @ wa, np.eye(32, dtype=np.float32), atol=1e-4)

    # Action order matters: non-commutative path integration differs from static 1D positional index
    pi_ab.step("act_alpha")
    s_ab = pi_ab.step("act_beta")
    pi_ba.step("act_beta")
    s_ba = pi_ba.step("act_alpha")
    assert float(np.dot(s_ab, s_ba)) < 0.90

    # Exact TEM-t causal attention bridge: Q, K = E W_e (frame-only), V = X W_x (content-only)
    rng = np.random.default_rng(20261004)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=64, value_dim=64)
    bridge = TEMTHippocampalBridge(mem)

    seq_len = 8
    frames_e = np.stack(
        [
            mem.build_frame(
                g_partner=_unit_vec(rng, 16),
                g_affect=_unit_vec(rng, 32),
                action_id=f"move_{t % 3}",
                advance_path=True,
                tick=t,
            ).combined_g
            for t in range(seq_len)
        ],
        axis=0,
    )
    contents_x1 = np.stack([_unit_vec(rng, 64) for _ in range(seq_len)], axis=0)
    contents_x2 = np.stack([_unit_vec(rng, 64) for _ in range(seq_len)], axis=0)

    out1 = bridge.causal_temt_attention(frames_e, contents_x1, causal_mask=True, strict_history=False)
    out2 = bridge.causal_temt_attention(frames_e, contents_x2, causal_mask=True, strict_history=False)
    out_strict = bridge.causal_temt_attention(frames_e, contents_x1, causal_mask=True, strict_history=True)

    # 1. Strict causal unmasking: zero leakage from future positions tau > t (and tau >= t when strict_history=True)
    for t in range(seq_len):
        assert float(np.max(np.abs(out1.attention_weights[t, t + 1 :]))) == 0.0 if t + 1 < seq_len else True
        assert float(np.sum(out1.attention_weights[t, : t + 1])) == pytest.approx(1.0, abs=1e-5)
        assert float(np.max(np.abs(out_strict.attention_weights[t, t:]))) == 0.0
        if t > 0:
            assert float(np.sum(out_strict.attention_weights[t, :t])) == pytest.approx(1.0, abs=1e-5)

    # 2. Strict Key/Value factorization: changing X leaves Q/K and attention_weights bit-for-bit identical!
    assert np.array_equal(out1.qk_frames, out2.qk_frames)
    assert np.array_equal(out1.attention_weights, out2.attention_weights)
    assert not np.allclose(out1.attended_values, out2.attended_values)
