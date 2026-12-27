"""PR-12 Suite 3: Amygdala-Hippocampus Dual-Band Gating & Right Frontotemporal Pragmatic Decoupling.

Verifies primary neuroscience constraints & double dissociation:
1. Zhang et al. (2024): Waking hippocampal SWR onset & priority tagging are driven by AROUSAL,
   strictly invariant to valence sign (``+0.8`` vs ``-0.8`` at identical arousal).
2. Zheng et al. (2019): Bidirectional theta (3-7 Hz) coherence supports pattern separation,
   whereas unidirectional amygdala->hippocampus alpha (7-13 Hz) suppression widens the lure
   rejection threshold and blocks false-memory replay fail-closed (C11 SIMD exact parity).
3. Costa et al. (2022, 2025) & Inman et al. (2018): Encoding phase window (~1.67 rad) selectively
   distinguishes ``vivid_remember`` from ``familiarity_only``, recalled content comes strictly from
   hippocampal ``value_x``, and ``AmygdalaSalienceTag.is_subjective_feeling`` is hard-locked False.
4. Younes et al. (2022) / Gainotti (2019) / Carvajal (2020): Right frontotemporal social-pragmatic
   decoding (``PersonaSubspaceMemory.decode_social_pragmatic``) resolves sarcasm/irony via
   literal-vs-cortical-affective incongruence independently of BLA tagging; frontotemporal lesion
   selectively degrades irony while preserving sincere utterances intact (double dissociation).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from secdogie_citadel.cortex.evb_replay import (
    COSTA_OPTIMAL_THETA_PHASE_RAD,
    AmygdalaSalienceTag,
    EVBSWRReplayer,
    evaluate_dual_band_separation,
)
from secdogie_citadel.cortex.gauss_gate_core import is_native_simd_available
from secdogie_citadel.cortex.research_station import ResearchStation
from secdogie_citadel.cortex.temt_memory import TEMTHippocampalMemory
from secdogie_citadel.mind.persona_subspace import PersonaSubspaceMemory
from secdogie_life.daemon import LifeConfig, LifeDaemon


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def test_zhang_arousal_precedence_is_valence_invariant_and_non_subjective() -> None:
    """BLA salience tag depends strictly on arousal (not valence sign) and never claims subjective emotion."""
    tag_pos = EVBSWRReplayer.compute_amygdala_salience_tag(arousal=0.82, valence=+0.85)
    tag_neg = EVBSWRReplayer.compute_amygdala_salience_tag(arousal=0.82, valence=-0.85)
    assert tag_pos.priority_boost == pytest.approx(tag_neg.priority_boost, abs=1e-9)
    assert tag_pos.is_subjective_feeling is False
    assert tag_neg.is_subjective_feeling is False
    assert tag_pos.pre_ripple_lead_ms == pytest.approx(18.0, abs=1e-6)
    assert tag_pos.taint_local_private == 1

    # Inman (2018) / LeDoux (2017) invariant: attempting to mark BLA tag as subjective feeling fails closed
    with pytest.raises(ValueError, match="is_subjective_feeling"):
        AmygdalaSalienceTag(arousal_level=0.8, is_subjective_feeling=True)

    rng = np.random.default_rng(20261220)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=64, value_dim=64)
    replayer = EVBSWRReplayer(temt_memory=mem, arousal_trigger_threshold=0.65, evb_min_threshold=0.05)

    f0 = mem.build_frame(g_task=_unit_vec(rng, 32), g_partner=_unit_vec(rng, 16), g_affect=_unit_vec(rng, 32))
    val0 = _unit_vec(rng, 64)
    mem.store_episode("high_arousal_trace", frame=f0, value_vec=val0, salience=0.60, prediction_error=0.50)

    # Low arousal without DMN/error does NOT trigger
    b_low = replayer.maybe_replay(current_frame=f0, current_tick=1, amygdala_arousal=0.20)
    assert b_low.triggered is False

    # High arousal triggers waking SWR via amygdala_arousal_precedence regardless of + vs - valence
    b_pos = replayer.maybe_replay(current_frame=f0, current_tick=2, amygdala_tag=tag_pos)
    assert b_pos.triggered is True
    assert b_pos.trigger_reason == "amygdala_arousal_precedence"
    assert b_pos.events[0].content_source == "hippocampal_value"
    assert np.allclose(b_pos.events[0].value_vec, val0, atol=1e-5)

    # Reset replay tick & verify negative valence produces identical EVB score at same arousal
    tr = mem.get_trace("high_arousal_trace")
    assert tr is not None
    tr.replay_count = 0
    tr.last_replayed_tick = -10_000
    b_neg = replayer.maybe_replay(current_frame=f0, current_tick=2, amygdala_tag=tag_neg)
    assert b_neg.triggered is True
    assert b_neg.events[0].evb_score == pytest.approx(b_pos.events[0].evb_score, abs=1e-6)


def test_zheng_dual_band_theta_vs_alpha_blocks_false_memory_lures_and_costa_phase() -> None:
    """High theta coherence accepts separated memories; high alpha suppression rejects close lures fail-closed."""
    assert is_native_simd_available() is True

    # 1. C11 SIMD vs NumPy parity across theta/alpha/phase grid + NaN fail-closed
    for t_coh, a_sup, phase in (
        (0.90, 0.05, COSTA_OPTIMAL_THETA_PHASE_RAD),
        (0.25, 0.85, COSTA_OPTIMAL_THETA_PHASE_RAD + math.pi),
        (0.60, 0.40, 0.50),
    ):
        v_s = evaluate_dual_band_separation(0.85, 0.72, theta_coherence=t_coh, alpha_suppression=a_sup, phase_rad=phase, use_simd=True)
        v_n = evaluate_dual_band_separation(0.85, 0.72, theta_coherence=t_coh, alpha_suppression=a_sup, phase_rad=phase, use_simd=False)
        assert v_s == v_n

    v_nan = evaluate_dual_band_separation(float("nan"), 0.5, use_simd=True)
    assert v_nan.accepted is False and v_nan.lure_rejected is True

    # 2. Live lure interference in EVBSWRReplayer: similar lure trace under alpha suppression gets blocked!
    rng = np.random.default_rng(20261221)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=128, value_dim=64)
    replayer = EVBSWRReplayer(temt_memory=mem, dual_band_base_margin=0.08, evb_min_threshold=0.05)

    t_base = _unit_vec(rng, 32)
    p_base = _unit_vec(rng, 16)
    a_base = _unit_vec(rng, 32)
    f_target = mem.build_frame(g_task=t_base, g_partner=p_base, g_affect=a_base)
    # Very close lure frame (slight task perturbation -> small key margin ~0.10-0.18)
    t_lure = t_base + 0.30 * _unit_vec(rng, 32)
    t_lure = (t_lure / float(np.linalg.norm(t_lure))).astype(np.float32)
    f_lure = mem.build_frame(g_task=t_lure, g_partner=p_base, g_affect=a_base)

    mem.store_episode("true_target", frame=f_target, value_vec=_unit_vec(rng, 64), salience=0.90, prediction_error=0.80)
    mem.store_episode("similar_lure", frame=f_lure, value_vec=_unit_vec(rng, 64), salience=0.85, prediction_error=0.75)

    # Strong bidirectional theta (0.90) + low alpha suppression (0.05) + Costa 1.67 rad -> vivid_remember!
    tag_theta = EVBSWRReplayer.compute_amygdala_salience_tag(
        arousal=0.80,
        theta_coherence=0.90,
        alpha_suppression=0.05,
        theta_phase_rad=COSTA_OPTIMAL_THETA_PHASE_RAD,
    )
    b_theta = replayer.maybe_replay(current_frame=f_target, current_tick=1, amygdala_tag=tag_theta, max_events=1)
    assert b_theta.triggered is True
    assert b_theta.events[0].concept_id == "true_target"
    assert b_theta.events[0].remember_quality == "vivid_remember"
    assert b_theta.events[0].phase_remember_gain > 0.99

    # Out-of-phase (1.67 + pi) degrades to familiarity_only (Costa 2022)
    tag_antiphase = EVBSWRReplayer.compute_amygdala_salience_tag(
        arousal=0.80,
        theta_coherence=0.90,
        alpha_suppression=0.05,
        theta_phase_rad=COSTA_OPTIMAL_THETA_PHASE_RAD + math.pi,
    )
    b_fam = replayer.maybe_replay(current_frame=f_target, current_tick=20, amygdala_tag=tag_antiphase, max_events=1)
    assert b_fam.triggered is True
    assert b_fam.events[0].remember_quality == "familiarity_only"
    assert b_fam.events[0].phase_remember_gain < 0.05

    # High unidirectional alpha suppression (0.95) + weak theta (0.10) on ambiguous midpoint query -> lure BLOCKED!
    t_mid = (0.52 * t_base + 0.48 * t_lure).astype(np.float32)
    t_mid /= float(np.linalg.norm(t_mid))
    f_ambig = mem.build_frame(g_task=t_mid, g_partner=p_base, g_affect=a_base)
    tag_alpha = EVBSWRReplayer.compute_amygdala_salience_tag(
        arousal=0.85,
        theta_coherence=0.10,
        alpha_suppression=0.95,
    )
    b_alpha = replayer.maybe_replay(current_frame=f_ambig, current_tick=40, amygdala_tag=tag_alpha, max_events=2)
    assert b_alpha.false_memory_blocked_count >= 1
    assert len(b_alpha.events) == 0


def test_frontotemporal_pragmatic_sarcasm_double_dissociation_and_r5_egress(tmp_path: Path) -> None:
    """Right frontotemporal PersonaSubspace decodes sarcasm independently of BLA; lesion spares sincere."""
    dim = 32
    subspace = PersonaSubspaceMemory()

    # Semantic valence axis (e_0) and orthogonal topic vector (e_1)
    val_axis = np.zeros(dim, dtype=np.float32)
    val_axis[0] = 1.0
    topic = np.zeros(dim, dtype=np.float32)
    topic[1] = 1.0

    # Register a partner prototype with high irony/metaphor density in this domain
    subspace.observe_verified_alignment(
        topic,
        topic,
        topic,
        g_gate=1.0,
        cognitive_profile={"metaphor_density": 0.85, "directness_pref": 0.80},
    )

    # Surface praise utterance: topic + positive literal valence (+val_axis)
    u_praise = (0.60 * topic + 0.80 * val_axis).astype(np.float32)
    lit_pos = np.array([+1.0, 0.2], dtype=np.float32)
    ctx_pos = np.array([+0.95, 0.2], dtype=np.float32)  # sincere positive context
    ctx_neg = np.array([-0.95, 0.2], dtype=np.float32)  # frustrated/negative prosodic context -> SARCASM!

    # 1. Sincere utterance: positive literal + positive context -> stays positive & sincere
    res_sincere = subspace.decode_social_pragmatic(
        u_praise,
        context_coord=topic,
        literal_valence_vec=lit_pos,
        affective_context_vec=ctx_pos,
        valence_axis_vec=val_axis,
    )
    assert res_sincere.is_sarcastic_or_ironic is False
    assert res_sincere.pragmatic_mode == "sincere"
    assert res_sincere.amygdala_independent is True
    assert float(np.dot(res_sincere.calibrated_vec, val_axis)) > 0.70

    # 2. Sarcastic utterance: positive literal + negative cortical context -> inverted to negative valence!
    res_sarc = subspace.decode_social_pragmatic(
        u_praise,
        context_coord=topic,
        literal_valence_vec=lit_pos,
        affective_context_vec=ctx_neg,
        valence_axis_vec=val_axis,
    )
    assert res_sarc.is_sarcastic_or_ironic is True
    assert res_sarc.pragmatic_mode == "ironic_inverted"
    assert res_sarc.literal_vs_affect_incongruence > 0.85
    assert res_sarc.amygdala_independent is True
    assert float(np.dot(res_sarc.calibrated_vec, val_axis)) < -0.50

    # 3. Frontotemporal lesion ablation (Younes 2022 rtvFTD/sbvFTD):
    #    selectively destroys sarcasm comprehension while leaving sincere comprehension 100% intact!
    res_sarc_lesion = subspace.decode_social_pragmatic(
        u_praise,
        context_coord=topic,
        literal_valence_vec=lit_pos,
        affective_context_vec=ctx_neg,
        valence_axis_vec=val_axis,
        frontotemporal_integrity=0.0,
    )
    res_sincere_lesion = subspace.decode_social_pragmatic(
        u_praise,
        context_coord=topic,
        literal_valence_vec=lit_pos,
        affective_context_vec=ctx_pos,
        valence_axis_vec=val_axis,
        frontotemporal_integrity=0.0,
    )
    assert res_sarc_lesion.is_sarcastic_or_ironic is False
    assert float(np.dot(res_sarc_lesion.calibrated_vec, val_axis)) > 0.70  # literal misread under rtvFTD
    assert res_sincere_lesion.pragmatic_mode == "sincere"  # sincere spared!

    # 4. R5 zero-cloud-plaintext egress block on both AmygdalaSalienceTag and PragmaticDecodeResult
    station = ResearchStation(station_dir=tmp_path / "station_r5")
    tag = EVBSWRReplayer.compute_amygdala_salience_tag(arousal=0.75)
    assert station.check_egress(tag) == "DENY_EGRESS"
    assert station.check_egress(res_sarc) == "DENY_EGRESS"

    # 5. LifeDaemon end-to-end tick runs cleanly with PR-12 dual-band SWR wiring
    daemon = LifeDaemon(LifeConfig(state_dir=tmp_path / "life_pr12", enable_autonomous_discovery=False))
    rep = daemon.tick(persist=False)
    assert rep.cycle == 1
    assert daemon.last_swr_burst is not None
