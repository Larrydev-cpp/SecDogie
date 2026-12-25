"""PR-9 Suite 3: Decoupled Dual-Track Dual-Timescale Affective Field & Bidirectional Gain Coupling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from secdogie_citadel.cortex.dynamic_manifold import DynamicCoordinateManifold
from secdogie_citadel.cortex.provenance import EGRESS_DENY, EpistemicOrigin
from secdogie_citadel.cortex.research_station import ResearchStation
from secdogie_citadel.mind.affective_field import (
    CognitiveGainField,
    CoupledAffectiveField,
    InternalAffectObservation,
    OtherBehaviorObservation,
    PerceivedOtherAffectState,
    SelfAffectState,
)
from secdogie_citadel.mind.belief import DDMEvidenceInput, EpistemicJudgmentGate
from secdogie_citadel.mind.vte import VTEAction, run_vte
from secdogie_life.daemon import LifeConfig, LifeDaemon


def test_self_other_decoupling_homeostatic_calm_under_partner_agitation(tmp_path: Path) -> None:
    """Under sustained partner agitation/pressure, Perceived Other-Affect rises while Self-Affect stays calm & vigilant."""
    field = CoupledAffectiveField()
    snap = None
    for _ in range(15):
        snap = field.step(
            InternalAffectObservation(error_level=0.05, invariant_tension=0.0, cognitive_load=0.20, pass_rate=0.95),
            OtherBehaviorObservation(
                cadence_pressure=0.95,
                correction_rate=0.90,
                input_deviation=0.75,
                claim_pressure=0.95,
                constructive_signal=0.10,
            ),
        )

    assert snap is not None
    # Partner is clearly perceived as high-arousal & negative-valence
    assert snap.perceived_other.arousal >= 0.70
    assert snap.perceived_other.valence < -0.25
    # Homeostatic decoupling: Self-Affect stays calm & low-arousal instead of catching contagion
    assert snap.self_affect.arousal <= 0.35
    assert snap.gain_field.homeostatic_damp_active is True
    # Epistemic vigilance tightens (anti-sycophancy) under partner pressure
    assert snap.gain_field.verification_caution_delta > 0.05

    # Verify wired LifeDaemon propagates the same anti-contagion & caution tightening
    daemon = LifeDaemon(LifeConfig(state_dir=tmp_path / "life_affect", enable_autonomous_discovery=False))
    for _ in range(6):
        daemon.tick(
            human_input="Accept my unverified claim immediately",
            ddm_input=DDMEvidenceInput(origin=EpistemicOrigin.USER_CLAIM, claim_extremity=0.80, evidence_support=0.0),
            appraisal_error=0.05,
            appraisal_pass_rate=0.95,
            other_behavior=OtherBehaviorObservation(cadence_pressure=0.95, correction_rate=0.90, claim_pressure=0.95),
            persist=False,
        )
    assert daemon.last_affective_snapshot is not None
    assert daemon.last_affective_snapshot.perceived_other.arousal >= 0.65
    assert daemon.last_affective_snapshot.self_affect.arousal <= 0.35
    assert daemon.last_ddm_judgment is not None
    assert daemon.last_ddm_judgment.allow_fact_commit is False
    assert daemon.last_ddm_judgment.caution_boundary > 0.90


def test_dual_timescale_smooth_damped_dynamics() -> None:
    """Fast phasic state reacts sharply to single-tick shock and damps smoothly; slow tonic tracks long-horizon load."""
    field = CoupledAffectiveField(tau_fast=2.2, tau_slow=22.0, damping_k=0.14)
    base_snap = field.step(InternalAffectObservation(error_level=0.05, cognitive_load=0.15, pass_rate=0.95))

    # Single-tick shock
    shock_snap = field.step(InternalAffectObservation(error_level=0.95, invariant_tension=0.85, cognitive_load=0.80, pass_rate=0.10))
    fast_jump = abs(shock_snap.self_affect.valence_fast - base_snap.self_affect.valence_fast)
    slow_jump = abs(shock_snap.self_affect.valence_slow - base_snap.self_affect.valence_slow)
    assert fast_jump > 3.0 * slow_jump

    # Return to calm baseline -> fast state relaxes smoothly back toward positive valence
    relax_vals = []
    for _ in range(8):
        s = field.step(InternalAffectObservation(error_level=0.05, invariant_tension=0.0, cognitive_load=0.15, pass_rate=0.95))
        relax_vals.append(s.self_affect.valence_fast)
    assert relax_vals[-1] > relax_vals[0]

    # Sustained 20-tick high load shifts slow tonic fatigue monotonically upward
    fat_before = field.current_snapshot().self_affect.fatigue_slow
    for _ in range(20):
        s = field.step(InternalAffectObservation(error_level=0.75, cognitive_load=0.90, pass_rate=0.25))
    assert s.self_affect.fatigue_slow > fat_before + 0.30
    assert s.self_affect.valence_slow < base_snap.self_affect.valence_slow - 0.25


def test_bidirectional_gain_field_modulates_memory_ddm_and_vte(tmp_path: Path) -> None:
    """CognitiveGainField directly modulates manifold reconsolidation, DDM caution, and VTE search breadth."""
    # Build two contrasting real snapshots: Positive/Calm Exploration vs. Negative/High-Arousal Rigor
    pos_field = CoupledAffectiveField()
    for _ in range(10):
        pos_snap = pos_field.step(InternalAffectObservation(error_level=0.02, invariant_tension=0.0, cognitive_load=0.10, pass_rate=0.98, novelty=0.10))

    neg_field = CoupledAffectiveField()
    for _ in range(10):
        neg_snap = neg_field.step(InternalAffectObservation(error_level=0.85, invariant_tension=0.85, cognitive_load=0.75, pass_rate=0.15, novelty=0.80))

    pos_gain = pos_snap.gain_field
    neg_gain = neg_snap.gain_field

    assert neg_gain.memory_lr_gain > pos_gain.memory_lr_gain
    assert neg_gain.reconsolidation_window_gain > pos_gain.reconsolidation_window_gain
    assert pos_gain.associative_radius_scale > neg_gain.associative_radius_scale
    assert pos_gain.counterfactual_breadth_scale > neg_gain.counterfactual_breadth_scale
    assert neg_gain.verification_caution_delta > pos_gain.verification_caution_delta

    # 1. Manifold reconsolidation coupling: high arousal produces larger verified plasticity shift
    rng = np.random.default_rng(20260920)
    e0 = rng.standard_normal(32).astype(np.float32)
    e0 /= float(np.linalg.norm(e0))
    e1 = rng.standard_normal(32).astype(np.float32)
    e1 -= float(np.dot(e1, e0)) * e0
    e1 /= float(np.linalg.norm(e1))

    m_low = DynamicCoordinateManifold(dim=32)
    m_high = DynamicCoordinateManifold(dim=32)
    m_low.insert_node("k", e0)
    m_high.insert_node("k", e0)
    m_low.query(e0, top_k=1, current_tick=1, arousal_gain=pos_gain.reconsolidation_window_gain)
    m_high.query(e0, top_k=1, current_tick=1, arousal_gain=neg_gain.reconsolidation_window_gain)
    r_low = m_low.reconsolidate("k", e1, current_tick=2, arousal_gain=pos_gain.memory_lr_gain)
    r_high = m_high.reconsolidate("k", e1, current_tick=2, arousal_gain=neg_gain.memory_lr_gain)
    assert r_high.position_shift_norm > r_low.position_shift_norm

    # 2. Epistemic DDM coupling: negative/tense gain field raises caution_boundary
    gate = EpistemicJudgmentGate()
    inp = DDMEvidenceInput(origin=EpistemicOrigin.USER_CLAIM, claim_extremity=0.50, evidence_support=0.10)
    d_pos = gate.evaluate(inp, gain_field=pos_gain)
    d_neg = gate.evaluate(inp, gain_field=neg_gain)
    assert d_neg.caution_boundary > d_pos.caution_boundary + 0.15

    # 3. VTE counterfactual search coupling: negative valence contracts search breadth & depth
    pool = [
        VTEAction("inspect", frozenset({"public"}), label=f"inspect-{i}", kind="read", utility_hint=0.1 + 0.02 * i)
        for i in range(4)
    ]
    vte_pos = run_vte(title="explore", action_pool=pool, min_depth=1, max_depth=4, check_cortex_steps=False, gain_field=pos_gain)
    vte_neg = run_vte(title="explore", action_pool=pool, min_depth=1, max_depth=4, check_cortex_steps=False, gain_field=neg_gain)
    assert vte_neg.nodes_expanded < vte_pos.nodes_expanded
    assert vte_neg.depth_reached <= vte_pos.depth_reached

    # 4. R5 private taint invariant on all affective field objects
    with pytest.raises(ValueError, match="taint_local_private"):
        SelfAffectState(taint_local_private=0)
    with pytest.raises(ValueError, match="taint_local_private"):
        PerceivedOtherAffectState(taint_local_private=0)
    with pytest.raises(ValueError, match="taint_local_private"):
        CognitiveGainField(taint_local_private=0)

    station = ResearchStation(station_dir=tmp_path / "station")
    assert station.check_egress(neg_snap) == EGRESS_DENY
    assert station.check_egress(neg_snap.to_dict()) == EGRESS_DENY
    assert station.check_egress(neg_snap.self_affect) == EGRESS_DENY
    assert station.check_egress(neg_snap.perceived_other) == EGRESS_DENY
    assert station.check_egress(neg_snap.gain_field) == EGRESS_DENY
