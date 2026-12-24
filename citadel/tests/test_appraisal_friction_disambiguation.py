"""PR-8 Suite 3: Error-Dynamics & EVC Affective Appraisal Disambiguation (TENACITY vs SWITCH) & UtteranceGate."""
from __future__ import annotations

from pathlib import Path

from secdogie_citadel.mind.belief import (
    AffectiveAppraisalEngine,
    AppraisalRegime,
)
from secdogie_citadel.mind.working_memory import OtherTraitMap
from secdogie_life.daemon import LifeConfig, LifeDaemon
from secdogie_life.utterance_gate import ProactiveUtteranceScheduler


def test_high_focus_technical_friction_enters_tenacity() -> None:
    """High technical error + strong coping control + positive EVC enters TENACITY with dense, direct policy."""
    engine = AffectiveAppraisalEngine()
    traits = OtherTraitMap(directness_pref=0.80, rigor_pref=0.85)

    state = None
    policy = None
    for _ in range(4):
        state, policy = engine.step(
            error_t=0.55,
            open_goals_norm=0.30,
            pass_rate=0.78,
            trait_map=traits,
        )

    assert state is not None and policy is not None
    assert state.regime is AppraisalRegime.TENACITY
    assert state.taint_local_private == 1
    assert state.coping_control >= 0.55
    assert state.evc_score >= 0.25
    assert policy.regime is AppraisalRegime.TENACITY
    assert policy.info_density >= 0.85
    assert policy.directness >= 0.88
    assert policy.reasoning_depth >= 0.85
    assert policy.proactive_interrupt_threshold >= 0.90
    assert policy.suppress_comfort_templates is True


def test_low_control_overload_enters_switch() -> None:
    """High unresolved latent load + low coping control enters SWITCH (fine verifiable steps, zero comfort fluff)."""
    engine = AffectiveAppraisalEngine()

    state = None
    policy = None
    for _ in range(4):
        state, policy = engine.step(
            error_t=0.85,
            open_goals_norm=0.90,
            pass_rate=0.15,
        )

    assert state is not None and policy is not None
    assert state.regime is AppraisalRegime.SWITCH
    assert state.latent_load >= 0.65
    assert state.coping_control < 0.45 or state.evc_score < 0.0
    assert policy.regime is AppraisalRegime.SWITCH
    assert policy.step_granularity >= 0.85
    assert policy.directness >= 0.75
    assert policy.suppress_comfort_templates is True

    # Dropping error and unresolved load transitions cleanly out of SWITCH into COOLDOWN
    cd_state, cd_policy = engine.step(
        error_t=0.25,
        open_goals_norm=0.20,
        pass_rate=0.78,
    )
    assert cd_state.regime is AppraisalRegime.COOLDOWN
    assert cd_state.error_slope < -0.05
    assert cd_policy.step_granularity < policy.step_granularity


def test_utterance_gate_suppresses_low_priority_in_tenacity(tmp_path: Path) -> None:
    """In TENACITY mode, non-urgent proactive interrupts below threshold are suppressed while critical alerts emit."""
    engine = AffectiveAppraisalEngine()
    _state, tenacity_policy = engine.step(error_t=0.55, open_goals_norm=0.25, pass_rate=0.82)
    assert tenacity_policy.regime is AppraisalRegime.TENACITY
    assert tenacity_policy.proactive_interrupt_threshold >= 0.90

    sched = ProactiveUtteranceScheduler(cooldown_s=0.0)
    sched.apply_policy_register(tenacity_policy)

    # Medium-priority proactive interrupt (0.75 < 0.92) must be suppressed
    dec_low, ev_low = sched.evaluate_proactive_interrupt(
        priority=0.75,
        candidate_text="Background discovery summary ready for review.",
    )
    assert dec_low.should_speak is False
    assert dec_low.should_emit is False
    assert dec_low.deferred is True
    assert "tenacity" in dec_low.reason
    assert ev_low is None

    # Critical alert (priority=0.96 >= 0.92) passes through cleanly
    dec_high, ev_high = sched.evaluate_proactive_interrupt(
        priority=0.96,
        candidate_text="Critical safety invariant violation detected in build pipeline.",
    )
    assert dec_high.should_speak is True
    assert dec_high.should_emit is True
    assert ev_high is not None

    # End-to-end LifeDaemon wiring: appraisal step updates scheduler policy automatically
    daemon = LifeDaemon(LifeConfig(state_dir=tmp_path / "life_tenacity", enable_autonomous_discovery=False, proactive_cooldown_s=0.0))
    daemon.tick(
        surprise_score=0.75,
        surprise_insight="Low-priority DMN background association.",
        appraisal_error=0.55,
        appraisal_open_goals_norm=0.25,
        appraisal_pass_rate=0.82,
        proactive_priority=0.75,
        persist=False,
    )
    assert daemon.last_appraisal_state is not None
    assert daemon.last_appraisal_state.regime is AppraisalRegime.TENACITY
    assert daemon.last_policy_register is not None
    assert daemon.scheduler.proactive_interrupt_threshold == daemon.last_policy_register.proactive_interrupt_threshold
    assert len(daemon.scheduler.event_queue) == 0
