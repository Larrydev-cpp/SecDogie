"""End-to-end verification tests for LifeDaemon P0 (anchor confidence & write barrier), P1 (calibrator), and P2 (ModeHysteresisController)."""
from __future__ import annotations

from pathlib import Path

import pytest
from secdogie_citadel.cortex.hippocampal_anchor import HippocampalAnchor, unpack_header_flags
from secdogie_citadel.cortex.provenance import (
    TAINT_NONE,
    TAINT_SHADOW_ROLLOUT,
    ProofKind,
    VerifierAttestation,
    canonical_claim_hash,
)
from secdogie_citadel.cortex.verifier_loop import CandidateHypothesis, VerificationResult
from secdogie_identity import Identity
from secdogie_life import (
    STATE_PULSE_MAX_BYTES,
    UNVERIFIED_ANCHOR_INITIAL_CONFIDENCE,
    VERIFIED_ANCHOR_CONFIDENCE,
    CognitiveMode,
    LifeConfig,
    LifeDaemon,
    ModeHysteresisController,
    StatePulse,
)


def test_p0_life_daemon_unverified_user_utterance_starts_low_confidence_and_elevates_on_verification(
    tmp_path: Path,
) -> None:
    daemon = LifeDaemon(
        LifeConfig(
            node_id="conf-node",
            state_dir=tmp_path / "life",
            enable_local_api=False,
        )
    )
    claim = "The production database uses SHA-256 checksums for every shard."
    rep1 = daemon.tick(human_input=claim)
    assert rep1.new_anchor_id
    anc1 = HippocampalAnchor.from_bytes(daemon.dag._anchors[rep1.new_anchor_id])
    _v1, _mod1, conf1, _cons1 = unpack_header_flags(anc1.header_flags)
    assert conf1 == UNVERIFIED_ANCHOR_INITIAL_CONFIDENCE == 4
    assert conf1 < 6

    # Second unverified repetition raises confidence incrementally, still below verified level
    rep2 = daemon.tick(human_input=claim)
    anc2 = HippocampalAnchor.from_bytes(daemon.dag._anchors[rep2.new_anchor_id])
    _v2, _mod2, conf2, _cons2 = unpack_header_flags(anc2.header_flags)
    assert conf1 < conf2 < VERIFIED_ANCHOR_CONFIDENCE

    # Forged attestation fails closed via EpistemicWriteBarrier
    foreign = Identity.generate()
    forged_att = VerifierAttestation.issue(
        claim_hash=canonical_claim_hash(claim),
        proof_kind=ProofKind.LOCAL_DETERMINISTIC,
        identity_or_seed=foreign,
        taint_flags=TAINT_NONE,
    )
    assert daemon.reinforce_anchor_confidence(claim, attestation=forged_att) is None

    # Authentic HKDF attestation elevates anchor to verified confidence (13/15)
    valid_att = VerifierAttestation.issue(
        claim_hash=canonical_claim_hash(claim),
        proof_kind=ProofKind.LOCAL_DETERMINISTIC,
        identity_or_seed=daemon.identity,
        taint_flags=TAINT_NONE,
    )
    promoted = daemon.reinforce_anchor_confidence(claim, attestation=valid_att)
    assert promoted is not None
    _aid_v, anc_v = promoted
    _vv, _mod_v, conf_v, _cons_v = unpack_header_flags(anc_v.header_flags)
    assert conf_v == VERIFIED_ANCHOR_CONFIDENCE == 13

    # Shadow rollout taint cannot be written into durable hippocampal anchors
    with pytest.raises(PermissionError):
        daemon._record_anchor("ephemeral shadow branch", source_taint=TAINT_SHADOW_ROLLOUT)


def test_p1_life_daemon_live_calibration_loop_and_self_state_vector_in_pulse(
    tmp_path: Path,
) -> None:
    daemon = LifeDaemon(
        LifeConfig(
            node_id="cal-node",
            state_dir=tmp_path / "cal",
            sleep_after_idle_ticks=2,
            enable_local_api=False,
        )
    )
    # Production verifier loop shares the daemon's live MetacognitiveCalibrator
    assert daemon.reasoner.verifier.calibrator is daemon.calibrator

    for ep in range(4):
        cands = [
            CandidateHypothesis(
                hypothesis_id=f"h_{ep}_{i}",
                domain="formal",
                prior_score=5.5 if i < 3 else -1.5,
            )
            for i in range(4)
        ]

        def _eval(c: CandidateHypothesis, _ep: int = ep) -> VerificationResult:
            idx = int(c.hypothesis_id.split("_")[2])
            passed = idx == 3 and _ep < 2
            return VerificationResult(passed=passed, score=1.0 if passed else 0.0)

        daemon.reasoner.verifier.parallel_mesh_search(cands, _eval, cancel_on_first=True)
    pre_rep = daemon.calibration_report(calibrated=False)
    assert pre_rep.count == 16
    assert pre_rep.ece > 0.15

    # Synthetic sleep tick fits Platt temperature automatically and packs SelfStateVectorV1 into StatePulse
    sleep_rep = daemon.tick(force_sleep=True)
    assert sleep_rep.mode is CognitiveMode.SYNTHETIC_SLEEP
    post_rep = daemon.calibration_report(calibrated=True)
    assert post_rep.temperature != 1.0
    assert post_rep.brier_score < pre_rep.brier_score
    assert post_rep.ece < pre_rep.ece

    # Verify StatePulse wire frame carries 32B SelfStateVectorV1 within <= 256 B budget
    wire = sleep_rep.pulse.pack_wire()
    assert len(wire) <= STATE_PULSE_MAX_BYTES
    unpacked = StatePulse.unpack_wire(wire)
    assert unpacked.self_state is not None
    assert unpacked.self_state.mode is CognitiveMode.SYNTHETIC_SLEEP
    assert abs(unpacked.self_state.confidence - post_rep.mean_confidence) < 0.01


def test_p2_mode_hysteresis_controller_prevents_thrashing_and_supports_multi_tick_sleep(
    tmp_path: Path,
) -> None:
    ctrl = ModeHysteresisController(
        initial_mode=CognitiveMode.DMN,
        sleep_after_idle_ticks=3,
        task_enter_threshold=0.60,
        task_exit_threshold=0.30,
        sleep_enter_threshold=1.00,
        sleep_exit_threshold=0.35,
        sleep_decay_per_tick=0.50,
    )
    # Inside deadband (0.45) starting from DMN -> stays DMN (does NOT thrash to TASK_POSITIVE)
    assert ctrl.step(working_load=0.45) is CognitiveMode.DMN
    # Cross upper threshold (0.75 >= 0.60) -> enters TASK_POSITIVE
    assert ctrl.step(working_load=0.75) is CognitiveMode.TASK_POSITIVE
    # Drop back into deadband (0.45 > 0.30) -> holds TASK_POSITIVE (hysteresis!)
    assert ctrl.step(working_load=0.45) is CognitiveMode.TASK_POSITIVE
    assert ctrl.step(working_load=0.35) is CognitiveMode.TASK_POSITIVE
    # Drop below exit threshold (0.10 <= 0.30) -> transitions cleanly to DMN
    assert ctrl.step(working_load=0.10) is CognitiveMode.DMN

    # High consolidation debt sustains multi-tick SYNTHETIC_SLEEP before exiting to DMN
    daemon = LifeDaemon(
        LifeConfig(
            node_id="hyst-node",
            state_dir=tmp_path / "hyst",
            sleep_after_idle_ticks=2,
            enable_local_api=False,
        )
    )
    r1 = daemon.tick(consolidation_debt=1.6)
    r2 = daemon.tick()
    r3 = daemon.tick()
    assert r1.mode is CognitiveMode.SYNTHETIC_SLEEP
    assert r2.mode is CognitiveMode.SYNTHETIC_SLEEP
    assert r3.mode is CognitiveMode.SYNTHETIC_SLEEP
    assert daemon.sleep_cycles == 3
    # After pressure drains below sleep_exit_threshold, returns cleanly to DMN
    r4 = daemon.tick()
    assert r4.mode is CognitiveMode.DMN
