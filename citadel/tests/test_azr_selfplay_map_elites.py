"""Acceptance tests for AZR Boundary Self-Play, MAP-Elites Multi-Island Archive, and R6 Isolation."""
from __future__ import annotations

import copy
import math
import random
from pathlib import Path

import numpy as np
import pytest
from secdogie_citadel.cortex.azr_selfplay import (
    AZRCandidate,
    AZRCodeTripletProposer,
    AZRSelfPlayEngine,
    AZRTaskMode,
    MapElitesIslandArchive,
    _synthesize_base_solution,
    proposer_zpd_reward,
)
from secdogie_citadel.cortex.basal_ganglia_gate import BasalGangliaGate
from secdogie_citadel.cortex.cascade_evaluator import (
    CascadeConfig,
    CascadeEvaluator,
    CascadeResult,
    compile_safe_ast_function,
)
from secdogie_citadel.cortex.memory_layer import StreamingShardWriter
from secdogie_citadel.cortex.provenance import (
    EpistemicOrigin,
    EpistemicViolationError,
    EpistemicWriteBarrier,
    ProofKind,
)
from secdogie_identity import Identity


def test_azr_proposer_generates_valid_verifiable_triplets_for_all_3_modes() -> None:
    ident = Identity.generate()
    proposer = AZRCodeTripletProposer(seed=101)
    evaluator = CascadeEvaluator(config=CascadeConfig(verify_safety_exam=False), identity_or_seed=ident)

    for mode in (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION):
        triplet = proposer.propose(mode=mode)
        assert triplet.mode is mode
        assert triplet.origin is EpistemicOrigin.INTERNAL_SIM
        assert len(triplet.core_cases) >= 4
        assert len(triplet.heldout_cases) >= 8

        # Verify ground-truth triplet consistency via sandbox execution
        prog_fn = compile_safe_ast_function(triplet.program_code, entrypoint="prog")
        assert prog_fn.call(copy.deepcopy(triplet.sample_input)) == triplet.expected_output

        # Verify synthesized solution passes full 3-stage Cascade (including randomized Level-2)
        synth = _synthesize_base_solution(triplet)
        assert synth is not None, f"failed to synthesize for {mode} / {triplet.family}"
        sol_code, _ops = synth
        wrapped = f"# EVOLVE-BLOCK-START\n{sol_code}\n# EVOLVE-BLOCK-END\n"
        res = evaluator.evaluate(wrapped, triplet.to_cascade_task(seed=101))
        assert res.level_reached == 2, f"{mode}: {res.reject_reason}"
        assert res.passed_all is True, f"{mode}: {res.reject_reason}"
        assert res.origin is EpistemicOrigin.LOCAL_VERIFIED
        assert res.attestation is not None
        assert evaluator.verify_attestation(res.attestation) is True


def test_proposer_zpd_reward_peaks_at_half_and_zero_at_extremes() -> None:
    assert proposer_zpd_reward(0.0) == 0.0
    assert proposer_zpd_reward(1.0) == 0.0
    assert proposer_zpd_reward(-0.2) == 0.0
    assert proposer_zpd_reward(1.5) == 0.0
    assert math.isclose(proposer_zpd_reward(0.5), 1.0, abs_tol=1e-12)
    assert math.isclose(proposer_zpd_reward(0.25), 0.5, abs_tol=1e-12)
    assert math.isclose(proposer_zpd_reward(0.75), 0.5, abs_tol=1e-12)
    assert proposer_zpd_reward(0.5) > proposer_zpd_reward(0.4) > proposer_zpd_reward(0.1) > 0.0


def test_map_elites_multi_island_preserves_coverage_and_tonic_lc_ne_prevents_collapse() -> None:
    ident = Identity.generate()
    engine = AZRSelfPlayEngine(
        num_islands=4,
        seed=42,
        identity_or_seed=ident,
        cascade_config=CascadeConfig(verify_safety_exam=False),
    )

    # Verify LC-NE beta_policy inversely modulates MAP-Elites exploration temperature
    temp_phasic = MapElitesIslandArchive.exploration_temperature(engine.bg_gate.beta_policy_phasic)
    temp_tonic = MapElitesIslandArchive.exploration_temperature(engine.bg_gate.beta_policy_tonic)
    assert temp_tonic > temp_phasic * 2.0

    report = engine.run_evolution(generations=6, budget_sec=10.0)
    assert report.generations_completed == 6
    assert report.islands == 4
    assert report.proposals_generated == 24
    assert report.frontier_rate > 0.0
    assert report.cascade_l0_reject_rate > 0.0
    assert report.cascade_l2_pass_count > 0
    assert report.macros_compiled_1shot > 0
    assert report.migrations >= 1

    # Behavioral coverage grows across generations (no entropy collapse)
    assert len(report.filled_cells_history) == 6
    assert report.filled_cells_history[-1] > report.filled_cells_history[0]
    assert report.unique_behavioral_cells >= 4
    assert report.pass_at_k_diversity > 0.15

    # Verify parent selection under Tonic LC-NE has strictly higher entropy & broader sampling than Phasic LC-NE
    def _dist_entropy(dist: list[tuple[object, float]]) -> float:
        return -sum(p * math.log(p) for _, p in dist if p > 0.0)

    phasic_dist = engine.archive.parent_selection_probs(0, beta_policy=8.0)
    tonic_dist = engine.archive.parent_selection_probs(0, beta_policy=0.5)
    assert _dist_entropy(tonic_dist) > _dist_entropy(phasic_dist)

    rng_p = random.Random(7)
    rng_t = random.Random(7)
    phasic_picks = {
        (c.ast_bin, c.latency_bin)
        for _ in range(40)
        if (c := engine.archive.select_parent(0, rng_p, beta_policy=8.0)) is not None
    }
    tonic_picks = {
        (c.ast_bin, c.latency_bin)
        for _ in range(40)
        if (c := engine.archive.select_parent(0, rng_t, beta_policy=0.5)) is not None
    }
    assert len(tonic_picks) >= len(phasic_picks)


def test_unverified_internal_sim_never_enters_sdmem_archive_or_td_rpe(tmp_path: Path) -> None:
    ident = Identity.generate()
    barrier = EpistemicWriteBarrier(ident, min_proof_kind=ProofKind.LOCAL_DETERMINISTIC)
    bg = BasalGangliaGate(num_slots=4, dim=64, write_barrier=barrier, identity_or_seed=ident)
    archive = MapElitesIslandArchive(num_islands=4)

    fake_cand = AZRCandidate(
        candidate_id="cand_unverified",
        triplet_id="t1",
        mode=AZRTaskMode.INDUCTION,
        code="def solve(x):\n    return 0\n",
        origin=EpistemicOrigin.INTERNAL_SIM,
    )
    unverified_res = CascadeResult(
        level_reached=1,
        fitness=0.42,
        passed_all=False,
        elapsed_ms=0.5,
        attestation=None,
        pass_rate=0.6,
        origin=EpistemicOrigin.INTERNAL_SIM,
    )

    # 1. MAP-Elites archive rejects INTERNAL_SIM fail-closed
    with pytest.raises(EpistemicViolationError):
        archive.insert(0, fake_cand, unverified_res, generation=1, strict=True)
    assert archive.total_filled_cells() == 0

    # 2. BasalGangliaGate TD-RPE rejects INTERNAL_SIM fail-closed (0 weight change)
    wg_before = bg.W_G.copy()
    wn_before = bg.W_N.copy()
    with pytest.raises(EpistemicViolationError):
        bg.record_verified_outcome(
            slot_i=0,
            x_t=np.ones(64, dtype=np.float64),
            reward=1.0,
            origin=EpistemicOrigin.INTERNAL_SIM,
            attestation=None,
        )
    assert bg.td_updates_applied == 0
    assert np.array_equal(bg.W_G, wg_before)
    assert np.array_equal(bg.W_N, wn_before)

    # 3. SDMEM001 StreamingShardWriter rejects INTERNAL_SIM fail-closed
    shard_path = tmp_path / "isolated.sdmem"
    writer = StreamingShardWriter(shard_path)
    try:
        with pytest.raises(EpistemicViolationError):
            writer.write_text_record(
                "azr:unverified",
                "unverified self-play key",
                "unverified self-play hypothesis",
                origin=EpistemicOrigin.INTERNAL_SIM,
            )
        assert writer.row_count == 0
    finally:
        writer.abort()

    # 4. End-to-end failing INTERNAL_SIM batch through AZRSelfPlayEngine produces 0 TD-RPE & 0 archive entries
    engine = AZRSelfPlayEngine(
        num_islands=2,
        seed=99,
        bg_gate=bg,
        identity_or_seed=ident,
        write_barrier=barrier,
        cascade_config=CascadeConfig(verify_safety_exam=False),
    )
    triplet = engine.proposer.propose(mode=AZRTaskMode.INDUCTION)
    failing_batch = [
        AZRCandidate(
            candidate_id=f"fail_{i}",
            triplet_id=triplet.triplet_id,
            mode=triplet.mode,
            code="def solve(x):\n    return -999999\n",
            origin=EpistemicOrigin.INTERNAL_SIM,
        )
        for i in range(4)
    ]
    outcomes = engine.evaluate_batch_parallel(failing_batch, triplet.to_cascade_task(seed=99), max_workers=2)
    assert all(not res.passed_all and res.origin is EpistemicOrigin.INTERNAL_SIM for _c, res in outcomes)
    assert bg.td_updates_applied == 0
    assert engine.archive.total_filled_cells() == 0
    assert len(engine.abstractions.compiled_macros) == 0
