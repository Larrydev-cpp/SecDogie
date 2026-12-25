"""PR-10 Suite 3: Waking-State EVB (Gain x Need) SWR Replayer & LifeDaemon Integration."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from secdogie_citadel.cortex.dynamic_manifold import DynamicCoordinateManifold
from secdogie_citadel.cortex.evb_replay import EVBSWRReplayer, ReplayDirection
from secdogie_citadel.cortex.provenance import EpistemicOrigin
from secdogie_citadel.cortex.temt_memory import HippocampalKVTrace, TEMTHippocampalMemory
from secdogie_life.daemon import LifeConfig, LifeDaemon
from secdogie_life.pulse import CognitiveMode


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def test_evb_forward_planning_vs_backward_consolidation() -> None:
    """Need-dominant traces replay as FORWARD_PLANNING; Gain-dominant error traces replay as BACKWARD_CONSOLIDATION."""
    rng = np.random.default_rng(20261010)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=64, value_dim=64)
    replayer = EVBSWRReplayer(temt_memory=mem, evb_min_threshold=0.05)

    curr_task = _unit_vec(rng, 32)
    curr_partner = _unit_vec(rng, 16)
    curr_aff = _unit_vec(rng, 32)
    curr_frame = mem.build_frame(g_task=curr_task, g_partner=curr_partner, g_affect=curr_aff, tick=1)

    # Trace A (Forward Planning): identical frame + SR successor link, modest error -> Need >> Gain
    mem.store_episode(
        "plan_next_step",
        frame=curr_frame,
        value_vec=_unit_vec(rng, 64),
        summary="Predicted next execution invariant",
        salience=0.45,
        prediction_error=0.12,
        sigma=0.20,
        conflict_lesson=0.0,
    )
    replayer.observe_transition("state_now", "plan_next_step", weight=3.0)
    assert replayer.successor_need("state_now", "plan_next_step") > 0.90

    # Trace B (Backward Consolidation): partially overlapping frame (moderate Need) + extreme error/conflict -> Gain >> Need
    other_task = curr_task + 1.15 * _unit_vec(rng, 32)
    other_task = (other_task / float(np.linalg.norm(other_task))).astype(np.float32)
    back_frame = mem.build_frame(g_task=other_task, g_partner=curr_partner, g_affect=curr_aff, tick=2)
    mem.store_episode(
        "critical_error_lesson",
        frame=back_frame,
        value_vec=_unit_vec(rng, 64),
        summary="High-error contradiction lesson",
        salience=0.95,
        prediction_error=0.95,
        sigma=0.90,
        conflict_lesson=0.95,
    )

    burst = replayer.maybe_replay(
        current_frame=curr_frame,
        predicted_next_frame=curr_frame,
        current_concept="state_now",
        current_tick=5,
        is_idle_dmn=True,
        max_events=2,
    )
    assert burst.triggered is True
    by_id = {ev.concept_id: ev for ev in burst.events}
    assert "plan_next_step" in by_id
    assert "critical_error_lesson" in by_id
    assert by_id["plan_next_step"].direction is ReplayDirection.FORWARD_PLANNING
    assert by_id["plan_next_step"].need_term > by_id["plan_next_step"].gain_term
    assert by_id["critical_error_lesson"].direction is ReplayDirection.BACKWARD_CONSOLIDATION
    assert by_id["critical_error_lesson"].gain_term > by_id["critical_error_lesson"].need_term


def test_anti_rumination_refractory_brake_and_recovery() -> None:
    """Recently replayed high-EVB trace is suppressed by refractory brake so other memories surface."""
    rng = np.random.default_rng(20261011)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=64, value_dim=64)
    replayer = EVBSWRReplayer(
        temt_memory=mem,
        evb_min_threshold=0.05,
        refractory_decay=1.5,
        refractory_recovery_ticks=5.0,
    )

    f_shared = mem.build_frame(
        g_task=_unit_vec(rng, 32),
        g_partner=_unit_vec(rng, 16),
        g_affect=_unit_vec(rng, 32),
        tick=1,
    )
    mem.store_episode("dominant_mem", frame=f_shared, value_vec=_unit_vec(rng, 64), salience=0.95, prediction_error=0.90)
    mem.store_episode("secondary_mem", frame=f_shared, value_vec=_unit_vec(rng, 64), salience=0.75, prediction_error=0.65)

    # Burst 1 at tick 10: dominant_mem wins with full refractory_factor=1.0
    b1 = replayer.maybe_replay(current_frame=f_shared, current_tick=10, force_swr=True, max_events=1)
    assert b1.triggered is True
    assert b1.events[0].concept_id == "dominant_mem"
    assert b1.events[0].refractory_factor == 1.0

    # Immediate Burst 2 at tick 11: anti-rumination brake suppresses dominant_mem -> secondary_mem surfaces!
    b2 = replayer.maybe_replay(current_frame=f_shared, current_tick=11, force_swr=True, max_events=1)
    assert b2.triggered is True
    assert b2.rumination_suppressed_count >= 1
    assert b2.events[0].concept_id == "secondary_mem"

    # After 40 ticks: refractory factor recovers cleanly above 0.80
    dom_trace = mem.get_trace("dominant_mem")
    assert dom_trace is not None
    rec_factor, suppressed = replayer._refractory_factor(dom_trace, current_tick=50)
    assert suppressed is False
    assert rec_factor > 0.80


def test_anti_hallucination_r6_blocks_unverified_replay() -> None:
    """EVBSWRReplayer strictly skips any trace whose origin != LOCAL_VERIFIED (anti-hallucination guard)."""
    rng = np.random.default_rng(20261012)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=64, value_dim=64)
    replayer = EVBSWRReplayer(temt_memory=mem, evb_min_threshold=0.05)

    f0 = mem.build_frame(g_task=_unit_vec(rng, 32), g_partner=_unit_vec(rng, 16), g_affect=_unit_vec(rng, 32))
    mem.store_episode("verified_only", frame=f0, value_vec=_unit_vec(rng, 64), salience=0.60, prediction_error=0.50)

    # Fault-inject a corrupted unverified trace directly into internal list to test defense-in-depth
    mem._traces.append(
        HippocampalKVTrace(
            trace_id="kv-corrupt",
            concept_id="hallucinated_claim",
            frame_g=f0.combined_g.copy(),
            key_k=mem.encode_key_from_frame(f0.combined_g, separate=True),
            value_x=_unit_vec(rng, 64),
            summary="Unverified external hallucination",
            origin=EpistemicOrigin.EXTERNAL_WEB,
            salience=1.0,
            prediction_error=1.0,
            sigma=1.0,
            conflict_lesson=1.0,
        )
    )

    burst = replayer.maybe_replay(current_frame=f0, current_tick=1, force_swr=True, max_events=3)
    assert burst.triggered is True
    assert burst.unverified_skipped_count == 1
    assert [ev.concept_id for ev in burst.events] == ["verified_only"]
    assert all(ev.origin is EpistemicOrigin.LOCAL_VERIFIED for ev in burst.events)


def test_waking_state_swr_wired_in_life_daemon_gwt_and_reconsolidation(tmp_path: Path) -> None:
    """End-to-end: LifeDaemon idle DMN / error-jump triggers waking SWR, surfaces to GWT, and opens reconsolidation."""
    rng = np.random.default_rng(20261013)
    daemon = LifeDaemon(LifeConfig(state_dir=tmp_path / "life_swr", enable_autonomous_discovery=False))

    # Prime 1 tick so live TEM-t frame & affective grid state are populated
    daemon.tick(persist=False)
    assert daemon.last_temt_frame is not None
    assert daemon.last_affective_snapshot is not None
    assert daemon.last_affective_snapshot.grid_state is not None

    # Seed a verified episode aligned with the next path-integrated step + matching DynamicCoordinateManifold node
    val_vec = _unit_vec(rng, daemon.cortex.dim)
    next_g_task = daemon.temt_memory.path_integrator.peek_next("step")
    seed_frame = daemon.temt_memory.build_frame(
        g_task=next_g_task,
        g_partner=None,
        g_affect=daemon.last_affective_snapshot.grid_state.combined_grid_coord,
        action_id="step",
        advance_path=False,
        tick=daemon.cycle_count,
    )
    daemon.dynamic_manifold.insert_node("verified_axiom_swr", val_vec)
    daemon.temt_memory.store_episode(
        "verified_axiom_swr",
        frame=seed_frame,
        value_vec=val_vec,
        summary="Verified invariant surfaced via waking SWR",
        salience=0.92,
        prediction_error=0.85,
        sigma=0.70,
        conflict_lesson=0.60,
        origin=EpistemicOrigin.LOCAL_VERIFIED,
    )

    # Idle DMN tick with prediction-error jump triggers waking-state SWR burst automatically
    daemon.tick(appraisal_error=0.60, persist=False)
    assert daemon.mode is CognitiveMode.DMN
    assert daemon.last_swr_burst is not None
    assert daemon.last_swr_burst.triggered is True
    assert daemon.last_swr_burst.events[0].concept_id == "verified_axiom_swr"
    assert daemon.last_swr_burst.events[0].reconsolidation_opened is True

    # Reconsolidation window is now open on DynamicCoordinateManifold!
    node = daemon.dynamic_manifold.get_node("verified_axiom_swr")
    assert node is not None
    assert node.in_reconsolidation_window(daemon.cycle_count) is True

    # Verify SWR broadcast candidate entered GWT competition cleanly
    assert daemon.last_broadcast is not None
    assert daemon.last_broadcast.candidate_count >= 2
    assert daemon.last_temt_recall is not None
    assert daemon.last_temt_recall.hits[0].concept_id == "verified_axiom_swr"

    # Also verify DynamicCoordinateManifold standalone integration directly
    dm = DynamicCoordinateManifold(dim=daemon.cortex.dim)
    dm.insert_node("solo_mem", val_vec)
    solo_replayer = EVBSWRReplayer(temt_memory=daemon.temt_memory, dynamic_manifold=dm)
    daemon.temt_memory.store_episode("solo_mem", frame=seed_frame, value_vec=val_vec, salience=0.95, prediction_error=0.90)
    solo_burst = solo_replayer.maybe_replay(current_frame=seed_frame, current_tick=5, force_swr=True)
    assert any(ev.concept_id == "solo_mem" and ev.reconsolidation_opened for ev in solo_burst.events)
    assert dm.get_node("solo_mem").in_reconsolidation_window(5) is True  # type: ignore[union-attr]
