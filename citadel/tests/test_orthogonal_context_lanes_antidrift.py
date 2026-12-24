"""PR-8 Suite 2: 16,384-D Orthogonal Context Lanes, Anti-Recency Drift, Sleep Pruning & Private Taint."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from secdogie_citadel.cortex.hippocampal_anchor import HippocampalAnchorStore
from secdogie_citadel.cortex.memory_layer import ProductKeyMemoryLayer
from secdogie_citadel.cortex.provenance import EGRESS_DENY, EpistemicOrigin
from secdogie_citadel.cortex.research_station import ResearchStation
from secdogie_citadel.cortex.sleep import run_synthetic_sleep_cycle
from secdogie_citadel.mind.belief import AffectiveAppraisalState
from secdogie_citadel.mind.working_memory import (
    ContextLaneRouter,
    LaneKind,
    OtherTraitMap,
    WorkingMemory,
)
from secdogie_life.daemon import LifeConfig, LifeDaemon

DIM_16K = 16384


def _make_orthonormal_axes(rng: np.random.Generator, count: int, dim: int = DIM_16K) -> list[np.ndarray]:
    axes: list[np.ndarray] = []
    for _ in range(count):
        v = rng.standard_normal(dim).astype(np.float32)
        for prev in axes:
            v = v - float(np.dot(v, prev)) * prev
        v /= float(np.linalg.norm(v))
        axes.append(v)
    return axes


def _cluster_vec(rng: np.random.Generator, axis: np.ndarray, *, noise_scale: float = 0.20) -> np.ndarray:
    noise = rng.standard_normal(axis.size).astype(np.float32)
    noise /= max(1e-8, float(np.linalg.norm(noise)))
    v = axis + float(noise_scale) * noise
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def test_isolated_banter_zero_drift_on_task_lane(tmp_path: Path) -> None:
    """Isolated orthogonal banter routes to AMBIENT_FAST_LANE with g_gate=0.0 and exact 0.0 task/trait drift."""
    rng = np.random.default_rng(20260801)
    axes = _make_orthonormal_axes(rng, 7, DIM_16K)
    task_axis = axes[0]
    banter_axes = axes[1:6]  # 5 mutually orthogonal banter axes, all orthogonal to task_axis

    wm = WorkingMemory(capacity=5)
    # Seed 10 coherent technical task turns on TASK_LANE_0
    for t in range(1, 11):
        dec = wm.route_context_turn(
            _cluster_vec(rng, task_axis, noise_scale=0.05),
            content=f"task-step-{t}",
            tick=t,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
            trait_observation={"directness_pref": 0.80, "rigor_pref": 0.85},
        )
        assert dec.target_kind is LaneKind.TASK_LANE
        assert dec.target_lane_id == "TASK_LANE_0"
        assert dec.slow_track_g_gate == 1.0

    centroid_before = wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec.copy()
    traits_before = wm.other_trait_map.snapshot()

    # Inject 5 isolated orthogonal banter turns with extreme opposite trait observations
    for idx, b_axis in enumerate(banter_axes, start=11):
        dec = wm.route_context_turn(
            _cluster_vec(rng, b_axis, noise_scale=0.02),
            content=f"banter-turn-{idx}",
            tick=idx,
            origin=EpistemicOrigin.USER_CLAIM,
            trait_observation={"directness_pref": 0.0, "rigor_pref": 0.0, "abstraction_pref": 0.0, "autonomy_pref": 0.0},
        )
        assert dec.target_kind is LaneKind.AMBIENT_FAST_LANE
        assert dec.target_lane_id == "AMBIENT_FAST_LANE"
        assert dec.slow_track_g_gate == 0.0
        assert dec.spawned_new_task_lane is False

    centroid_after = wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec
    drift = float(np.linalg.norm(centroid_after - centroid_before))
    assert drift == 0.0
    assert wm.other_trait_map.snapshot() == traits_before

    # Foreground context assembly must contain 0% AMBIENT_FAST_LANE banter entries
    fg = wm.assemble_foreground_context()
    assert fg["active_lane_id"] == "TASK_LANE_0"
    assert fg["ambient_excluded_count"] == 5
    assert all("banter-turn" not in e["content"] for e in fg["entries"])

    # Also verify LifeDaemon enforces g_gate=0.0 slow-track lock during AMBIENT_FAST_LANE turns
    daemon = LifeDaemon(LifeConfig(state_dir=tmp_path / "daemon_state", enable_autonomous_discovery=False))
    for t in range(1, 5):
        daemon.tick(
            human_input=f"kernel-spec-{t}",
            sensory_vec_16k=_cluster_vec(rng, task_axis, noise_scale=0.04),
            persist=False,
        )
    slow_before = daemon._cortical_slow.copy()
    daemon.tick(
        human_input="random banter",
        sensory_vec_16k=_cluster_vec(rng, banter_axes[0], noise_scale=0.02),
        persist=False,
    )
    assert daemon.last_lane_decision is not None
    assert daemon.last_lane_decision.target_kind is LaneKind.AMBIENT_FAST_LANE
    assert float(np.linalg.norm(daemon._cortical_slow - slow_before)) == 0.0


def test_sustained_coherent_shift_spawns_new_task_lane() -> None:
    """4+ consecutive mutually coherent off-task turns trigger Page CUSUM and spawn TASK_LANE_1 intact."""
    rng = np.random.default_rng(20260802)
    axis_a, axis_b = _make_orthonormal_axes(rng, 2, DIM_16K)
    router = ContextLaneRouter()

    for t in range(1, 7):
        d = router.route(_cluster_vec(rng, axis_a, noise_scale=0.05), content=f"topic-A-{t}", tick=t)
        assert d.target_lane_id == "TASK_LANE_0"

    lane0_centroid = router.task_lanes["TASK_LANE_0"].centroid_vec.copy()

    spawned_decision = None
    for t in range(7, 12):
        d = router.route(_cluster_vec(rng, axis_b, noise_scale=0.05), content=f"topic-B-{t}", tick=t)
        if d.spawned_new_task_lane:
            spawned_decision = d

    assert spawned_decision is not None
    assert spawned_decision.target_kind is LaneKind.TASK_LANE
    assert spawned_decision.target_lane_id == "TASK_LANE_1"
    assert router.active_task_lane_id == "TASK_LANE_1"
    assert "TASK_LANE_1" in router.task_lanes

    # Earlier TASK_LANE_0 centroid must remain 100% unmodified
    assert float(np.linalg.norm(router.task_lanes["TASK_LANE_0"].centroid_vec - lane0_centroid)) == 0.0


def test_ambient_lane_ttl_and_sleep_pruning() -> None:
    """Synthetic Sleep prunes expired AMBIENT_FAST_LANE and stale USER_CLAIM buffers while consolidating traits."""
    rng = np.random.default_rng(20260803)
    axis_a, axis_b = _make_orthonormal_axes(rng, 2, DIM_16K)
    wm = WorkingMemory(capacity=5, ambient_ttl_ticks=12)
    store = HippocampalAnchorStore()

    wm.route_context_turn(_cluster_vec(rng, axis_a), content="durable-task-turn", tick=1)
    wm.route_context_turn(_cluster_vec(rng, axis_b), content="ephemeral-banter-1", tick=2)
    wm.route_context_turn(_cluster_vec(rng, axis_b), content="ephemeral-banter-2", tick=3)
    wm.record_unverified_claim("hash-stale", "unverified-claim-1", tick=2, ttl_ticks=10)
    store.record_user_claim_candidate("stale-anchor-claim", tick=2, ttl_ticks=10)

    # Queue verified slow-trait observations for sleep consolidation
    before_dir = wm.other_trait_map.directness_pref
    wm.other_trait_map.queue_verified_observation({"directness_pref": 0.90})
    wm.other_trait_map.queue_verified_observation({"directness_pref": 0.95})

    report = run_synthetic_sleep_cycle(
        generation=2,
        working_memory=wm,
        anchor_store=store,
        current_tick=30,
    )
    assert report.adopted is True
    assert report.ambient_entries_pruned == 2
    assert report.unverified_claims_pruned == 2
    assert report.trait_observations_consolidated == 2
    assert len(wm.lane_router.ambient_lane.entries) == 0
    assert len(wm.unverified_claim_buffer) == 0
    assert len(store.unverified_candidates) == 0
    assert len(wm.lane_router.task_lanes["TASK_LANE_0"].entries) == 1
    assert wm.other_trait_map.directness_pref > before_dir


def test_other_trait_map_private_taint_invariant(tmp_path: Path) -> None:
    """OtherTraitMap, AffectiveAppraisalState, and slow-trait memory slots enforce taint_local_private=1 (R5)."""
    traits = OtherTraitMap(directness_pref=0.82, rigor_pref=0.91)
    app_state = AffectiveAppraisalState()
    assert traits.taint_local_private == 1
    assert app_state.taint_local_private == 1

    with pytest.raises(ValueError, match="taint_local_private"):
        OtherTraitMap(taint_local_private=0)
    with pytest.raises(ValueError, match="taint_local_private"):
        AffectiveAppraisalState(taint_local_private=0)

    station = ResearchStation(station_dir=tmp_path / "station")
    assert station.check_egress(traits) == EGRESS_DENY
    assert station.check_egress(traits.to_dict()) == EGRESS_DENY
    assert station.check_egress(app_state) == EGRESS_DENY
    assert station.check_egress(app_state.to_dict()) == EGRESS_DENY

    mem = ProductKeyMemoryLayer(num_subkeys=32, key_dim=16, value_dim=16)
    slot_rec = mem.write_slow_trait_slot("partner:primary", traits.to_dict())
    assert slot_rec["taint_local_private"] == 1
    assert station.check_egress(slot_rec) == EGRESS_DENY
