"""PR-9 Suite 2: Context-Conditioned Persona Subspace & Prior-Conditioned Pragmatic Input Decoding."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from secdogie_citadel.cortex.provenance import (
    EGRESS_DENY,
    EpistemicOrigin,
    EpistemicViolationError,
)
from secdogie_citadel.cortex.research_station import ResearchStation
from secdogie_citadel.mind.persona_subspace import PersonaPrototype, PersonaSubspaceMemory
from secdogie_citadel.mind.working_memory import LaneKind, WorkingMemory

DIM_16K = 16384


def _orthonormal_axes(rng: np.random.Generator, k: int, dim: int = DIM_16K) -> list[np.ndarray]:
    axes: list[np.ndarray] = []
    for _ in range(k):
        v = rng.standard_normal(dim).astype(np.float32)
        for prev in axes:
            v = v - float(np.dot(v, prev)) * prev
        v /= float(np.linalg.norm(v))
        axes.append(v)
    return axes


def _mix_unit(a: np.ndarray, w_a: float, b: np.ndarray, w_b: float) -> np.ndarray:
    v = float(w_a) * a + float(w_b) * b
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def test_context_conditioned_distinct_domain_prototypes() -> None:
    """The same partner maintains distinct high-dim prototypes & profiles across orthogonal domains."""
    rng = np.random.default_rng(20260910)
    ctx_arch, idiom_arch, ctx_vision, idiom_vision = _orthonormal_axes(rng, 4, DIM_16K)
    persona = PersonaSubspaceMemory()

    # Train Domain A (systems architecture): terse, high rigor, direct shorthand
    for _ in range(4):
        raw_a = _mix_unit(ctx_arch, 0.35, idiom_arch, 0.937)
        persona.observe_verified_alignment(
            ctx_arch,
            raw_a,
            ctx_arch,
            g_gate=1.0,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
            cognitive_profile={"directness_pref": 0.95, "rigor_pref": 0.92, "terseness_level": 0.90, "metaphor_density": 0.15},
        )

    # Train Domain B (open frontier vision): high abstraction & metaphor density, distinct offset
    for _ in range(4):
        raw_b = _mix_unit(ctx_vision, 0.40, idiom_vision, 0.916)
        persona.observe_verified_alignment(
            ctx_vision,
            raw_b,
            ctx_vision,
            g_gate=1.0,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
            cognitive_profile={"directness_pref": 0.65, "rigor_pref": 0.70, "abstraction_level": 0.95, "metaphor_density": 0.90},
        )

    assert len(persona) == 2
    delta_a, prof_a, _, sim_a, pid_a = persona.context_offset_and_profile(ctx_arch)
    delta_b, prof_b, _, sim_b, pid_b = persona.context_offset_and_profile(ctx_vision)
    assert pid_a != pid_b
    assert sim_a > 0.95 and sim_b > 0.95
    assert float(np.linalg.norm(delta_a - delta_b)) > 0.80
    assert prof_a["rigor_pref"] > prof_b["rigor_pref"] + 0.15
    assert prof_b["metaphor_density"] > prof_a["metaphor_density"] + 0.50

    # Decoding a Domain-A shorthand under Domain-B context must NOT spuriously apply Domain-A offset
    raw_a_test = _mix_unit(ctx_arch, 0.32, idiom_arch, 0.947)
    wrong_ctx_dec = persona.decode_input(raw_a_test, context_coord=ctx_vision)
    assert wrong_ctx_dec.applied_gain == 0.0
    assert float(np.dot(wrong_ctx_dec.calibrated_vec, ctx_vision)) < 0.05


def test_prior_conditioned_decoding_rescues_shorthand_without_pulling_banter() -> None:
    """Prior-conditioned decoding rescues partner shorthand into TASK_LANE_0 while keeping banter at 0.0 drift."""
    rng = np.random.default_rng(20260911)
    ctx_task, idiom_axis, banter_1, banter_2 = _orthonormal_axes(rng, 4, DIM_16K)

    wm = WorkingMemory(capacity=5)
    # Seed TASK_LANE_0 on ctx_task
    for t in range(1, 5):
        dec = wm.route_context_turn(ctx_task, content=f"arch-turn-{t}", tick=t, origin=EpistemicOrigin.LOCAL_VERIFIED)
        assert dec.target_lane_id == "TASK_LANE_0"

    # Without persona prior, terse shorthand (raw cos = 0.30 < 0.45) falls out of TASK_LANE_0
    raw_shorthand = _mix_unit(ctx_task, 0.30, idiom_axis, 0.954)
    assert float(np.dot(raw_shorthand, ctx_task)) < 0.32

    # Learn verified partner shorthand alignment in ctx_task
    for _ in range(5):
        wm.persona_subspace.observe_verified_alignment(
            ctx_task,
            raw_shorthand,
            ctx_task,
            g_gate=1.0,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
            cognitive_profile={"terseness_level": 0.92, "directness_pref": 0.90},
        )

    # Now route the partner's shorthand through WorkingMemory -> decoded BEFORE ContextLaneRouter!
    dec_rescued = wm.route_context_turn(raw_shorthand, content="terse-partner-shorthand", tick=6)
    assert wm.last_decoded_input is not None
    assert wm.last_decoded_input.applied_gain > 0.40
    calibrated_cos = float(np.dot(wm.last_decoded_input.calibrated_vec, ctx_task))
    assert calibrated_cos >= 0.80  # lifted from 0.30 -> >= 0.80!
    assert dec_rescued.target_kind is LaneKind.TASK_LANE
    assert dec_rescued.target_lane_id == "TASK_LANE_0"

    # Orthogonal unrelated banter must NOT be spuriously pulled into TASK_LANE_0 and must cause 0.0 drift
    centroid_before = wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec.copy()
    offsets_before = wm.persona_subspace.snapshot_offsets()
    for tick_b, b_vec in [(7, banter_1), (8, banter_2)]:
        b_dec = wm.route_context_turn(b_vec, content=f"banter-{tick_b}", tick=tick_b, origin=EpistemicOrigin.USER_CLAIM)
        assert wm.last_decoded_input is not None
        assert wm.last_decoded_input.applied_gain == 0.0
        assert b_dec.target_kind is LaneKind.AMBIENT_FAST_LANE
        assert b_dec.slow_track_g_gate == 0.0
        # Attempting persona update with g_gate=0.0 must be an exact no-op
        res = wm.persona_subspace.observe_verified_alignment(
            ctx_task,
            b_vec,
            b_vec,
            g_gate=b_dec.slow_track_g_gate,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
        )
        assert res is None

    assert float(np.linalg.norm(wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec - centroid_before)) == 0.0
    for pid, before_off in offsets_before.items():
        after_off = wm.persona_subspace.snapshot_offsets()[pid]
        assert float(np.linalg.norm(after_off - before_off)) == 0.0


def test_persona_subspace_private_taint_and_epistemic_barrier(tmp_path: Path) -> None:
    """PersonaPrototype & PersonaSubspaceMemory enforce R5 taint_local_private=1 and R6 LOCAL_VERIFIED barrier."""
    rng = np.random.default_rng(20260912)
    c0, u0 = _orthonormal_axes(rng, 2, 64)

    with pytest.raises(ValueError, match="taint_local_private"):
        PersonaSubspaceMemory(taint_local_private=0)
    with pytest.raises(ValueError, match="taint_local_private"):
        PersonaPrototype("p0", c0, np.zeros(64, dtype=np.float32), taint_local_private=0)

    persona = PersonaSubspaceMemory()
    with pytest.raises(EpistemicViolationError, match="USER_CLAIM"):
        persona.observe_verified_alignment(c0, u0, c0, g_gate=1.0, origin=EpistemicOrigin.USER_CLAIM)
    assert len(persona) == 0

    proto = persona.observe_verified_alignment(c0, u0, c0, g_gate=1.0, origin=EpistemicOrigin.LOCAL_VERIFIED)
    assert proto is not None
    assert proto.taint_local_private == 1

    station = ResearchStation(station_dir=tmp_path / "station")
    assert station.check_egress(persona) == EGRESS_DENY
    assert station.check_egress(persona.to_dict()) == EGRESS_DENY
    assert station.check_egress(proto) == EGRESS_DENY
    assert station.check_egress(proto.to_dict()) == EGRESS_DENY
