"""PR-12 Suite 1: Supramodal Border-Cell Anchor Reset & Hybrid Metric/Topological Place Graph.

Verifies primary empirical bounds (Wolbers 2011; Hardcastle et al. 2015; Bush 2015; Peer 2021;
Sigismondi 2024; Peng et al. 2025):
1. Pure non-visual path integration accumulates drift over long trajectories; directional
   Border-Cell encounters snap drift down >= 75% ONLY along the encountered boundary normal
   (orthogonal boundary encounters do NOT falsely trigger).
2. Hybrid TopologicalPlaceGraph combines small-scale local metric displacement vectors with
   large-scale labeled topological routes supporting non-Euclidean wormhole shortcuts.
3. C11 SIMD ``sd_border_reset_f32`` matches NumPy reference (``atol <= 1e-5``) and fails closed
   on NaN/Inf inputs; R6 strictly blocks untrusted origins from mutating anchors or graph edges.
"""
from __future__ import annotations

import numpy as np
import pytest
from secdogie_citadel.cortex.gauss_gate_core import is_native_simd_available
from secdogie_citadel.cortex.provenance import EpistemicOrigin, EpistemicViolationError
from secdogie_citadel.cortex.temt_memory import (
    PathIntegrator,
    TEMTHippocampalMemory,
    TopologicalPlaceGraph,
    border_reset_step,
)


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def test_directional_border_cell_reset_collapses_nonvisual_path_drift() -> None:
    """Pure self-motion drifts without landmarks; aligned Border-Cell encounter snaps drift down >= 75%."""
    rng = np.random.default_rng(20261201)
    dim = 32
    pi_no_border = PathIntegrator(dim=dim, seed=101)
    pi_with_border = PathIntegrator(dim=dim, seed=101)
    pi_true = PathIntegrator(dim=dim, seed=101)

    north_normal = np.zeros(dim, dtype=np.float32)
    north_normal[0] = 1.0
    east_normal = np.zeros(dim, dtype=np.float32)
    east_normal[1] = 1.0

    # Advance 30 steps: pi_true is clean ground truth; both noisy integrators suffer self-motion noise
    for _step_idx in range(30):
        noise = (0.09 * rng.standard_normal(dim)).astype(np.float32)
        pi_true.step("north")
        pi_no_border.step("north", drift_noise_vec=noise)
        pi_with_border.step("north", drift_noise_vec=noise)

    true_coord = pi_true.state
    drift_without_reset = float(np.linalg.norm(pi_no_border.state - true_coord))
    assert drift_without_reset > 0.30, f"Expected significant non-visual drift, got {drift_without_reset:.4f}"
    assert pi_with_border.steps_since_reset == 30

    # Register verified Border-Cell landmark for the NORTH wall
    pi_with_border.register_border_anchor(
        "north_wall",
        boundary_normal=north_normal,
        anchor_coord=true_coord,
        reset_gain=0.92,
        directional_threshold=0.55,
    )

    # Orthogonal heading (traveling EAST) MUST NOT falsely trigger NORTH border reset (Hardcastle 2015)
    ev_ortho = pi_with_border.apply_border_reset(heading_vec=east_normal)
    assert ev_ortho.triggered is False
    assert ev_ortho.directional_alignment == pytest.approx(0.0, abs=1e-5)
    assert pi_with_border.border_resets_total == 0
    assert pi_with_border.steps_since_reset == 30

    # Aligned heading (traveling NORTH into NORTH wall) triggers directional reset & collapses drift!
    ev_hit = pi_with_border.apply_border_reset(heading_vec=north_normal, observed_boundary_normal=north_normal)
    assert ev_hit.triggered is True
    assert ev_hit.anchor_id == "north_wall"
    assert ev_hit.directional_alignment > 0.99
    assert ev_hit.drift_reduction_ratio >= 0.75
    assert ev_hit.post_reset_drift < 0.25 * ev_hit.pre_reset_drift
    assert pi_with_border.border_resets_total == 1
    assert pi_with_border.steps_since_reset == 0
    assert abs(float(np.linalg.norm(pi_with_border.state)) - 1.0) < 1e-5


def test_hybrid_topological_place_graph_wormhole_and_local_metric_vectors() -> None:
    """TopologicalPlaceGraph unifies local metric displacement vectors with non-Euclidean wormhole shortcuts."""
    rng = np.random.default_rng(20261202)
    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=64, value_dim=64)

    coords = {name: _unit_vec(rng, 32) for name in ("hub", "hall_a", "hall_b", "vault")}
    for name, c in coords.items():
        mem.topological_graph.register_place(name, c)

    # Long metric chain: hub -> hall_a -> hall_b -> vault (cost 3.0)
    mem.topological_graph.add_edge("hub", "hall_a", action_label="walk_east", metric_cost=1.0)
    mem.topological_graph.add_edge("hall_a", "hall_b", action_label="walk_north", metric_cost=1.0)
    mem.topological_graph.add_edge("hall_b", "vault", action_label="walk_west", metric_cost=1.0)

    r_chain = mem.plan_hybrid_route("hub", "vault")
    assert r_chain.found is True
    assert r_chain.path == ("hub", "hall_a", "hall_b", "vault")
    assert r_chain.edge_labels == ("walk_east", "walk_north", "walk_west")
    assert r_chain.uses_wormhole is False
    assert r_chain.total_cost == pytest.approx(3.0, abs=1e-4)
    # Local metric displacement vector matches exact unit vector from hub -> hall_a
    expected_disp = coords["hall_a"] - coords["hub"]
    expected_disp /= float(np.linalg.norm(expected_disp))
    assert float(np.dot(r_chain.local_displacement_vec, expected_disp)) > 0.999

    # Add non-Euclidean topological wormhole shortcut directly hub -> vault (Peer et al. 2021)
    mem.topological_graph.add_edge("hub", "vault", action_label="portal_jump", metric_cost=0.30, is_wormhole=True)
    r_worm = mem.plan_hybrid_route("hub", "vault")
    assert r_worm.found is True
    assert r_worm.path == ("hub", "vault")
    assert r_worm.edge_labels == ("portal_jump",)
    assert r_worm.uses_wormhole is True
    assert r_worm.total_cost == pytest.approx(0.30, abs=1e-4)


def test_border_reset_c11_simd_parity_fail_closed_and_r6_isolation() -> None:
    """Verify exact C11 SIMD vs NumPy parity for sd_border_reset_f32, NaN fail-closed, and R6 guards."""
    assert is_native_simd_available() is True
    rng = np.random.default_rng(20261203)
    for i in range(100):
        e = _unit_vec(rng, 32)
        a = _unit_vec(rng, 32)
        n = _unit_vec(rng, 32)
        h = n.copy() if (i % 2 == 0) else _unit_vec(rng, 32)

        o_s, t_s, da_s, pre_s, post_s, ok_s = border_reset_step(e, a, n, h, reset_gain=0.85, directional_threshold=0.50, use_simd=True)
        o_n, t_n, da_n, pre_n, post_n, ok_n = border_reset_step(e, a, n, h, reset_gain=0.85, directional_threshold=0.50, use_simd=False)
        assert ok_s is True and ok_n is True
        assert t_s == t_n
        assert np.allclose(o_s, o_n, atol=1e-5)
        assert abs(da_s - da_n) <= 1e-5
        assert abs(pre_s - pre_n) <= 1e-5
        assert abs(post_s - post_n) <= 1e-5

    # NaN / Inf fail-closed: zero mutation
    e0 = _unit_vec(rng, 32)
    a_bad = _unit_vec(rng, 32)
    a_bad[3] = np.nan
    out_bad, trig_bad, _, _, _, ok_bad = border_reset_step(e0, a_bad, _unit_vec(rng, 32), _unit_vec(rng, 32), use_simd=True)
    assert ok_bad is False and trig_bad is False
    assert np.array_equal(out_bad, e0)

    # R6 fail-closed: untrusted origins cannot plant border anchors or graph edges
    pi = PathIntegrator(dim=32)
    graph = TopologicalPlaceGraph(dim=32)
    for bad_origin in (EpistemicOrigin.USER_CLAIM, EpistemicOrigin.EXTERNAL_WEB, EpistemicOrigin.INTERNAL_SIM, EpistemicOrigin.QUARANTINED):
        with pytest.raises(EpistemicViolationError):
            pi.register_border_anchor("bad", _unit_vec(rng, 32), _unit_vec(rng, 32), origin=bad_origin)
        with pytest.raises(EpistemicViolationError):
            graph.register_place("bad_place", _unit_vec(rng, 32), origin=bad_origin)
    assert len(pi.border_anchors) == 0
    assert len(graph) == 0
