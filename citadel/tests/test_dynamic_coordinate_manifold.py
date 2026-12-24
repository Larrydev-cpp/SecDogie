"""PR-9 Suite 1: Dynamic Coordinate Manifold — Particle Dynamics, O(DK) Metric M(t) & Reconsolidation."""
from __future__ import annotations

import numpy as np
import pytest
from secdogie_citadel.cortex.dynamic_manifold import (
    DynamicCoordinateManifold,
    DynamicLowRankMetric,
)
from secdogie_citadel.cortex.memory_layer import ProductKeyMemoryLayer
from secdogie_citadel.cortex.provenance import (
    EpistemicOrigin,
    EpistemicViolationError,
    EpistemicWriteBarrier,
    ProofKind,
    VerifierAttestation,
    canonical_claim_hash,
)
from secdogie_citadel.cortex.sleep import run_synthetic_sleep_cycle
from secdogie_identity import Identity


def _orthonormal_basis(rng: np.random.Generator, k: int, dim: int) -> list[np.ndarray]:
    vecs: list[np.ndarray] = []
    for _ in range(k):
        v = rng.standard_normal(dim).astype(np.float32)
        for prev in vecs:
            v = v - float(np.dot(v, prev)) * prev
        v /= float(np.linalg.norm(v))
        vecs.append(v)
    return vecs


def test_low_rank_metric_exact_parity_with_dense_quadratic_form() -> None:
    """O(DK) DynamicLowRankMetric inner product, distance, and batch ops match dense x^T M y within 1e-5."""
    rng = np.random.default_rng(20260901)
    dim = 64
    dirs = _orthonormal_basis(rng, 4, dim)
    metric = DynamicLowRankMetric.from_focus_directions(dirs, dim=dim, focus_gain=2.0, alpha_iso=0.75, decay=0.7)

    # Dense SPD matrix M = alpha_iso * I + U^T diag(w) U (only for test parity verification)
    m_dense = metric.alpha_iso * np.eye(dim, dtype=np.float64)
    for row, w in zip(metric.basis, metric.weights, strict=True):
        r64 = row.astype(np.float64)
        m_dense += float(w) * np.outer(r64, r64)

    q = rng.standard_normal(dim).astype(np.float32)
    q /= float(np.linalg.norm(q))
    pts = rng.standard_normal((16, dim)).astype(np.float32)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)

    batch_sims, batch_dists = metric.batch_similarity_and_distance(q, pts)
    q64 = q.astype(np.float64)
    q_n_dense = float(np.sqrt(q64 @ m_dense @ q64))

    for idx in range(pts.shape[0]):
        p = pts[idx]
        p64 = p.astype(np.float64)
        dense_ip = float(q64 @ m_dense @ p64)
        dense_p_n = float(np.sqrt(p64 @ m_dense @ p64))
        dense_sim = dense_ip / (q_n_dense * dense_p_n)
        diff64 = q64 - p64
        dense_dist = float(np.sqrt(max(0.0, float(diff64 @ m_dense @ diff64))))

        assert abs(metric.inner_product(q, p) - dense_ip) <= 1e-4
        assert abs(metric.similarity(q, p) - dense_sim) <= 1e-5
        assert abs(metric.distance(q, p) - dense_dist) <= 1e-4
        assert abs(float(batch_sims[idx]) - dense_sim) <= 1e-5
        assert abs(float(batch_dists[idx]) - dense_dist) <= 1e-4


def test_dynamic_metric_elevates_task_relevant_memory_topography() -> None:
    """Two memories equidistant in static cosine separate cleanly when M(t) focuses on active TASK_LANE."""
    rng = np.random.default_rng(20260902)
    dim = 64
    e_task, e_other, e_shared = _orthonormal_basis(rng, 3, dim)

    # Query lies symmetrically between task and other axes
    q = (e_shared + 0.5 * e_task + 0.5 * e_other).astype(np.float32)
    q /= float(np.linalg.norm(q))
    m_task = (e_shared + 0.8 * e_task).astype(np.float32)
    m_task /= float(np.linalg.norm(m_task))
    m_other = (e_shared + 0.8 * e_other).astype(np.float32)
    m_other /= float(np.linalg.norm(m_other))

    # Confirm exact static Euclidean cosine tie
    assert abs(float(np.dot(q, m_task)) - float(np.dot(q, m_other))) < 1e-6

    manifold = DynamicCoordinateManifold(dim=dim)
    manifold.insert_node("mem_task", m_task, sigma=0.20)
    manifold.insert_node("mem_other", m_other, sigma=0.20)

    # Focus metric on TASK_LANE axis -> mem_task rises topographically above mem_other
    manifold.set_focus_metric([e_task], focus_gain=2.5, alpha_iso=1.0)
    hits_task = manifold.query(q, top_k=2, current_tick=1)
    assert hits_task[0].concept_id == "mem_task"
    assert hits_task[0].metric_similarity > hits_task[1].metric_similarity + 0.05

    # Flip active focus to e_other -> mem_other rises above mem_task on the exact same manifold!
    manifold.set_focus_metric([e_other], focus_gain=2.5, alpha_iso=1.0)
    hits_other = manifold.query(q, top_k=2, current_tick=2)
    assert hits_other[0].concept_id == "mem_other"
    assert hits_other[0].metric_similarity > hits_other[1].metric_similarity + 0.05


def test_verified_attraction_and_contradiction_orthogonal_repulsion() -> None:
    """Verified co-activation pulls coordinates closer & shrinks sigma; contradiction repels & expands sigma."""
    rng = np.random.default_rng(20260903)
    dim = 64
    e0, e1, e2 = _orthonormal_basis(rng, 3, dim)
    manifold = DynamicCoordinateManifold(dim=dim)

    p_a = (0.85 * e0 + 0.52 * e1).astype(np.float32)
    p_b = (0.85 * e0 + 0.52 * e2).astype(np.float32)
    manifold.insert_node("concept_a", p_a, sigma=0.30)
    manifold.insert_node("concept_b", p_b, sigma=0.30)

    # 1. Verified co-activation attraction pulls nodes closer and shrinks uncertainty radii
    sigma_a0 = manifold.get_node("concept_a").sigma
    cos_before, cos_after = manifold.apply_verified_attraction("concept_a", "concept_b", tick=1, strength=0.25)
    assert cos_after > cos_before
    assert manifold.get_node("concept_a").sigma < sigma_a0
    assert manifold.get_node("concept_b").sigma < sigma_a0

    # 2. Contradiction / falsification repels orthogonally and expands sigma (even on collinear vector!)
    sigma_before_rep = manifold.get_node("concept_a").sigma
    pos_a_now = manifold.get_node("concept_a").position.copy()
    c_before, c_after, sigma_after_rep = manifold.apply_contradiction_repulsion(
        "concept_a",
        pos_a_now,  # collinear worst-case: must still split along deterministic orthogonal direction
        tick=2,
        strength=0.28,
        sigma_expand=0.20,
    )
    assert abs(c_before - 1.0) < 1e-5
    assert c_after < 0.98
    assert sigma_after_rep > sigma_before_rep + 0.15


def test_retrieval_induced_reconsolidation_window_and_epistemic_isolation() -> None:
    """Reconsolidation runs only inside the post-recall window and fails closed on non-LOCAL_VERIFIED."""
    rng = np.random.default_rng(20260904)
    dim = 64
    e0, e1 = _orthonormal_basis(rng, 2, dim)
    ident = Identity.generate()
    barrier = EpistemicWriteBarrier(ident, min_proof_kind=ProofKind.LOCAL_DETERMINISTIC)

    manifold = DynamicCoordinateManifold(dim=dim, base_reconsolidation_window=4)
    claim_h = canonical_claim_hash("verified-node-1")
    att = VerifierAttestation.issue(claim_hash=claim_h, proof_kind=ProofKind.LOCAL_DETERMINISTIC, identity_or_seed=ident)

    # Unverified USER_CLAIM cannot insert into manifold
    with pytest.raises(EpistemicViolationError, match="USER_CLAIM"):
        manifold.insert_node("bad", e0, origin=EpistemicOrigin.USER_CLAIM)
    assert len(manifold) == 0

    manifold.insert_node("fact_1", e0, sigma=0.30, origin=EpistemicOrigin.LOCAL_VERIFIED, attestation=att, write_barrier=barrier)

    # Attempting reconsolidation BEFORE retrieval (outside plasticity window) -> 0.0 mutation
    pos_init = manifold.get_node("fact_1").position.copy()
    res_closed = manifold.reconsolidate(
        "fact_1",
        e1,
        current_tick=1,
        origin=EpistemicOrigin.LOCAL_VERIFIED,
        attestation=att,
        write_barrier=barrier,
    )
    assert res_closed.updated is False
    assert res_closed.reason == "outside_reconsolidation_window"
    assert float(np.linalg.norm(manifold.get_node("fact_1").position - pos_init)) == 0.0

    # Recall opens plasticity window [tick=10, 10 + window]
    hits = manifold.query(e0, top_k=1, current_tick=10, arousal_gain=1.5)
    assert hits[0].concept_id == "fact_1"
    assert hits[0].reconsolidation_open is True

    # USER_CLAIM inside open window STILL raises EpistemicViolationError with exact 0.0 shift
    with pytest.raises(EpistemicViolationError, match="USER_CLAIM"):
        manifold.reconsolidate("fact_1", e1, current_tick=11, origin=EpistemicOrigin.USER_CLAIM)
    assert float(np.linalg.norm(manifold.get_node("fact_1").position - pos_init)) == 0.0

    # Valid LOCAL_VERIFIED feedback inside window moves coordinate toward e1 and contracts sigma
    res_ok = manifold.reconsolidate(
        "fact_1",
        e1,
        current_tick=11,
        origin=EpistemicOrigin.LOCAL_VERIFIED,
        attestation=att,
        write_barrier=barrier,
        arousal_gain=1.6,
        verified_match=True,
    )
    assert res_ok.updated is True
    assert res_ok.position_shift_norm > 0.05
    assert res_ok.sigma_after < res_ok.sigma_before
    assert float(np.dot(manifold.get_node("fact_1").position, e1)) > 0.10

    # After window expires (tick 30 > 16), further reconsolidation is blocked cleanly
    res_expired = manifold.reconsolidate(
        "fact_1",
        e1,
        current_tick=30,
        origin=EpistemicOrigin.LOCAL_VERIFIED,
        attestation=att,
        write_barrier=barrier,
    )
    assert res_expired.updated is False
    assert res_expired.reason == "outside_reconsolidation_window"


def test_product_key_memory_dynamic_reconsolidation_and_sleep_relaxation() -> None:
    """ProductKeyMemoryLayer integrates dynamic manifold query, reconsolidation, and sleep velocity damping."""
    rng = np.random.default_rng(20260905)
    mem = ProductKeyMemoryLayer(num_subkeys=32, key_dim=32, value_dim=16)
    e0, e1 = _orthonormal_basis(rng, 2, 32)
    val = np.ones(16, dtype=np.float32) * 0.25

    mem.write_once("dyn-concept", e0, val, origin=EpistemicOrigin.LOCAL_VERIFIED, tick=1)
    hits = mem.query_dynamic(e0, top_k=1, current_tick=2)
    assert hits[0].concept_id == "dyn-concept"

    rec_res = mem.reconsolidate_concept("dyn-concept", e1, current_tick=3, origin=EpistemicOrigin.LOCAL_VERIFIED)
    assert rec_res.updated is True
    vel_before_sleep = float(np.linalg.norm(mem.manifold.get_node("dyn-concept").velocity))
    assert vel_before_sleep > 0.0

    sleep_rep = run_synthetic_sleep_cycle(generation=2, dynamic_manifold=mem.manifold, current_tick=10)
    assert sleep_rep.adopted is True
    assert sleep_rep.manifold_velocities_relaxed >= 1
    vel_after_sleep = float(np.linalg.norm(mem.manifold.get_node("dyn-concept").velocity))
    assert vel_after_sleep < vel_before_sleep
