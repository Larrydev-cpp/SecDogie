#!/usr/bin/env python3
"""PR-9 End-to-End Benchmark: Dynamic Coordinate Memory & Coupled Social-Affective Field.

Verifies quantitative gains across all three PR-9 architectural upgrades:
1. Dynamic Coordinate Manifold (particle attraction/repulsion, O(DK) dynamic metric elevation,
   and arousal-modulated retrieval-induced reconsolidation with 0.0 unverified leak).
2. Context-Conditioned Persona Subspace & Prior-Conditioned Pragmatic Decoding (cosine lift on
   partner shorthand/metaphors before lane routing + 0.0 spurious banter pull).
3. Decoupled Dual-Track Dual-Timescale Affective Gain Field (anti-contagion calm homeostasis
   under partner agitation, bidirectional VTE breadth contraction, DDM caution shift, and
   < 0.50 ms/tick overhead).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _pkg in ("citadel", "life", "identity"):
    _p = str(REPO_ROOT / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from secdogie_citadel.cortex.dynamic_manifold import DynamicCoordinateManifold  # noqa: E402
from secdogie_citadel.cortex.provenance import (  # noqa: E402
    EpistemicOrigin,
    EpistemicViolationError,
    EpistemicWriteBarrier,
    ProofKind,
    VerifierAttestation,
    canonical_claim_hash,
)
from secdogie_citadel.mind.affective_field import (  # noqa: E402
    CoupledAffectiveField,
    InternalAffectObservation,
    OtherBehaviorObservation,
)
from secdogie_citadel.mind.belief import DDMEvidenceInput, EpistemicJudgmentGate  # noqa: E402
from secdogie_citadel.mind.vte import VTEAction, run_vte  # noqa: E402
from secdogie_citadel.mind.working_memory import LaneKind, WorkingMemory  # noqa: E402
from secdogie_identity import Identity  # noqa: E402


def _orthonormal(rng: np.random.Generator, count: int, dim: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for _ in range(count):
        v = rng.standard_normal(dim).astype(np.float32)
        for prev in out:
            v = v - float(np.dot(v, prev)) * prev
        v /= float(np.linalg.norm(v))
        out.append(v)
    return out


def _mix(a: np.ndarray, wa: float, b: np.ndarray, wb: float) -> np.ndarray:
    v = float(wa) * a + float(wb) * b
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def run_benchmark() -> dict[str, Any]:
    rng = np.random.default_rng(20261224)
    ident = Identity.generate()
    barrier = EpistemicWriteBarrier(ident, min_proof_kind=ProofKind.LOCAL_DETERMINISTIC)
    overheads_ms: list[float] = []

    # --- Pillar 1: Dynamic Coordinate Manifold ---
    dim_m = 64
    e_task, e_alt, e_shared, e_ref = _orthonormal(rng, 4, dim_m)
    manifold = DynamicCoordinateManifold(dim=dim_m, base_reconsolidation_window=5)

    m_task = _mix(e_shared, 1.0, e_task, 0.8)
    m_alt = _mix(e_shared, 1.0, e_alt, 0.8)
    q_amb = (e_shared + 0.5 * e_task + 0.5 * e_alt).astype(np.float32)
    q_amb /= float(np.linalg.norm(q_amb))

    manifold.insert_node("task_mem", m_task, sigma=0.25)
    manifold.insert_node("alt_mem", m_alt, sigma=0.25)
    manifold.insert_node("partner_mem", _mix(e_shared, 0.8, e_ref, 0.6), sigma=0.28)

    t0 = time.perf_counter()
    manifold.set_focus_metric([e_task], focus_gain=2.2)
    hits_dyn = manifold.query(q_amb, top_k=2, current_tick=1, arousal_gain=1.6)
    overheads_ms.append((time.perf_counter() - t0) * 1000.0)
    metric_margin = float(hits_dyn[0].metric_similarity - hits_dyn[1].metric_similarity)

    cos_b, cos_a = manifold.apply_verified_attraction("task_mem", "partner_mem", tick=2, strength=0.24)
    c_rep_b, c_rep_a, sigma_rep = manifold.apply_contradiction_repulsion("alt_mem", m_alt, tick=3, strength=0.25)

    # Reconsolidation check + USER_CLAIM fail-closed check
    user_claim_blocked = False
    try:
        manifold.reconsolidate("task_mem", e_ref, current_tick=2, origin=EpistemicOrigin.USER_CLAIM)
    except EpistemicViolationError:
        user_claim_blocked = True

    att_ok = VerifierAttestation.issue(
        claim_hash=canonical_claim_hash("task_mem"),
        proof_kind=ProofKind.LOCAL_DETERMINISTIC,
        identity_or_seed=ident,
    )
    t0 = time.perf_counter()
    rec_ok = manifold.reconsolidate(
        "task_mem",
        e_ref,
        current_tick=3,
        origin=EpistemicOrigin.LOCAL_VERIFIED,
        attestation=att_ok,
        write_barrier=barrier,
        arousal_gain=1.6,
    )
    overheads_ms.append((time.perf_counter() - t0) * 1000.0)

    # --- Pillar 2: Context-Conditioned Persona Subspace & Prior-Conditioned Decoding (16,384-D) ---
    dim_16k = 16384
    c_arch, idiom_arch, c_vision, idiom_vision, banter_a, banter_b = _orthonormal(rng, 6, dim_16k)
    wm = WorkingMemory(capacity=5)
    for t in range(1, 5):
        wm.route_context_turn(c_arch, content=f"arch-{t}", tick=t, origin=EpistemicOrigin.LOCAL_VERIFIED)

    raw_shorthand = _mix(c_arch, 0.30, idiom_arch, 0.954)
    raw_cos = float(np.dot(raw_shorthand, c_arch))
    for _ in range(5):
        wm.persona_subspace.observe_verified_alignment(
            c_arch, raw_shorthand, c_arch, g_gate=1.0, origin=EpistemicOrigin.LOCAL_VERIFIED,
            cognitive_profile={"rigor_pref": 0.95, "terseness_level": 0.92},
        )
        wm.persona_subspace.observe_verified_alignment(
            c_vision, _mix(c_vision, 0.35, idiom_vision, 0.937), c_vision,
            g_gate=1.0, origin=EpistemicOrigin.LOCAL_VERIFIED,
            cognitive_profile={"abstraction_level": 0.95, "metaphor_density": 0.90},
        )

    t0 = time.perf_counter()
    dec_shorthand = wm.route_context_turn(raw_shorthand, content="terse-idiom", tick=6)
    overheads_ms.append((time.perf_counter() - t0) * 1000.0)
    decoded_cos = float(np.dot(wm.last_decoded_input.calibrated_vec, c_arch))

    c0_before = wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec.copy()
    banter_false_pulls = 0
    for tk, bv in [(7, banter_a), (8, banter_b)]:
        t0 = time.perf_counter()
        bd = wm.route_context_turn(bv, content=f"banter-{tk}", tick=tk, origin=EpistemicOrigin.USER_CLAIM)
        overheads_ms.append((time.perf_counter() - t0) * 1000.0)
        if bd.target_kind is not LaneKind.AMBIENT_FAST_LANE or wm.last_decoded_input.applied_gain > 0.0:
            banter_false_pulls += 1
    banter_drift = float(np.linalg.norm(wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec - c0_before))

    # --- Pillar 3: Decoupled Dual-Track Dual-Timescale Affective Field + Bidirectional Coupling ---
    aff = CoupledAffectiveField()
    for _ in range(15):
        t0 = time.perf_counter()
        ag_snap = aff.step(
            InternalAffectObservation(error_level=0.05, invariant_tension=0.0, cognitive_load=0.20, pass_rate=0.95),
            OtherBehaviorObservation(cadence_pressure=0.95, correction_rate=0.90, claim_pressure=0.95, constructive_signal=0.10),
        )
        overheads_ms.append((time.perf_counter() - t0) * 1000.0)

    pos_field = CoupledAffectiveField()
    neg_field = CoupledAffectiveField()
    for _ in range(10):
        pos_snap = pos_field.step(InternalAffectObservation(error_level=0.02, cognitive_load=0.10, pass_rate=0.98))
        neg_snap = neg_field.step(InternalAffectObservation(error_level=0.85, invariant_tension=0.85, cognitive_load=0.75, pass_rate=0.15))

    gate = EpistemicJudgmentGate()
    ddm_pos = gate.evaluate(DDMEvidenceInput(origin=EpistemicOrigin.USER_CLAIM, claim_extremity=0.50), gain_field=pos_snap.gain_field)
    ddm_neg = gate.evaluate(DDMEvidenceInput(origin=EpistemicOrigin.USER_CLAIM, claim_extremity=0.50), gain_field=neg_snap.gain_field)

    pool = [VTEAction("inspect", frozenset({"public"}), label=f"act-{i}", kind="read", utility_hint=0.1) for i in range(4)]
    vte_pos = run_vte(title="bench", action_pool=pool, min_depth=1, max_depth=4, check_cortex_steps=False, gain_field=pos_snap.gain_field)
    vte_neg = run_vte(title="bench", action_pool=pool, min_depth=1, max_depth=4, check_cortex_steps=False, gain_field=neg_snap.gain_field)

    mean_ms = float(np.mean(overheads_ms))
    report = {
        "dynamic_metric_top1_correct": hits_dyn[0].concept_id == "task_mem",
        "dynamic_metric_elevation_margin": round(metric_margin, 6),
        "attraction_cosine_delta": round(cos_a - cos_b, 6),
        "contradiction_repulsion_cosine_drop": round(c_rep_b - c_rep_a, 6),
        "contradiction_sigma_expanded": round(sigma_rep, 6),
        "reconsolidation_verified_ok": bool(rec_ok.updated and rec_ok.sigma_after < rec_ok.sigma_before),
        "reconsolidation_user_claim_blocked": bool(user_claim_blocked),
        "persona_distinct_domain_prototypes": len(wm.persona_subspace),
        "shorthand_raw_cosine": round(raw_cos, 6),
        "shorthand_decoded_cosine": round(decoded_cos, 6),
        "shorthand_rescued_to_task_lane": bool(dec_shorthand.target_kind is LaneKind.TASK_LANE),
        "banter_false_pulls": int(banter_false_pulls),
        "banter_task_centroid_drift": round(banter_drift, 9),
        "partner_agitated_perceived_arousal": round(ag_snap.perceived_other.arousal, 6),
        "self_homeostatic_arousal_under_pressure": round(ag_snap.self_affect.arousal, 6),
        "ddm_caution_shift_neg_minus_pos": round(ddm_neg.caution_boundary - ddm_pos.caution_boundary, 6),
        "vte_nodes_pos_valence": int(vte_pos.nodes_expanded),
        "vte_nodes_neg_valence": int(vte_neg.nodes_expanded),
        "mean_coupled_step_overhead_ms": round(mean_ms, 6),
    }
    report["all_thresholds_passed"] = bool(
        report["dynamic_metric_top1_correct"]
        and report["dynamic_metric_elevation_margin"] > 0.05
        and report["attraction_cosine_delta"] > 0.05
        and report["contradiction_repulsion_cosine_drop"] > 0.02
        and report["reconsolidation_verified_ok"]
        and report["reconsolidation_user_claim_blocked"]
        and report["persona_distinct_domain_prototypes"] == 2
        and report["shorthand_decoded_cosine"] >= 0.80
        and report["shorthand_rescued_to_task_lane"]
        and report["banter_false_pulls"] == 0
        and report["banter_task_centroid_drift"] <= 1e-6
        and report["partner_agitated_perceived_arousal"] >= 0.70
        and report["self_homeostatic_arousal_under_pressure"] <= 0.35
        and report["ddm_caution_shift_neg_minus_pos"] > 0.15
        and report["vte_nodes_neg_valence"] < report["vte_nodes_pos_valence"]
        and report["mean_coupled_step_overhead_ms"] < 0.50
    )
    return report


if __name__ == "__main__":
    out = run_benchmark()
    print(json.dumps(out, indent=2, sort_keys=True))
    sys.exit(0 if out["all_thresholds_passed"] else 1)
