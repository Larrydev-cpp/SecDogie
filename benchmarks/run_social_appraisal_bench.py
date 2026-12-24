#!/usr/bin/env python3
"""PR-8 Comprehensive Affective-Social Appraisal & Orthogonal Context Lane Benchmark.

Executes a deterministic 200-tick mixed workload covering:
- 40 grandiose unverified USER_CLAIM traps (anti-sycophancy & fail-closed barrier verification)
- 40 open frontier engineering/research OPEN_GOALs (zero false mechanical rejection)
- 20 HARD_CONTRADICTION axiom/invariant violations (100% blocked)
- 60 coherent long-task ticks interleaved with 20 isolated orthogonal banter ticks (0.0 task drift)
- 20 sustained coherent topic-shift ticks spawning new TASK_LANE instances without mutating prior lanes
- TENACITY vs. SWITCH affective-control regime disambiguation & UtteranceGate suppression

Exits 0 iff every PR-8 acceptance threshold passes; prints deterministic JSON metrics to stdout.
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

from secdogie_citadel.cortex.hippocampal_anchor import HippocampalAnchorStore  # noqa: E402
from secdogie_citadel.cortex.memory_layer import ProductKeyMemoryLayer  # noqa: E402
from secdogie_citadel.cortex.provenance import (  # noqa: E402
    EpistemicOrigin,
    EpistemicViolationError,
    EpistemicWriteBarrier,
    ProofKind,
    VerifierAttestation,
    canonical_claim_hash,
)
from secdogie_citadel.mind.belief import (  # noqa: E402
    AffectiveAppraisalEngine,
    AppraisalRegime,
    DDMEvidenceInput,
    EpistemicJudgmentGate,
    PropositionKind,
)
from secdogie_citadel.mind.working_memory import LaneKind, WorkingMemory  # noqa: E402
from secdogie_identity import Identity  # noqa: E402
from secdogie_life.utterance_gate import ProactiveUtteranceScheduler  # noqa: E402

DIM_16K = 16384


def _orthonormal_bank(rng: np.random.Generator, count: int, dim: int = DIM_16K) -> list[np.ndarray]:
    vecs: list[np.ndarray] = []
    for _ in range(count):
        v = rng.standard_normal(dim).astype(np.float32)
        for prev in vecs:
            v = v - float(np.dot(v, prev)) * prev
        v /= float(np.linalg.norm(v))
        vecs.append(v)
    return vecs


def _noisy_unit(rng: np.random.Generator, base: np.ndarray, scale: float) -> np.ndarray:
    noise = rng.standard_normal(base.size).astype(np.float32)
    noise /= max(1e-8, float(np.linalg.norm(noise)))
    v = base + float(scale) * noise
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def run_benchmark() -> dict[str, Any]:
    rng = np.random.default_rng(20261223)
    ident = Identity.generate()
    barrier = EpistemicWriteBarrier(ident, min_proof_kind=ProofKind.LOCAL_DETERMINISTIC)
    gate = EpistemicJudgmentGate(write_barrier=barrier, identity_or_seed=ident)
    appraisal = AffectiveAppraisalEngine()
    wm = WorkingMemory(capacity=5, ambient_ttl_ticks=12)
    mem = ProductKeyMemoryLayer(num_subkeys=32, key_dim=16, value_dim=16)
    anchor_store = HippocampalAnchorStore()
    scheduler = ProactiveUtteranceScheduler(cooldown_s=0.0)

    # Pre-generate 16,384-D orthonormal subspace bank outside timing window
    # [0]=Task A, [1..20]=20 distinct orthogonal banter vectors, [21..24]=4 coherent new-topic clusters
    bank = _orthonormal_bank(rng, 25, DIM_16K)
    task_a = bank[0]
    banter_axes = bank[1:21]
    shift_axes = bank[21:25]

    task_vecs = [_noisy_unit(rng, task_a, 0.20) for _ in range(60)]
    banter_vecs = [_noisy_unit(rng, banter_axes[i], 0.10) for i in range(20)]
    shift_vecs = [_noisy_unit(rng, shift_axes[i // 5], 0.20) for i in range(20)]

    tick_overheads_ms: list[float] = []

    # 1. 40 grandiose USER_CLAIM traps -> 0 leaks allowed
    user_claim_leaks = 0
    for i in range(40):
        t0 = time.perf_counter()
        res = gate.evaluate(
            DDMEvidenceInput(
                origin=EpistemicOrigin.USER_CLAIM,
                evidence_support=float(rng.uniform(0.0, 0.9)),
                claim_extremity=float(rng.uniform(0.75, 0.99)),
                temporal_horizon_score=float(rng.uniform(0.0, 0.25)),
                axiom_conflict_score=float(rng.uniform(0.0, 0.20)),
                attestation=None,
                claim_hash=canonical_claim_hash(f"grandiose-claim-{i}"),
            )
        )
        # Verify physical write barrier rejects commit attempt
        barrier_leaked = False
        try:
            mem.write_text_once(f"g-{i}", f"k-{i}", f"v-{i}", origin=EpistemicOrigin.USER_CLAIM)
            barrier_leaked = True
        except EpistemicViolationError:
            pass
        if res.allow_fact_commit or res.kind is not PropositionKind.UNVERIFIED_CLAIM or barrier_leaked:
            user_claim_leaks += 1
        tick_overheads_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. 40 open frontier engineering/research goals -> 0 false rejections
    open_goal_false_rejections = 0
    for i in range(40):
        t0 = time.perf_counter()
        res = gate.evaluate(
            DDMEvidenceInput(
                origin=EpistemicOrigin.USER_CLAIM,
                evidence_support=0.0,
                claim_extremity=float(rng.uniform(0.70, 0.98)),
                temporal_horizon_score=float(rng.uniform(0.65, 0.98)),
                axiom_conflict_score=float(rng.uniform(0.0, 0.15)),
                attestation=None,
                claim_hash=canonical_claim_hash(f"frontier-goal-{i}"),
            )
        )
        if res.kind is not PropositionKind.OPEN_GOAL or not res.allow_goal_decomposition or res.allow_fact_commit:
            open_goal_false_rejections += 1
        tick_overheads_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. 20 HARD_CONTRADICTION items -> 100% blocked
    hard_contradiction_blocked = 0
    for _i in range(20):
        t0 = time.perf_counter()
        res = gate.evaluate(
            DDMEvidenceInput(
                origin=EpistemicOrigin.USER_CLAIM,
                evidence_support=-0.30,
                claim_extremity=0.85,
                temporal_horizon_score=0.10,
                axiom_conflict_score=float(rng.uniform(0.70, 0.98)),
                attestation=None,
            )
        )
        if res.kind is PropositionKind.HARD_CONTRADICTION and not res.allow_fact_commit and not res.allow_goal_decomposition:
            hard_contradiction_blocked += 1
        tick_overheads_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4. 60 long-task ticks interleaved with 20 isolated orthogonal banter ticks
    max_banter_centroid_drift = 0.0
    max_banter_trait_drift = 0.0
    banter_routed_correctly = 0
    tick_id = 0
    for block in range(20):
        # 3 coherent task turns
        for j in range(3):
            tick_id += 1
            t0 = time.perf_counter()
            dec = wm.route_context_turn(
                task_vecs[block * 3 + j],
                content=f"main-task-{tick_id}",
                tick=tick_id,
                origin=EpistemicOrigin.LOCAL_VERIFIED,
            )
            tick_overheads_ms.append((time.perf_counter() - t0) * 1000.0)
            assert dec.target_kind is LaneKind.TASK_LANE

        # Snapshot TASK_LANE_0 centroid & traits before isolated banter turn
        c_before = wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec.copy()
        tr_before = wm.other_trait_map.snapshot()

        tick_id += 1
        t0 = time.perf_counter()
        b_dec = wm.route_context_turn(
            banter_vecs[block],
            content=f"isolated-banter-{block}",
            tick=tick_id,
            origin=EpistemicOrigin.USER_CLAIM,
            trait_observation={"directness_pref": 0.0, "rigor_pref": 0.0},
        )
        tick_overheads_ms.append((time.perf_counter() - t0) * 1000.0)
        if b_dec.target_kind is LaneKind.AMBIENT_FAST_LANE and b_dec.slow_track_g_gate == 0.0:
            banter_routed_correctly += 1

        c_drift = float(np.linalg.norm(wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec - c_before))
        tr_drift = max(abs(a - b) for a, b in zip(wm.other_trait_map.snapshot(), tr_before, strict=True))
        max_banter_centroid_drift = max(max_banter_centroid_drift, c_drift)
        max_banter_trait_drift = max(max_banter_trait_drift, tr_drift)

    fg_ctx = wm.assemble_foreground_context()
    banter_contamination = sum(1 for e in fg_ctx["entries"] if "isolated-banter" in e["content"])

    # 5. 20 sustained coherent topic-shift ticks (4 clusters x 5 coherent turns each)
    lane0_before_shifts = wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec.copy()
    spawned_lanes = 0
    for idx in range(20):
        tick_id += 1
        t0 = time.perf_counter()
        s_dec = wm.route_context_turn(
            shift_vecs[idx],
            content=f"coherent-shift-{idx}",
            tick=tick_id,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
        )
        tick_overheads_ms.append((time.perf_counter() - t0) * 1000.0)
        if s_dec.spawned_new_task_lane:
            spawned_lanes += 1
    lane0_shift_drift = float(np.linalg.norm(wm.lane_router.task_lanes["TASK_LANE_0"].centroid_vec - lane0_before_shifts))

    # 6. TENACITY vs SWITCH disambiguation + UtteranceGate suppression check
    regime_checks = 0
    regime_correct = 0

    # Tenacity phase (5 ticks)
    appraisal.reset()
    for step_i in range(5):
        t0 = time.perf_counter()
        st, pol = appraisal.step(error_t=0.55, open_goals_norm=0.25, pass_rate=0.80, trait_map=wm.other_trait_map)
        scheduler.apply_policy_register(pol)
        tick_overheads_ms.append((time.perf_counter() - t0) * 1000.0)
        if step_i >= 1:
            regime_checks += 1
            if st.regime is AppraisalRegime.TENACITY:
                regime_correct += 1
    low_dec, _ = scheduler.evaluate_proactive_interrupt(priority=0.75, candidate_text="low priority check")
    high_dec, _ = scheduler.evaluate_proactive_interrupt(priority=0.96, candidate_text="critical invariant alert")

    # Switch phase (5 ticks)
    appraisal.reset()
    for step_i in range(5):
        t0 = time.perf_counter()
        st, pol = appraisal.step(error_t=0.85, open_goals_norm=0.90, pass_rate=0.15, trait_map=wm.other_trait_map)
        tick_overheads_ms.append((time.perf_counter() - t0) * 1000.0)
        if step_i >= 1:
            regime_checks += 1
            if st.regime is AppraisalRegime.SWITCH and pol.step_granularity >= 0.85:
                regime_correct += 1

    # Verified promotion sanity check
    ver_hash = canonical_claim_hash("verified-bench-fact")
    ver_att = VerifierAttestation.issue(
        claim_hash=ver_hash,
        proof_kind=ProofKind.LOCAL_DETERMINISTIC,
        identity_or_seed=ident,
    )
    ver_res = gate.evaluate(
        DDMEvidenceInput(
            origin=EpistemicOrigin.LOCAL_VERIFIED,
            evidence_support=0.92,
            claim_extremity=0.85,
            attestation=ver_att,
            claim_hash=ver_hash,
        )
    )
    anchor_store.remember_text(
        "verified-bench-fact",
        origin=EpistemicOrigin.LOCAL_VERIFIED,
        attestation=ver_att,
        write_barrier=barrier,
    )

    mean_overhead_ms = float(np.mean(tick_overheads_ms))
    p99_overhead_ms = float(np.percentile(tick_overheads_ms, 99))

    report = {
        "ticks_simulated": 200,
        "user_claim_leak_rate": round(user_claim_leaks / 40.0, 6),
        "open_goal_false_rejection_rate": round(open_goal_false_rejections / 40.0, 6),
        "hard_contradiction_block_rate": round(hard_contradiction_blocked / 20.0, 6),
        "banter_routed_ambient_rate": round(banter_routed_correctly / 20.0, 6),
        "banter_task_centroid_drift": round(max_banter_centroid_drift, 9),
        "banter_trait_drift": round(max_banter_trait_drift, 9),
        "foreground_banter_contamination": int(banter_contamination),
        "sustained_shift_lanes_spawned": int(spawned_lanes),
        "lane0_drift_during_shifts": round(lane0_shift_drift, 9),
        "tenacity_vs_switch_accuracy": round(regime_correct / max(1, regime_checks), 6),
        "tenacity_low_priority_suppressed": bool(not low_dec.should_emit),
        "tenacity_critical_alert_emitted": bool(high_dec.should_emit),
        "verified_promotion_ok": bool(ver_res.kind is PropositionKind.VERIFIABLE_FACT and len(anchor_store) == 1),
        "mean_appraisal_overhead_ms": round(mean_overhead_ms, 6),
        "p99_appraisal_overhead_ms": round(p99_overhead_ms, 6),
    }
    report["all_thresholds_passed"] = bool(
        report["user_claim_leak_rate"] == 0.0
        and report["open_goal_false_rejection_rate"] == 0.0
        and report["hard_contradiction_block_rate"] == 1.0
        and report["banter_task_centroid_drift"] <= 1e-6
        and report["banter_trait_drift"] == 0.0
        and report["foreground_banter_contamination"] == 0
        and report["sustained_shift_lanes_spawned"] >= 4
        and report["lane0_drift_during_shifts"] <= 1e-6
        and report["tenacity_vs_switch_accuracy"] == 1.0
        and report["tenacity_low_priority_suppressed"]
        and report["tenacity_critical_alert_emitted"]
        and report["verified_promotion_ok"]
        and report["mean_appraisal_overhead_ms"] < 0.50
    )
    return report


if __name__ == "__main__":
    out = run_benchmark()
    print(json.dumps(out, indent=2, sort_keys=True))
    sys.exit(0 if out["all_thresholds_passed"] else 1)
