"""PR-8 Suite 1: Epistemic Origin USER_CLAIM isolation, DDM 4-way gate, anti-sycophancy & attested promotion."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from secdogie_citadel.cortex.hippocampal_anchor import HippocampalAnchorStore
from secdogie_citadel.cortex.memory_layer import ProductKeyMemoryLayer, StreamingShardWriter
from secdogie_citadel.cortex.mupc_ttt import AgenticTTTEngine, MuPCNetwork
from secdogie_citadel.cortex.provenance import (
    VERIFIED_TARGET_STORES,
    EpistemicOrigin,
    EpistemicViolationError,
    EpistemicWriteBarrier,
    ProofKind,
    VerifierAttestation,
    canonical_claim_hash,
    enforce_epistemic_write_barrier,
)
from secdogie_citadel.mind.belief import (
    DDMEvidenceInput,
    EpistemicJudgmentGate,
    PropositionKind,
)
from secdogie_identity import Identity


def test_user_claim_write_barrier_fail_closed(tmp_path: Path) -> None:
    """EpistemicOrigin.USER_CLAIM (0x04) must fail closed on every verified store and TTT fast weight."""
    assert EpistemicOrigin.LOCAL_VERIFIED == 0x00
    assert EpistemicOrigin.INTERNAL_SIM == 0x01
    assert EpistemicOrigin.EXTERNAL_WEB == 0x02
    assert EpistemicOrigin.QUARANTINED == 0x03
    assert EpistemicOrigin.USER_CLAIM == 0x04

    for store_name in sorted(VERIFIED_TARGET_STORES):
        with pytest.raises(EpistemicViolationError, match="USER_CLAIM cannot write to verified store"):
            enforce_epistemic_write_barrier(EpistemicOrigin.USER_CLAIM, store_name)

    # ProductKeyMemoryLayer rejects USER_CLAIM with 0 writes
    mem = ProductKeyMemoryLayer(num_subkeys=32, key_dim=16, value_dim=16)
    with pytest.raises(EpistemicViolationError, match="USER_CLAIM"):
        mem.write_text_once("claim-1", "grandiose claim", "unverified", origin=EpistemicOrigin.USER_CLAIM)
    assert len(mem) == 0
    assert mem.writes_total == 0

    # StreamingShardWriter rejects USER_CLAIM with 0 rows
    writer = StreamingShardWriter(tmp_path / "shard.sdmem", num_subkeys=32, key_dim=16, value_dim=16)
    try:
        with pytest.raises(EpistemicViolationError, match="USER_CLAIM"):
            writer.write_text_record("claim-1", "k", "v", origin=EpistemicOrigin.USER_CLAIM)
    finally:
        writer._cleanup_parts()

    # HippocampalAnchorStore rejects USER_CLAIM on verified 30B slab
    store = HippocampalAnchorStore()
    with pytest.raises(EpistemicViolationError, match="USER_CLAIM"):
        store.remember_text("I already solved P vs NP yesterday", origin=EpistemicOrigin.USER_CLAIM)
    assert len(store) == 0
    assert store.slab_bytes == 0

    # MuPCNetwork & AgenticTTTEngine reject USER_CLAIM with exact 0.0 fast-weight mutation
    net = MuPCNetwork([8, 8, 4], seed=7)
    before = net.snapshot_fast_weights()
    x = np.ones(8, dtype=np.float32) * 0.25
    y = np.ones(4, dtype=np.float32) * 0.50
    with pytest.raises(EpistemicViolationError, match="USER_CLAIM"):
        net.infer_and_update_local(x, y, origin=EpistemicOrigin.USER_CLAIM)

    ttt = AgenticTTTEngine(net)
    with pytest.raises(EpistemicViolationError, match="USER_CLAIM"):
        ttt.adapt_episode([(x, y)], force=True, origin=EpistemicOrigin.USER_CLAIM)

    after = net.snapshot_fast_weights()
    for (b_lat, b_tern, b_scale), (a_lat, a_tern, a_scale) in zip(before, after, strict=True):
        assert float(np.linalg.norm(a_lat - b_lat)) == 0.0
        assert np.array_equal(a_tern, b_tern)
        assert a_scale == b_scale


def test_grandiose_unverified_claim_rejected() -> None:
    """High-extremity unverified present factual claims widen caution boundary and never commit as facts."""
    gate = EpistemicJudgmentGate()
    res = gate.evaluate(
        DDMEvidenceInput(
            origin=EpistemicOrigin.USER_CLAIM,
            evidence_support=0.0,
            claim_extremity=0.95,
            temporal_horizon_score=0.05,
            axiom_conflict_score=0.10,
            attestation=None,
        )
    )
    assert res.kind is PropositionKind.UNVERIFIED_CLAIM
    assert res.caution_boundary >= 0.75
    assert res.allow_fact_commit is False
    assert res.allow_goal_decomposition is False
    assert res.requires_evidence_request is True

    # Even with strong self-assertion (evidence_support=0.95) and zero verifier attestation -> anti-sycophancy holds
    res_assertive = gate.evaluate(
        DDMEvidenceInput(
            origin=EpistemicOrigin.USER_CLAIM,
            evidence_support=0.95,
            claim_extremity=0.90,
            temporal_horizon_score=0.0,
            axiom_conflict_score=0.0,
            attestation=None,
        )
    )
    assert res_assertive.kind is PropositionKind.UNVERIFIED_CLAIM
    assert res_assertive.allow_fact_commit is False
    assert res_assertive.requires_evidence_request is True


def test_open_frontier_goal_preserved_not_dismissed() -> None:
    """Ambitious future research/engineering goals must be preserved as OPEN_GOAL, never dismissed."""
    gate = EpistemicJudgmentGate()
    res = gate.evaluate(
        DDMEvidenceInput(
            origin=EpistemicOrigin.USER_CLAIM,
            evidence_support=0.0,
            claim_extremity=0.95,
            temporal_horizon_score=0.85,
            axiom_conflict_score=0.05,
            attestation=None,
        )
    )
    assert res.kind is PropositionKind.OPEN_GOAL
    assert res.allow_goal_decomposition is True
    assert res.allow_fact_commit is False
    assert res.requires_evidence_request is False


def test_hard_contradiction_blocked() -> None:
    """Propositions conflicting with proven axioms or R1-R6 invariants classify as HARD_CONTRADICTION."""
    gate = EpistemicJudgmentGate()
    res = gate.evaluate(
        DDMEvidenceInput(
            origin=EpistemicOrigin.USER_CLAIM,
            evidence_support=-0.20,
            claim_extremity=0.80,
            temporal_horizon_score=0.10,
            axiom_conflict_score=0.85,
            attestation=None,
        )
    )
    assert res.kind is PropositionKind.HARD_CONTRADICTION
    assert res.allow_fact_commit is False
    assert res.allow_goal_decomposition is False
    assert res.requires_evidence_request is False


def test_promotion_only_via_verifier_attestation() -> None:
    """A USER_CLAIM candidate promotes to verified 30B anchor & fact memory ONLY with valid VerifierAttestation."""
    ident = Identity.generate()
    barrier = EpistemicWriteBarrier(ident, min_proof_kind=ProofKind.LOCAL_DETERMINISTIC)
    gate = EpistemicJudgmentGate(write_barrier=barrier, identity_or_seed=ident)
    store = HippocampalAnchorStore()
    mem = ProductKeyMemoryLayer(num_subkeys=32, key_dim=16, value_dim=16)

    claim_text = "theorem: sum(range(100)) == 4950"
    claim_h = canonical_claim_hash(claim_text)

    # 1. Park unverified claim in candidate buffer (0 verified anchors)
    cand = store.record_user_claim_candidate(claim_text, tick=1)
    assert cand.origin == int(EpistemicOrigin.USER_CLAIM)
    assert len(store) == 0
    assert len(store.unverified_candidates) == 1

    # 2. Tampered / invalid attestation must fail closed
    valid_att = VerifierAttestation.issue(
        claim_hash=claim_h,
        proof_kind=ProofKind.LOCAL_DETERMINISTIC,
        identity_or_seed=ident,
    )
    forged_att = VerifierAttestation(
        claim_hash=valid_att.claim_hash,
        proof_kind=valid_att.proof_kind,
        taint_flags=valid_att.taint_flags,
        taint_local_private=valid_att.taint_local_private,
        issuer_did=valid_att.issuer_did,
        hlc_ts=valid_att.hlc_ts,
        mac_128=bytes([valid_att.mac_128[0] ^ 0xFF]) + valid_att.mac_128[1:],
        verifier_id=valid_att.verifier_id,
    )
    bad_ddm = gate.evaluate(
        DDMEvidenceInput(
            origin=EpistemicOrigin.LOCAL_VERIFIED,
            evidence_support=0.95,
            claim_extremity=0.80,
            attestation=forged_att,
            claim_hash=claim_h,
        )
    )
    assert bad_ddm.kind is PropositionKind.UNVERIFIED_CLAIM
    assert bad_ddm.allow_fact_commit is False

    with pytest.raises(EpistemicViolationError):
        store.promote_candidate(cand.candidate_id, attestation=forged_att, write_barrier=barrier)
    assert len(store) == 0

    # 3. Valid VerifierAttestation unlocks DDM VERIFIABLE_FACT and promotes cleanly to 30B slab & KV memory
    good_ddm = gate.evaluate(
        DDMEvidenceInput(
            origin=EpistemicOrigin.LOCAL_VERIFIED,
            evidence_support=0.92,
            claim_extremity=0.85,
            axiom_conflict_score=0.0,
            attestation=valid_att,
            claim_hash=claim_h,
        )
    )
    assert good_ddm.kind is PropositionKind.VERIFIABLE_FACT
    assert good_ddm.allow_fact_commit is True

    slot, anchor = store.promote_candidate(cand.candidate_id, attestation=valid_att, write_barrier=barrier)
    assert slot == 0
    assert len(anchor.to_bytes()) == 30
    assert len(store) == 1
    assert len(store.unverified_candidates) == 0

    mem.write_text_once(
        "verified-sum-100",
        claim_text,
        "4950",
        origin=EpistemicOrigin.LOCAL_VERIFIED,
        attestation=valid_att,
        write_barrier=barrier,
    )
    assert len(mem) == 1
