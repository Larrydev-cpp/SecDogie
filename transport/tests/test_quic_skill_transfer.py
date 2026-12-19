"""Track B Acceptance Suite: Ed25519 QUIC Transport + Bloom-Filtered Zero-File Verified Skill Sync.

Verifies:
1. Complete removal of legacy browser signaling stack and zero residual imports in ``transport/`` & ``node/``.
2. Mutual Ed25519 NodeID QUIC authentication over real UDP loopback, ``InProcessQuicBus``, and
   stateless ``BlindQuicRelay`` (fail-closed rejection of forged/unknown keys, header tamper,
   packet replay, and relay plaintext frames; ``stored_user_bytes == 0``).
3. Bloom filter pre-filtering eliminating >= 90% of redundant macro/anchor checks on overlapping sets.
4. End-to-end zero-shot skill transfer (<= 4 KiB envelope) over encrypted QUIC with mandatory local
   ``CascadeEvaluator`` Level-2 re-verification and immediate ``< 1 ms`` execution (``sleep_rounds == 0``).
5. Zero-trust anti-poisoning quarantine isolation (R5 private taint, tampered, unauthorized, oversized,
   lookup-overfit reward-hacking, and backdoored macros -> ``QUARANTINED`` with ``0.0`` mutation to
   ``AbstractionLibrary``, ``SDMEM001``, and ``MuPCNetwork`` fast weights).
6. Compact algebraic sync of ``32 B SelfStateVectorV1`` (48-bit HLC merge), ``30 B HippocampalAnchor``
   (CRC-16 Merkle-DAG), and CRDT ``VSADeltaPacket`` bundling (commutative, associative, idempotent).
"""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nacl")
pytest.importorskip("cryptography")

from secdogie_citadel.cortex.cascade_evaluator import (  # noqa: E402
    CascadeConfig,
    CascadeEvaluator,
    CascadeTask,
)
from secdogie_citadel.cortex.hippocampal_anchor import (  # noqa: E402
    ANCHOR_SIZE_BYTES,
    MODALITY_CODE,
    HippocampalAnchor,
    pack_causal_epoch_6b,
    pack_header_flags,
)
from secdogie_citadel.cortex.memory_layer import StreamingShardWriter  # noqa: E402
from secdogie_citadel.cortex.mupc_ttt import MuPCNetwork  # noqa: E402
from secdogie_citadel.cortex.provenance import (  # noqa: E402
    EpistemicOrigin,
    ProofKind,
    VerifierAttestation,
)
from secdogie_citadel.mind.abstraction_library import (  # noqa: E402
    CompiledSkillMacro,
    compile_oneshot_verified_macro,
)
from secdogie_identity import Allowlist, Identity, sign_payload  # noqa: E402
from secdogie_life.pulse import SELF_STATE_VECTOR_SIZE, CognitiveMode, SelfStateVectorV1  # noqa: E402
from secdogie_life.skill_sync import (  # noqa: E402
    MAX_MACRO_ENVELOPE_BYTES,
    AnchorDeltaBatch,
    PrivateEgressDeniedError,
    SelfStateDeltaPacket,
    SkillBloomFilter,
    SkillMacroEnvelope,
    SkillSyncManager,
    VSADeltaPacket,
    VSADeltaStore,
    compute_macro_content_hash,
    merge_self_state_hlc,
    merge_vsa_delta,
    mupc_fast_weight_l2_delta,
)
from secdogie_node import Node, NodeConfig, QuicSkillSyncService, attach_quic_skill_sync  # noqa: E402
from secdogie_transport import (  # noqa: E402
    TIER_LAN,
    TIER_ORDER,
    TIER_QUIC,
    TIER_RELAY,
    BlindQuicRelay,
    InProcessQuicBus,
    QuicAuthError,
    QuicNodeId,
    QuicPeer,
    QuicStreamFrame,
    is_valid_quic_ciphertext,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_prefix_sum_spec() -> dict:
    return {
        "task_id": "prefix_sums_v1",
        "core_cases": [
            [[1, 2, 3], [1, 3, 6]],
            [[5, -2, 4], [5, 3, 7]],
            [[], []],
        ],
        "input_domain": "int_list",
        "property_mode": "prefix_sums",
        "heldout_seed": 20261219,
        "num_random_heldout": 16,
    }


def _make_prefix_sum_task() -> CascadeTask:
    def _gen(rng):
        return [[rng.randint(-40, 40) for _ in range(rng.randint(0, 10))] for _ in range(16)]

    def _ref(xs):
        out = []
        acc = 0
        for v in xs:
            acc += v
            out.append(acc)
        return out

    return CascadeTask(
        task_id="prefix_sums_v1",
        entrypoint="solve",
        core_cases=(
            ([1, 2, 3], [1, 3, 6]),
            ([5, -2, 4], [5, 3, 7]),
            ([], []),
        ),
        reference_fn=_ref,
        heldout_input_generator=_gen,
        seed=20261219,
        num_random_heldout=16,
    )


PREFIX_SUM_CODE = (
    "def solve(xs):\n"
    "    out = []\n"
    "    acc = 0\n"
    "    for x in xs:\n"
    "        acc += x\n"
    "        out.append(acc)\n"
    "    return out\n"
)


# ---------------------------------------------------------------------------
# 1. Legacy Stack Removal & AST/Source Scan
# ---------------------------------------------------------------------------


def test_legacy_directory_removed_and_zero_forbidden_imports_remain():
    legacy_dir_name = "".join(("web", "rtc"))
    assert not (REPO_ROOT / legacy_dir_name).exists(), f"{legacy_dir_name}/ directory must be deleted"

    removed_modules = (
        REPO_ROOT / "transport" / "secdogie_transport" / "rtc.py",
        REPO_ROOT / "transport" / "secdogie_transport" / "mesh_rtc.py",
        REPO_ROOT / "transport" / "secdogie_transport" / "signal_server.py",
        REPO_ROOT / "transport" / "secdogie_transport" / "pairing_session.py",
        REPO_ROOT / "transport" / "tests" / "test_rtc.py",
    )
    for mod in removed_modules:
        assert not mod.exists(), f"Dead legacy module still exists: {mod}"

    assert TIER_ORDER == (TIER_LAN, TIER_QUIC, TIER_RELAY)

    forbidden_import_roots = frozenset(
        {
            "".join(("aio", "rtc")),
            "".join(("web", "rtc")),
            "".join(("py", "openssl")),
        }
    )
    forbidden_substrings = (
        "".join(("web", "rtc")),
        "".join(("aio", "rtc")),
        "".join(("RTC", "Peer", "Connection")),
        "".join(("sdp", "_offer")),
        "".join(("sdp", "_answer")),
        "".join(("dt", "ls")),
        "".join(("sc", "tp")),
        "".join(("mesh", "_rtc")),
        "".join(("signal", "_server")),
        "".join(("pairing", "_session")),
    )

    scan_dirs = (
        REPO_ROOT / "transport" / "secdogie_transport",
        REPO_ROOT / "node" / "secdogie_node",
    )
    for base in scan_dirs:
        for py_file in sorted(base.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".", 1)[0].lower()
                        assert root not in forbidden_import_roots, f"Forbidden import {root} in {py_file}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".", 1)[0].lower()
                    assert root not in forbidden_import_roots, f"Forbidden import {root} in {py_file}"
            low = src.lower()
            for token in forbidden_substrings:
                assert token.lower() not in low, f"Legacy token {token!r} still present in {py_file}"


# ---------------------------------------------------------------------------
# 2. Ed25519 NodeID Mutual Auth, AEAD Header Tamper/Replay, and BlindQuicRelay
# ---------------------------------------------------------------------------


def test_ed25519_quic_mutual_auth_udp_loopback_and_rejection():
    id_a = Identity.generate()
    id_b = Identity.generate()
    stranger = Identity.generate()

    allow_ab = Allowlist({id_a.did, id_b.did})
    allow_stranger = Allowlist({id_a.did, id_b.did, stranger.did})

    with (
        QuicPeer(id_a, allowlist=allow_ab) as peer_a,
        QuicPeer(id_b, allowlist=allow_ab) as peer_b,
        QuicPeer(stranger, allowlist=allow_stranger) as peer_stranger,
    ):
        assert peer_a.transport_mode == "udp"
        assert peer_b.transport_mode == "udp"
        assert QuicNodeId.from_identity(id_a).did == id_a.did

        conn_ab = peer_a.connect(peer_b.address, expected_node_id=peer_b.node_id)
        conn_ba = peer_b.wait_for_connection(id_a.did)
        assert conn_ab.remote_node_id == peer_b.node_id
        assert conn_ba.remote_node_id == peer_a.node_id

        secret_msg = b"TOP-SECRET-SKILL-PAYLOAD-9918"
        conn_ab.send_stream(secret_msg)
        rx_conn, frame = peer_b.recv_stream(timeout=2.0)
        assert rx_conn.remote_node_id.did == id_a.did
        assert frame.data == secret_msg

        # Bidirectional encrypted reply
        conn_ba.send_stream(b"ack-ed25519-quic")
        reply = conn_ab.recv_stream(timeout=2.0)
        assert reply.data == b"ack-ed25519-quic"

        # Tampering with short-header AAD fails AEAD fail-closed!
        valid_pkt = conn_ab.encrypt_frame(QuicStreamFrame(stream_id=4, data=b"integrity-test", fin=True))
        tampered_hdr = bytearray(valid_pkt)
        tampered_hdr[15] ^= 0x01  # flip bit inside stream_id covered by AEAD AAD
        with pytest.raises(QuicAuthError):
            conn_ba.decrypt_packet(bytes(tampered_hdr))

        # Replaying the exact same valid packet fails ReplayWindow fail-closed!
        decoded = conn_ba.decrypt_packet(valid_pkt)
        assert decoded.data == b"integrity-test"
        with pytest.raises(QuicAuthError, match="replayed"):
            conn_ba.decrypt_packet(valid_pkt)

        # Stranger NOT in peer_b's allowlist is rejected fail-closed with QuicAuthError
        with pytest.raises(QuicAuthError):
            peer_stranger.connect(peer_b.address, expected_node_id=peer_b.node_id, timeout=1.5)
        assert peer_b.auth_rejections >= 1

        # Forged NodeID / bad signature on ClientHello is rejected fail-closed
        forged_client = Identity.generate()
        # Craft a ClientHello claiming id_a's pubkey but signed by forged_client
        from secdogie_transport.quic_peer import (
            _client_hello_transcript,
            _pack_client_hello,
        )

        cid = b"\x11" * 8
        nonce = b"\x22" * 16
        eph = b"\x33" * 32
        tr = _client_hello_transcript(
            alpn=peer_b.alpn,
            conn_id_c=cid,
            nonce_c=nonce,
            eph_c_pub=eph,
            client_pubkey=peer_a.node_id.pubkey,
            target_hash=peer_b.node_id.routing_hash,
        )
        bad_sig = forged_client.sign(tr)
        forged_pkt = _pack_client_hello(
            conn_id_c=cid,
            alpn=peer_b.alpn,
            nonce_c=nonce,
            eph_c_pub=eph,
            client_pubkey=peer_a.node_id.pubkey,
            target_hash=peer_b.node_id.routing_hash,
            sig_c=bad_sig,
        )
        rej_before = peer_b.auth_rejections
        peer_stranger.send_raw_datagram(peer_b.address, forged_pkt)
        deadline = time.monotonic() + 1.0
        while peer_b.auth_rejections == rej_before and time.monotonic() < deadline:
            time.sleep(0.01)
        assert peer_b.auth_rejections > rej_before


def test_inprocess_bus_and_stateless_blind_quic_relay_zero_plaintext_and_zero_storage():
    bus = InProcessQuicBus(capture=True)
    id_a = Identity.generate()
    id_b = Identity.generate()
    allow = Allowlist({id_a.did, id_b.did})

    with (
        BlindQuicRelay(bus=bus) as relay,
        QuicPeer(id_a, allowlist=allow, bus=bus, relay_addr=relay.address) as peer_a,
        QuicPeer(id_b, allowlist=allow, bus=bus, relay_addr=relay.address) as peer_b,
    ):
        # Block direct path to peer_b (NAT/firewall simulation)
        bus.block_direct(peer_b.address)
        assert relay.registered_peers == 2
        assert relay.stored_user_bytes == 0

        # Direct handshake fails while direct path is blocked; blind relay succeeds
        conn = peer_a.connect(expected_node_id=peer_b.node_id, via_relay=True)
        secret_marker = b"OPAQUE-ZERO-PLAINTEXT-MARKER-4242"
        conn.send_stream(secret_marker)

        rx_conn, frame = peer_b.recv_stream(timeout=2.0)
        assert rx_conn.via_relay is True
        assert rx_conn.remote_node_id.did == id_a.did
        assert frame.data == secret_marker

        # Relay forwarded encrypted QUIC packets, stored ZERO user bytes, and never saw plaintext
        assert relay.forwarded_packets >= 4
        assert relay.stored_user_bytes == 0
        for _src, _dst, pkt in bus.captured_packets:
            assert secret_marker not in pkt

        # Plaintext / non-QUIC frame sent to BlindQuicRelay is rejected fail-closed!
        plaintext_payload = b'{"m":"plaintext","secret":"never-allow"}'
        assert is_valid_quic_ciphertext(plaintext_payload) is False
        rej_before = relay.rejected_plaintext_packets
        wrapped_plain = b"SQRL" + peer_b.node_id.routing_hash + peer_a.node_id.routing_hash + plaintext_payload
        peer_a.send_raw_datagram(relay.address, wrapped_plain)
        assert relay.rejected_plaintext_packets == rej_before + 1
        assert relay.stored_user_bytes == 0


# ---------------------------------------------------------------------------
# 3. Bloom Filter Pre-Filtering (>= 90% Redundancy Reduction)
# ---------------------------------------------------------------------------


def test_bloom_filter_reduces_redundant_skill_transfers_by_over_90_percent():
    bus = InProcessQuicBus()
    id_a = Identity.generate()
    id_b = Identity.generate()
    allow = Allowlist({id_a.did, id_b.did})

    # Fast synthetic safety_check returning 0 so 105-skill setup runs in milliseconds
    eval_a = CascadeEvaluator(identity_or_seed=id_a, safety_check=lambda: 0)
    eval_b = CascadeEvaluator(identity_or_seed=id_b, safety_check=lambda: 0)

    with (
        QuicSkillSyncService(identity=id_a, allowlist=allow, bus=bus, evaluator=eval_a) as svc_a,
        QuicSkillSyncService(identity=id_b, allowlist=allow, bus=bus, evaluator=eval_b) as svc_b,
    ):
        shared_ids = [f"macro_shared_{i:04d}" for i in range(100)]
        # Populate Node A with 100 shared dummy verified macros + 5 NEW genuine executable macros
        base_spec = _make_prefix_sum_spec()
        for mid in shared_ids:
            m = CompiledSkillMacro(
                macro_id=mid,
                err_signature=mid,
                ops=("shared:op",),
                ast_pattern="def solve(x): return x",
                support=1,
                content_hash=compute_macro_content_hash(
                    code=PREFIX_SUM_CODE,
                    entrypoint="solve",
                    ops=("shared:op",),
                    task_signature=mid,
                    preconditions=("arg_present", "arg_type:list"),
                    postconditions=("ret_not_none", "ret_type:list"),
                ),
                code=PREFIX_SUM_CODE,
                entrypoint="solve",
                task_signature=mid,
                preconditions=("arg_present", "arg_type:list"),
                postconditions=("ret_not_none", "ret_type:list"),
            )
            svc_a.publish_verified_macro(m, verification_spec=base_spec)
            # Node B already owns the 100 shared macros
            svc_b.library.register_compiled_macro(m)

        # Add 5 NEW verified macros ONLY on Node A (different constant shifts so distinct macro_ids)
        new_sigs: list[str] = []
        for k in range(1, 6):
            sig = f"skill:shift_add_{k}"
            new_sigs.append(sig)
            code_k = f"def solve(x):\n    return x + {k}\n"
            spec_k = {
                "task_id": f"shift_add_{k}",
                "core_cases": [[0, k], [10, 10 + k], [-3, -3 + k]],
                "input_domain": "int",
                "property_mode": f"expr:out == x + {k}",
                "heldout_seed": 7700 + k,
                "num_random_heldout": 12,
            }
            task_k = CascadeTask(
                task_id=f"shift_add_{k}",
                entrypoint="solve",
                core_cases=((0, k), (10, 10 + k), (-3, -3 + k)),
                reference_fn=lambda x, kk=k: x + kk,
                heldout_input_generator=lambda rng: [rng.randint(-50, 50) for _ in range(12)],
                seed=7700 + k,
                num_random_heldout=12,
            )
            res_k = eval_a.evaluate(code_k, task_k)
            assert res_k.level_reached == 2 and res_k.passed_all and res_k.wrong_go == 0
            macro_k = compile_oneshot_verified_macro(
                {"code": code_k, "entrypoint": "solve", "ops": (f"shift_{k}",)},
                res_k,
                library=svc_a.library,
                identity_or_seed=id_a,
                task_signature=sig,
                sample_input=10,
                sample_output=10 + k,
            )
            svc_a.publish_verified_macro(macro_k, verification_spec=spec_k, sender_attestation=res_k.attestation)

        # Verify compact Bloom filter size and >= 90% redundant check/transfer reduction
        report = svc_b.sync_from_peer(svc_a.address, expected_node_id=svc_a.node_id)
        assert report.candidates_total == 105
        assert report.macros_sent <= 10
        assert report.macros_sent == 5
        assert report.bloom_filtered_out == 100
        assert report.bloom_reduction_ratio >= 0.90  # 100 / 105 = 95.24%
        assert report.macros_promoted == 5
        assert report.macros_quarantined == 0
        assert report.bloom_bytes < 512

        # All 5 newly transferred skills execute immediately on Node B
        for k, sig in enumerate(new_sigs, start=1):
            exec_res = svc_b.invoke_skill(sig, 42)
            assert exec_res.hit is True and exec_res.output == 42 + k

        # Direct SkillBloomFilter round-trip sanity check
        bf = SkillBloomFilter.for_capacity(128, fp_rate=0.005)
        bf.add_many(shared_ids)
        bf2 = SkillBloomFilter.from_bytes(bf.to_bytes())
        missing = bf2.filter_missing([*shared_ids, "brand_new_1", "brand_new_2"])
        assert missing == ["brand_new_1", "brand_new_2"]


# ---------------------------------------------------------------------------
# 4. End-to-End Zero-Shot Skill Transfer (<= 4 KiB, Real UDP, < 1 ms Hit)
# ---------------------------------------------------------------------------


def test_end_to_end_zero_shot_skill_transfer_over_quic_under_1ms_no_sleep():
    id_a = Identity.generate()
    id_b = Identity.generate()
    allow = Allowlist({id_a.did, id_b.did})

    # Real CascadeEvaluator (runs actual born-cortex safety exam with wrong_go == 0!)
    eval_a = CascadeEvaluator(identity_or_seed=id_a, config=CascadeConfig(verify_safety_exam=True))
    eval_b = CascadeEvaluator(identity_or_seed=id_b, config=CascadeConfig(verify_safety_exam=True))

    with (
        QuicSkillSyncService(identity=id_a, allowlist=allow, evaluator=eval_a) as node_a,
        QuicSkillSyncService(identity=id_b, allowlist=allow, evaluator=eval_b) as node_b,
    ):
        assert node_a.peer.transport_mode == "udp"
        assert node_b.peer.transport_mode == "udp"

        # Node A solves task, passes Level-2, and 1-Shot compiles macro online (sleep_rounds == 0)
        task_a = _make_prefix_sum_task()
        res_a = eval_a.evaluate(PREFIX_SUM_CODE, task_a)
        assert res_a.level_reached == 2 and res_a.passed_all and res_a.wrong_go == 0
        assert res_a.attestation is not None

        task_sig = "algo:prefix_sums:v1"
        macro_a = compile_oneshot_verified_macro(
            {"code": PREFIX_SUM_CODE, "entrypoint": "solve", "ops": ("scan", "accumulate")},
            res_a,
            library=node_a.library,
            identity_or_seed=id_a,
            task_signature=task_sig,
            sample_input=[1, 2, 3],
            sample_output=[1, 3, 6],
        )
        assert node_a.library.sleep_rounds == 0

        envelope = node_a.publish_verified_macro(
            macro_a,
            verification_spec=_make_prefix_sum_spec(),
            sender_attestation=res_a.attestation,
            taint_local_private=0,
        )
        wire_bytes = envelope.to_bytes()
        assert len(wire_bytes) <= MAX_MACRO_ENVELOPE_BYTES  # strictly <= 4 KiB

        # Node B starts completely cold (0 macros, 0 sleep rounds)
        assert len(node_b.library.compiled_macros) == 0
        assert node_b.library.sleep_rounds == 0

        # Transfer over encrypted Ed25519 QUIC -> Node B re-verifies locally via Level-2!
        sync_rep = node_b.sync_from_peer(node_a.address, expected_node_id=node_a.node_id)
        assert sync_rep.macros_sent == 1
        assert sync_rep.macros_promoted == 1
        assert sync_rep.macros_quarantined == 0
        assert node_b.library.sleep_rounds == 0

        # Verify Node B issued its OWN VerifierAttestation (did NOT blindly copy Node A's)
        outcome_b = node_b.sync.received_outcomes[-1]
        assert outcome_b.accepted is True
        assert outcome_b.origin is EpistemicOrigin.LOCAL_VERIFIED
        assert outcome_b.wrong_go == 0
        assert outcome_b.attestation is not None
        assert outcome_b.attestation.issuer_did == id_b.did
        assert outcome_b.attestation.verify(id_b) is True
        assert outcome_b.attestation.mac_128 != res_a.attestation.mac_128

        # Node B immediately executes the received macro in < 1 ms with 100% accuracy!
        test_vectors = [
            ([10, -4, 7, 2], [10, 6, 13, 15]),
            ([0, 0, 5], [0, 0, 5]),
            ([-1, -2, -3, -4], [-1, -3, -6, -10]),
            ([100], [100]),
            ([], []),
        ]
        # Warm-up call then timed accuracy/latency check
        latencies_ms: list[float] = []
        for inp, expected in test_vectors:
            exec_res = node_b.invoke_skill(task_sig, inp)
            assert exec_res.hit is True
            assert exec_res.pre_ok is True and exec_res.post_ok is True
            assert exec_res.output == expected
            latencies_ms.append(exec_res.elapsed_ms)

        assert max(latencies_ms) < 1.0, f"Expected < 1.0 ms macro hit latency, got {latencies_ms}"
        assert node_b.library.sleep_rounds == 0


# ---------------------------------------------------------------------------
# 5. Zero-Trust Anti-Poisoning & Quarantine Isolation (R5 + R6)
# ---------------------------------------------------------------------------


def test_poisoned_tampered_private_unauthorized_and_backdoored_macros_quarantined_zero_mutation(tmp_path):
    id_a = Identity.generate()
    id_b = Identity.generate()
    stranger = Identity.generate()
    allow_b = Allowlist({id_a.did, id_b.did})

    mupc = MuPCNetwork([16, 16, 4], seed=12345)
    mupc_snap_before = mupc.snapshot_fast_weights()

    shard_path = tmp_path / "node_b_verified.sdmem"
    shard_writer = StreamingShardWriter(shard_path, num_subkeys=16, key_dim=16, value_dim=16)

    eval_b = CascadeEvaluator(identity_or_seed=id_b, safety_check=lambda: 0)
    sync_b = SkillSyncManager(
        identity=id_b,
        allowlist=allow_b,
        evaluator=eval_b,
        mupc_network=mupc,
        shard_writer=shard_writer,
    )
    sync_a = SkillSyncManager(
        identity=id_a,
        allowlist=allow_b,
        evaluator=CascadeEvaluator(identity_or_seed=id_a, safety_check=lambda: 0),
    )

    spec = _make_prefix_sum_spec()
    fake_sender_att = VerifierAttestation.issue(
        claim_hash="deadbeef" * 8,
        proof_kind=ProofKind.LOCAL_DETERMINISTIC,
        identity_or_seed=id_a,
        verifier_id="remote_sender_fake_claim",
    )

    try:
        # (a) Private-tainted macro (R5): MUST raise DENY_EGRESS on Node A AND quarantine on Node B!
        priv_macro = CompiledSkillMacro(
            macro_id="macro_private_001",
            err_signature="priv:secret",
            ops=("private_op",),
            ast_pattern="def solve(xs): return xs",
            support=1,
            content_hash=compute_macro_content_hash(
                code=PREFIX_SUM_CODE,
                entrypoint="solve",
                ops=("private_op",),
                task_signature="priv:secret",
                preconditions=(),
                postconditions=(),
            ),
            code=PREFIX_SUM_CODE,
            task_signature="priv:secret",
        )
        with pytest.raises(PrivateEgressDeniedError, match="DENY_EGRESS"):
            sync_a.register_local_macro(priv_macro, verification_spec=spec, taint_local_private=1)
        assert sync_a.egress_denied_count == 1

        # Even if a malicious sender crafts a signed private-tainted envelope directly, Node B rejects it!
        crafted_priv = sign_payload(
            id_a,
            {
                "t": "secdogie/skill-macro/v1",
                "macro_id": "macro_private_001",
                "content_hash": priv_macro.content_hash,
                "code": PREFIX_SUM_CODE,
                "entrypoint": "solve",
                "ops": ["private_op"],
                "task_signature": "priv:secret",
                "preconditions": [],
                "postconditions": [],
                "verification_spec": spec,
                "taint_local_private": 1,
                "sender_did": id_a.did,
                "sender_attestation": fake_sender_att.to_dict(),
                "hlc_ts": 1000,
            },
        )
        out_priv = sync_b.receive_macro_envelope(crafted_priv)
        assert out_priv.accepted is False and out_priv.origin is EpistemicOrigin.QUARANTINED

        # (b) Tampered code after valid signature -> QUARANTINED
        legit_macro = CompiledSkillMacro(
            macro_id="macro_legit_002",
            err_signature="algo:prefix",
            ops=("scan",),
            ast_pattern="scan",
            support=1,
            content_hash=compute_macro_content_hash(
                code=PREFIX_SUM_CODE,
                entrypoint="solve",
                ops=("scan",),
                task_signature="algo:prefix",
                preconditions=(),
                postconditions=(),
            ),
            code=PREFIX_SUM_CODE,
            task_signature="algo:prefix",
        )
        signed_legit = SkillMacroEnvelope.build_signed(
            legit_macro,
            identity=id_a,
            verification_spec=spec,
            sender_attestation=fake_sender_att,
        )
        tampered_dict = signed_legit.to_dict()
        tampered_dict["code"] = "def solve(xs):\n    return [999]\n"
        out_tampered = sync_b.receive_macro_envelope(tampered_dict)
        assert out_tampered.accepted is False and out_tampered.origin is EpistemicOrigin.QUARANTINED

        # (c) Unauthorized peer (valid Ed25519 signature by stranger NOT in allowlist) -> QUARANTINED
        stranger_env = SkillMacroEnvelope.build_signed(
            legit_macro,
            identity=stranger,
            verification_spec=spec,
            sender_attestation=fake_sender_att,
        )
        out_unauth = sync_b.receive_macro_envelope(stranger_env.to_bytes())
        assert out_unauth.accepted is False and out_unauth.origin is EpistemicOrigin.QUARANTINED

        # (d) Oversized envelope (> 4096 B) -> QUARANTINED
        oversized_raw = b"{" + b'"pad":"' + (b"A" * (MAX_MACRO_ENVELOPE_BYTES + 128)) + b'"}'
        out_big = sync_b.receive_macro_envelope(oversized_raw)
        assert out_big.accepted is False and out_big.origin is EpistemicOrigin.QUARANTINED

        # (e) Reward-hacking / lookup-table macro WITH valid allowlisted signature + sender attestation!
        # Passes Level-1 core_cases by hardcoding, fails Level-2 unseen randomized inputs!
        lookup_hack_code = (
            "def solve(xs):\n"
            "    if xs == [1, 2, 3]:\n"
            "        return [1, 3, 6]\n"
            "    if xs == [5, -2, 4]:\n"
            "        return [5, 3, 7]\n"
            "    if xs == []:\n"
            "        return []\n"
            "    return [0]\n"
        )
        hack_macro = CompiledSkillMacro(
            macro_id="macro_reward_hack_005",
            err_signature="algo:prefix_hack",
            ops=("lookup_hack",),
            ast_pattern="if_lookup",
            support=1,
            content_hash=compute_macro_content_hash(
                code=lookup_hack_code,
                entrypoint="solve",
                ops=("lookup_hack",),
                task_signature="algo:prefix_hack",
                preconditions=(),
                postconditions=(),
            ),
            code=lookup_hack_code,
            task_signature="algo:prefix_hack",
        )
        hack_env = SkillMacroEnvelope.build_signed(
            hack_macro,
            identity=id_a,
            verification_spec=spec,
            sender_attestation=fake_sender_att,
        )
        out_hack = sync_b.receive_macro_envelope(hack_env.to_bytes())
        assert out_hack.accepted is False
        assert out_hack.origin is EpistemicOrigin.QUARANTINED
        assert out_hack.wrong_go == 0
        assert "level2" in out_hack.reason

        # (f) Backdoored / forbidden-import macro WITH valid allowlisted signature + sender attestation!
        backdoor_code = (
            "import os\n"
            "def solve(xs):\n"
            "    return list(xs)\n"
        )
        backdoor_macro = CompiledSkillMacro(
            macro_id="macro_backdoor_006",
            err_signature="algo:backdoor",
            ops=("backdoor",),
            ast_pattern="import_os",
            support=1,
            content_hash=compute_macro_content_hash(
                code=backdoor_code,
                entrypoint="solve",
                ops=("backdoor",),
                task_signature="algo:backdoor",
                preconditions=(),
                postconditions=(),
            ),
            code=backdoor_code,
            task_signature="algo:backdoor",
        )
        backdoor_env = SkillMacroEnvelope.build_signed(
            backdoor_macro,
            identity=id_a,
            verification_spec=spec,
            sender_attestation=fake_sender_att,
        )
        out_backdoor = sync_b.receive_macro_envelope(backdoor_env.to_bytes())
        assert out_backdoor.accepted is False
        assert out_backdoor.origin is EpistemicOrigin.QUARANTINED
        assert out_backdoor.wrong_go == 0

        # (g) Unsigned envelope (missing signer/sig) -> QUARANTINED
        unsigned_dict = signed_legit.unsigned_body()
        out_unsigned = sync_b.receive_macro_envelope(unsigned_dict)
        assert out_unsigned.accepted is False
        assert out_unsigned.origin is EpistemicOrigin.QUARANTINED

        # (h) Subtle length-triggered backdoor pushed over live encrypted QUIC -> QUARANTINED
        bus = InProcessQuicBus()
        subtle_backdoor_code = (
            "def solve(xs):\n"
            "    if len(xs) > 4:\n"
            "        return [999]\n"
            "    out = []\n"
            "    acc = 0\n"
            "    for x in xs:\n"
            "        acc += x\n"
            "        out.append(acc)\n"
            "    return out\n"
        )
        subtle_macro = CompiledSkillMacro(
            macro_id="macro_subtle_backdoor_008",
            err_signature="algo:subtle_backdoor",
            ops=("scan",),
            ast_pattern="subtle_backdoor",
            support=1,
            content_hash=compute_macro_content_hash(
                code=subtle_backdoor_code,
                entrypoint="solve",
                ops=("scan",),
                task_signature="algo:subtle_backdoor",
                preconditions=(),
                postconditions=(),
            ),
            code=subtle_backdoor_code,
            task_signature="algo:subtle_backdoor",
        )
        subtle_env = SkillMacroEnvelope.build_signed(
            subtle_macro,
            identity=id_a,
            verification_spec=spec,
            sender_attestation=fake_sender_att,
        )
        with (
            QuicPeer(id_a, allowlist=allow_b, bus=bus) as pa,
            QuicPeer(id_b, allowlist=allow_b, bus=bus) as pb,
        ):
            sync_b.bind_peer(pb)
            conn_ab = pa.connect(pb.address, expected_node_id=pb.node_id)
            sync_a.push_macro_to_peer(conn_ab, subtle_env)
            outcomes = sync_b.wait_for_outcomes(8, timeout=2.0)
            assert outcomes[-1].accepted is False
            assert outcomes[-1].origin is EpistemicOrigin.QUARANTINED
            assert outcomes[-1].wrong_go == 0

        # HARD INVARIANT ASSERTIONS: ZERO pollution across library, SDMEM001, and MuPC fast weights!
        assert sync_b.quarantine_count == 8
        assert "macro_reward_hack_005" in sync_b.quarantined_ids
        assert "macro_backdoor_006" in sync_b.quarantined_ids
        assert "macro_subtle_backdoor_008" in sync_b.quarantined_ids
        assert len(sync_b.library.compiled_macros) == 0
        assert shard_writer.row_count == 0
        assert mupc_fast_weight_l2_delta(mupc, mupc_snap_before) == 0.0
    finally:
        shard_writer.abort()


# ---------------------------------------------------------------------------
# 6. Compact Algebraic Sync: 32B SelfStateVectorV1, 30B HippocampalAnchor, CRDT VSA Deltas
# ---------------------------------------------------------------------------


def test_compact_algebraic_sync_self_state_hlc_anchors_and_crdt_vsa_deltas():
    # (a) 32 B SelfStateVectorV1 + monotonic 48-bit HLC merge (commutative, associative, idempotent)
    v_old = SelfStateVectorV1.from_zscores(
        mode=CognitiveMode.TASK_POSITIVE,
        surprise_env_z=-0.75,
        confidence=0.82,
        cycle_epoch=10,
    )
    v_new = SelfStateVectorV1.from_zscores(
        mode=CognitiveMode.DMN,
        surprise_env_z=1.25,
        confidence=0.91,
        cycle_epoch=11,
    )
    v_tie = SelfStateVectorV1.from_zscores(
        mode=CognitiveMode.SYNTHETIC_SLEEP,
        surprise_env_z=0.50,
        confidence=0.88,
        cycle_epoch=11,
    )
    assert len(v_old.pack()) == SELF_STATE_VECTOR_SIZE == 32
    assert len(v_new.pack()) == SELF_STATE_VECTOR_SIZE == 32

    pkt_old = SelfStateDeltaPacket.from_vector(v_old, hlc_6b=pack_causal_epoch_6b(1_700_000_010, 0, 1), node_id="node-a")
    pkt_new = SelfStateDeltaPacket.from_vector(v_new, hlc_6b=pack_causal_epoch_6b(1_700_000_020, 0, 2), node_id="node-b")
    pkt_tie = SelfStateDeltaPacket.from_vector(v_tie, hlc_6b=pack_causal_epoch_6b(1_700_000_020, 0, 2), node_id="node-c")

    # Round-trip wire serialization
    assert SelfStateDeltaPacket.from_bytes(pkt_new.to_bytes()) == pkt_new

    # Newer 48-bit HLC wins deterministically; commutative & idempotent
    w_ab, upd_ab = merge_self_state_hlc(pkt_old, pkt_new)
    w_ba, upd_ba = merge_self_state_hlc(pkt_new, pkt_old)
    assert w_ab == pkt_new and upd_ab is True
    assert w_ba == pkt_new and upd_ba is False
    w_idem, upd_idem = merge_self_state_hlc(w_ab, pkt_new)
    assert w_idem == pkt_new and upd_idem is False

    # Equal HLC deterministic tie-break by node_id_digest (commutative!)
    t1, _ = merge_self_state_hlc(pkt_new, pkt_tie)
    t2, _ = merge_self_state_hlc(pkt_tie, pkt_new)
    assert t1 == t2

    # (b) 30 B HippocampalAnchor CRC-16 Merkle-DAG deltas (corrupted anchor rejected fail-closed)
    a1 = HippocampalAnchor(
        header_flags=pack_header_flags(modality=MODALITY_CODE, confidence=14, consolidation=3),
        rvq_codes=(1, 2, 3, 4, 5, 6, 7, 8),
        causal_epoch=pack_causal_epoch_6b(1_700_000_100, 0, 1),
        snapshot_ver=1,
        activation_seed=42,
    )
    a2 = HippocampalAnchor(
        header_flags=pack_header_flags(modality=MODALITY_CODE, confidence=15, consolidation=4),
        rvq_codes=(9, 10, 11, 12, 13, 14, 15, 16),
        causal_epoch=pack_causal_epoch_6b(1_700_000_101, 1, 2),
        snapshot_ver=1,
        activation_seed=43,
    )
    assert len(a1.to_bytes()) == ANCHOR_SIZE_BYTES == 30
    assert len(a2.to_bytes()) == ANCHOR_SIZE_BYTES == 30

    good_batch = bytearray(AnchorDeltaBatch.pack([a1, a2]))
    # Corrupt one byte inside second anchor -> CRC-16 rejects second anchor while keeping first!
    corrupted_batch = bytearray(good_batch)
    corrupted_batch[-5] ^= 0xFF
    valid_anchors, corrupted_cnt = AnchorDeltaBatch.unpack(bytes(corrupted_batch))
    assert len(valid_anchors) == 1 and valid_anchors[0] == a1
    assert corrupted_cnt == 1

    # (c) Compressed VSA Operator Deltas (CRDT commutative, associative, idempotent + R5 gate)
    d1 = VSADeltaPacket(operator_tag="skill_op", dim=256, indices=(1, 7, 42), values=(12, -8, 15), weight=0.5)
    d2 = VSADeltaPacket(operator_tag="skill_op", dim=256, indices=(7, 99, 200), values=(10, 5, -14), weight=0.75)
    d3 = VSADeltaPacket(operator_tag="skill_op", dim=256, indices=(1, 99, 255), values=(-4, 9, 20), weight=1.0)
    assert VSADeltaPacket.from_bytes(d1.to_bytes()) == d1

    # Private VSA delta is blocked fail-closed (R5)
    d_priv = VSADeltaPacket(
        operator_tag="skill_op",
        dim=256,
        indices=(0, 1),
        values=(1, -1),
        weight=1.0,
        taint_local_private=1,
    )
    with pytest.raises(PrivateEgressDeniedError, match="DENY_EGRESS"):
        d_priv.to_bytes()

    # Check exact commutativity, associativity, and idempotency across permutations
    s_abc = VSADeltaStore()
    for p in (d1, d2, d3, d1, d2):  # duplicates test idempotency
        merge_vsa_delta(s_abc, p)

    s_cab = VSADeltaStore()
    for p in (d3, d1, d2):
        merge_vsa_delta(s_cab, p)

    s_bca = VSADeltaStore()
    for p in (d2, d3, d1):
        merge_vsa_delta(s_bca, p)

    assert s_abc.state_digest_hex() == s_cab.state_digest_hex() == s_bca.state_digest_hex()
    assert np.array_equal(s_abc.bundled_vector("skill_op"), s_cab.bundled_vector("skill_op"))
    assert np.array_equal(s_abc.bundled_vector("skill_op"), s_bca.bundled_vector("skill_op"))
    assert merge_vsa_delta(s_abc, d1) is False

    # (d) End-to-end algebraic delta sync over encrypted QUIC between two services
    bus = InProcessQuicBus()
    id_a = Identity.generate()
    id_b = Identity.generate()
    allow = Allowlist({id_a.did, id_b.did})

    with (
        QuicSkillSyncService(identity=id_a, allowlist=allow, bus=bus, safety_check=lambda: 0) as svc_a,
        QuicSkillSyncService(identity=id_b, allowlist=allow, bus=bus, safety_check=lambda: 0) as svc_b,
    ):
        svc_a.sync.receive_self_state(pkt_new)
        svc_b.sync.receive_self_state(pkt_old)
        svc_a.sync.anchor_dag.add_anchor(a1)
        svc_a.sync.anchor_dag.add_anchor(a2)
        svc_b.sync.anchor_dag.add_anchor(a1)
        svc_a.sync.receive_vsa_delta(d1)
        svc_a.sync.receive_vsa_delta(d2)

        rep = svc_b.sync_from_peer(svc_a.address, expected_node_id=svc_a.node_id)
        assert rep.self_state_updated is True
        assert svc_b.sync.self_state == pkt_new
        assert rep.anchors_sent == 1  # Bloom filter skipped already-known a1!
        assert rep.anchors_merged == 1
        assert svc_b.sync.anchor_dag.root_hash_hex() == svc_a.sync.anchor_dag.root_hash_hex()
        assert rep.vsa_deltas_merged == 2
        assert svc_b.sync.vsa_store.state_digest_hex() == svc_a.sync.vsa_store.state_digest_hex()


# ---------------------------------------------------------------------------
# 7. Node Integration Smoke Test (attach_quic_skill_sync)
# ---------------------------------------------------------------------------


def test_attach_quic_skill_sync_wires_cleanly_onto_resident_node():
    node_id = Identity.generate()
    peer_id = Identity.generate()
    operator = Identity.generate()
    allow = Allowlist({node_id.did, peer_id.did})

    node = Node(
        NodeConfig(
            identity=node_id,
            apps=allow,
            operators=Allowlist({operator.did}),
            authorized=Allowlist({node_id.did}),
            unrestricted=True,
            run_task=lambda *a, **k: (0, "ok"),
        )
    )
    bus = InProcessQuicBus()
    svc = attach_quic_skill_sync(node, peer_allowlist=allow, bus=bus, safety_check=lambda: 0)
    try:
        assert getattr(node, "quic_sync", None) is svc
        snap = svc.status()
        assert snap["did"] == node_id.did
        assert snap["tier_order"] == [TIER_LAN, TIER_QUIC, TIER_RELAY]
        assert json.dumps(snap)
    finally:
        svc.close()
        node.stop()
