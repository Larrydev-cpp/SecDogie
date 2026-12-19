"""Node-level wiring for Ed25519 QUIC P2P transport & zero-file verified skill sync.

Connects ``QuicPeer`` (Iroh-model Ed25519 NodeID QUIC + stateless blind relay
fallback), ``HybridTunnel`` (``TIER_LAN -> TIER_QUIC -> TIER_RELAY``), and
``SkillSyncManager`` (Bloom-filtered ``<= 4 KiB`` skill envelopes with mandatory
local ``CascadeEvaluator`` Level-2 re-verification) onto resident ``Node``
instances without altering existing operator dialogue or supervisor behavior.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from secdogie_citadel.cortex.cascade_evaluator import CascadeConfig, CascadeEvaluator, CascadeTask
from secdogie_citadel.mind.abstraction_library import (
    AbstractionLibrary,
    CompiledSkillMacro,
    MacroExecutionResult,
)
from secdogie_identity import Allowlist, Identity, require_trust
from secdogie_life.hlc import MerkleAnchorDAG
from secdogie_life.skill_sync import (
    SkillMacroEnvelope,
    SkillSyncManager,
    SyncRoundReport,
)
from secdogie_transport.hybrid_tunnel import (
    TIER_LAN,
    TIER_ORDER,
    TIER_QUIC,
    TIER_RELAY,
    HybridTunnel,
)
from secdogie_transport.quic_peer import (
    ALPN_SKILL_SYNC,
    InProcessQuicBus,
    QuicConnection,
    QuicNodeId,
    QuicPeer,
)


class QuicSkillSyncService:
    """Self-contained Ed25519 QUIC + zero-trust ``SkillSyncManager`` service for a ``Node``."""

    def __init__(
        self,
        *,
        identity: Identity,
        allowlist: Allowlist,
        host: str = "127.0.0.1",
        port: int = 0,
        alpn: str = ALPN_SKILL_SYNC,
        bus: InProcessQuicBus | None = None,
        relay_addr: tuple[str, int] | None = None,
        library: AbstractionLibrary | None = None,
        evaluator: CascadeEvaluator | None = None,
        mupc_network: Any | None = None,
        shard_writer: Any | None = None,
        anchor_dag: MerkleAnchorDAG | None = None,
        task_registry: dict[str, CascadeTask] | None = None,
        safety_check: Callable[[], int] | None = None,
        cascade_config: CascadeConfig | None = None,
    ) -> None:
        self.identity = identity
        self.allowlist = require_trust(allowlist, "QuicSkillSyncService allowlist")
        self.peer = QuicPeer(
            identity,
            allowlist=self.allowlist,
            host=host,
            port=port,
            alpn=alpn,
            bus=bus,
            relay_addr=relay_addr,
        )
        self.sync = SkillSyncManager(
            identity=identity,
            allowlist=self.allowlist,
            library=library,
            evaluator=evaluator,
            peer=self.peer,
            mupc_network=mupc_network,
            shard_writer=shard_writer,
            anchor_dag=anchor_dag,
            task_registry=task_registry,
            safety_check=safety_check,
            cascade_config=cascade_config,
        )
        self.tunnel = HybridTunnel(
            senders={
                TIER_LAN: self._send_tunnel_direct,
                TIER_QUIC: self._send_tunnel_direct,
                TIER_RELAY: self._send_tunnel_relay,
            },
            require_e2ee_on_relay=True,
        )
        self._peer_addrs: dict[str, tuple[str, int]] = {}

    @property
    def address(self) -> tuple[str, int]:
        return self.peer.address

    @property
    def node_id(self) -> QuicNodeId:
        return self.peer.node_id

    @property
    def library(self) -> AbstractionLibrary:
        return self.sync.library

    def register_peer_address(self, peer_did: str, addr: tuple[str, int]) -> None:
        self._peer_addrs[str(peer_did)] = (str(addr[0]), int(addr[1]))

    def _send_tunnel_direct(self, peer_did: str, frame: dict) -> tuple[bool, int | None, str]:
        t0 = time.perf_counter()
        conn = self.peer.connection_for(peer_did)
        if conn is None or conn.is_closed:
            addr = self._peer_addrs.get(peer_did)
            if addr is None:
                return False, None, "peer address unknown"
            conn = self.peer.connect(addr, expected_node_id=peer_did, via_relay=False)
        raw = str(frame.get("payload", "")).encode("utf-8")
        conn.send_stream(raw)
        return True, max(0, int((time.perf_counter() - t0) * 1000.0)), ""

    def _send_tunnel_relay(self, peer_did: str, frame: dict) -> tuple[bool, int | None, str]:
        if self.peer.relay_addr is None:
            return False, None, "blind relay not configured"
        t0 = time.perf_counter()
        conn = self.peer.connect(expected_node_id=peer_did, via_relay=True)
        raw = str(frame.get("payload", "")).encode("utf-8")
        conn.send_stream(raw)
        return True, max(0, int((time.perf_counter() - t0) * 1000.0)), ""

    def connect_peer(
        self,
        remote_addr: tuple[str, int] | None = None,
        *,
        expected_node_id: QuicNodeId | str | None = None,
        via_relay: bool = False,
        timeout: float = 3.0,
    ) -> QuicConnection:
        conn = self.peer.connect(
            remote_addr,
            expected_node_id=expected_node_id,
            via_relay=via_relay,
            timeout=timeout,
        )
        if remote_addr is not None:
            self._peer_addrs[conn.remote_node_id.did] = remote_addr
        return conn

    def publish_verified_macro(
        self,
        macro: CompiledSkillMacro,
        *,
        verification_spec: Mapping[str, Any],
        sender_attestation: Any | None = None,
        taint_local_private: int = 0,
    ) -> SkillMacroEnvelope:
        """Sign and publish a locally verified macro for Bloom-filtered QUIC sharing."""
        return self.sync.register_local_macro(
            macro,
            verification_spec=verification_spec,
            sender_attestation=sender_attestation,
            taint_local_private=taint_local_private,
        )

    def sync_from_peer(
        self,
        remote_addr: tuple[str, int] | None = None,
        *,
        expected_node_id: QuicNodeId | str | None = None,
        via_relay: bool = False,
        timeout: float = 3.0,
    ) -> SyncRoundReport:
        """Connect over Ed25519 QUIC and run one Bloom-filtered zero-trust skill sync."""
        conn = self.connect_peer(
            remote_addr,
            expected_node_id=expected_node_id,
            via_relay=via_relay,
            timeout=timeout,
        )
        return self.sync.sync_from_peer(conn, timeout=timeout)

    def invoke_skill(self, key: str, *args: Any, timeout_ms: float = 5.0) -> MacroExecutionResult:
        """Execute a locally verified or zero-shot synced macro in O(1) ``< 1 ms``."""
        return self.sync.library.invoke_compiled_macro(key, *args, timeout_ms=timeout_ms)

    def status(self) -> dict[str, Any]:
        return {
            "did": self.identity.did,
            "node_id_hex": self.peer.node_id.node_id_hex,
            "address": f"{self.peer.address[0]}:{self.peer.address[1]}",
            "transport_mode": self.peer.transport_mode,
            "tier_order": list(TIER_ORDER),
            "compiled_macros": len(self.sync.library.compiled_macros),
            "sleep_rounds": self.sync.library.sleep_rounds,
            "promoted_count": self.sync.promoted_count,
            "quarantine_count": self.sync.quarantine_count,
            "egress_denied_count": self.sync.egress_denied_count,
            "anchors": len(self.sync.anchor_dag),
            "vsa_deltas": len(self.sync.vsa_store.applied_ids),
        }

    def close(self) -> None:
        self.peer.close()

    def __enter__(self) -> QuicSkillSyncService:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def attach_quic_skill_sync(
    node: Any,
    *,
    peer_allowlist: Allowlist | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    bus: InProcessQuicBus | None = None,
    relay_addr: tuple[str, int] | None = None,
    library: AbstractionLibrary | None = None,
    evaluator: CascadeEvaluator | None = None,
    mupc_network: Any | None = None,
    shard_writer: Any | None = None,
    task_registry: dict[str, CascadeTask] | None = None,
    safety_check: Callable[[], int] | None = None,
) -> QuicSkillSyncService:
    """Attach a ``QuicSkillSyncService`` to an existing ``Node`` cleanly."""
    trust = peer_allowlist if peer_allowlist is not None else getattr(node, "apps", None)
    service = QuicSkillSyncService(
        identity=node.identity,
        allowlist=require_trust(trust, "attach_quic_skill_sync peer_allowlist"),
        host=host,
        port=port,
        bus=bus,
        relay_addr=relay_addr,
        library=library,
        evaluator=evaluator,
        mupc_network=mupc_network,
        shard_writer=shard_writer,
        task_registry=task_registry,
        safety_check=safety_check,
    )
    node.quic_sync = service
    return service


__all__ = [
    "QuicSkillSyncService",
    "attach_quic_skill_sync",
]
