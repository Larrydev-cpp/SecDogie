"""Zero-File Verified Skill & VSA Delta Sync over Ed25519-Authenticated QUIC (``skill_sync.py``).

Synchronizes ONLY compact, algebraic, high-leverage state packets — NEVER bulk
files or raw document chunks:

1. **``32 B SelfStateVectorV1``** with deterministic 48-bit HLC monotonic merge
   (``merge_self_state_hlc``: strictly commutative, associative, idempotent).
2. **``30 B HippocampalAnchor``** CRC-16-CCITT verified Merkle-DAG deltas.
3. **``SkillMacroEnvelope`` (strictly ``<= 4096 B`` / 4 KiB)**: compact signed
   ``CompiledSkillMacro`` + deterministic Level-2 verification spec with hard
   R5 ``DENY_EGRESS`` private-taint gate.
4. **``VSADeltaPacket``**: compact sparse/int8 quantized VSA operator deltas
   with strictly commutative, associative, idempotent CRDT bundling.
5. **``SkillBloomFilter``**: double-hashed Blake2b bitset exchanged prior to
   sync to eliminate >= 90% of redundant macro/anchor existence checks.
6. **Zero-Trust Receiver Re-Verification (R6 Anti-Poisoning Rule)**:
   A remote peer's ``VerifierAttestation`` is NEVER trusted blindly. Every
   inbound macro is tagged ``EpistemicOrigin.EXTERNAL_WEB``, checked for R5
   private taint and Ed25519 allowlist signature, and re-verified locally from
   scratch through ``CascadeEvaluator`` Levels 0 -> 1 -> 2 (unseen randomized
   held-out checks + ``wrong_go == 0`` safety lock). Only upon local Level-2
   pass is it promoted to ``EpistemicOrigin.LOCAL_VERIFIED`` under the
   receiver's OWN newly issued ``VerifierAttestation`` and compiled online via
   ``compile_oneshot_verified_macro`` for ``< 1 ms`` O(1) execution.

Hard Invariants R1–R6: zero external weights, zero regex, zero vision/UI imports,
fail-closed private taint egress/ingress rejection, strict epistemic isolation.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import struct
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from secdogie_citadel.cortex.cascade_evaluator import (
    CascadeConfig,
    CascadeEvaluator,
    CascadeResult,
    CascadeTask,
    check_level0_static,
    compile_safe_ast_function,
)
from secdogie_citadel.cortex.hippocampal_anchor import (
    ANCHOR_SIZE_BYTES,
    HippocampalAnchor,
    unpack_causal_epoch_6b,
)
from secdogie_citadel.cortex.provenance import (
    EGRESS_DENY,
    TAINT_LOCAL_PRIVATE,
    TAINT_NONE,
    EpistemicOrigin,
    EpistemicWriteBarrier,
    VerifierAttestation,
    check_private_egress,
    has_private_taint,
)
from secdogie_citadel.cortex.verifier_loop import eval_safe_expr
from secdogie_citadel.mind.abstraction_library import (
    AbstractionLibrary,
    CompiledSkillMacro,
    compile_oneshot_verified_macro,
)
from secdogie_identity import (
    Allowlist,
    Identity,
    require_trust,
    sign_payload,
    verify_payload,
)
from secdogie_transport.quic_peer import QuicConnection, QuicPeer, QuicStreamFrame

from .hlc import MergeReport, MerkleAnchorDAG
from .pulse import SELF_STATE_VECTOR_SIZE, SelfStateVectorV1

MAX_MACRO_ENVELOPE_BYTES = 4096
MAX_VSA_DELTA_BYTES = 4096

# Compact QUIC stream message type tags (1-byte prefix)
SYNC_MSG_BLOOM_OFFER = 0x01
SYNC_MSG_MACRO_ENVELOPE = 0x02
SYNC_MSG_SELF_STATE = 0x03
SYNC_MSG_ANCHOR_BATCH = 0x04
SYNC_MSG_VSA_DELTA = 0x05
SYNC_MSG_SYNC_DONE = 0x06

# Wire magics
_BLOOM_MAGIC = b"SDBF"
_BLOOM_HDR = struct.Struct("<4sBBII")  # magic(4) | ver(1) | k(1) | size_bits(4) | item_count(4) = 14B
_SELF_STATE_MAGIC = b"SDSV"
_SELF_STATE_PKT_STRUCT = struct.Struct("<4s6s8s32s")  # 50B total
_ANCHOR_BATCH_MAGIC = b"SDAD"
_ANCHOR_BATCH_HDR = struct.Struct("<4sH")  # magic(4) | count(2)
_VSA_DELTA_MAGIC = b"SDVD"
_VSA_DELTA_HDR = struct.Struct("<4sBBIf8sQB")  # magic(4)|ver(1)|taint(1)|dim(4)|weight(4)|id8(8)|hlc(8)|tag_len(1)
_VSA_ENTRY = struct.Struct("<Hb")  # uint16 idx, int8 val = 3B per nonzero coordinate
_VSA_FIXED_SCALE = 1024  # Exact fixed-point multiplier for bitwise-commutative CRDT accumulation

_ENVELOPE_TYPE = "secdogie/skill-macro/v1"


class SkillSyncError(RuntimeError):
    """Base error for zero-file verified skill synchronization."""


class PrivateEgressDeniedError(SkillSyncError, PermissionError):
    """Raised fail-closed (R5) whenever ``taint_local_private == 1`` attempts egress."""


# ---------------------------------------------------------------------------
# 1. Bloom Filter Pre-Filtering (Double-Hashed Blake2b)
# ---------------------------------------------------------------------------


class SkillBloomFilter:
    """Compact double-hashed Blake2b Bloom filter for pre-filtering known skill/anchor IDs."""

    VERSION = 1

    def __init__(
        self,
        *,
        size_bits: int = 2048,
        num_hashes: int = 7,
        bitset: bytearray | bytes | None = None,
        item_count: int = 0,
    ) -> None:
        if size_bits < 64 or size_bits % 8 != 0:
            raise ValueError("size_bits must be >= 64 and a multiple of 8")
        if not (1 <= int(num_hashes) <= 16):
            raise ValueError("num_hashes must be in 1..16")
        self.size_bits = int(size_bits)
        self.num_hashes = int(num_hashes)
        expected_bytes = self.size_bits // 8
        if bitset is None:
            self._bits = bytearray(expected_bytes)
        else:
            raw = bytearray(bitset)
            if len(raw) != expected_bytes:
                raise ValueError(f"bitset must be {expected_bytes} bytes, got {len(raw)}")
            self._bits = raw
        self.item_count = max(0, int(item_count))

    @classmethod
    def for_capacity(cls, expected_items: int, *, fp_rate: float = 0.005) -> SkillBloomFilter:
        """Compute optimal bitset width and hash count for ``expected_items`` at ``fp_rate``."""
        n = max(16, int(expected_items))
        p = max(1e-6, min(0.25, float(fp_rate)))
        raw_bits = int(math.ceil(-n * math.log(p) / (math.log(2.0) ** 2)))
        size_bits = max(256, ((raw_bits + 7) // 8) * 8)
        k = max(2, min(12, int(round((size_bits / float(n)) * math.log(2.0)))))
        return cls(size_bits=size_bits, num_hashes=k)

    def _positions(self, item_id: str) -> tuple[int, ...]:
        digest = hashlib.blake2b(str(item_id).encode("utf-8"), digest_size=16, person=b"sd-blm1").digest()
        h1 = int.from_bytes(digest[:8], "little")
        h2 = int.from_bytes(digest[8:], "little") | 1
        m = self.size_bits
        return tuple((h1 + i * h2) % m for i in range(self.num_hashes))

    def add(self, item_id: str) -> None:
        for pos in self._positions(item_id):
            self._bits[pos >> 3] |= 1 << (pos & 7)
        self.item_count += 1

    def add_many(self, item_ids: Iterable[str]) -> int:
        cnt = 0
        for item in item_ids:
            self.add(str(item))
            cnt += 1
        return cnt

    def __contains__(self, item_id: object) -> bool:
        if not isinstance(item_id, str):
            return False
        for pos in self._positions(item_id):
            if not (self._bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    def filter_missing(self, candidate_ids: Sequence[str]) -> list[str]:
        """Return ONLY candidate IDs not already represented in this Bloom filter."""
        return [cid for cid in candidate_ids if cid not in self]

    def estimated_fp_rate(self) -> float:
        if self.item_count == 0:
            return 0.0
        exponent = -float(self.num_hashes * self.item_count) / float(self.size_bits)
        return float((1.0 - math.exp(exponent)) ** self.num_hashes)

    def to_bytes(self) -> bytes:
        return _BLOOM_HDR.pack(_BLOOM_MAGIC, self.VERSION, self.num_hashes, self.size_bits, self.item_count) + bytes(
            self._bits
        )

    @classmethod
    def from_bytes(cls, raw: bytes | memoryview) -> SkillBloomFilter:
        buf = bytes(raw)
        if len(buf) < _BLOOM_HDR.size:
            raise ValueError("truncated SkillBloomFilter wire payload")
        magic, ver, num_hashes, size_bits, item_count = _BLOOM_HDR.unpack_from(buf, 0)
        if magic != _BLOOM_MAGIC or ver != cls.VERSION:
            raise ValueError("invalid SkillBloomFilter magic or version")
        bitset = buf[_BLOOM_HDR.size :]
        return cls(size_bits=size_bits, num_hashes=num_hashes, bitset=bitset, item_count=item_count)


# ---------------------------------------------------------------------------
# 2. 32 B SelfStateVectorV1 + Monotonic 48-bit HLC Merge
# ---------------------------------------------------------------------------


def _node_digest_8b(node_id: str | bytes) -> bytes:
    raw = node_id if isinstance(node_id, bytes) else str(node_id).encode("utf-8")
    if len(raw) == 8 and isinstance(node_id, bytes):
        return raw
    return hashlib.blake2b(raw, digest_size=8, person=b"sd-ndig1").digest()


@dataclass(frozen=True)
class SelfStateDeltaPacket:
    """Exact 32 B ``SelfStateVectorV1`` tagged with a 48-bit HLC for monotonic LWW merge."""

    state_bytes: bytes
    hlc_6b: bytes
    node_id_digest: bytes

    def __post_init__(self) -> None:
        if len(self.state_bytes) != SELF_STATE_VECTOR_SIZE:
            raise ValueError(f"state_bytes must be {SELF_STATE_VECTOR_SIZE} bytes, got {len(self.state_bytes)}")
        if len(self.hlc_6b) != 6:
            raise ValueError(f"hlc_6b must be 6 bytes, got {len(self.hlc_6b)}")
        if len(self.node_id_digest) != 8:
            raise ValueError(f"node_id_digest must be 8 bytes, got {len(self.node_id_digest)}")
        # Fail-closed CRC-8 + version validation
        SelfStateVectorV1.unpack(self.state_bytes)

    @classmethod
    def from_vector(
        cls,
        vector: SelfStateVectorV1,
        *,
        hlc_6b: bytes,
        node_id: str | bytes,
    ) -> SelfStateDeltaPacket:
        return cls(
            state_bytes=vector.pack(),
            hlc_6b=bytes(hlc_6b),
            node_id_digest=_node_digest_8b(node_id),
        )

    @property
    def hlc_int(self) -> int:
        return int.from_bytes(self.hlc_6b, "big")

    @property
    def hlc_tuple(self) -> tuple[int, int, int]:
        return unpack_causal_epoch_6b(self.hlc_6b)

    def to_vector(self) -> SelfStateVectorV1:
        return SelfStateVectorV1.unpack(self.state_bytes)

    def order_key(self) -> tuple[int, bytes, bytes]:
        return (self.hlc_int, self.node_id_digest, self.state_bytes)

    def to_bytes(self) -> bytes:
        return _SELF_STATE_PKT_STRUCT.pack(_SELF_STATE_MAGIC, self.hlc_6b, self.node_id_digest, self.state_bytes)

    @classmethod
    def from_bytes(cls, raw: bytes | memoryview) -> SelfStateDeltaPacket:
        buf = bytes(raw)
        if len(buf) != _SELF_STATE_PKT_STRUCT.size:
            raise ValueError(f"SelfStateDeltaPacket must be {_SELF_STATE_PKT_STRUCT.size} bytes, got {len(buf)}")
        magic, hlc_6b, node_digest, state_bytes = _SELF_STATE_PKT_STRUCT.unpack(buf)
        if magic != _SELF_STATE_MAGIC:
            raise ValueError("invalid SelfStateDeltaPacket magic")
        return cls(state_bytes=state_bytes, hlc_6b=hlc_6b, node_id_digest=node_digest)


def merge_self_state_hlc(
    local: SelfStateDeltaPacket | None,
    remote: SelfStateDeltaPacket,
) -> tuple[SelfStateDeltaPacket, bool]:
    """Deterministically merge two 32 B ``SelfStateVectorV1`` packets by 48-bit HLC.

    Newer 48-bit HLC wins; equal HLC breaks ties deterministically by ``node_id_digest``
    (then ``state_bytes``). Strictly commutative, associative, and idempotent.
    Returns ``(winner, updated_from_remote)``.
    """
    # Validate remote state CRC-8 fail-closed
    SelfStateVectorV1.unpack(remote.state_bytes)
    if local is None:
        return remote, True
    SelfStateVectorV1.unpack(local.state_bytes)
    if remote.order_key() > local.order_key():
        return remote, True
    return local, False


# ---------------------------------------------------------------------------
# 3. 30 B HippocampalAnchor Merkle-DAG Delta Batch
# ---------------------------------------------------------------------------


def validate_anchor_delta_bytes(raw_30b: bytes | memoryview) -> HippocampalAnchor:
    """Validate exact 30-byte length and CRC-16-CCITT integrity fail-closed."""
    buf = bytes(raw_30b)
    if len(buf) != ANCHOR_SIZE_BYTES:
        raise ValueError(f"HippocampalAnchor must be exactly {ANCHOR_SIZE_BYTES} bytes, got {len(buf)}")
    return HippocampalAnchor.from_bytes(buf)


class AnchorDeltaBatch:
    """Compact wire batch of exact 30-byte ``HippocampalAnchor`` deltas."""

    @staticmethod
    def pack(anchors: Sequence[HippocampalAnchor | bytes]) -> bytes:
        raw_items: list[bytes] = []
        for item in anchors:
            if isinstance(item, HippocampalAnchor):
                raw = item.to_bytes()
            else:
                validate_anchor_delta_bytes(item)
                raw = bytes(item)
            raw_items.append(raw)
        if len(raw_items) > 0xFFFF:
            raise ValueError("anchor batch exceeds uint16 count limit")
        return _ANCHOR_BATCH_HDR.pack(_ANCHOR_BATCH_MAGIC, len(raw_items)) + b"".join(raw_items)

    @staticmethod
    def unpack(raw: bytes | memoryview) -> tuple[list[HippocampalAnchor], int]:
        """Unpack and validate every 30 B anchor via CRC-16-CCITT; returns ``(valid, corrupted_count)``."""
        buf = bytes(raw)
        if len(buf) < _ANCHOR_BATCH_HDR.size:
            raise ValueError("truncated AnchorDeltaBatch")
        magic, count = _ANCHOR_BATCH_HDR.unpack_from(buf, 0)
        if magic != _ANCHOR_BATCH_MAGIC:
            raise ValueError("invalid AnchorDeltaBatch magic")
        body = buf[_ANCHOR_BATCH_HDR.size :]
        if len(body) != count * ANCHOR_SIZE_BYTES:
            raise ValueError(
                f"AnchorDeltaBatch length mismatch: expected {count * ANCHOR_SIZE_BYTES}, got {len(body)}"
            )
        valid: list[HippocampalAnchor] = []
        corrupted = 0
        for i in range(count):
            chunk = body[i * ANCHOR_SIZE_BYTES : (i + 1) * ANCHOR_SIZE_BYTES]
            try:
                valid.append(validate_anchor_delta_bytes(chunk))
            except ValueError:
                corrupted += 1
        return valid, corrupted


# ---------------------------------------------------------------------------
# 4. Compressed VSA Operator Deltas (CRDT Commutative / Associative / Idempotent)
# ---------------------------------------------------------------------------


def _compute_vsa_delta_id(
    *,
    operator_tag: str,
    dim: int,
    indices: tuple[int, ...],
    values: tuple[int, ...],
    weight_q10: int,
) -> bytes:
    h = hashlib.blake2b(digest_size=8, person=b"sd-vsad1")
    h.update(operator_tag.encode("utf-8"))
    h.update(struct.pack("<Ii", int(dim), int(weight_q10)))
    for idx, val in zip(indices, values, strict=True):
        h.update(_VSA_ENTRY.pack(int(idx), int(val)))
    return h.digest()


@dataclass(frozen=True)
class VSADeltaPacket:
    """Compact quantized sparse int8/bipolar VSA operator delta with deterministic ``delta_id``."""

    operator_tag: str
    dim: int
    indices: tuple[int, ...]
    values: tuple[int, ...]
    weight: float = 1.0
    delta_id: str = ""
    taint_local_private: int = 0
    hlc_ts: int = 0

    def __post_init__(self) -> None:
        if not self.operator_tag or len(self.operator_tag.encode("utf-8")) > 64:
            raise ValueError("operator_tag must be 1..64 UTF-8 bytes")
        if not (1 <= int(self.dim) <= 65535):
            raise ValueError(f"dim out of range 1..65535: {self.dim}")
        if len(self.indices) != len(self.values):
            raise ValueError("indices and values must have identical length")
        if int(self.taint_local_private) not in (0, 1):
            raise ValueError("taint_local_private must be 0 or 1")
        if not math.isfinite(float(self.weight)):
            raise ValueError("weight must be finite")

        # Canonicalize index order and validate int8 bounds
        pairs = sorted(zip((int(i) for i in self.indices), (int(v) for v in self.values), strict=True))
        seen: set[int] = set()
        for idx, val in pairs:
            if not (0 <= idx < int(self.dim)):
                raise ValueError(f"index {idx} out of bounds for dim={self.dim}")
            if idx in seen:
                raise ValueError(f"duplicate coordinate index {idx}")
            seen.add(idx)
            if not (-127 <= val <= 127):
                raise ValueError(f"quantized int8 value out of range [-127, 127]: {val}")

        canon_idx = tuple(p[0] for p in pairs)
        canon_val = tuple(p[1] for p in pairs)
        object.__setattr__(self, "indices", canon_idx)
        object.__setattr__(self, "values", canon_val)
        wq10 = int(round(float(self.weight) * _VSA_FIXED_SCALE))
        object.__setattr__(self, "weight", float(wq10) / float(_VSA_FIXED_SCALE))
        expected_id = _compute_vsa_delta_id(
            operator_tag=self.operator_tag,
            dim=self.dim,
            indices=canon_idx,
            values=canon_val,
            weight_q10=wq10,
        ).hex()
        if not self.delta_id:
            object.__setattr__(self, "delta_id", expected_id)
        elif self.delta_id != expected_id:
            raise ValueError(f"delta_id mismatch: expected {expected_id}, got {self.delta_id}")

    @classmethod
    def from_dense(
        cls,
        operator_tag: str,
        vec: np.ndarray,
        *,
        top_k: int = 128,
        weight: float | None = None,
        taint_local_private: int = 0,
        hlc_ts: int = 0,
    ) -> VSADeltaPacket:
        """Quantize a dense float VSA delta into a compact sparse int8 ``VSADeltaPacket``."""
        arr = np.asarray(vec, dtype=np.float32).ravel()
        dim = int(arr.size)
        abs_arr = np.abs(arr)
        max_abs = float(np.max(abs_arr)) if dim > 0 else 0.0
        if max_abs < 1e-8:
            return cls(
                operator_tag=operator_tag,
                dim=dim,
                indices=(),
                values=(),
                weight=0.0,
                taint_local_private=taint_local_private,
                hlc_ts=hlc_ts,
            )
        k = min(dim, max(1, int(top_k)))
        nz = np.flatnonzero(abs_arr > max_abs * 1e-4)
        if nz.size > k:
            top_local = np.argpartition(abs_arr[nz], -k)[-k:]
            chosen = np.sort(nz[top_local])
        else:
            chosen = np.sort(nz)
        eff_weight = float(weight) if weight is not None else max_abs
        scale = 127.0 / max(max_abs, 1e-8)
        q_vals = np.clip(np.rint(arr[chosen] * scale), -127, 127).astype(np.int8)
        keep = q_vals != 0
        indices = tuple(int(i) for i in chosen[keep])
        values = tuple(int(v) for v in q_vals[keep])
        return cls(
            operator_tag=operator_tag,
            dim=dim,
            indices=indices,
            values=values,
            weight=eff_weight / 127.0,
            taint_local_private=taint_local_private,
            hlc_ts=hlc_ts,
        )

    @property
    def weight_q10(self) -> int:
        return int(round(float(self.weight) * _VSA_FIXED_SCALE))

    def to_dense(self) -> np.ndarray:
        out = np.zeros(self.dim, dtype=np.float32)
        if self.indices:
            w = float(self.weight_q10) / float(_VSA_FIXED_SCALE)
            for idx, val in zip(self.indices, self.values, strict=True):
                out[idx] = float(val) * w
        return out

    def to_bytes(self) -> bytes:
        if self.taint_local_private == 1 or check_private_egress(self) == EGRESS_DENY:
            raise PrivateEgressDeniedError("DENY_EGRESS: VSADeltaPacket carries taint_local_private=1")
        tag_b = self.operator_tag.encode("utf-8")
        id_b = bytes.fromhex(self.delta_id)
        hdr = _VSA_DELTA_HDR.pack(
            _VSA_DELTA_MAGIC,
            1,
            int(self.taint_local_private) & 0xFF,
            self.dim,
            float(self.weight),
            id_b,
            int(self.hlc_ts) & 0xFFFFFFFFFFFFFFFF,
            len(tag_b),
        )
        body = b"".join(_VSA_ENTRY.pack(idx, val) for idx, val in zip(self.indices, self.values, strict=True))
        raw = hdr + tag_b + struct.pack("<H", len(self.indices)) + body
        if len(raw) > MAX_VSA_DELTA_BYTES:
            raise ValueError(f"VSADeltaPacket exceeds {MAX_VSA_DELTA_BYTES} bytes: {len(raw)}")
        return raw

    @classmethod
    def from_bytes(cls, raw: bytes | memoryview) -> VSADeltaPacket:
        buf = bytes(raw)
        if len(buf) < _VSA_DELTA_HDR.size + 2 or len(buf) > MAX_VSA_DELTA_BYTES:
            raise ValueError(f"invalid VSADeltaPacket length: {len(buf)}")
        magic, ver, taint, dim, weight, id_b, hlc_ts, tag_len = _VSA_DELTA_HDR.unpack_from(buf, 0)
        if magic != _VSA_DELTA_MAGIC or ver != 1:
            raise ValueError("invalid VSADeltaPacket magic or version")
        off = _VSA_DELTA_HDR.size
        if off + tag_len + 2 > len(buf):
            raise ValueError("truncated VSADeltaPacket tag")
        tag = buf[off : off + tag_len].decode("utf-8")
        off += tag_len
        (count,) = struct.unpack_from("<H", buf, off)
        off += 2
        if len(buf) - off != count * _VSA_ENTRY.size:
            raise ValueError("VSADeltaPacket coordinate length mismatch")
        indices: list[int] = []
        values: list[int] = []
        for i in range(count):
            idx, val = _VSA_ENTRY.unpack_from(buf, off + i * _VSA_ENTRY.size)
            indices.append(idx)
            values.append(val)
        return cls(
            operator_tag=tag,
            dim=dim,
            indices=tuple(indices),
            values=tuple(values),
            weight=weight,
            delta_id=id_b.hex(),
            taint_local_private=taint,
            hlc_ts=hlc_ts,
        )


class VSADeltaStore:
    """Commutative, associative, idempotent CRDT bundler for ``VSADeltaPacket`` updates."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._deltas: dict[str, VSADeltaPacket] = {}
        self._acc_q10: dict[str, np.ndarray] = {}  # exact int64 fixed-point sum per operator_tag

    @property
    def applied_ids(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._deltas.keys())

    def all_packets(self) -> list[VSADeltaPacket]:
        with self._lock:
            return [self._deltas[k] for k in sorted(self._deltas.keys())]

    def merge(self, packet: VSADeltaPacket) -> bool:
        """Apply ``packet`` idempotently; returns True iff it was newly added."""
        if packet.taint_local_private == 1 or has_private_taint(packet):
            raise PrivateEgressDeniedError("DENY_EGRESS: refusing private-tainted VSADeltaPacket")
        with self._lock:
            if packet.delta_id in self._deltas:
                return False
            acc = self._acc_q10.get(packet.operator_tag)
            if acc is None:
                acc = np.zeros(packet.dim, dtype=np.int64)
                self._acc_q10[packet.operator_tag] = acc
            elif acc.size != packet.dim:
                raise ValueError(f"VSA dim mismatch for {packet.operator_tag}: {acc.size} != {packet.dim}")
            wq10 = packet.weight_q10
            for idx, val in zip(packet.indices, packet.values, strict=True):
                acc[idx] += int(val) * wq10
            self._deltas[packet.delta_id] = packet
            return True

    def bundled_vector(self, operator_tag: str, *, bipolar: bool = False) -> np.ndarray:
        """Return the exact order-independent bundled VSA operator vector."""
        with self._lock:
            acc = self._acc_q10.get(operator_tag)
            if acc is None:
                return np.zeros(0, dtype=np.float32)
            vec = (acc.astype(np.float64) / float(_VSA_FIXED_SCALE)).astype(np.float32)
            if bipolar:
                return np.where(vec > 0.0, 1.0, np.where(vec < 0.0, -1.0, 0.0)).astype(np.float32)
            return vec

    def state_digest_hex(self) -> str:
        with self._lock:
            h = hashlib.blake2b(digest_size=16, person=b"sd-vsas1")
            for tag in sorted(self._acc_q10.keys()):
                h.update(tag.encode("utf-8"))
                h.update(self._acc_q10[tag].tobytes())
            return h.hexdigest()


def merge_vsa_delta(store: VSADeltaStore, packet: VSADeltaPacket) -> bool:
    """Commutative, associative, idempotent CRDT merge of one ``VSADeltaPacket`` into ``store``."""
    return store.merge(packet)


# ---------------------------------------------------------------------------
# 5. Compact SkillMacroEnvelope (<= 4096 B) + Deterministic Level-2 Task Spec
# ---------------------------------------------------------------------------


def compute_macro_content_hash(
    *,
    code: str,
    entrypoint: str,
    ops: Sequence[str],
    task_signature: str,
    preconditions: Sequence[str],
    postconditions: Sequence[str],
) -> str:
    payload = json.dumps(
        {
            "code": code.strip(),
            "entrypoint": str(entrypoint or "solve"),
            "ops": [str(o) for o in ops],
            "task_signature": str(task_signature),
            "preconditions": [str(p) for p in preconditions],
            "postconditions": [str(p) for p in postconditions],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=12, person=b"sd-smenv").hexdigest()


@dataclass(frozen=True)
class SkillMacroEnvelope:
    """Compact signed ``CompiledSkillMacro`` transfer envelope (strictly ``<= 4096 bytes``)."""

    macro_id: str
    content_hash: str
    code: str
    entrypoint: str
    ops: tuple[str, ...]
    task_signature: str
    preconditions: tuple[str, ...]
    postconditions: tuple[str, ...]
    verification_spec: dict[str, Any]
    taint_local_private: int
    sender_did: str
    sender_attestation: dict[str, Any] | None
    hlc_ts: int
    signer: str = ""
    sig: str = ""

    def unsigned_body(self) -> dict[str, Any]:
        return {
            "t": _ENVELOPE_TYPE,
            "macro_id": self.macro_id,
            "content_hash": self.content_hash,
            "code": self.code,
            "entrypoint": self.entrypoint,
            "ops": list(self.ops),
            "task_signature": self.task_signature,
            "preconditions": list(self.preconditions),
            "postconditions": list(self.postconditions),
            "verification_spec": self.verification_spec,
            "taint_local_private": int(self.taint_local_private),
            "sender_did": self.sender_did,
            "sender_attestation": self.sender_attestation,
            "hlc_ts": int(self.hlc_ts),
        }

    def to_dict(self) -> dict[str, Any]:
        body = self.unsigned_body()
        if self.signer:
            body["signer"] = self.signer
        if self.sig:
            body["sig"] = self.sig
        return body

    def to_bytes(self) -> bytes:
        """Serialize to compact UTF-8 JSON enforcing R5 private-taint gate and 4 KiB hard cap."""
        if int(self.taint_local_private) == 1 or has_private_taint(self.to_dict()):
            raise PrivateEgressDeniedError(
                f"DENY_EGRESS: SkillMacroEnvelope {self.macro_id} carries taint_local_private=1"
            )
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(raw) > MAX_MACRO_ENVELOPE_BYTES:
            raise ValueError(
                f"SkillMacroEnvelope exceeds {MAX_MACRO_ENVELOPE_BYTES} bytes: got {len(raw)} bytes"
            )
        return raw

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkillMacroEnvelope:
        if not isinstance(data, Mapping) or data.get("t") != _ENVELOPE_TYPE:
            raise ValueError("not a SkillMacroEnvelope payload")
        vspec = data.get("verification_spec")
        if not isinstance(vspec, dict):
            raise ValueError("missing verification_spec dict")
        s_att = data.get("sender_attestation")
        if s_att is not None and not isinstance(s_att, dict):
            raise ValueError("invalid sender_attestation")
        return cls(
            macro_id=str(data["macro_id"]),
            content_hash=str(data["content_hash"]),
            code=str(data["code"]),
            entrypoint=str(data.get("entrypoint", "solve") or "solve"),
            ops=tuple(str(o) for o in data.get("ops", ())),
            task_signature=str(data.get("task_signature", "")),
            preconditions=tuple(str(p) for p in data.get("preconditions", ())),
            postconditions=tuple(str(p) for p in data.get("postconditions", ())),
            verification_spec=dict(vspec),
            taint_local_private=int(data.get("taint_local_private", 0) or 0),
            sender_did=str(data.get("sender_did", "")),
            sender_attestation=dict(s_att) if s_att is not None else None,
            hlc_ts=int(data.get("hlc_ts", 0) or 0),
            signer=str(data.get("signer", "")),
            sig=str(data.get("sig", "")),
        )

    @classmethod
    def from_bytes(cls, raw: bytes | memoryview) -> SkillMacroEnvelope:
        buf = bytes(raw)
        if len(buf) > MAX_MACRO_ENVELOPE_BYTES:
            raise ValueError(
                f"SkillMacroEnvelope exceeds {MAX_MACRO_ENVELOPE_BYTES} bytes: got {len(buf)} bytes"
            )
        obj = json.loads(buf.decode("utf-8"))
        return cls.from_dict(obj)

    @classmethod
    def build_signed(
        cls,
        macro: CompiledSkillMacro,
        *,
        identity: Identity,
        verification_spec: Mapping[str, Any],
        sender_attestation: VerifierAttestation | Mapping[str, Any] | None = None,
        taint_local_private: int = 0,
        hlc_ts: int | None = None,
    ) -> SkillMacroEnvelope:
        """Build and Ed25519-sign a compact ``<= 4 KiB`` ``SkillMacroEnvelope`` (R5 enforced)."""
        att_dict: dict[str, Any] | None
        if isinstance(sender_attestation, VerifierAttestation):
            att_dict = sender_attestation.to_dict()
        elif isinstance(sender_attestation, Mapping):
            att_dict = dict(sender_attestation)
        else:
            att_dict = None

        eff_private = 1 if (
            int(taint_local_private) == 1
            or has_private_taint(att_dict)
            or has_private_taint(verification_spec)
        ) else 0
        if eff_private == 1:
            raise PrivateEgressDeniedError(
                f"DENY_EGRESS: refusing to build SkillMacroEnvelope for private macro {macro.macro_id}"
            )

        ch = compute_macro_content_hash(
            code=macro.code,
            entrypoint=macro.entrypoint,
            ops=macro.ops,
            task_signature=macro.task_signature or macro.err_signature,
            preconditions=macro.preconditions,
            postconditions=macro.postconditions,
        )
        unsigned = {
            "t": _ENVELOPE_TYPE,
            "macro_id": macro.macro_id,
            "content_hash": ch,
            "code": macro.code,
            "entrypoint": macro.entrypoint or "solve",
            "ops": list(macro.ops),
            "task_signature": macro.task_signature or macro.err_signature,
            "preconditions": list(macro.preconditions),
            "postconditions": list(macro.postconditions),
            "verification_spec": dict(verification_spec),
            "taint_local_private": 0,
            "sender_did": identity.did,
            "sender_attestation": att_dict,
            "hlc_ts": int(time.time() * 1000) if hlc_ts is None else int(hlc_ts),
        }
        signed = sign_payload(identity, unsigned)
        env = cls.from_dict(signed)
        # Validate 4 KiB hard cap immediately at build time
        env.to_bytes()
        return env


def _build_input_generator(spec: Mapping[str, Any]) -> Callable[[random.Random], Sequence[Any]] | None:
    domain = str(spec.get("input_domain", "") or "").strip()
    if not domain:
        return None
    count = max(8, min(64, int(spec.get("num_random_heldout", 16) or 16)))
    min_val = int(spec.get("min_val", -50))
    max_val = int(spec.get("max_val", 50))
    min_len = max(0, int(spec.get("min_len", 0)))
    max_len = max(min_len, min(32, int(spec.get("max_len", 12))))

    if domain == "int_list":
        def _gen_int_list(rng: random.Random) -> list[list[int]]:
            out: list[list[int]] = [[], [rng.randint(min_val, max_val)]]
            while len(out) < count:
                n = rng.randint(max(2, min_len), max(2, max_len))
                out.append([rng.randint(min_val, max_val) for _ in range(n)])
            return out[:count]
        return _gen_int_list

    if domain == "nonempty_int_list":
        def _gen_nonempty_list(rng: random.Random) -> list[list[int]]:
            return [
                [rng.randint(min_val, max_val) for _ in range(rng.randint(max(1, min_len), max(1, max_len)))]
                for _ in range(count)
            ]
        return _gen_nonempty_list

    if domain == "int":
        def _gen_int(rng: random.Random) -> list[int]:
            return [rng.randint(min_val, max_val) for _ in range(count)]
        return _gen_int

    if domain == "nonneg_int":
        lo = max(0, min_val)
        hi = max(lo + 1, min(max_val, 30))

        def _gen_nonneg(rng: random.Random) -> list[int]:
            return [rng.randint(lo, hi) for _ in range(count)]
        return _gen_nonneg

    if domain == "int_pair":
        def _gen_pair(rng: random.Random) -> list[tuple[int, int]]:
            return [(rng.randint(min_val, max_val), rng.randint(min_val, max_val)) for _ in range(count)]
        return _gen_pair

    if domain == "str_ascii":
        alphabet = "abcdefxyz012"

        def _gen_str(rng: random.Random) -> list[str]:
            return [
                "".join(rng.choice(alphabet) for _ in range(rng.randint(min_len, max_len)))
                for _ in range(count)
            ]
        return _gen_str

    return None


def _build_property_predicate(mode: str) -> Callable[[Any, Any], bool] | None:
    m = str(mode or "").strip()
    if not m:
        return None
    if m == "sorted_nondecreasing":
        return lambda inp, out: isinstance(out, list) and out == sorted(inp)
    if m == "sum_of_squares":
        return lambda inp, out: isinstance(out, int) and not isinstance(out, bool) and out == sum(v * v for v in inp)
    if m == "prefix_sums":
        def _check_prefix(inp: Any, out: Any) -> bool:
            if not isinstance(out, list) or len(out) != len(inp):
                return False
            acc = 0
            for x, y in zip(inp, out, strict=True):
                acc += x
                if y != acc:
                    return False
            return True
        return _check_prefix
    if m == "dedup_preserve_order":
        def _check_dedup(inp: Any, out: Any) -> bool:
            if not isinstance(out, list):
                return False
            seen: list[Any] = []
            for x in inp:
                if x not in seen:
                    seen.append(x)
            return out == seen
        return _check_dedup
    if m == "even_squares":
        return lambda inp, out: isinstance(out, list) and out == [v * v for v in inp if v % 2 == 0]
    if m == "reverse_list":
        return lambda inp, out: isinstance(out, list) and out == list(reversed(inp))
    if m == "gcd_pair":
        return lambda inp, out: isinstance(out, int) and out == math.gcd(int(inp[0]), int(inp[1]))
    if m == "fibonacci":
        def _check_fib(inp: Any, out: Any) -> bool:
            n = int(inp)
            a, b = 0, 1
            for _ in range(max(0, n)):
                a, b = b, a + b
            return isinstance(out, int) and not isinstance(out, bool) and out == a
        return _check_fib
    if m == "palindrome_bool":
        return lambda inp, out: isinstance(out, bool) and out is (inp == inp[::-1])
    if m.startswith("expr:"):
        expr = m[5:]

        def _check_expr(inp: Any, out: Any) -> bool:
            return bool(eval_safe_expr(expr, {"x": inp, "out": out, "y": out}))
        return _check_expr
    return None


def build_task_from_verification_spec(
    spec: Mapping[str, Any],
    *,
    entrypoint: str = "solve",
    receiver_seed_salt: int = 0,
    config: CascadeConfig | None = None,
) -> CascadeTask:
    """Reconstruct a receiver-local ``CascadeTask`` from a compact ``verification_spec``.

    Mixes ``receiver_seed_salt`` into ``seed`` so randomized unseen Level-2 inputs are
    unpredictable to a remote sender (preventing lookup-table / reward-hacking attacks).
    """
    raw_core = spec.get("core_cases")
    if not isinstance(raw_core, list) or not raw_core:
        raise ValueError("verification_spec requires non-empty core_cases")
    core_cases: list[tuple[Any, Any]] = []
    for pair in raw_core:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("each core_case must be a [input, expected] pair")
        core_cases.append((pair[0], pair[1]))

    heldout_cases: list[tuple[Any, Any]] = []
    for pair in spec.get("heldout_cases") or ():
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            heldout_cases.append((pair[0], pair[1]))

    unpack_args = bool(spec.get("unpack_args", False))
    prop_pred = _build_property_predicate(str(spec.get("property_mode", "") or ""))
    ref_fn: Callable[..., Any] | None = None
    ref_code = str(spec.get("reference_code", "") or "").strip()
    if ref_code and prop_pred is None:
        ref_entry = str(spec.get("reference_entrypoint", entrypoint) or entrypoint)
        l0 = check_level0_static(ref_code, config=config or CascadeConfig(), entrypoint=ref_entry)
        if not l0.ok or l0.tree is None:
            raise ValueError(f"reference_code rejected by Level-0 AST gate: {l0.reason}")
        compiled_ref = compile_safe_ast_function(ref_code, entrypoint=ref_entry, config=config, tree=l0.tree)

        def _call_ref(*args: Any) -> Any:
            return compiled_ref.call(*args, timeout_ms=5.0)
        ref_fn = _call_ref

    gen = _build_input_generator(spec)
    if not heldout_cases and (gen is None or (prop_pred is None and ref_fn is None)):
        raise ValueError("verification_spec lacks receiver-verifiable Level-2 heldout oracle")

    base_seed = int(spec.get("heldout_seed", 202612) or 202612)
    eff_seed = (base_seed ^ (int(receiver_seed_salt) & 0x7FFFFFFF)) & 0x7FFFFFFF
    num_random = max(8, min(64, int(spec.get("num_random_heldout", 16) or 16)))
    task_id = str(spec.get("task_id", "") or "remote_skill_task")
    return CascadeTask(
        task_id=task_id,
        entrypoint=entrypoint or "solve",
        core_cases=tuple(core_cases),
        heldout_cases=tuple(heldout_cases),
        reference_fn=ref_fn,
        heldout_input_generator=gen,
        property_predicate=prop_pred,
        unpack_args=unpack_args,
        seed=eff_seed,
        num_random_heldout=num_random,
    )


# ---------------------------------------------------------------------------
# 6. Zero-Trust Receiver Re-Verification & QUIC Skill Sync Manager
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuarantineRecord:
    """Audit record for a rejected/quarantined remote skill envelope."""

    macro_id: str
    sender_did: str
    origin: EpistemicOrigin
    reason: str
    wrong_go: int = 0
    ts: float = field(default_factory=time.time)


@dataclass(frozen=True)
class MacroSyncOutcome:
    """Result of passing one remote ``SkillMacroEnvelope`` through the zero-trust pipeline."""

    accepted: bool
    macro_id: str
    origin: EpistemicOrigin
    reason: str
    wrong_go: int = 0
    macro: CompiledSkillMacro | None = None
    attestation: VerifierAttestation | None = None
    cascade_result: CascadeResult | None = None


@dataclass(frozen=True)
class SyncRoundReport:
    """Measured telemetry from one Bloom-filtered QUIC skill & algebraic delta sync round."""

    remote_did: str
    bloom_bytes: int
    candidates_total: int
    bloom_filtered_out: int
    macros_sent: int
    macros_received: int
    macros_promoted: int
    macros_quarantined: int
    anchors_sent: int
    anchors_merged: int
    self_state_updated: bool
    vsa_deltas_merged: int
    elapsed_ms: float

    @property
    def bloom_reduction_ratio(self) -> float:
        if self.candidates_total <= 0:
            return 0.0
        return float(self.bloom_filtered_out) / float(self.candidates_total)


class SkillSyncManager:
    """Zero-trust P2P verified skill & algebraic delta synchronizer over ``QuicPeer``.

    Strict anti-poisoning invariant (R6):
    - Remote ``VerifierAttestation`` is NEVER trusted.
    - Every received ``SkillMacroEnvelope`` enters as ``EpistemicOrigin.EXTERNAL_WEB``.
    - Only macros passing R5 private-taint check, Ed25519 allowlist signature check,
      and full local ``CascadeEvaluator`` Level-0/1/2 re-verification (``wrong_go == 0``)
      are promoted to ``EpistemicOrigin.LOCAL_VERIFIED`` under the receiver's OWN
      ``VerifierAttestation`` and compiled online via ``compile_oneshot_verified_macro``.
    - Rejected macros go immediately to ``EpistemicOrigin.QUARANTINED`` with ``0.0``
      mutation to ``AbstractionLibrary``, ``SDMEM001``, or ``MuPCNetwork`` fast weights.
    """

    def __init__(
        self,
        *,
        identity: Identity,
        allowlist: Allowlist,
        library: AbstractionLibrary | None = None,
        evaluator: CascadeEvaluator | None = None,
        peer: QuicPeer | None = None,
        mupc_network: Any | None = None,
        shard_writer: Any | None = None,
        anchor_dag: MerkleAnchorDAG | None = None,
        task_registry: dict[str, CascadeTask] | None = None,
        safety_check: Callable[[], int] | None = None,
        cascade_config: CascadeConfig | None = None,
    ) -> None:
        self.identity = identity
        self.allowlist = require_trust(allowlist, "SkillSyncManager allowlist")
        self.library = library if library is not None else AbstractionLibrary(node_id=identity.did)
        self.evaluator = (
            evaluator
            if evaluator is not None
            else CascadeEvaluator(
                config=cascade_config or CascadeConfig(),
                identity_or_seed=identity,
                safety_check=safety_check,
            )
        )
        self.write_barrier = EpistemicWriteBarrier(identity)
        self.mupc_network = mupc_network
        self.shard_writer = shard_writer
        self.anchor_dag = anchor_dag if anchor_dag is not None else MerkleAnchorDAG()
        self.task_registry: dict[str, CascadeTask] = dict(task_registry or {})
        self.vsa_store = VSADeltaStore()
        self.self_state: SelfStateDeltaPacket | None = None

        self._lock = threading.RLock()
        self._local_envelopes: dict[str, SkillMacroEnvelope] = {}
        self.quarantine_count: int = 0
        self.quarantined_ids: list[str] = []
        self.quarantine_log: list[QuarantineRecord] = []
        self.egress_denied_count: int = 0
        self.promoted_count: int = 0
        self.received_outcomes: list[MacroSyncOutcome] = []
        self._sync_done_events: dict[str, threading.Event] = {}
        self._sync_done_payloads: dict[str, dict[str, Any]] = {}
        self._receiver_salt = int.from_bytes(
            hashlib.blake2b(identity.did.encode("utf-8"), digest_size=4, person=b"sd-rsalt").digest(),
            "little",
        )

        self.peer: QuicPeer | None = None
        if peer is not None:
            self.bind_peer(peer)

    def bind_peer(self, peer: QuicPeer) -> None:
        self.peer = peer
        peer.set_stream_handler(self._on_quic_stream)

    def register_task(self, task_signature: str, task: CascadeTask) -> None:
        """Register a locally trusted ground-truth ``CascadeTask`` for ``task_signature``."""
        with self._lock:
            self.task_registry[str(task_signature)] = task

    def register_local_macro(
        self,
        macro: CompiledSkillMacro,
        *,
        verification_spec: Mapping[str, Any],
        sender_attestation: VerifierAttestation | Mapping[str, Any] | None = None,
        taint_local_private: int = 0,
    ) -> SkillMacroEnvelope:
        """Register a locally verified macro and sign its compact ``<= 4 KiB`` envelope."""
        try:
            env = SkillMacroEnvelope.build_signed(
                macro,
                identity=self.identity,
                verification_spec=verification_spec,
                sender_attestation=sender_attestation,
                taint_local_private=taint_local_private,
            )
        except PrivateEgressDeniedError:
            with self._lock:
                self.egress_denied_count += 1
            raise
        with self._lock:
            self._local_envelopes[macro.macro_id] = env
        return env

    def build_bloom_filter(
        self,
        *,
        include_anchors: bool = True,
        extra_known_ids: Iterable[str] = (),
        fp_rate: float = 0.005,
    ) -> SkillBloomFilter:
        """Build a compact Bloom filter of all locally known macro IDs and 30 B anchor IDs."""
        with self._lock:
            macro_ids = set(self._local_envelopes.keys()) | {m.macro_id for m in self.library.compiled_macros}
            anchor_ids = set(self.anchor_dag.anchor_ids()) if include_anchors else set()
            all_ids = list(macro_ids | anchor_ids | set(extra_known_ids))
        bf = SkillBloomFilter.for_capacity(max(64, len(all_ids)), fp_rate=fp_rate)
        bf.add_many(all_ids)
        return bf

    def filter_missing_envelopes(self, remote_bloom: SkillBloomFilter) -> tuple[list[SkillMacroEnvelope], int, int]:
        """Use peer's Bloom filter to eliminate redundant macro checks/transfers.

        Returns ``(missing_envelopes, total_candidates, filtered_out_count)``.
        """
        with self._lock:
            all_ids = sorted(self._local_envelopes.keys())
            missing_ids = remote_bloom.filter_missing(all_ids)
            missing_envs = [self._local_envelopes[mid] for mid in missing_ids]
        total = len(all_ids)
        filtered = total - len(missing_envs)
        return missing_envs, total, filtered

    def filter_missing_anchors(self, remote_bloom: SkillBloomFilter) -> tuple[list[bytes], int, int]:
        """Use peer's Bloom filter to select only missing 30 B ``HippocampalAnchor`` deltas."""
        all_ids = sorted(self.anchor_dag.anchor_ids())
        missing_ids = set(remote_bloom.filter_missing(all_ids))
        known_ids = set(all_ids) - missing_ids
        missing_raw = self.anchor_dag.delta_for_peer(known_ids)
        return missing_raw, len(all_ids), len(all_ids) - len(missing_raw)

    def _quarantine(self, *, macro_id: str, sender_did: str, reason: str, wrong_go: int = 0) -> MacroSyncOutcome:
        rec = QuarantineRecord(
            macro_id=macro_id or "unknown",
            sender_did=sender_did or "unknown",
            origin=EpistemicOrigin.QUARANTINED,
            reason=reason,
            wrong_go=int(wrong_go),
        )
        outcome = MacroSyncOutcome(
            accepted=False,
            macro_id=rec.macro_id,
            origin=EpistemicOrigin.QUARANTINED,
            reason=reason,
            wrong_go=int(wrong_go),
        )
        with self._lock:
            self.quarantine_count += 1
            self.quarantined_ids.append(rec.macro_id)
            self.quarantine_log.append(rec)
            self.received_outcomes.append(outcome)
        return outcome

    def receive_macro_envelope(
        self,
        incoming: bytes | Mapping[str, Any] | SkillMacroEnvelope,
    ) -> MacroSyncOutcome:
        """Zero-Trust Receiver Re-Verification pipeline for an inbound ``SkillMacroEnvelope``.

        Strictly enforces:
        1. Tag immediately as ``EpistemicOrigin.EXTERNAL_WEB``.
        2. Enforce ``<= 4096 B`` hard size ceiling and R5 private-taint rejection.
        3. Verify Ed25519 signature against explicit ``self.allowlist``.
        4. NEVER trust sender's ``VerifierAttestation`` blindly.
        5. Re-verify code locally via ``CascadeEvaluator`` Levels 0 -> 1 -> 2 (``wrong_go == 0``).
        6. Promote ``EXTERNAL_WEB -> LOCAL_VERIFIED`` under receiver's OWN attestation and
           compile online via ``compile_oneshot_verified_macro``.
        7. Route any failure to ``EpistemicOrigin.QUARANTINED`` with 0.0 local state change.
        """
        # Step 1: Tag immediately as untrusted EXTERNAL_WEB
        origin = EpistemicOrigin.EXTERNAL_WEB
        assert origin is EpistemicOrigin.EXTERNAL_WEB

        # Step 2: Size cap & wire decode
        if isinstance(incoming, (bytes, bytearray, memoryview)):
            raw = bytes(incoming)
            if len(raw) > MAX_MACRO_ENVELOPE_BYTES:
                return self._quarantine(macro_id="oversized", sender_did="", reason="envelope_exceeds_4096_bytes")
            try:
                env_dict = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return self._quarantine(macro_id="malformed", sender_did="", reason="invalid_json_envelope")
        elif isinstance(incoming, SkillMacroEnvelope):
            env_dict = incoming.to_dict()
            raw_check = json.dumps(env_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if len(raw_check) > MAX_MACRO_ENVELOPE_BYTES:
                return self._quarantine(
                    macro_id=incoming.macro_id,
                    sender_did=incoming.sender_did,
                    reason="envelope_exceeds_4096_bytes",
                )
        elif isinstance(incoming, Mapping):
            env_dict = dict(incoming)
            raw_check = json.dumps(env_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if len(raw_check) > MAX_MACRO_ENVELOPE_BYTES:
                return self._quarantine(
                    macro_id=str(env_dict.get("macro_id", "oversized")),
                    sender_did=str(env_dict.get("sender_did", "")),
                    reason="envelope_exceeds_4096_bytes",
                )
        else:
            return self._quarantine(macro_id="invalid_type", sender_did="", reason="unsupported_envelope_type")

        if not isinstance(env_dict, dict):
            return self._quarantine(macro_id="malformed", sender_did="", reason="envelope_not_dict")

        macro_id = str(env_dict.get("macro_id", "") or "unknown")
        sender_did = str(env_dict.get("sender_did", "") or "")

        # Step 2b: Hard R5 private-taint rejection on receive
        if (
            int(env_dict.get("taint_local_private", 0) or 0) == 1
            or bool(int(env_dict.get("taint_flags", 0) or 0) & TAINT_LOCAL_PRIVATE)
            or has_private_taint(env_dict)
        ):
            return self._quarantine(
                macro_id=macro_id,
                sender_did=sender_did,
                reason="DENY_EGRESS:private_taint_rejected_on_receive",
            )

        # Step 3: Verify Ed25519 signature + explicit Allowlist (never omitted, never None!)
        sig_ok, verified_signer = verify_payload(env_dict, allowlist=self.allowlist)
        if not sig_ok or not verified_signer or verified_signer != sender_did:
            reason = (
                "unauthorized_peer_did"
                if (verified_signer is not None and not self.allowlist.contains(verified_signer))
                else "invalid_ed25519_signature"
            )
            return self._quarantine(macro_id=macro_id, sender_did=sender_did or (verified_signer or ""), reason=reason)

        try:
            env = SkillMacroEnvelope.from_dict(env_dict)
        except (ValueError, KeyError, TypeError) as exc:
            return self._quarantine(macro_id=macro_id, sender_did=verified_signer, reason=f"malformed_envelope:{exc}")

        # Verify content_hash matches code & metadata integrity
        expected_ch = compute_macro_content_hash(
            code=env.code,
            entrypoint=env.entrypoint,
            ops=env.ops,
            task_signature=env.task_signature,
            preconditions=env.preconditions,
            postconditions=env.postconditions,
        )
        if env.content_hash != expected_ch:
            return self._quarantine(
                macro_id=env.macro_id,
                sender_did=verified_signer,
                reason="content_hash_tampered",
            )

        # Step 4: NEVER trust env.sender_attestation — construct local CascadeTask & re-verify
        with self._lock:
            local_task = self.task_registry.get(env.task_signature)
        if local_task is not None:
            task = local_task
        else:
            try:
                task = build_task_from_verification_spec(
                    env.verification_spec,
                    entrypoint=env.entrypoint,
                    receiver_seed_salt=self._receiver_salt,
                    config=self.evaluator.config,
                )
            except Exception as exc:  # noqa: BLE001
                return self._quarantine(
                    macro_id=env.macro_id,
                    sender_did=verified_signer,
                    reason=f"invalid_verification_spec:{exc}",
                )

        # Step 5: Execute local CascadeEvaluator Levels 0 -> 1 -> 2 from scratch!
        res = self.evaluator.evaluate(env.code, task, origin=EpistemicOrigin.EXTERNAL_WEB)
        if (
            res.level_reached != 2
            or not res.passed_all
            or res.wrong_go != 0
            or res.attestation is None
            or res.origin is not EpistemicOrigin.LOCAL_VERIFIED
        ):
            return self._quarantine(
                macro_id=env.macro_id,
                sender_did=verified_signer,
                reason=f"local_level2_rejected:{res.reject_reason or 'failed'}",
                wrong_go=res.wrong_go,
            )

        # Verify receiver's OWN newly issued attestation through local EpistemicWriteBarrier
        wb_decision = self.write_barrier.evaluate_write(
            claim_hash=res.claim_hash,
            attestation=res.attestation,
            source_taint=TAINT_NONE,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
        )
        if not wb_decision.allowed:
            return self._quarantine(
                macro_id=env.macro_id,
                sender_did=verified_signer,
                reason=f"write_barrier_rejected:{wb_decision.reason}",
                wrong_go=res.wrong_go,
            )

        # Step 6: Promote EXTERNAL_WEB -> LOCAL_VERIFIED & 1-Shot compile online into local library!
        sample_in = task.core_cases[0][0] if task.core_cases else None
        sample_out = task.core_cases[0][1] if task.core_cases else None
        candidate = {
            "code": env.code,
            "entrypoint": env.entrypoint,
            "ops": list(env.ops),
            "task_signature": env.task_signature,
            "preconditions": list(env.preconditions),
            "postconditions": list(env.postconditions),
        }
        try:
            compiled_macro = compile_oneshot_verified_macro(
                candidate,
                res,
                library=self.library,
                identity_or_seed=self.identity,
                write_barrier=self.write_barrier,
                task_signature=env.task_signature,
                preconditions=env.preconditions,
                postconditions=env.postconditions,
                sample_input=sample_in,
                sample_output=sample_out,
            )
        except Exception as exc:  # noqa: BLE001
            return self._quarantine(
                macro_id=env.macro_id,
                sender_did=verified_signer,
                reason=f"oneshot_compile_failed:{exc}",
                wrong_go=res.wrong_go,
            )

        # Optional durable SDMEM001 record write ONLY after full LOCAL_VERIFIED promotion
        if self.shard_writer is not None and not getattr(self.shard_writer, "_closed", False):
            self.shard_writer.write_text_record(
                concept_id=f"skill:{compiled_macro.macro_id}",
                key_text=f"{compiled_macro.task_signature} {' '.join(compiled_macro.ops)}",
                value_text=compiled_macro.ast_pattern[:256],
                salience=1.0,
                metadata={
                    "macro_id": compiled_macro.macro_id,
                    "task_signature": compiled_macro.task_signature,
                    "origin": EpistemicOrigin.LOCAL_VERIFIED.name,
                    "taint_local_private": 0,
                    "attestation_mac_hex": res.attestation.mac_128.hex(),
                },
                origin=EpistemicOrigin.LOCAL_VERIFIED,
            )

        # Also store re-signed local envelope so this node can propagate verified skills further
        try:
            local_env = SkillMacroEnvelope.build_signed(
                compiled_macro,
                identity=self.identity,
                verification_spec=env.verification_spec,
                sender_attestation=res.attestation,
                taint_local_private=0,
            )
        except Exception:  # noqa: BLE001
            local_env = None

        outcome = MacroSyncOutcome(
            accepted=True,
            macro_id=compiled_macro.macro_id,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
            reason="promoted_local_verified_l2",
            wrong_go=0,
            macro=compiled_macro,
            attestation=res.attestation,
            cascade_result=res,
        )
        with self._lock:
            self.promoted_count += 1
            if local_env is not None:
                self._local_envelopes[compiled_macro.macro_id] = local_env
            self.received_outcomes.append(outcome)
        return outcome

    def receive_self_state(self, incoming: bytes | SelfStateDeltaPacket) -> tuple[SelfStateDeltaPacket, bool]:
        pkt = incoming if isinstance(incoming, SelfStateDeltaPacket) else SelfStateDeltaPacket.from_bytes(incoming)
        with self._lock:
            winner, updated = merge_self_state_hlc(self.self_state, pkt)
            self.self_state = winner
            return winner, updated

    def receive_anchor_batch(self, raw: bytes) -> MergeReport:
        valid, corrupted = AnchorDeltaBatch.unpack(raw)
        rep = self.anchor_dag.merge_raw_anchors([a.to_bytes() for a in valid])
        return MergeReport(
            added=rep.added,
            duplicates_skipped=rep.duplicates_skipped,
            corrupted_rejected=rep.corrupted_rejected + corrupted,
            total_anchors=rep.total_anchors,
            merkle_root_hex=rep.merkle_root_hex,
        )

    def receive_vsa_delta(self, incoming: bytes | VSADeltaPacket) -> bool:
        pkt = incoming if isinstance(incoming, VSADeltaPacket) else VSADeltaPacket.from_bytes(incoming)
        return merge_vsa_delta(self.vsa_store, pkt)

    # -- QUIC Stream Wire Handlers --------------------------------------------------

    def _on_quic_stream(self, conn: QuicConnection, frame: QuicStreamFrame) -> None:
        if not frame.data:
            return
        msg_type = frame.data[0]
        body = frame.data[1:]

        if msg_type == SYNC_MSG_BLOOM_OFFER:
            self._handle_bloom_offer(conn, body)
        elif msg_type == SYNC_MSG_MACRO_ENVELOPE:
            self.receive_macro_envelope(body)
        elif msg_type == SYNC_MSG_SELF_STATE:
            try:
                self.receive_self_state(body)
            except ValueError:
                pass
        elif msg_type == SYNC_MSG_ANCHOR_BATCH:
            try:
                self.receive_anchor_batch(body)
            except ValueError:
                pass
        elif msg_type == SYNC_MSG_VSA_DELTA:
            try:
                self.receive_vsa_delta(body)
            except (ValueError, PrivateEgressDeniedError):
                pass
        elif msg_type == SYNC_MSG_SYNC_DONE:
            try:
                info = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                info = {}
            did = conn.remote_node_id.did
            with self._lock:
                self._sync_done_payloads[did] = info
                ev = self._sync_done_events.get(did)
            if ev is not None:
                ev.set()

    def _handle_bloom_offer(self, conn: QuicConnection, body: bytes) -> None:
        try:
            remote_bloom = SkillBloomFilter.from_bytes(body)
        except ValueError:
            return

        missing_envs, macro_total, macro_filtered = self.filter_missing_envelopes(remote_bloom)
        missing_anchors, anchor_total, anchor_filtered = self.filter_missing_anchors(remote_bloom)

        macros_sent = 0
        for env in missing_envs:
            try:
                wire = env.to_bytes()
            except (PrivateEgressDeniedError, ValueError):
                with self._lock:
                    self.egress_denied_count += 1
                continue
            conn.send_stream(bytes([SYNC_MSG_MACRO_ENVELOPE]) + wire)
            macros_sent += 1

        anchors_sent = 0
        if missing_anchors:
            batch = AnchorDeltaBatch.pack(missing_anchors)
            conn.send_stream(bytes([SYNC_MSG_ANCHOR_BATCH]) + batch)
            anchors_sent = len(missing_anchors)

        with self._lock:
            cur_state = self.self_state
        if cur_state is not None:
            conn.send_stream(bytes([SYNC_MSG_SELF_STATE]) + cur_state.to_bytes())

        vsa_sent = 0
        for vp in self.vsa_store.all_packets():
            try:
                conn.send_stream(bytes([SYNC_MSG_VSA_DELTA]) + vp.to_bytes())
                vsa_sent += 1
            except (PrivateEgressDeniedError, ValueError):
                continue

        done_payload = json.dumps(
            {
                "candidates_total": macro_total + anchor_total,
                "bloom_filtered_out": macro_filtered + anchor_filtered,
                "macros_sent": macros_sent,
                "anchors_sent": anchors_sent,
                "vsa_sent": vsa_sent,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        conn.send_stream(bytes([SYNC_MSG_SYNC_DONE]) + done_payload)

    def push_macro_to_peer(self, conn: QuicConnection, envelope: SkillMacroEnvelope) -> int:
        """Send a single signed ``<= 4 KiB`` ``SkillMacroEnvelope`` over an encrypted QUIC stream."""
        try:
            wire = envelope.to_bytes()
        except PrivateEgressDeniedError:
            with self._lock:
                self.egress_denied_count += 1
            raise
        conn.send_stream(bytes([SYNC_MSG_MACRO_ENVELOPE]) + wire)
        return len(wire)

    def wait_for_outcomes(self, min_count: int, *, timeout: float = 3.0) -> list[MacroSyncOutcome]:
        """Wait until at least ``min_count`` macro receive outcomes have been recorded."""
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            with self._lock:
                if len(self.received_outcomes) >= int(min_count):
                    return list(self.received_outcomes)
            time.sleep(0.005)
        with self._lock:
            return list(self.received_outcomes)

    def sync_from_peer(
        self,
        conn: QuicConnection,
        *,
        extra_known_ids: Iterable[str] = (),
        timeout: float = 3.0,
    ) -> SyncRoundReport:
        """Initiate a Bloom-filtered zero-file pull sync from ``conn`` over encrypted QUIC."""
        t0 = time.perf_counter()
        remote_did = conn.remote_node_id.did

        with self._lock:
            before_promoted = self.promoted_count
            before_quarantined = self.quarantine_count
            before_received = len(self.received_outcomes)
            before_anchors = len(self.anchor_dag)
            before_state = self.self_state
            before_vsa = len(self.vsa_store.applied_ids)
            ev = threading.Event()
            self._sync_done_events[remote_did] = ev
            self._sync_done_payloads.pop(remote_did, None)

        bloom = self.build_bloom_filter(extra_known_ids=extra_known_ids)
        bloom_bytes = bloom.to_bytes()
        conn.send_stream(bytes([SYNC_MSG_BLOOM_OFFER]) + bloom_bytes)

        if not ev.wait(timeout=timeout):
            raise SkillSyncError(f"timed out waiting for Bloom-filtered QUIC skill sync from {remote_did}")

        with self._lock:
            done_info = dict(self._sync_done_payloads.pop(remote_did, {}))
            self._sync_done_events.pop(remote_did, None)
            macros_received = len(self.received_outcomes) - before_received
            macros_promoted = self.promoted_count - before_promoted
            macros_quarantined = self.quarantine_count - before_quarantined
            anchors_merged = len(self.anchor_dag) - before_anchors
            state_updated = self.self_state != before_state
            vsa_merged = len(self.vsa_store.applied_ids) - before_vsa

        return SyncRoundReport(
            remote_did=remote_did,
            bloom_bytes=len(bloom_bytes),
            candidates_total=int(done_info.get("candidates_total", 0)),
            bloom_filtered_out=int(done_info.get("bloom_filtered_out", 0)),
            macros_sent=int(done_info.get("macros_sent", 0)),
            macros_received=macros_received,
            macros_promoted=macros_promoted,
            macros_quarantined=macros_quarantined,
            anchors_sent=int(done_info.get("anchors_sent", 0)),
            anchors_merged=anchors_merged,
            self_state_updated=state_updated,
            vsa_deltas_merged=vsa_merged,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )


def mupc_fast_weight_l2_delta(network: Any, snapshot_before: Sequence[tuple[np.ndarray, np.ndarray, float]]) -> float:
    """Compute exact L2 norm change across all ``MuPCNetwork`` fast-weight shadow tensors."""
    total_sq = 0.0
    for layer, (prev_shadow, _prev_t, _prev_sc) in zip(network.layers, snapshot_before, strict=True):
        diff = np.asarray(layer.w_fast_shadow, dtype=np.float64) - np.asarray(prev_shadow, dtype=np.float64)
        total_sq += float(np.sum(diff * diff))
    return float(math.sqrt(total_sq))


__all__ = [
    "MAX_MACRO_ENVELOPE_BYTES",
    "MAX_VSA_DELTA_BYTES",
    "SYNC_MSG_ANCHOR_BATCH",
    "SYNC_MSG_BLOOM_OFFER",
    "SYNC_MSG_MACRO_ENVELOPE",
    "SYNC_MSG_SELF_STATE",
    "SYNC_MSG_SYNC_DONE",
    "SYNC_MSG_VSA_DELTA",
    "AnchorDeltaBatch",
    "MacroSyncOutcome",
    "PrivateEgressDeniedError",
    "QuarantineRecord",
    "SelfStateDeltaPacket",
    "SkillBloomFilter",
    "SkillMacroEnvelope",
    "SkillSyncError",
    "SkillSyncManager",
    "SyncRoundReport",
    "VSADeltaPacket",
    "VSADeltaStore",
    "build_task_from_verification_spec",
    "compute_macro_content_hash",
    "merge_self_state_hlc",
    "merge_vsa_delta",
    "mupc_fast_weight_l2_delta",
    "validate_anchor_delta_bytes",
]
