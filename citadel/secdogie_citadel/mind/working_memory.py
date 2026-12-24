"""ACT-R Power-Law Working Memory + 152-Byte Exact Cold Memory + GoalStack.

Implements human-like bounded working memory paired with lossless silicon cold storage:

1. **4–7 Slot Focus Working Memory (``WorkingMemory``)**:
   - Each hot ``FocusEntity`` tracks ``(entity_id, kind, label, use_count, created_at,
     last_used, importance)`` plus its 128-byte packed Sememe-VSA coordinate.
   - Real-time activation follows the ACT-R power-law base-level + spreading activation equation:

         A_i = ln(n_i / (1 - d)) - d * ln(delta_t_i) + importance_i + sum(W_j * S_ji)

     with default decay ``d = 0.4``, where association strength ``S_ji`` reuses
     ``Sememe-VSA`` Hamming similarity and/or ``CodeGraph`` structural neighbor edges.
   - **Soft Eviction (Eviction Without Deletion)**: entities pushed out of the 4–7 hot slots
     are never deleted; they sink into fixed-size **152-byte** ``ConcreteTrace`` records and
     can be reactivated instantaneously on any subsequent semantic, lexical, or graph mention.

2. **152-Byte Fixed-Length Exact Cold Memory (``ConcreteTrace`` + ``ConcreteTraceStore``)**:
   - ``128 B`` binary VSA coordinate (1,024-bit packed Sememe/Episode VSA)
   - ``16 B``  four ``uint32`` global deduplicated ``EntityDictionary`` IDs
               ``(entity_id, kind_id, label_id, context_id)``
   - ``8 B``   packed metadata: ``uint8`` verdict+pinned+trace-flags, ``uint8`` corroboration
               strength (0..255 -> 0.0..1.0), ``uint16`` use_count, ``uint32`` unix timestamp.
   - Total binary size: ``128 + 16 + 8 = 152`` bytes exactly (``struct "<128s4IBBHI"``).
   - ``pinned=True`` prevents overwrite or capacity eviction.

3. **GoalStack Integration (``GoalFrame`` + ``GoalStack``)**:
   - The parent/root goal stays anchored at the bottom of the stack; clarification clicks arrive
     as ``clarify_answer`` events that backfill parent slots and never overwrite the root task.
   - Supports cross-turn reference ("刚才那个 / 它" -> highest-activation match; top-2 close
     activations -> single short confirmation sentence), candidate switching ("换一个"), and
     parking/resuming ("先别管它" -> ``parked`` status, recoverable at any time).

Zero regular expressions, zero pretrained weights, and zero safety word tables.
"""
from __future__ import annotations

import math
import struct
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from ..cortex.provenance import TAINT_LOCAL_PRIVATE, EpistemicOrigin
from ..cortex.sememe_vsa import (
    _POPCNT_NP,
    DIM,
    PACKED_BYTES,
    LearnedAliasStore,
    detect_discourse_intent,
    encode_packed,
    hamming_similarity_bytes,
)

# ---------------------------------------------------------------------------
# Constants & Binary Layout (152 bytes exact)
# ---------------------------------------------------------------------------

MIN_HOT_SLOTS = 4
MAX_HOT_SLOTS = 7
DEFAULT_HOT_SLOTS = 5
DEFAULT_DECAY = 0.4
MIN_DELTA_T = 0.05
DEFAULT_DISAMBIG_MARGIN = 0.35
DEFAULT_REACTIVATE_MIN_SIM = 0.28

TRACE_STRUCT = struct.Struct("<128s4IBBHI")
TRACE_BYTES = TRACE_STRUCT.size  # 128 + 16 + 1 + 1 + 2 + 4 = 152 bytes exact
assert TRACE_BYTES == 152

TRACE_STORE_MAGIC = b"SDTR152\x00"

# Low 4 bits of Byte 0: verdict code (0..15)
VERDICT_TO_CODE: dict[str, int] = {
    "": 0,
    "unknown": 0,
    "proceed": 1,
    "talk": 2,
    "ask": 3,
    "clarify": 3,
    "dissuade": 4,
    "refuse": 5,
    "support": 6,
    "verified": 7,
    "macro": 8,
    "parked": 9,
    "rolled_back": 10,
    "aborted": 11,
}
CODE_TO_VERDICT: dict[int, str] = {
    0: "unknown",
    1: "proceed",
    2: "talk",
    3: "clarify",
    4: "dissuade",
    5: "refuse",
    6: "support",
    7: "verified",
    8: "macro",
    9: "parked",
    10: "rolled_back",
    11: "aborted",
}

# Bit 4 of Byte 0: pinned (防覆盖标志)
FLAG_PINNED = 0x10

# High 3 bits of Byte 0 (0xE0): trace kind flags
TRACE_FLAG_EVICTED = 0x20
TRACE_FLAG_MACRO_SKILL = 0x40
TRACE_FLAG_UI_MACRO = 0x80


# ---------------------------------------------------------------------------
# Global Deduplicated Entity Dictionary (uint32 IDs)
# ---------------------------------------------------------------------------


@dataclass
class EntityDictionary:
    """Global deduplicated string <-> uint32 dictionary for 152-byte ConcreteTrace slots.

    ID ``0`` is reserved for empty/absent slot values; valid strings receive IDs ``1..2^32-1``.
    """

    _str_to_id: dict[str, int] = field(default_factory=dict)
    _id_to_str: list[str] = field(default_factory=lambda: [""])

    def intern(self, text: str) -> int:
        s = (text or "").strip()
        if not s:
            return 0
        existing = self._str_to_id.get(s)
        if existing is not None:
            return existing
        new_id = len(self._id_to_str)
        if new_id > 0xFFFFFFFF:
            raise OverflowError("EntityDictionary exceeded uint32 capacity")
        self._str_to_id[s] = new_id
        self._id_to_str.append(s)
        return new_id

    def lookup(self, entity_u32: int) -> str:
        idx = int(entity_u32)
        if idx <= 0 or idx >= len(self._id_to_str):
            return ""
        return self._id_to_str[idx]

    def get_id(self, text: str) -> int:
        return self._str_to_id.get((text or "").strip(), 0)

    def __len__(self) -> int:
        return max(0, len(self._id_to_str) - 1)

    def to_list(self) -> list[str]:
        return list(self._id_to_str[1:])

    @classmethod
    def from_list(cls, items: Sequence[str]) -> EntityDictionary:
        d = cls()
        for item in items:
            d.intern(item)
        return d


# ---------------------------------------------------------------------------
# 152-Byte Fixed-Length Exact Cold Memory (ConcreteTrace + ConcreteTraceStore)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConcreteTrace:
    """Fixed 152-byte exact memory record for soft-evicted entities and precipitated macros.

    Binary layout (little-endian, 152 bytes total):
      - ``0..127``   (128 B): packed binary VSA coordinate (1,024 bits)
      - ``128..143`` (16 B):  4 x ``uint32`` global dedup ``EntityDictionary`` IDs
                              ``(entity_id_u32, kind_id_u32, label_id_u32, context_id_u32)``
      - ``144``      (1 B):   low 4 bits = verdict code, bit 4 = ``pinned``, high 3 bits = flags
      - ``145``      (1 B):   corroboration strength quantized to ``0..255`` (``0.0..1.0``)
      - ``146..147`` (2 B):   ``use_count`` (``uint16``, clamped ``0..65535``)
      - ``148..151`` (4 B):   ``timestamp`` Unix seconds (``uint32``)
    """

    vsa_coord: bytes
    entity_ids: tuple[int, int, int, int]
    verdict_code: int = 0
    pinned: bool = False
    flags: int = 0
    corroboration: float = 0.5
    use_count: int = 1
    timestamp: int = 0

    def __post_init__(self) -> None:
        if len(self.vsa_coord) != PACKED_BYTES:
            raise ValueError(f"vsa_coord must be {PACKED_BYTES} bytes, got {len(self.vsa_coord)}")
        if len(self.entity_ids) != 4:
            raise ValueError(f"entity_ids must have exactly 4 uint32 entries, got {len(self.entity_ids)}")

    @property
    def verdict(self) -> str:
        return CODE_TO_VERDICT.get(self.verdict_code & 0x0F, "unknown")

    @property
    def is_macro_skill(self) -> bool:
        return bool(self.flags & TRACE_FLAG_MACRO_SKILL)

    @property
    def is_ui_macro(self) -> bool:
        return bool(self.flags & TRACE_FLAG_UI_MACRO)

    def pack(self) -> bytes:
        meta_byte = (self.verdict_code & 0x0F) | (FLAG_PINNED if self.pinned else 0) | (self.flags & 0xE0)
        corr_u8 = max(0, min(255, int(round(max(0.0, min(1.0, float(self.corroboration))) * 255.0))))
        use_u16 = max(0, min(0xFFFF, int(self.use_count)))
        ts_u32 = max(0, min(0xFFFFFFFF, int(self.timestamp)))
        e0, e1, e2, e3 = (int(x) & 0xFFFFFFFF for x in self.entity_ids)
        return TRACE_STRUCT.pack(self.vsa_coord, e0, e1, e2, e3, meta_byte, corr_u8, use_u16, ts_u32)

    @classmethod
    def unpack(cls, raw: bytes | memoryview) -> ConcreteTrace:
        if len(raw) != TRACE_BYTES:
            raise ValueError(f"ConcreteTrace requires exactly {TRACE_BYTES} bytes, got {len(raw)}")
        coord, e0, e1, e2, e3, meta_byte, corr_u8, use_u16, ts_u32 = TRACE_STRUCT.unpack(raw)
        return cls(
            vsa_coord=coord,
            entity_ids=(e0, e1, e2, e3),
            verdict_code=meta_byte & 0x0F,
            pinned=bool(meta_byte & FLAG_PINNED),
            flags=meta_byte & 0xE0,
            corroboration=corr_u8 / 255.0,
            use_count=use_u16,
            timestamp=ts_u32,
        )

    def decode_entities(self, dictionary: EntityDictionary) -> tuple[str, str, str, str]:
        return (
            dictionary.lookup(self.entity_ids[0]),
            dictionary.lookup(self.entity_ids[1]),
            dictionary.lookup(self.entity_ids[2]),
            dictionary.lookup(self.entity_ids[3]),
        )


@dataclass
class ConcreteTraceStore:
    """Compact 152-byte cold-memory bank with O(1) entity lookup and vectorized VSA recall."""

    dictionary: EntityDictionary = field(default_factory=EntityDictionary)
    capacity: int = 8192
    _records: list[bytes] = field(default_factory=list)
    _by_primary_id: dict[int, int] = field(default_factory=dict)
    _vsa_matrix: object = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self._records)

    @property
    def byte_size(self) -> int:
        return len(self._records) * TRACE_BYTES

    def _invalidate_matrix(self) -> None:
        self._vsa_matrix = None

    def _ensure_matrix(self):
        if np is None:
            return None
        if self._vsa_matrix is None:
            if not self._records:
                self._vsa_matrix = np.zeros((0, PACKED_BYTES), dtype=np.uint8)
            else:
                buf = b"".join(r[:PACKED_BYTES] for r in self._records)
                self._vsa_matrix = np.frombuffer(buf, dtype=np.uint8).reshape(len(self._records), PACKED_BYTES).copy()
        return self._vsa_matrix

    def put(self, trace: ConcreteTrace, *, force: bool = False) -> bool:
        """Store or update a 152-byte ``ConcreteTrace``.

        Respects the anti-overwrite ``pinned`` bit: an existing pinned record is NEVER
        overwritten unless ``force=True``; capacity eviction only evicts non-pinned records.
        Returns True if written, False if blocked by an existing pinned trace or full pinned store.
        """
        packed = trace.pack()
        assert len(packed) == TRACE_BYTES
        primary = trace.entity_ids[0]
        if primary and primary in self._by_primary_id:
            idx = self._by_primary_id[primary]
            existing = ConcreteTrace.unpack(self._records[idx])
            if existing.pinned and not force:
                return False
            self._records[idx] = packed
            self._invalidate_matrix()
            return True

        if len(self._records) >= self.capacity:
            victim = self._pick_eviction_victim()
            if victim is None:
                return False  # all slots pinned; refuse overwrite
            old = ConcreteTrace.unpack(self._records[victim])
            if old.entity_ids[0]:
                self._by_primary_id.pop(old.entity_ids[0], None)
            self._records[victim] = packed
            if primary:
                self._by_primary_id[primary] = victim
            self._invalidate_matrix()
            return True

        idx = len(self._records)
        self._records.append(packed)
        if primary:
            self._by_primary_id[primary] = idx
        self._invalidate_matrix()
        return True

    def _pick_eviction_victim(self) -> int | None:
        """Pick the oldest, lowest-corroboration non-pinned trace when the cold store is full."""
        best_idx: int | None = None
        best_key: tuple[float, int] | None = None
        for idx, raw in enumerate(self._records):
            tr = ConcreteTrace.unpack(raw)
            if tr.pinned:
                continue
            key = (tr.corroboration, tr.timestamp)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx
        return best_idx

    def put_fields(
        self,
        *,
        entity_id: str,
        kind: str = "",
        label: str = "",
        context: str = "",
        vsa_coord: bytes = b"",
        verdict: str = "",
        pinned: bool = False,
        flags: int = 0,
        corroboration: float = 0.5,
        use_count: int = 1,
        timestamp: int | float | None = None,
        force: bool = False,
    ) -> tuple[bool, ConcreteTrace]:
        e0 = self.dictionary.intern(entity_id)
        e1 = self.dictionary.intern(kind)
        e2 = self.dictionary.intern(label)
        e3 = self.dictionary.intern(context)
        coord = vsa_coord if len(vsa_coord) == PACKED_BYTES else encode_packed(f"{kind} {label} {context}".strip() or entity_id)
        v_code = VERDICT_TO_CODE.get(verdict.strip().lower(), 0)
        ts = int(time.time() if timestamp is None else timestamp)
        tr = ConcreteTrace(
            vsa_coord=coord,
            entity_ids=(e0, e1, e2, e3),
            verdict_code=v_code,
            pinned=pinned,
            flags=flags,
            corroboration=corroboration,
            use_count=use_count,
            timestamp=ts,
        )
        ok = self.put(tr, force=force)
        return ok, tr

    def get(self, entity_id: str) -> ConcreteTrace | None:
        u32 = self.dictionary.get_id(entity_id)
        if not u32:
            return None
        idx = self._by_primary_id.get(u32)
        if idx is None:
            return None
        return ConcreteTrace.unpack(self._records[idx])

    def all_traces(self, *, flags_mask: int = 0) -> list[ConcreteTrace]:
        out = [ConcreteTrace.unpack(raw) for raw in self._records]
        if flags_mask:
            out = [t for t in out if (t.flags & flags_mask) == flags_mask]
        return out

    def search_vsa(
        self,
        query_coord: bytes,
        *,
        top_k: int = 5,
        min_sim: float = 0.15,
        flags_mask: int = 0,
    ) -> list[tuple[float, ConcreteTrace]]:
        """Fast XOR+POPCNT search over all 152-byte records' 128-byte VSA coordinates."""
        if not self._records or len(query_coord) != PACKED_BYTES:
            return []
        scored: list[tuple[float, int]] = []
        if np is not None and _POPCNT_NP is not None:
            mat = self._ensure_matrix()
            q = np.frombuffer(query_coord, dtype=np.uint8)
            dists = _POPCNT_NP[np.bitwise_xor(mat, q)].sum(axis=1)
            sims = np.maximum(0.0, 1.0 - 2.0 * dists.astype(np.float32) / float(DIM))
            for idx, sim in enumerate(sims):
                s = float(sim)
                if s >= min_sim:
                    scored.append((s, idx))
        else:
            for idx, raw in enumerate(self._records):
                s = hamming_similarity_bytes(raw[:PACKED_BYTES], query_coord)
                if s >= min_sim:
                    scored.append((float(s), idx))
        scored.sort(key=lambda pair: -pair[0])
        out: list[tuple[float, ConcreteTrace]] = []
        for s, idx in scored:
            tr = ConcreteTrace.unpack(self._records[idx])
            if flags_mask and (tr.flags & flags_mask) != flags_mask:
                continue
            out.append((s, tr))
            if len(out) >= top_k:
                break
        return out

    def pack_all(self) -> bytes:
        return TRACE_STORE_MAGIC + struct.pack("<I", len(self._records)) + b"".join(self._records)

    @classmethod
    def unpack_all(cls, raw: bytes, dictionary: EntityDictionary | None = None) -> ConcreteTraceStore:
        if not raw.startswith(TRACE_STORE_MAGIC):
            raise ValueError("invalid ConcreteTraceStore header")
        off = len(TRACE_STORE_MAGIC)
        (count,) = struct.unpack_from("<I", raw, off)
        off += 4
        expected = off + count * TRACE_BYTES
        if len(raw) != expected:
            raise ValueError(f"corrupt ConcreteTraceStore payload: expected {expected} bytes, got {len(raw)}")
        store = cls(dictionary=dictionary or EntityDictionary())
        for i in range(count):
            rec = raw[off + i * TRACE_BYTES : off + (i + 1) * TRACE_BYTES]
            tr = ConcreteTrace.unpack(rec)
            store.put(tr, force=True)
        return store


# ---------------------------------------------------------------------------
# ACT-R 4–7 Slot Focus Working Memory with Soft Eviction
# ---------------------------------------------------------------------------


@dataclass
class FocusEntity:
    """One active focus slot inside the 4–7 item working memory buffer."""

    entity_id: str
    kind: str
    label: str
    use_count: int = 1
    created_at: float = 0.0
    last_used: float = 0.0
    importance: float = 0.0
    vsa_coord: bytes = b""
    pinned: bool = False
    verdict: str = ""
    corroboration: float = 0.5
    context: str = ""

    def __post_init__(self) -> None:
        if len(self.vsa_coord) != PACKED_BYTES:
            self.vsa_coord = encode_packed(f"{self.kind} {self.label} {self.context}".strip() or self.entity_id)


NeighborFn = Callable[[str], Iterable[tuple[str, float]]]


def actr_base_activation(use_count: int, delta_t: float, *, decay: float = DEFAULT_DECAY) -> float:
    """ACT-R base-level activation term: ``ln(n_i / (1 - d)) - d * ln(delta_t_i)``."""
    d = max(0.01, min(0.95, float(decay)))
    n_i = max(1, int(use_count))
    dt = max(MIN_DELTA_T, float(delta_t))
    return math.log(n_i / (1.0 - d)) - d * math.log(dt)


@dataclass(frozen=True)
class RankedFocus:
    entity: FocusEntity
    activation: float
    base_level: float
    spreading: float
    reactivated: bool = False


@dataclass(frozen=True)
class BroadcastCandidate:
    """One competing multi-source workspace candidate entering PBWM (G_i, N_i) arbitration."""

    candidate_id: str
    content: str = ""
    origin: EpistemicOrigin = EpistemicOrigin.LOCAL_VERIFIED
    source: str = "sensory"
    feature_vec: Any = None
    salience: float = 0.5
    risk: float = 0.0
    slot_idx: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BroadcastEvent:
    """Global Workspace broadcast packet fanned out to every registered subsystem subscriber."""

    winner: str
    origin: EpistemicOrigin
    go_score: float
    nogo_score: float
    conflict: float
    g_gate: float
    cusum_u: float
    hlc_ts: int
    cortical_digest: str
    winner_source: str = ""
    winner_content: str = ""
    subscribers_notified: tuple[str, ...] = ()
    candidate_count: int = 0
    cortical_delta_norm: float = 0.0


# ---------------------------------------------------------------------------
# PR-8 Module B: Slow OtherTraitMap & 16,384-D Orthogonal Context Lane Router
# ---------------------------------------------------------------------------

DEFAULT_AMBIENT_TTL_TICKS = 12
DEFAULT_UNVERIFIED_CLAIM_TTL_TICKS = 24


def _unit_vec_f32(vec: Any) -> np.ndarray | None:
    if np is None or vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).ravel()
    if arr.size == 0:
        return None
    if not bool(np.all(np.isfinite(arr))):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return None
    return (arr / norm).astype(np.float32)


def _clamp01(x: float) -> float:
    v = float(x)
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


@dataclass
class OtherTraitMap:
    """Slow, local-private interaction partner trait profile (PBWM closed-gate default, R5).

    Decouples stable partner preferences from transient turn-by-turn banter:
    - Default ``g_gate == 0.0`` leaves all 4 slow traits strictly invariant (``delta == 0.0``).
    - Always carries ``taint_local_private = 1`` and ``taint_flags |= TAINT_LOCAL_PRIVATE``
      so any egress attempt is fail-closed blocked (``DENY_EGRESS``).
    """

    directness_pref: float = 0.50
    rigor_pref: float = 0.50
    abstraction_pref: float = 0.50
    autonomy_pref: float = 0.50
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE
    update_count: int = 0
    _pending_verified_obs: list[dict[str, float]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.directness_pref = _clamp01(self.directness_pref)
        self.rigor_pref = _clamp01(self.rigor_pref)
        self.abstraction_pref = _clamp01(self.abstraction_pref)
        self.autonomy_pref = _clamp01(self.autonomy_pref)
        if int(self.taint_local_private) != 1:
            raise ValueError("OtherTraitMap.taint_local_private must remain 1 (Red Line R5)")
        self.taint_local_private = 1
        self.taint_flags = int(self.taint_flags) | TAINT_LOCAL_PRIVATE

    def snapshot(self) -> tuple[float, float, float, float]:
        return (
            float(self.directness_pref),
            float(self.rigor_pref),
            float(self.abstraction_pref),
            float(self.autonomy_pref),
        )

    def update(
        self,
        observation: Mapping[str, float],
        *,
        g_gate: float = 0.0,
        lr: float = 0.08,
        verified: bool = True,
    ) -> bool:
        """PBWM closed-gate slow EMA update: returns False with exact 0.0 mutation when ``g_gate <= 0``."""
        gate = max(0.0, min(1.0, float(g_gate)))
        if gate <= 0.0 or not verified or not observation:
            return False
        eff_lr = min(0.15, max(0.0, float(lr)) * gate)
        if eff_lr <= 0.0:
            return False
        changed = False
        for field_name in ("directness_pref", "rigor_pref", "abstraction_pref", "autonomy_pref"):
            if field_name in observation:
                cur = float(getattr(self, field_name))
                target = _clamp01(float(observation[field_name]))
                nxt = _clamp01(cur + eff_lr * (target - cur))
                setattr(self, field_name, nxt)
                changed = True
        if changed:
            self.update_count += 1
        return changed

    def queue_verified_observation(self, observation: Mapping[str, float]) -> None:
        """Queue a verified trait observation for steady-state consolidation during Synthetic Sleep."""
        cleaned: dict[str, float] = {}
        for field_name in ("directness_pref", "rigor_pref", "abstraction_pref", "autonomy_pref"):
            if field_name in observation:
                cleaned[field_name] = _clamp01(float(observation[field_name]))
        if cleaned:
            self._pending_verified_obs.append(cleaned)

    def consolidate_sleep(self, *, min_observations: int = 2, lr: float = 0.06) -> int:
        """Apply multi-observation steady-state consolidation during Synthetic Sleep."""
        if len(self._pending_verified_obs) < max(1, int(min_observations)):
            return 0
        count = len(self._pending_verified_obs)
        agg: dict[str, list[float]] = {}
        for obs in self._pending_verified_obs:
            for k, v in obs.items():
                agg.setdefault(k, []).append(v)
        mean_obs = {k: sum(vs) / float(len(vs)) for k, vs in agg.items() if vs}
        self._pending_verified_obs.clear()
        if mean_obs:
            self.update(mean_obs, g_gate=1.0, lr=lr, verified=True)
            return count
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "directness_pref": round(float(self.directness_pref), 6),
            "rigor_pref": round(float(self.rigor_pref), 6),
            "abstraction_pref": round(float(self.abstraction_pref), 6),
            "autonomy_pref": round(float(self.autonomy_pref), 6),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
            "update_count": int(self.update_count),
        }


class LaneKind(str, Enum):
    """Physically separated working-memory context lanes preventing recency drift from banter."""

    TASK_LANE = "task_lane"
    AMBIENT_FAST_LANE = "ambient_fast_lane"


@dataclass(frozen=True)
class ContextLaneEntry:
    """One turn stored inside an isolated ``ContextLane``."""

    tick: int
    content: str
    origin: EpistemicOrigin
    lane_id: str
    cosine_to_lane: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContextLane:
    """Isolated vector-anchored context lane (either durable ``TASK_LANE`` or ephemeral ``AMBIENT_FAST_LANE``)."""

    lane_id: str
    kind: LaneKind
    centroid_vec: Any = None
    entries: list[ContextLaneEntry] = field(default_factory=list)
    ttl_ticks: int = 0
    created_tick: int = 0
    last_tick: int = 0
    sample_count: int = 0

    def update_centroid(self, unit_vec: np.ndarray, *, alpha: float = 0.12) -> None:
        if self.centroid_vec is None:
            self.centroid_vec = unit_vec.copy()
            self.sample_count = 1
            return
        a = max(0.01, min(0.50, float(alpha)))
        blended = (1.0 - a) * self.centroid_vec + a * unit_vec
        norm = float(np.linalg.norm(blended))
        if norm > 1e-8:
            self.centroid_vec = (blended / norm).astype(np.float32)
        self.sample_count += 1


@dataclass(frozen=True)
class LaneRoutingDecision:
    """Result of routing one 16,384-D input vector through ``ContextLaneRouter``."""

    target_lane_id: str
    target_kind: LaneKind
    active_task_lane_id: str
    cosine_to_task: float
    orthogonal_deviation: float
    cusum_stat: float
    slow_track_g_gate: float
    spawned_new_task_lane: bool = False
    coherent_shift_streak: int = 0


class ContextLaneRouter:
    """Zero-regex 16,384-D orthogonal deviation + Page CUSUM context lane router.

    - On-task vectors (cosine ``>= on_task_cosine_threshold`` to active ``TASK_LANE``) update
      the active ``TASK_LANE`` centroid and keep ``slow_track_g_gate = 1.0``.
    - Isolated or mutually incoherent off-task banter vectors route to ``AMBIENT_FAST_LANE``
      with ``slow_track_g_gate = 0.0`` and ZERO mutation to ``TASK_LANE.centroid_vec``.
    - Sustained, mutually coherent off-task shifts (``coherent_shift_streak >= shift_min_streak``
      AND Page CUSUM ``>= cusum_shift_threshold``) spawn a fresh ``TASK_LANE_{k}`` while leaving
      earlier ``TASK_LANE_*`` centroids completely intact.
    """

    def __init__(
        self,
        *,
        on_task_cosine_threshold: float = 0.45,
        resume_cosine_threshold: float = 0.65,
        cusum_slack: float = 0.35,
        cusum_shift_threshold: float = 1.80,
        shift_coherence_threshold: float = 0.60,
        shift_min_streak: int = 4,
        ambient_ttl_ticks: int = DEFAULT_AMBIENT_TTL_TICKS,
        centroid_alpha: float = 0.12,
    ) -> None:
        self.on_task_cosine_threshold = float(on_task_cosine_threshold)
        self.resume_cosine_threshold = float(resume_cosine_threshold)
        self.cusum_slack = float(cusum_slack)
        self.cusum_shift_threshold = float(cusum_shift_threshold)
        self.shift_coherence_threshold = float(shift_coherence_threshold)
        self.shift_min_streak = max(2, int(shift_min_streak))
        self.ambient_ttl_ticks = max(1, int(ambient_ttl_ticks))
        self.centroid_alpha = float(centroid_alpha)

        self.task_lanes: dict[str, ContextLane] = {
            "TASK_LANE_0": ContextLane(
                lane_id="TASK_LANE_0",
                kind=LaneKind.TASK_LANE,
                ttl_ticks=0,
            )
        }
        self.active_task_lane_id: str = "TASK_LANE_0"
        self.ambient_lane = ContextLane(
            lane_id="AMBIENT_FAST_LANE",
            kind=LaneKind.AMBIENT_FAST_LANE,
            ttl_ticks=self.ambient_ttl_ticks,
        )
        self._cusum_stat: float = 0.0
        self._pending_shift_vecs: list[np.ndarray] = []
        self._pending_shift_entries: list[ContextLaneEntry] = []
        self._pending_shift_centroid: np.ndarray | None = None
        self._next_task_idx: int = 1
        self._last_tick: int = 0

    @property
    def active_task_lane(self) -> ContextLane:
        return self.task_lanes[self.active_task_lane_id]

    @property
    def cusum_stat(self) -> float:
        return float(self._cusum_stat)

    def _reset_shift_state(self) -> None:
        self._cusum_stat = 0.0
        self._pending_shift_vecs.clear()
        self._pending_shift_entries.clear()
        self._pending_shift_centroid = None

    def route(
        self,
        vec_16k: Any,
        *,
        content: str = "",
        tick: int | None = None,
        origin: EpistemicOrigin = EpistemicOrigin.LOCAL_VERIFIED,
        metadata: dict[str, Any] | None = None,
    ) -> LaneRoutingDecision:
        """Route one normalized 16,384-D vector using orthogonal deviation + Page CUSUM."""
        cur_tick = self._last_tick + 1 if tick is None else int(tick)
        self._last_tick = cur_tick
        u = _unit_vec_f32(vec_16k)
        if u is None:
            entry = ContextLaneEntry(
                tick=cur_tick,
                content=str(content),
                origin=origin,
                lane_id=self.ambient_lane.lane_id,
                cosine_to_lane=0.0,
                metadata=dict(metadata or {}),
            )
            self.ambient_lane.entries.append(entry)
            self.ambient_lane.last_tick = cur_tick
            return LaneRoutingDecision(
                target_lane_id=self.ambient_lane.lane_id,
                target_kind=LaneKind.AMBIENT_FAST_LANE,
                active_task_lane_id=self.active_task_lane_id,
                cosine_to_task=0.0,
                orthogonal_deviation=1.0,
                cusum_stat=round(self._cusum_stat, 6),
                slow_track_g_gate=0.0,
                spawned_new_task_lane=False,
                coherent_shift_streak=len(self._pending_shift_vecs),
            )

        active_lane = self.task_lanes[self.active_task_lane_id]
        # Bootstrap first task lane centroid on very first vector
        if active_lane.centroid_vec is None:
            active_lane.centroid_vec = u.copy()
            active_lane.sample_count = 1
            active_lane.created_tick = cur_tick
            active_lane.last_tick = cur_tick
            active_lane.entries.append(
                ContextLaneEntry(
                    tick=cur_tick,
                    content=str(content),
                    origin=origin,
                    lane_id=active_lane.lane_id,
                    cosine_to_lane=1.0,
                    metadata=dict(metadata or {}),
                )
            )
            self._reset_shift_state()
            return LaneRoutingDecision(
                target_lane_id=active_lane.lane_id,
                target_kind=LaneKind.TASK_LANE,
                active_task_lane_id=active_lane.lane_id,
                cosine_to_task=1.0,
                orthogonal_deviation=0.0,
                cusum_stat=0.0,
                slow_track_g_gate=1.0,
                spawned_new_task_lane=False,
                coherent_shift_streak=0,
            )

        # Handle dimension mismatch gracefully (fail-closed to ambient without corrupting task centroid)
        if active_lane.centroid_vec.size != u.size:
            self.ambient_lane.entries.append(
                ContextLaneEntry(
                    tick=cur_tick,
                    content=str(content),
                    origin=origin,
                    lane_id=self.ambient_lane.lane_id,
                    cosine_to_lane=0.0,
                    metadata=dict(metadata or {}),
                )
            )
            self.ambient_lane.last_tick = cur_tick
            return LaneRoutingDecision(
                target_lane_id=self.ambient_lane.lane_id,
                target_kind=LaneKind.AMBIENT_FAST_LANE,
                active_task_lane_id=active_lane.lane_id,
                cosine_to_task=0.0,
                orthogonal_deviation=1.0,
                cusum_stat=round(self._cusum_stat, 6),
                slow_track_g_gate=0.0,
                spawned_new_task_lane=False,
                coherent_shift_streak=len(self._pending_shift_vecs),
            )

        cos_active = float(np.dot(u, active_lane.centroid_vec))
        cos_clamped = max(-1.0, min(1.0, cos_active))
        orth_dev = math.sqrt(max(0.0, 1.0 - cos_clamped * cos_clamped))

        # Case 1: On-task vector matching active TASK_LANE
        if cos_active >= self.on_task_cosine_threshold:
            active_lane.update_centroid(u, alpha=self.centroid_alpha)
            active_lane.last_tick = cur_tick
            active_lane.entries.append(
                ContextLaneEntry(
                    tick=cur_tick,
                    content=str(content),
                    origin=origin,
                    lane_id=active_lane.lane_id,
                    cosine_to_lane=round(cos_active, 6),
                    metadata=dict(metadata or {}),
                )
            )
            self._reset_shift_state()
            return LaneRoutingDecision(
                target_lane_id=active_lane.lane_id,
                target_kind=LaneKind.TASK_LANE,
                active_task_lane_id=active_lane.lane_id,
                cosine_to_task=round(cos_active, 6),
                orthogonal_deviation=round(orth_dev, 6),
                cusum_stat=0.0,
                slow_track_g_gate=1.0,
                spawned_new_task_lane=False,
                coherent_shift_streak=0,
            )

        # Case 2: Check whether vector explicitly returns to an existing parked TASK_LANE
        best_other_id = ""
        best_other_cos = -1.0
        for lid, lane in self.task_lanes.items():
            if lid == self.active_task_lane_id or lane.centroid_vec is None or lane.centroid_vec.size != u.size:
                continue
            c_other = float(np.dot(u, lane.centroid_vec))
            if c_other > best_other_cos:
                best_other_cos = c_other
                best_other_id = lid
        if best_other_id and best_other_cos >= self.resume_cosine_threshold:
            resumed = self.task_lanes[best_other_id]
            self.active_task_lane_id = best_other_id
            resumed.update_centroid(u, alpha=self.centroid_alpha)
            resumed.last_tick = cur_tick
            resumed.entries.append(
                ContextLaneEntry(
                    tick=cur_tick,
                    content=str(content),
                    origin=origin,
                    lane_id=resumed.lane_id,
                    cosine_to_lane=round(best_other_cos, 6),
                    metadata=dict(metadata or {}),
                )
            )
            self._reset_shift_state()
            resumed_dev = math.sqrt(max(0.0, 1.0 - min(1.0, best_other_cos * best_other_cos)))
            return LaneRoutingDecision(
                target_lane_id=resumed.lane_id,
                target_kind=LaneKind.TASK_LANE,
                active_task_lane_id=resumed.lane_id,
                cosine_to_task=round(best_other_cos, 6),
                orthogonal_deviation=round(resumed_dev, 6),
                cusum_stat=0.0,
                slow_track_g_gate=1.0,
                spawned_new_task_lane=False,
                coherent_shift_streak=0,
            )

        # Case 3: Off-task vector -> check inter-turn coherence & Page CUSUM over orthogonal deviation
        inc = orth_dev - self.cusum_slack
        pending_entry = ContextLaneEntry(
            tick=cur_tick,
            content=str(content),
            origin=origin,
            lane_id=self.ambient_lane.lane_id,
            cosine_to_lane=round(cos_active, 6),
            metadata=dict(metadata or {}),
        )
        if self._pending_shift_centroid is not None and self._pending_shift_centroid.size == u.size:
            coh = float(np.dot(u, self._pending_shift_centroid))
            if coh >= self.shift_coherence_threshold:
                self._pending_shift_vecs.append(u)
                self._pending_shift_entries.append(pending_entry)
                mean_vec = np.mean(np.stack(self._pending_shift_vecs, axis=0), axis=0).astype(np.float32)
                mn = float(np.linalg.norm(mean_vec))
                self._pending_shift_centroid = (mean_vec / mn).astype(np.float32) if mn > 1e-8 else u.copy()
                self._cusum_stat = max(0.0, self._cusum_stat + inc)
            else:
                # Incoherent / random banter -> reset sustained-shift accumulator (zero leakage to TASK_LANE)
                self._pending_shift_vecs = [u]
                self._pending_shift_entries = [pending_entry]
                self._pending_shift_centroid = u.copy()
                self._cusum_stat = max(0.0, inc)
        else:
            self._pending_shift_vecs = [u]
            self._pending_shift_entries = [pending_entry]
            self._pending_shift_centroid = u.copy()
            self._cusum_stat = max(0.0, inc)

        streak = len(self._pending_shift_vecs)
        if streak >= self.shift_min_streak and self._cusum_stat >= self.cusum_shift_threshold:
            # Sustained coherent topic shift -> spawn a brand new TASK_LANE while preserving TASK_LANE_0 intact!
            new_id = f"TASK_LANE_{self._next_task_idx}"
            self._next_task_idx += 1
            new_centroid = (
                self._pending_shift_centroid.copy()
                if self._pending_shift_centroid is not None
                else u.copy()
            )
            promoted_entries = [
                ContextLaneEntry(
                    tick=e.tick,
                    content=e.content,
                    origin=e.origin,
                    lane_id=new_id,
                    cosine_to_lane=1.0,
                    metadata=dict(e.metadata),
                )
                for e in self._pending_shift_entries
            ]
            # Remove promoted shift turns from ambient_lane so foreground/ambient stay cleanly partitioned
            promoted_ticks = {e.tick for e in self._pending_shift_entries}
            if promoted_ticks:
                self.ambient_lane.entries = [
                    e for e in self.ambient_lane.entries if e.tick not in promoted_ticks
                ]
            new_lane = ContextLane(
                lane_id=new_id,
                kind=LaneKind.TASK_LANE,
                centroid_vec=new_centroid,
                entries=promoted_entries,
                ttl_ticks=0,
                created_tick=promoted_entries[0].tick if promoted_entries else cur_tick,
                last_tick=cur_tick,
                sample_count=len(self._pending_shift_vecs),
            )
            self.task_lanes[new_id] = new_lane
            self.active_task_lane_id = new_id
            final_cusum = float(self._cusum_stat)
            self._reset_shift_state()
            return LaneRoutingDecision(
                target_lane_id=new_id,
                target_kind=LaneKind.TASK_LANE,
                active_task_lane_id=new_id,
                cosine_to_task=round(cos_active, 6),
                orthogonal_deviation=round(orth_dev, 6),
                cusum_stat=round(final_cusum, 6),
                slow_track_g_gate=1.0,
                spawned_new_task_lane=True,
                coherent_shift_streak=streak,
            )

        # Isolated banter or unconfirmed shift -> route strictly to AMBIENT_FAST_LANE with g_gate=0.0
        self.ambient_lane.entries.append(pending_entry)
        self.ambient_lane.last_tick = cur_tick
        return LaneRoutingDecision(
            target_lane_id=self.ambient_lane.lane_id,
            target_kind=LaneKind.AMBIENT_FAST_LANE,
            active_task_lane_id=self.active_task_lane_id,
            cosine_to_task=round(cos_active, 6),
            orthogonal_deviation=round(orth_dev, 6),
            cusum_stat=round(self._cusum_stat, 6),
            slow_track_g_gate=0.0,
            spawned_new_task_lane=False,
            coherent_shift_streak=streak,
        )

    def prune_expired_ambient(self, current_tick: int, *, ttl_ticks: int | None = None) -> int:
        """Prune expired entries from ``AMBIENT_FAST_LANE`` without touching any ``TASK_LANE_*``."""
        eff_ttl = self.ambient_ttl_ticks if ttl_ticks is None else max(1, int(ttl_ticks))
        cur = int(current_tick)
        before = len(self.ambient_lane.entries)
        self.ambient_lane.entries = [
            e for e in self.ambient_lane.entries if (cur - int(e.tick)) < eff_ttl
        ]
        return before - len(self.ambient_lane.entries)

    def assemble_foreground_context(self, *, max_entries: int = 16) -> dict[str, Any]:
        """Assemble foreground reasoning context strictly from the active ``TASK_LANE`` (0% banter leakage)."""
        active = self.task_lanes[self.active_task_lane_id]
        recent = active.entries[-max(1, int(max_entries)) :]
        return {
            "active_lane_id": active.lane_id,
            "lane_kind": active.kind.value,
            "entries": [
                {
                    "tick": e.tick,
                    "content": e.content,
                    "origin": e.origin.name,
                    "lane_id": e.lane_id,
                }
                for e in recent
            ],
            "entry_count": len(recent),
            "ambient_excluded_count": len(self.ambient_lane.entries),
            "task_lane_ids": sorted(self.task_lanes.keys()),
        }


class WorkingMemory:
    """4–7 slot ACT-R Focus Working Memory backed by 152-byte ``ConcreteTraceStore``.

    - Capacity is strictly clamped to ``[4, 7]`` slots (human Miller/Cowan focus limit).
    - Evicted entities are softly demoted into 152-byte ``ConcreteTrace`` cold storage
      (Eviction Without Deletion) and reactivated transparently when mentioned again.
    - Spreading activation ``sum(W_j * S_ji)`` reuses ``Sememe-VSA`` similarity and
      optional ``CodeGraph`` neighbor weights.
    - Global Workspace competition & broadcast fan-out via ``subscribe()`` and
      ``compete_and_broadcast()`` driven by PBWM/OpAL ``(G_i, N_i)`` arbitration.
    - PR-8 orthogonal context lanes (``ContextLaneRouter``), slow partner traits
      (``OtherTraitMap``, ``taint_local_private=1``), and isolated ``unverified_claim_buffer`` /
      ``open_goal_buffer`` preventing recency drift and sycophancy.
    """

    def __init__(
        self,
        *,
        capacity: int = DEFAULT_HOT_SLOTS,
        decay: float = DEFAULT_DECAY,
        clock: Callable[[], float] = time.time,
        cold_store: ConcreteTraceStore | None = None,
        code_graph=None,
        neighbor_fn: NeighborFn | None = None,
        ambient_ttl_ticks: int = DEFAULT_AMBIENT_TTL_TICKS,
    ) -> None:
        self.capacity = max(MIN_HOT_SLOTS, min(MAX_HOT_SLOTS, int(capacity)))
        self.decay = float(decay)
        self._clock = clock
        self.cold_store = cold_store if cold_store is not None else ConcreteTraceStore()
        self.code_graph = code_graph
        self._neighbor_fn = neighbor_fn
        self._hot: dict[str, FocusEntity] = {}
        self.eviction_count: int = 0
        self.reactivation_count: int = 0
        self._subscribers: dict[str, Callable[[BroadcastEvent], None]] = {}
        self._delivery_counts: dict[str, int] = {}
        self._broadcast_history: list[BroadcastEvent] = []
        self.broadcast_count: int = 0
        self._default_bg_gate: Any = None
        # PR-8 / PR-9 Affective-Social Appraisal, Orthogonal Context Lanes & Persona Subspace
        from .persona_subspace import DecodedInputResult, PersonaSubspaceMemory

        self.other_trait_map: OtherTraitMap = OtherTraitMap()
        self.persona_subspace: PersonaSubspaceMemory = PersonaSubspaceMemory()
        self.last_decoded_input: DecodedInputResult | None = None
        self.lane_router: ContextLaneRouter = ContextLaneRouter(ambient_ttl_ticks=ambient_ttl_ticks)
        self.unverified_claim_buffer: list[dict[str, Any]] = []
        self.open_goal_buffer: list[dict[str, Any]] = []

    @property
    def hot_entities(self) -> tuple[FocusEntity, ...]:
        return tuple(self._hot.values())

    def __len__(self) -> int:
        return len(self._hot)

    def get_hot(self, entity_id: str) -> FocusEntity | None:
        return self._hot.get(entity_id)

    def _graph_neighbors(self, cue_text: str) -> dict[str, float]:
        """Collect structural neighbor weights from attached CodeGraph or custom callback."""
        weights: dict[str, float] = {}
        if self._neighbor_fn is not None:
            for name, w in self._neighbor_fn(cue_text):
                key = name.strip().lower()
                if key:
                    weights[key] = max(weights.get(key, 0.0), float(w))
        if self.code_graph is not None and hasattr(self.code_graph, "neighbor_weights"):
            for name, w in self.code_graph.neighbor_weights(cue_text).items():
                key = name.strip().lower()
                if key:
                    weights[key] = max(weights.get(key, 0.0), float(w))
        return weights

    def association_strength(
        self,
        cue_text: str,
        cue_coord: bytes,
        entity: FocusEntity,
        *,
        graph_weights: Mapping[str, float] | None = None,
    ) -> float:
        """Compute spreading association ``S_ji`` using Sememe-VSA similarity and CodeGraph edges."""
        sim = float(hamming_similarity_bytes(cue_coord, entity.vsa_coord))
        cue_l = cue_text.strip().lower()
        ent_l = entity.label.strip().lower()
        eid_l = entity.entity_id.strip().lower()
        lexical = 0.0
        if cue_l and (cue_l == ent_l or cue_l == eid_l):
            lexical = 1.0
        elif cue_l and ent_l and (ent_l in cue_l or cue_l in ent_l):
            lexical = 0.75
        g_sim = 0.0
        if graph_weights:
            g_sim = max(graph_weights.get(ent_l, 0.0), graph_weights.get(eid_l, 0.0))
        return max(sim, lexical, g_sim)

    def activation(
        self,
        entity: FocusEntity,
        *,
        now: float | None = None,
        context_cues: Sequence[tuple[str, float]] = (),
        _cue_cache: Sequence[tuple[str, bytes, float, dict[str, float]]] | None = None,
    ) -> tuple[float, float, float]:
        """Return ``(total_A_i, base_level, spreading)`` using the ACT-R activation equation."""
        t = float(self._clock() if now is None else now)
        delta_t = max(MIN_DELTA_T, t - float(entity.last_used))
        base = actr_base_activation(entity.use_count, delta_t, decay=self.decay)
        spread = 0.0
        if _cue_cache is not None:
            for cue_text, cue_coord, w_j, g_weights in _cue_cache:
                spread += w_j * self.association_strength(cue_text, cue_coord, entity, graph_weights=g_weights)
        elif context_cues:
            for cue_text, w_j in context_cues:
                if not cue_text.strip() or w_j == 0.0:
                    continue
                cue_coord = encode_packed(cue_text)
                g_weights = self._graph_neighbors(cue_text)
                spread += float(w_j) * self.association_strength(cue_text, cue_coord, entity, graph_weights=g_weights)
        total = base + float(entity.importance) + spread
        return total, base, spread

    def _prepare_cues(self, context_cues: Sequence[tuple[str, float]]) -> list[tuple[str, bytes, float, dict[str, float]]]:
        prepared = []
        for cue_text, w_j in context_cues:
            if not cue_text or not cue_text.strip() or w_j == 0.0:
                continue
            prepared.append((cue_text, encode_packed(cue_text), float(w_j), self._graph_neighbors(cue_text)))
        return prepared

    def _demote_to_cold(self, entity: FocusEntity, *, now: float) -> ConcreteTrace:
        """Soft-evict an entity from hot slots into the 152-byte ``ConcreteTraceStore``."""
        _, trace = self.cold_store.put_fields(
            entity_id=entity.entity_id,
            kind=entity.kind,
            label=entity.label,
            context=entity.context,
            vsa_coord=entity.vsa_coord,
            verdict=entity.verdict,
            pinned=entity.pinned,
            flags=TRACE_FLAG_EVICTED,
            corroboration=entity.corroboration,
            use_count=entity.use_count,
            timestamp=int(max(0.0, entity.last_used or now)),
            force=not entity.pinned,
        )
        self.eviction_count += 1
        return trace

    def _evict_if_full(self, *, now: float, exclude_id: str = "") -> FocusEntity | None:
        if len(self._hot) < self.capacity:
            return None
        candidates = [e for eid, e in self._hot.items() if eid != exclude_id]
        non_pinned = [e for e in candidates if not e.pinned]
        pool = non_pinned if non_pinned else candidates
        if not pool:
            return None
        victim = min(pool, key=lambda e: (self.activation(e, now=now)[0], e.last_used, e.entity_id))
        del self._hot[victim.entity_id]
        self._demote_to_cold(victim, now=now)
        return victim

    def _entity_from_trace(self, trace: ConcreteTrace, *, now: float) -> FocusEntity:
        entity_id, kind, label, context = trace.decode_entities(self.cold_store.dictionary)
        return FocusEntity(
            entity_id=entity_id or f"tr-{trace.entity_ids[0]}",
            kind=kind or "entity",
            label=label or entity_id,
            use_count=max(1, trace.use_count),
            created_at=float(trace.timestamp or now),
            last_used=float(trace.timestamp or now),
            importance=0.0,
            vsa_coord=trace.vsa_coord,
            pinned=trace.pinned,
            verdict=trace.verdict,
            corroboration=trace.corroboration,
            context=context,
        )

    def focus(
        self,
        entity_id: str,
        *,
        kind: str = "entity",
        label: str = "",
        importance: float | None = None,
        now: float | None = None,
        vsa_coord: bytes = b"",
        pinned: bool | None = None,
        verdict: str = "",
        corroboration: float | None = None,
        context: str = "",
    ) -> tuple[FocusEntity, FocusEntity | None]:
        """Insert or reinforce an entity in the 4–7 slot hot buffer.

        If ``entity_id`` was previously soft-evicted into cold memory, instantaneously
        reactivates it with its preserved ``use_count`` and metadata. Returns
        ``(focused_entity, softly_evicted_entity_or_None)``.
        """
        t = float(self._clock() if now is None else now)
        eid = entity_id.strip()
        if not eid:
            raise ValueError("entity_id must be non-empty")

        if eid in self._hot:
            ent = self._hot[eid]
            ent.use_count += 1
            ent.last_used = t
            if label:
                ent.label = label
            if kind and kind != "entity":
                ent.kind = kind
            if importance is not None:
                ent.importance = float(importance)
            if pinned is not None:
                ent.pinned = bool(pinned)
            if verdict:
                ent.verdict = verdict
            if corroboration is not None:
                ent.corroboration = float(corroboration)
            if context:
                ent.context = context
            return ent, None

        evicted = self._evict_if_full(now=t, exclude_id=eid)

        # Check if this entity lives in cold 152-byte memory -> reactivate seamlessly!
        cold = self.cold_store.get(eid)
        if cold is not None:
            ent = self._entity_from_trace(cold, now=t)
            ent.use_count += 1
            ent.last_used = t
            if label:
                ent.label = label
            if kind and kind != "entity":
                ent.kind = kind
            if importance is not None:
                ent.importance = float(importance)
            if pinned is not None:
                ent.pinned = bool(pinned)
            if verdict:
                ent.verdict = verdict
            if corroboration is not None:
                ent.corroboration = float(corroboration)
            if context:
                ent.context = context
            self._hot[eid] = ent
            self.reactivation_count += 1
            return ent, evicted

        ent = FocusEntity(
            entity_id=eid,
            kind=kind or "entity",
            label=label or eid,
            use_count=1,
            created_at=t,
            last_used=t,
            importance=0.0 if importance is None else float(importance),
            vsa_coord=vsa_coord,
            pinned=bool(pinned) if pinned is not None else False,
            verdict=verdict,
            corroboration=0.5 if corroboration is None else float(corroboration),
            context=context,
        )
        self._hot[eid] = ent
        return ent, evicted

    def rank(
        self,
        *,
        query: str = "",
        kind: str = "",
        context_cues: Sequence[tuple[str, float]] = (),
        now: float | None = None,
        reactivate_cold: bool = True,
        reactivate_min_sim: float = DEFAULT_REACTIVATE_MIN_SIM,
    ) -> list[RankedFocus]:
        """Rank entities by real-time ACT-R activation, reactivating matching cold traces on demand."""
        t = float(self._clock() if now is None else now)
        cues = list(context_cues)
        if query.strip():
            cues.append((query.strip(), 1.0))
        prepared = self._prepare_cues(cues)

        reactivated_ids: set[str] = set()
        if reactivate_cold and query.strip() and len(self.cold_store) > 0:
            q_text = query.strip()
            q_coord = encode_packed(q_text)
            q_low = q_text.lower()
            g_weights = self._graph_neighbors(q_text)

            best_cold: tuple[float, ConcreteTrace] | None = None
            # 1. Exact/substring label or CodeGraph neighbor check over cold traces
            for tr in self.cold_store.all_traces():
                eid, t_kind, t_label, _ = tr.decode_entities(self.cold_store.dictionary)
                if not eid or eid in self._hot:
                    continue
                if kind and t_kind.lower() != kind.lower():
                    continue
                score = 0.0
                if q_low == eid.lower() or (t_label and q_low == t_label.lower()):
                    score = 1.0
                elif t_label and (t_label.lower() in q_low or q_low in t_label.lower()):
                    score = 0.85
                else:
                    g_hit = max(g_weights.get(t_label.lower(), 0.0), g_weights.get(eid.lower(), 0.0))
                    if g_hit >= reactivate_min_sim:
                        score = g_hit
                if score > 0 and (best_cold is None or score > best_cold[0]):
                    best_cold = (score, tr)

            # 2. Vectorized 128-byte Sememe-VSA Hamming similarity search over cold traces
            for sim, tr in self.cold_store.search_vsa(q_coord, top_k=3, min_sim=reactivate_min_sim):
                eid, t_kind, _, _ = tr.decode_entities(self.cold_store.dictionary)
                if not eid or eid in self._hot:
                    continue
                if kind and t_kind.lower() != kind.lower():
                    continue
                if best_cold is None or sim > best_cold[0]:
                    best_cold = (sim, tr)

            if best_cold is not None:
                eid, t_kind, t_label, t_ctx = best_cold[1].decode_entities(self.cold_store.dictionary)
                if eid and eid not in self._hot:
                    self.focus(eid, kind=t_kind, label=t_label, context=t_ctx, now=t)
                    reactivated_ids.add(eid)

        ranked: list[RankedFocus] = []
        for ent in self._hot.values():
            if kind and ent.kind.lower() != kind.lower():
                continue
            total, base, spread = self.activation(ent, now=t, _cue_cache=prepared)
            ranked.append(
                RankedFocus(
                    entity=ent,
                    activation=total,
                    base_level=base,
                    spreading=spread,
                    reactivated=ent.entity_id in reactivated_ids,
                )
            )
        ranked.sort(key=lambda r: (-r.activation, -r.entity.last_used, r.entity.entity_id))
        return ranked

    # -----------------------------------------------------------------------
    # Global Workspace Theory (GWT): PBWM Competition & Subscriber Fan-Out
    # -----------------------------------------------------------------------

    @property
    def subscriber_names(self) -> tuple[str, ...]:
        return tuple(self._subscribers.keys())

    @property
    def delivery_stats(self) -> dict[str, int]:
        return dict(self._delivery_counts)

    @property
    def last_broadcast(self) -> BroadcastEvent | None:
        return self._broadcast_history[-1] if self._broadcast_history else None

    @property
    def broadcast_history(self) -> tuple[BroadcastEvent, ...]:
        return tuple(self._broadcast_history)

    def subscribe(self, name: str, callback: Callable[[BroadcastEvent], None]) -> None:
        """Register a named subsystem callback to receive every ``BroadcastEvent``."""
        key = str(name).strip()
        if not key:
            raise ValueError("subscriber name must be non-empty")
        self._subscribers[key] = callback
        self._delivery_counts.setdefault(key, 0)

    def unsubscribe(self, name: str) -> bool:
        key = str(name).strip()
        return self._subscribers.pop(key, None) is not None

    @staticmethod
    def _coerce_candidate(item: BroadcastCandidate | Mapping[str, Any], idx: int) -> BroadcastCandidate:
        if isinstance(item, BroadcastCandidate):
            return item
        raw_origin = item.get("origin", EpistemicOrigin.LOCAL_VERIFIED)
        origin = raw_origin if isinstance(raw_origin, EpistemicOrigin) else EpistemicOrigin(int(raw_origin))
        return BroadcastCandidate(
            candidate_id=str(item.get("candidate_id") or item.get("id") or f"cand-{idx}"),
            content=str(item.get("content") or item.get("text") or ""),
            origin=origin,
            source=str(item.get("source") or "sensory"),
            feature_vec=item.get("feature_vec"),
            salience=float(item.get("salience", 0.5)),
            risk=float(item.get("risk", 0.0)),
            slot_idx=int(item.get("slot_idx", idx)),
            metadata=dict(item.get("metadata") or {}),
        )

    @staticmethod
    def _candidate_feature_vec(cand: BroadcastCandidate, dim: int) -> Any:
        if cand.feature_vec is not None:
            return cand.feature_vec
        pk = encode_packed(f"{cand.source} {cand.candidate_id} {cand.content}".strip() or cand.candidate_id)
        if np is None:
            return [0.0] * dim
        arr = np.frombuffer(pk, dtype=np.uint8).astype(np.float32) - 127.5
        if arr.size >= dim:
            vec = arr[:dim]
        else:
            vec = np.pad(arr, (0, dim - arr.size))
        n = float(np.linalg.norm(vec))
        return (vec / n).astype(np.float32) if n > 1e-8 else np.zeros(dim, dtype=np.float32)

    def compete_and_broadcast(
        self,
        candidates: Sequence[BroadcastCandidate | Mapping[str, Any]],
        *,
        bg_gate: Any = None,
        cusum_u: float | None = None,
        hlc_ts: int = 0,
        cortical_digest: str = "",
        cortical_delta_norm: float = 0.0,
        now: float | None = None,
    ) -> BroadcastEvent:
        """Rank multi-source candidates via PBWM/OpAL ``(G_i, N_i)`` and broadcast winner to all subscribers."""
        gate = bg_gate
        if gate is None:
            if self._default_bg_gate is None:
                from ..cortex.basal_ganglia_gate import BasalGangliaGate

                self._default_bg_gate = BasalGangliaGate(num_slots=max(4, self.capacity), dim=64)
            gate = self._default_bg_gate

        eff_u = float(gate.cusum_u if cusum_u is None else cusum_u)
        sub_names = tuple(self._subscribers.keys())

        coerced = [self._coerce_candidate(c, i) for i, c in enumerate(candidates)]
        if not coerced:
            ev = BroadcastEvent(
                winner="idle",
                origin=EpistemicOrigin.LOCAL_VERIFIED,
                go_score=0.0,
                nogo_score=0.0,
                conflict=0.0,
                g_gate=0.0,
                cusum_u=round(eff_u, 6),
                hlc_ts=int(hlc_ts),
                cortical_digest=str(cortical_digest),
                winner_source="idle",
                winner_content="",
                subscribers_notified=sub_names,
                candidate_count=0,
                cortical_delta_norm=round(float(cortical_delta_norm), 6),
            )
            self._fan_out(ev)
            return ev

        scored: list[tuple[tuple[float, float, float, float], BroadcastCandidate, Any]] = []
        for idx, cand in enumerate(coerced):
            fvec = self._candidate_feature_vec(cand, gate.dim)
            slot_state = gate.evaluate_candidate(
                fvec,
                slot_idx=cand.slot_idx % gate.num_slots,
                salience_boost=2.4 * max(0.0, float(cand.salience)),
                risk_boost=2.8 * max(0.0, float(cand.risk)),
                origin=cand.origin,
            )
            rank_key = (
                float(slot_state.net_value),
                float(slot_state.g_gate),
                -float(cand.risk),
                -float(idx),
            )
            scored.append((rank_key, cand, slot_state))

        scored.sort(key=lambda item: item[0], reverse=True)
        _, win_cand, win_state = scored[0]

        if win_cand.origin is not EpistemicOrigin.QUARANTINED and win_cand.candidate_id.strip():
            self.focus(
                win_cand.candidate_id,
                kind=win_cand.source or "broadcast",
                label=(win_cand.content or win_cand.candidate_id)[:120],
                importance=max(0.0, float(win_cand.salience)),
                context=f"origin:{win_cand.origin.name}",
                now=now,
            )

        ev = BroadcastEvent(
            winner=win_cand.candidate_id,
            origin=win_cand.origin,
            go_score=round(float(win_state.go_score), 6),
            nogo_score=round(float(win_state.nogo_score), 6),
            conflict=round(float(win_state.conflict), 6),
            g_gate=round(float(win_state.g_gate), 6),
            cusum_u=round(eff_u, 6),
            hlc_ts=int(hlc_ts),
            cortical_digest=str(cortical_digest),
            winner_source=win_cand.source,
            winner_content=win_cand.content,
            subscribers_notified=sub_names,
            candidate_count=len(coerced),
            cortical_delta_norm=round(float(cortical_delta_norm), 6),
        )
        self._fan_out(ev)
        return ev

    def _fan_out(self, event: BroadcastEvent) -> None:
        self.broadcast_count += 1
        self._broadcast_history.append(event)
        if len(self._broadcast_history) > 256:
            del self._broadcast_history[:-256]
        for sub_name, callback in list(self._subscribers.items()):
            callback(event)
            self._delivery_counts[sub_name] = self._delivery_counts.get(sub_name, 0) + 1

    def route_context_turn(
        self,
        vec_16k: Any,
        *,
        content: str = "",
        tick: int | None = None,
        origin: EpistemicOrigin = EpistemicOrigin.LOCAL_VERIFIED,
        trait_observation: Mapping[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
        apply_persona_decode: bool = True,
    ) -> LaneRoutingDecision:
        """Calibrate input via context-conditioned ``PersonaSubspaceMemory`` then route into context lanes."""
        eff_vec = vec_16k
        active_centroid = self.lane_router.active_task_lane.centroid_vec
        if apply_persona_decode and len(self.persona_subspace) > 0 and active_centroid is not None:
            decoded = self.persona_subspace.decode_input(vec_16k, context_coord=active_centroid)
            self.last_decoded_input = decoded
            if decoded.applied_gain > 0.0 and decoded.calibrated_vec.size > 0:
                eff_vec = decoded.calibrated_vec
        else:
            self.last_decoded_input = None

        decision = self.lane_router.route(
            eff_vec,
            content=content,
            tick=tick,
            origin=origin,
            metadata=metadata,
        )
        if trait_observation is not None:
            # Closed-gate PBWM default: AMBIENT_FAST_LANE forces slow_track_g_gate == 0.0 -> 0.0 trait mutation
            self.other_trait_map.update(
                trait_observation,
                g_gate=decision.slow_track_g_gate,
                verified=(origin is EpistemicOrigin.LOCAL_VERIFIED),
            )
        return decision

    def record_unverified_claim(
        self,
        claim_hash: str,
        content: str,
        *,
        tick: int = 0,
        ttl_ticks: int = DEFAULT_UNVERIFIED_CLAIM_TTL_TICKS,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Park an unverified ``USER_CLAIM`` in volatile candidate storage (never verified fact memory)."""
        entry = {
            "claim_hash": str(claim_hash),
            "content": str(content),
            "origin": EpistemicOrigin.USER_CLAIM,
            "tick": int(tick),
            "ttl_ticks": max(1, int(ttl_ticks)),
            "metadata": dict(metadata or {}),
        }
        self.unverified_claim_buffer.append(entry)
        return entry

    def record_open_goal(
        self,
        goal_id: str,
        content: str,
        *,
        tick: int = 0,
        origin: EpistemicOrigin = EpistemicOrigin.USER_CLAIM,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store an open frontier engineering/research goal for decomposition without polluting fact tables."""
        entry = {
            "goal_id": str(goal_id),
            "content": str(content),
            "kind": "open_goal",
            "origin": origin,
            "tick": int(tick),
            "metadata": dict(metadata or {}),
        }
        self.open_goal_buffer.append(entry)
        return entry

    def prune_unverified_claims(self, current_tick: int) -> int:
        """Reclaim expired unpromoted ``USER_CLAIM`` entries during Synthetic Sleep."""
        before = len(self.unverified_claim_buffer)
        cur = int(current_tick)
        self.unverified_claim_buffer = [
            item
            for item in self.unverified_claim_buffer
            if (cur - int(item.get("tick", 0))) < max(1, int(item.get("ttl_ticks", DEFAULT_UNVERIFIED_CLAIM_TTL_TICKS)))
        ]
        return before - len(self.unverified_claim_buffer)

    def assemble_foreground_context(self, *, max_entries: int = 16) -> dict[str, Any]:
        """Assemble foreground reasoning context strictly from active ``TASK_LANE`` + open goals (0% banter)."""
        ctx = self.lane_router.assemble_foreground_context(max_entries=max_entries)
        ctx["open_goals"] = [dict(g) for g in self.open_goal_buffer[-8:]]
        ctx["unverified_claim_count"] = len(self.unverified_claim_buffer)
        return ctx


# ---------------------------------------------------------------------------
# GoalStack Linked with ACT-R WorkingMemory
# ---------------------------------------------------------------------------


_PARK_CUES = (
    "先别管它",
    "先别管",
    "先放着",
    "先放一放",
    "先挂起",
    "暂缓",
    "park it",
    "set it aside",
    "put it on hold",
    "hold off on that",
)
_RESUME_CUES = (
    "恢复刚才",
    "继续刚才",
    "接着刚才",
    "把刚才的继续",
    "resume",
    "pick back up",
    "continue previous",
)
_SWITCH_CUES = (
    "换一个",
    "另一个",
    "下一个",
    "换别的",
    "不是这个",
    "another one",
    "next one",
    "switch candidate",
    "try another",
)
_ANAPHORA_CUES = (
    "刚才那个",
    "刚刚那个",
    "上一个",
    "那个",
    "这个",
    "它",
    "that one",
    "the previous one",
    "that thing",
    " it",
)


def _contains_any(text: str, cues: tuple[str, ...]) -> bool:
    low = text.strip().lower()
    if not low:
        return False
    padded = f" {low} "
    for c in cues:
        if c.startswith(" "):
            if c in padded or low == c.strip():
                return True
        elif c in low:
            return True
    return False


@dataclass
class GoalFrame:
    """One goal frame in the ``GoalStack``; root/parent goal stays anchored at stack bottom."""

    goal_id: str
    title: str
    status: str = "active"  # active | waiting_clarify | parked | done | cancelled
    slots: dict[str, str] = field(default_factory=dict)
    pending_clarify_qid: str = ""
    pending_clarify_slot: str = ""
    clarify_history: list[dict[str, str]] = field(default_factory=list)
    entity_ids: list[str] = field(default_factory=list)
    candidate_ids: list[str] = field(default_factory=list)
    candidate_cursor: int = 0
    is_root: bool = False
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass(frozen=True)
class ReferenceResolution:
    """Outcome of resolving a cross-turn reference, candidate switch, or park/resume."""

    status: str  # resolved | ambiguous | switched | parked | resumed | clarified | missing
    entity: FocusEntity | None = None
    alternatives: tuple[FocusEntity, ...] = ()
    confirm_prompt: str = ""
    frame: GoalFrame | None = None
    activation_gap: float = 0.0


class GoalStack:
    """Hierarchical goal stack tightly coupled with ACT-R ``WorkingMemory``.

    Invariants:
    - The parent/root goal (``frames[0]``, ``is_root=True``) remains anchored at the stack bottom.
    - Clarification clicks arrive as ``clarify_answer`` and backfill slots on the target frame;
      they NEVER replace or overwrite the original parent goal title.
    - Supports cross-turn anaphora ("刚才那个 / 它"), candidate switching ("换一个"),
      parking/resuming ("先别管它" -> ``parked``), and single-sentence disambiguation when
      top-2 activations are close.
    """

    def __init__(
        self,
        working_memory: WorkingMemory | None = None,
        *,
        clock: Callable[[], float] = time.time,
        disambig_margin: float = DEFAULT_DISAMBIG_MARGIN,
        alias_store: LearnedAliasStore | None = None,
    ) -> None:
        self.wm = working_memory if working_memory is not None else WorkingMemory(clock=clock)
        self._clock = clock
        self.disambig_margin = float(disambig_margin)
        self.alias_store = alias_store
        self.frames: list[GoalFrame] = []
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"goal-{self._counter}"

    @property
    def root(self) -> GoalFrame | None:
        return self.frames[0] if self.frames else None

    @property
    def active(self) -> GoalFrame | None:
        for frame in reversed(self.frames):
            if frame.status in ("active", "waiting_clarify"):
                return frame
        return None

    def parked_frames(self) -> list[GoalFrame]:
        return [f for f in self.frames if f.status == "parked"]

    def push_goal(
        self,
        title: str,
        *,
        goal_id: str = "",
        slots: Mapping[str, str] | None = None,
        entities: Sequence[tuple[str, str, str]] = (),
        now: float | None = None,
    ) -> GoalFrame:
        t = float(self._clock() if now is None else now)
        gid = goal_id.strip() or self._next_id()
        is_root = len(self.frames) == 0
        frame = GoalFrame(
            goal_id=gid,
            title=title.strip(),
            status="active",
            slots=dict(slots or {}),
            is_root=is_root,
            created_at=t,
            updated_at=t,
        )
        for eid, kind, label in entities:
            self.wm.focus(eid, kind=kind, label=label, now=t)
            if eid not in frame.entity_ids:
                frame.entity_ids.append(eid)
        self.frames.append(frame)
        return frame

    def request_clarify(self, qid: str, *, slot: str = "", now: float | None = None) -> GoalFrame | None:
        """Mark the active/root goal as awaiting a clarification click without losing its stack slot."""
        frame = self.active or self.root
        if frame is None:
            return None
        frame.status = "waiting_clarify"
        frame.pending_clarify_qid = qid
        frame.pending_clarify_slot = slot or qid
        frame.updated_at = float(self._clock() if now is None else now)
        return frame

    def apply_clarify_answer(
        self,
        clarify_answer: str,
        *,
        qid: str = "",
        slot: str = "",
        entity_id: str = "",
        entity_kind: str = "slot_value",
        now: float | None = None,
    ) -> ReferenceResolution:
        """Backfill a clarification click into the waiting/parent ``GoalFrame`` slot.

        NEVER creates a new goal and NEVER overwrites ``frame.title``.
        """
        t = float(self._clock() if now is None else now)
        target = next((f for f in reversed(self.frames) if f.status == "waiting_clarify"), None)
        if target is None:
            target = self.active or self.root
        if target is None:
            return ReferenceResolution(status="missing")

        ans = clarify_answer.strip()
        target_qid = qid or target.pending_clarify_qid or "clarify"
        target_slot = slot or target.pending_clarify_slot or target_qid
        target.slots[target_slot] = ans
        target.clarify_history.append({"qid": target_qid, "slot": target_slot, "answer": ans})
        target.pending_clarify_qid = ""
        target.pending_clarify_slot = ""
        target.status = "active"
        target.updated_at = t

        ent: FocusEntity | None = None
        if entity_id or ans:
            eid = entity_id or f"slot:{target_slot}:{ans}"
            ent, _ = self.wm.focus(eid, kind=entity_kind, label=ans, now=t)
            if ent.entity_id not in target.entity_ids:
                target.entity_ids.append(ent.entity_id)
        return ReferenceResolution(status="clarified", entity=ent, frame=target)

    def resolve_referent(
        self,
        query: str = "",
        *,
        kind: str = "",
        lang: str = "zh",
        now: float | None = None,
    ) -> ReferenceResolution:
        """Bind anaphora ("刚才那个 / 它") to the highest-activation entity.

        When the top-2 activation scores are within ``disambig_margin``, asks only a single
        brief confirmation sentence instead of guessing blindly.
        """
        t = float(self._clock() if now is None else now)
        ranked = self.wm.rank(query=query, kind=kind, now=t, reactivate_cold=True)
        if not ranked:
            return ReferenceResolution(status="missing", frame=self.active or self.root)

        frame = self.active or self.root
        if frame is not None:
            frame.candidate_ids = [r.entity.entity_id for r in ranked]
            frame.candidate_cursor = 0
            frame.updated_at = t

        top1 = ranked[0]
        if len(ranked) >= 2:
            top2 = ranked[1]
            gap = top1.activation - top2.activation
            if gap < self.disambig_margin:
                prompt = (
                    f"你是指「{top1.entity.label}」还是「{top2.entity.label}」？"
                    if lang != "en"
                    else f"Did you mean “{top1.entity.label}” or “{top2.entity.label}”?"
                )
                return ReferenceResolution(
                    status="ambiguous",
                    entity=top1.entity,
                    alternatives=(top1.entity, top2.entity),
                    confirm_prompt=prompt,
                    frame=frame,
                    activation_gap=gap,
                )
        else:
            gap = float("inf")

        self.wm.focus(top1.entity.entity_id, kind=top1.entity.kind, label=top1.entity.label, now=t)
        if frame is not None:
            frame.slots["target"] = top1.entity.label
            frame.slots["target_entity_id"] = top1.entity.entity_id
            if top1.entity.entity_id not in frame.entity_ids:
                frame.entity_ids.append(top1.entity.entity_id)
        return ReferenceResolution(
            status="resolved",
            entity=top1.entity,
            alternatives=tuple(r.entity for r in ranked[:3]),
            frame=frame,
            activation_gap=gap,
        )

    def switch_candidate(self, *, kind: str = "", now: float | None = None) -> ReferenceResolution:
        """Handle "换一个" by switching to the next candidate entity in activation order."""
        t = float(self._clock() if now is None else now)
        frame = self.active or self.root
        ranked = self.wm.rank(kind=kind, now=t, reactivate_cold=False)
        if frame is not None and len(frame.candidate_ids) >= 2:
            next_idx = (frame.candidate_cursor + 1) % len(frame.candidate_ids)
            next_eid = frame.candidate_ids[next_idx]
            frame.candidate_cursor = next_idx
            ent, _ = self.wm.focus(next_eid, now=t)
            frame.slots["target"] = ent.label
            frame.slots["target_entity_id"] = ent.entity_id
            frame.updated_at = t
            return ReferenceResolution(
                status="switched",
                entity=ent,
                alternatives=tuple(self.wm.get_hot(e) for e in frame.candidate_ids if self.wm.get_hot(e) is not None),
                frame=frame,
            )

        if len(ranked) < 2:
            return ReferenceResolution(status="missing", frame=frame)
        chosen = ranked[1].entity
        self.wm.focus(chosen.entity_id, kind=chosen.kind, label=chosen.label, now=t)
        if frame is not None:
            frame.candidate_ids = [r.entity.entity_id for r in ranked]
            frame.candidate_cursor = 1
            frame.slots["target"] = chosen.label
            frame.slots["target_entity_id"] = chosen.entity_id
            frame.updated_at = t
        return ReferenceResolution(
            status="switched",
            entity=chosen,
            alternatives=tuple(r.entity for r in ranked[:3]),
            frame=frame,
        )

    def park_current(self, *, reason: str = "", now: float | None = None) -> ReferenceResolution:
        """Handle "先别管它" by marking the current ``GoalFrame`` as ``parked`` (recoverable anytime)."""
        t = float(self._clock() if now is None else now)
        frame = self.active
        if frame is None:
            return ReferenceResolution(status="missing")
        frame.status = "parked"
        if reason:
            frame.slots["parked_reason"] = reason
        frame.updated_at = t
        # Soft-preserve goal reference into cold 152-byte trace so it can always be recalled later
        self.wm.cold_store.put_fields(
            entity_id=frame.goal_id,
            kind="goal",
            label=frame.title,
            context=reason or "parked",
            verdict="parked",
            pinned=frame.is_root,
            flags=TRACE_FLAG_EVICTED,
            corroboration=0.8,
            timestamp=t,
            force=True,
        )
        return ReferenceResolution(status="parked", frame=frame)

    def resume_parked(
        self,
        *,
        goal_id: str = "",
        query: str = "",
        now: float | None = None,
    ) -> ReferenceResolution:
        """Restore a ``parked`` ``GoalFrame`` back to ``active`` with all slots intact."""
        t = float(self._clock() if now is None else now)
        parked = self.parked_frames()
        if not parked:
            return ReferenceResolution(status="missing")
        chosen: GoalFrame | None = None
        if goal_id:
            chosen = next((f for f in parked if f.goal_id == goal_id), None)
        if chosen is None and query.strip():
            q_coord = encode_packed(query.strip())
            q_low = query.strip().lower()
            chosen = max(
                parked,
                key=lambda f: (
                    1.0 if q_low in f.title.lower() else hamming_similarity_bytes(q_coord, encode_packed(f.title)),
                    f.updated_at,
                ),
            )
        if chosen is None:
            chosen = max(parked, key=lambda f: f.updated_at)
        chosen.status = "active"
        chosen.updated_at = t
        return ReferenceResolution(status="resumed", frame=chosen)

    def confirm_current(self, *, reason: str = "", now: float | None = None) -> ReferenceResolution:
        """Handle ``("ACT", "SEM:CONFIRM")`` (e.g. 'lgtm' / 'ok' / 'kk') by confirming the top active ``GoalFrame``."""
        t = float(self._clock() if now is None else now)
        frame = self.active
        if frame is None:
            return ReferenceResolution(status="missing")
        frame.slots["confirmed"] = "yes"
        if reason:
            frame.slots["confirm_utterance"] = reason
        if frame.status == "waiting_clarify":
            frame.status = "active"
            frame.pending_clarify_qid = ""
            frame.pending_clarify_slot = ""
        frame.updated_at = t
        return ReferenceResolution(status="confirmed", frame=frame)

    def process_turn(
        self,
        text: str,
        *,
        event_type: str = "utterance",
        qid: str = "",
        slot: str = "",
        kind: str = "",
        lang: str = "zh",
        now: float | None = None,
    ) -> ReferenceResolution:
        """Dispatch a dialogue turn cleanly without letting clarifications or slang overwrite the root goal."""
        t = float(self._clock() if now is None else now)
        if event_type == "clarify_answer":
            return self.apply_clarify_answer(text, qid=qid, slot=slot, now=t)
        intent = detect_discourse_intent(text, alias_store=self.alias_store)
        if intent == "cancel" or _contains_any(text, _PARK_CUES):
            return self.park_current(reason=text.strip(), now=t)
        if intent == "confirm" and self.active is not None:
            return self.confirm_current(reason=text.strip(), now=t)
        if intent == "clarify":
            return ReferenceResolution(status="clarify_last", frame=self.active or self.root)
        if intent == "uncertain":
            return ReferenceResolution(status="uncertain", frame=self.active or self.root)
        if _contains_any(text, _RESUME_CUES):
            return self.resume_parked(query=text.strip(), now=t)
        if _contains_any(text, _SWITCH_CUES):
            return self.switch_candidate(kind=kind, now=t)
        if _contains_any(text, _ANAPHORA_CUES):
            return self.resolve_referent(query="", kind=kind, lang=lang, now=t)
        # If there is a waiting clarify and no root exists yet, push root; otherwise push subgoal
        frame = self.push_goal(text, now=t)
        return ReferenceResolution(status="resolved", frame=frame)


__all__ = [
    "BroadcastCandidate",
    "BroadcastEvent",
    "CODE_TO_VERDICT",
    "ConcreteTrace",
    "ConcreteTraceStore",
    "ContextLane",
    "ContextLaneEntry",
    "ContextLaneRouter",
    "DEFAULT_AMBIENT_TTL_TICKS",
    "DEFAULT_DECAY",
    "DEFAULT_DISAMBIG_MARGIN",
    "DEFAULT_HOT_SLOTS",
    "DEFAULT_REACTIVATE_MIN_SIM",
    "DEFAULT_UNVERIFIED_CLAIM_TTL_TICKS",
    "EntityDictionary",
    "FLAG_PINNED",
    "FocusEntity",
    "GoalFrame",
    "GoalStack",
    "LaneKind",
    "LaneRoutingDecision",
    "MAX_HOT_SLOTS",
    "MIN_DELTA_T",
    "MIN_HOT_SLOTS",
    "OtherTraitMap",
    "RankedFocus",
    "ReferenceResolution",
    "TRACE_BYTES",
    "TRACE_FLAG_EVICTED",
    "TRACE_FLAG_MACRO_SKILL",
    "TRACE_FLAG_UI_MACRO",
    "VERDICT_TO_CODE",
    "WorkingMemory",
    "actr_base_activation",
]
