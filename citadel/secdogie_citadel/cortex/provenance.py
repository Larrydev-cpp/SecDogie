"""Cryptographic Provenance, HKDF Attestation, Taint Tracking, and Epistemic Write Barrier.

Implements:
- RFC-5869 HKDF-SHA256 derivation of ``VerifierAttestation.mac_128`` keys from a persistent
  node ``Identity`` (or persisted keyfile) with explicit domain separation — never a random
  ephemeral per-process key that breaks verification across restarts.
- ``VerifierAttestation`` with 128-bit HMAC-SHA256 authentication tag (``mac_128``),
  ``ProofKind`` levels, and bitmask taint propagation (``TAINT_LOCAL_PRIVATE``,
  ``TAINT_UNTRUSTED_WEB``, ``TAINT_SHADOW_ROLLOUT``).
- ``EpistemicWriteBarrier`` enforcing verified-only durable memory promotion, web-poisoning
  defense, DMN shadow-rollout isolation, and fail-closed ``DENY_EGRESS`` on any private taint.

Red Lines R1–R6: strictly zero regular expressions, zero pretrained weights, zero pixels.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import struct
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

try:
    from secdogie_identity import Identity
except ImportError:  # pragma: no cover
    Identity = None  # type: ignore[assignment,misc]

ATTESTATION_HKDF_SALT = b"secdogie.citadel.provenance.salt.v1"
ATTESTATION_HKDF_DOMAIN = b"secdogie.verifier.attestation.v1"

TAINT_NONE = 0x00
TAINT_LOCAL_PRIVATE = 0x01
TAINT_UNTRUSTED_WEB = 0x02
TAINT_SHADOW_ROLLOUT = 0x04

EGRESS_ALLOW = "ALLOW_EGRESS"
EGRESS_DENY = "DENY_EGRESS"


class ProofKind(IntEnum):
    """Epistemic verification level attached to a memory write or ingest record."""

    NONE = 0
    HEURISTIC = 1
    LOCAL_DETERMINISTIC = 2
    LOCAL_VERIFIED = 3
    FORMAL_PROOF = 4


class EpistemicOrigin(IntEnum):
    """Strict provenance tag separating verified local reality from simulation, web, quarantine, and user claims."""

    LOCAL_VERIFIED = 0x00
    INTERNAL_SIM = 0x01
    EXTERNAL_WEB = 0x02
    QUARANTINED = 0x03
    USER_CLAIM = 0x04


VERIFIED_TARGET_STORES: frozenset[str] = frozenset(
    {
        "verified_fact_memory",
        "ttt_fast_weights",
        "hippocampal_verified_anchor",
        "skill_macro_registry",
    }
)

CANDIDATE_TARGET_STORES: frozenset[str] = frozenset(
    {
        "unverified_claim_buffer",
        "open_goal_buffer",
        "user_claim_candidate_index",
        "ambient_fast_lane",
    }
)


class EpistemicViolationError(PermissionError):
    """Raised fail-closed whenever an unverified/non-LOCAL_VERIFIED origin attempts weight or memory mutation."""


def require_local_verified_origin(origin: EpistemicOrigin | int, *, context: str = "") -> None:
    """Enforce R6 epistemic isolation: only ``EpistemicOrigin.LOCAL_VERIFIED`` may mutate weights or durable memory."""
    try:
        resolved = EpistemicOrigin(int(origin))
    except (ValueError, TypeError) as exc:
        prefix = f"{context}: " if context else ""
        raise EpistemicViolationError(f"{prefix}invalid epistemic origin {origin!r}") from exc
    if resolved is not EpistemicOrigin.LOCAL_VERIFIED:
        prefix = f"{context}: " if context else ""
        if resolved is EpistemicOrigin.USER_CLAIM:
            raise EpistemicViolationError(
                f"{prefix}USER_CLAIM cannot write to verified store without verifier attestation"
            )
        raise EpistemicViolationError(
            f"{prefix}epistemic origin {resolved.name} forbidden; LOCAL_VERIFIED required"
        )


def hkdf_sha256(
    ikm: bytes,
    *,
    salt: bytes = ATTESTATION_HKDF_SALT,
    info: bytes = ATTESTATION_HKDF_DOMAIN,
    length: int = 32,
) -> bytes:
    """RFC-5869 HKDF-SHA256 extract-and-expand using Python stdlib ``hmac`` & ``hashlib``."""
    if not ikm:
        raise ValueError("HKDF input key material must be non-empty")
    if not info:
        raise ValueError("HKDF domain separation info must be non-empty")
    if not (1 <= int(length) <= 255 * 32):
        raise ValueError(f"invalid HKDF output length: {length}")
    prk = hmac.new(salt or (b"\x00" * 32), ikm, hashlib.sha256).digest()
    okm = bytearray()
    prev = b""
    counter = 1
    while len(okm) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
        counter += 1
    return bytes(okm[:length])


def load_or_create_persistent_identity(key_path: str | Path) -> Any:
    """Load a persisted Ed25519 node ``Identity`` from disk, creating it once (mode 0600)."""
    if Identity is None:
        raise RuntimeError("secdogie_identity is required for persistent node identity")
    p = Path(key_path)
    if p.exists():
        return Identity.load(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    ident = Identity.generate()
    ident.save(p)
    return ident


def derive_attestation_key(
    identity_or_seed: Any,
    *,
    domain: bytes = ATTESTATION_HKDF_DOMAIN,
    salt: bytes = ATTESTATION_HKDF_SALT,
) -> bytes:
    """Derive a deterministic 32-byte HMAC key via HKDF-SHA256 from a persistent node identity.

    Accepts:
    - ``secdogie_identity.Identity`` (uses its persistent 32-byte Ed25519 seed)
    - ``Path`` / ``str`` pointing to a persisted ``Identity`` keyfile
    - raw ``bytes`` (>= 16 bytes) representing a persisted node secret seed
    """
    if isinstance(identity_or_seed, (str, Path)):
        ident = load_or_create_persistent_identity(identity_or_seed)
        ikm = base64.b64decode(ident.seed_b64)
    elif hasattr(identity_or_seed, "seed_b64"):
        ikm = base64.b64decode(str(identity_or_seed.seed_b64))
    elif isinstance(identity_or_seed, (bytes, bytearray)):
        ikm = bytes(identity_or_seed)
        if len(ikm) < 16:
            raise ValueError("persistent seed bytes must be at least 16 bytes")
    else:
        raise TypeError("identity_or_seed must be an Identity, persistent keyfile Path, or >=16B seed bytes")
    return hkdf_sha256(ikm, salt=salt, info=domain, length=32)


def canonical_claim_hash(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over any structured claim payload."""
    if isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class VerifierAttestation:
    """Cryptographically authenticated epistemic proof record with 128-bit HKDF-HMAC tag."""

    claim_hash: str
    proof_kind: ProofKind
    taint_flags: int
    taint_local_private: int
    issuer_did: str
    hlc_ts: int
    mac_128: bytes
    verifier_id: str = "verifier_loop"

    def __post_init__(self) -> None:
        if len(self.mac_128) != 16:
            raise ValueError(f"VerifierAttestation.mac_128 must be 16 bytes, got {len(self.mac_128)}")
        if int(self.taint_local_private) not in (0, 1):
            raise ValueError(f"taint_local_private must be 0 or 1, got {self.taint_local_private}")

    @staticmethod
    def _signing_bytes(
        *,
        claim_hash: str,
        proof_kind: ProofKind,
        taint_flags: int,
        taint_local_private: int,
        issuer_did: str,
        hlc_ts: int,
        verifier_id: str,
    ) -> bytes:
        header = struct.pack(
            "<4sBBBQ",
            b"SDAT",
            int(proof_kind) & 0xFF,
            int(taint_flags) & 0xFF,
            int(taint_local_private) & 0xFF,
            int(hlc_ts) & 0xFFFFFFFFFFFFFFFF,
        )
        body = f"{claim_hash}|{issuer_did}|{verifier_id}".encode()
        return header + body

    @classmethod
    def issue(
        cls,
        *,
        claim_hash: str,
        proof_kind: ProofKind,
        identity_or_seed: Any,
        taint_flags: int = TAINT_NONE,
        taint_local_private: int = 0,
        issuer_did: str = "",
        hlc_ts: int | None = None,
        verifier_id: str = "verifier_loop",
        domain: bytes = ATTESTATION_HKDF_DOMAIN,
    ) -> VerifierAttestation:
        eff_private = 1 if (int(taint_local_private) == 1 or bool(int(taint_flags) & TAINT_LOCAL_PRIVATE)) else 0
        eff_taint = int(taint_flags) | (TAINT_LOCAL_PRIVATE if eff_private else 0)
        eff_did = issuer_did or (str(identity_or_seed.did) if hasattr(identity_or_seed, "did") else "did:local:node")
        eff_ts = int(time.time() * 1000) if hlc_ts is None else int(hlc_ts)
        key = derive_attestation_key(identity_or_seed, domain=domain)
        msg = cls._signing_bytes(
            claim_hash=claim_hash,
            proof_kind=ProofKind(int(proof_kind)),
            taint_flags=eff_taint,
            taint_local_private=eff_private,
            issuer_did=eff_did,
            hlc_ts=eff_ts,
            verifier_id=verifier_id,
        )
        mac_128 = hmac.new(key, msg, hashlib.sha256).digest()[:16]
        return cls(
            claim_hash=claim_hash,
            proof_kind=ProofKind(int(proof_kind)),
            taint_flags=eff_taint,
            taint_local_private=eff_private,
            issuer_did=eff_did,
            hlc_ts=eff_ts,
            mac_128=mac_128,
            verifier_id=verifier_id,
        )

    def verify(
        self,
        identity_or_seed: Any,
        *,
        domain: bytes = ATTESTATION_HKDF_DOMAIN,
    ) -> bool:
        try:
            key = derive_attestation_key(identity_or_seed, domain=domain)
        except Exception:  # noqa: BLE001
            return False
        msg = self._signing_bytes(
            claim_hash=self.claim_hash,
            proof_kind=self.proof_kind,
            taint_flags=self.taint_flags,
            taint_local_private=self.taint_local_private,
            issuer_did=self.issuer_did,
            hlc_ts=self.hlc_ts,
            verifier_id=self.verifier_id,
        )
        expected = hmac.new(key, msg, hashlib.sha256).digest()[:16]
        return hmac.compare_digest(self.mac_128, expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_hash": self.claim_hash,
            "proof_kind": int(self.proof_kind),
            "proof_kind_name": self.proof_kind.name,
            "taint_flags": int(self.taint_flags),
            "taint_local_private": int(self.taint_local_private),
            "issuer_did": self.issuer_did,
            "hlc_ts": int(self.hlc_ts),
            "mac_128_hex": self.mac_128.hex(),
            "verifier_id": self.verifier_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerifierAttestation:
        return cls(
            claim_hash=str(data["claim_hash"]),
            proof_kind=ProofKind(int(data["proof_kind"])),
            taint_flags=int(data.get("taint_flags", 0)),
            taint_local_private=int(data.get("taint_local_private", 0)),
            issuer_did=str(data.get("issuer_did", "")),
            hlc_ts=int(data.get("hlc_ts", 0)),
            mac_128=bytes.fromhex(str(data["mac_128_hex"])),
            verifier_id=str(data.get("verifier_id", "verifier_loop")),
        )


@dataclass(frozen=True)
class WriteBarrierDecision:
    """Fail-closed decision returned by ``EpistemicWriteBarrier``."""

    allowed: bool
    reason: str
    taint_flags: int = TAINT_NONE
    proof_kind: ProofKind = ProofKind.NONE


def has_private_taint(obj: Any) -> bool:
    """Return True if ``obj`` (attestation, dict, record, or SDMEM001 shard) carries ``taint_local_private``."""
    if obj is None:
        return False
    if isinstance(obj, VerifierAttestation):
        return bool(obj.taint_local_private == 1 or (obj.taint_flags & TAINT_LOCAL_PRIVATE))
    if isinstance(obj, Mapping):
        if int(obj.get("taint_local_private", 0) or 0) == 1:
            return True
        if int(obj.get("taint_flags", 0) or 0) & TAINT_LOCAL_PRIVATE:
            return True
        if int(obj.get("flags", 0) or 0) & TAINT_LOCAL_PRIVATE:
            return True
        att = obj.get("attestation")
        if att is not None and has_private_taint(att):
            return True
        meta = obj.get("metadata")
        if isinstance(meta, Mapping) and has_private_taint(meta):
            return True
        return False
    if isinstance(obj, (str, Path)):
        p = Path(obj)
        if p.is_file():
            from .memory_layer import open_sdmem_shard

            shard = open_sdmem_shard(p)
            try:
                for i in range(shard.record_count):
                    if int(shard.get_flags(i)) & TAINT_LOCAL_PRIVATE:
                        return True
                    meta = shard.get_metadata(i)
                    if meta and has_private_taint(meta):
                        return True
            finally:
                shard.close()
        return False
    if hasattr(obj, "record_count") and hasattr(obj, "get_flags") and hasattr(obj, "get_metadata"):
        for i in range(int(obj.record_count)):
            if int(obj.get_flags(i)) & TAINT_LOCAL_PRIVATE:
                return True
            meta = obj.get_metadata(i)
            if meta and has_private_taint(meta):
                return True
        return False
    if getattr(obj, "taint_local_private", 0) == 1:
        return True
    if int(getattr(obj, "taint_flags", 0) or 0) & TAINT_LOCAL_PRIVATE:
        return True
    if int(getattr(obj, "flags", 0) or 0) & TAINT_LOCAL_PRIVATE:
        return True
    return False


def check_private_egress(obj: Any) -> str:
    """Fail-closed egress gate: returns ``DENY_EGRESS`` if any private taint is present."""
    return EGRESS_DENY if has_private_taint(obj) else EGRESS_ALLOW


class EpistemicWriteBarrier:
    """Enforces HKDF-authenticated verified-only promotion, web-poisoning defense, and private isolation."""

    def __init__(
        self,
        identity_or_seed: Any,
        *,
        domain: bytes = ATTESTATION_HKDF_DOMAIN,
        min_proof_kind: ProofKind = ProofKind.LOCAL_DETERMINISTIC,
    ) -> None:
        self._identity_or_seed = identity_or_seed
        self._domain = domain
        self.min_proof_kind = ProofKind(int(min_proof_kind))

    def evaluate_write(
        self,
        *,
        claim_hash: str,
        attestation: VerifierAttestation | None,
        source_taint: int = TAINT_NONE,
        origin: EpistemicOrigin | None = None,
    ) -> WriteBarrierDecision:
        if origin is not None and EpistemicOrigin(int(origin)) is not EpistemicOrigin.LOCAL_VERIFIED:
            return WriteBarrierDecision(
                False,
                f"epistemic_origin_blocked:{EpistemicOrigin(int(origin)).name}",
                taint_flags=int(source_taint),
            )
        if attestation is None:
            return WriteBarrierDecision(False, "missing_attestation", taint_flags=int(source_taint))
        eff_taint = int(source_taint) | int(attestation.taint_flags)
        if attestation.claim_hash != claim_hash:
            return WriteBarrierDecision(False, "claim_hash_mismatch", taint_flags=eff_taint, proof_kind=attestation.proof_kind)
        if not attestation.verify(self._identity_or_seed, domain=self._domain):
            return WriteBarrierDecision(False, "invalid_mac_128", taint_flags=eff_taint, proof_kind=attestation.proof_kind)
        if eff_taint & TAINT_SHADOW_ROLLOUT:
            return WriteBarrierDecision(False, "shadow_rollout_isolated", taint_flags=eff_taint, proof_kind=attestation.proof_kind)
        if (eff_taint & TAINT_UNTRUSTED_WEB) and attestation.proof_kind < ProofKind.LOCAL_DETERMINISTIC:
            return WriteBarrierDecision(False, "web_poisoning_blocked", taint_flags=eff_taint, proof_kind=attestation.proof_kind)
        if attestation.proof_kind < self.min_proof_kind:
            return WriteBarrierDecision(False, "insufficient_proof_kind", taint_flags=eff_taint, proof_kind=attestation.proof_kind)
        return WriteBarrierDecision(True, "ok", taint_flags=eff_taint, proof_kind=attestation.proof_kind)

    def check_egress(self, obj: Any) -> str:
        """Return ``DENY_EGRESS`` whenever ``obj`` carries ``taint_local_private=1``."""
        return check_private_egress(obj)


def enforce_epistemic_write_barrier(
    origin: EpistemicOrigin | int,
    target_store: str,
    attestation: VerifierAttestation | None = None,
    *,
    claim_hash: str | None = None,
    identity_or_seed: Any = None,
    write_barrier: EpistemicWriteBarrier | None = None,
    min_proof_kind: ProofKind = ProofKind.LOCAL_DETERMINISTIC,
    source_taint: int = TAINT_NONE,
) -> WriteBarrierDecision:
    """Fail-closed write barrier separating verified stores from unverified claims & simulations.

    Rules:
    - Any write targeting ``VERIFIED_TARGET_STORES`` (or any unknown store, fail-closed)
      requires ``origin == EpistemicOrigin.LOCAL_VERIFIED`` AND a valid ``VerifierAttestation``.
    - Any ``EpistemicOrigin.USER_CLAIM`` attempting to write to a verified store raises
      ``EpistemicViolationError("USER_CLAIM cannot write to verified store without verifier attestation")``.
    - Explicit non-empirical candidate buffers (``CANDIDATE_TARGET_STORES``) accept
      ``USER_CLAIM`` / ``INTERNAL_SIM`` / ``EXTERNAL_WEB`` / ``LOCAL_VERIFIED`` while
      blocking ``QUARANTINED``.
    """
    try:
        resolved = EpistemicOrigin(int(origin))
    except (ValueError, TypeError) as exc:
        raise EpistemicViolationError(f"invalid epistemic origin {origin!r} for store {target_store!r}") from exc

    store = str(target_store or "").strip()
    if store in CANDIDATE_TARGET_STORES:
        if resolved is EpistemicOrigin.QUARANTINED:
            raise EpistemicViolationError(f"QUARANTINED origin cannot write to {store!r}")
        return WriteBarrierDecision(
            allowed=True,
            reason=f"candidate_store:{store}",
            taint_flags=int(source_taint),
            proof_kind=attestation.proof_kind if isinstance(attestation, VerifierAttestation) else ProofKind.NONE,
        )

    # All verified stores (and any unrecognized store name, fail-closed) require LOCAL_VERIFIED + attestation
    if resolved is EpistemicOrigin.USER_CLAIM:
        raise EpistemicViolationError("USER_CLAIM cannot write to verified store without verifier attestation")
    if resolved is not EpistemicOrigin.LOCAL_VERIFIED:
        raise EpistemicViolationError(
            f"epistemic origin {resolved.name} cannot write to verified store {store!r}; LOCAL_VERIFIED required"
        )
    if attestation is None or not isinstance(attestation, VerifierAttestation):
        raise EpistemicViolationError(f"missing VerifierAttestation for verified store {store!r}")

    eff_claim_hash = claim_hash if claim_hash is not None else attestation.claim_hash
    if write_barrier is not None:
        dec = write_barrier.evaluate_write(
            claim_hash=eff_claim_hash,
            attestation=attestation,
            source_taint=source_taint,
            origin=resolved,
        )
        if not dec.allowed:
            raise EpistemicViolationError(f"verified store {store!r} rejected attestation: {dec.reason}")
        return dec

    eff_taint = int(source_taint) | int(attestation.taint_flags)
    if attestation.claim_hash != eff_claim_hash:
        raise EpistemicViolationError(f"verified store {store!r} rejected attestation: claim_hash_mismatch")
    if eff_taint & TAINT_SHADOW_ROLLOUT:
        raise EpistemicViolationError(f"verified store {store!r} rejected attestation: shadow_rollout_isolated")
    if (eff_taint & TAINT_UNTRUSTED_WEB) and attestation.proof_kind < ProofKind.LOCAL_DETERMINISTIC:
        raise EpistemicViolationError(f"verified store {store!r} rejected attestation: web_poisoning_blocked")
    if attestation.proof_kind < ProofKind(int(min_proof_kind)):
        raise EpistemicViolationError(f"verified store {store!r} rejected attestation: insufficient_proof_kind")
    if identity_or_seed is not None and not attestation.verify(identity_or_seed):
        raise EpistemicViolationError(f"verified store {store!r} rejected attestation: invalid_mac_128")
    return WriteBarrierDecision(
        allowed=True,
        reason="ok",
        taint_flags=eff_taint,
        proof_kind=attestation.proof_kind,
    )


__all__ = [
    "ATTESTATION_HKDF_DOMAIN",
    "ATTESTATION_HKDF_SALT",
    "CANDIDATE_TARGET_STORES",
    "EGRESS_ALLOW",
    "EGRESS_DENY",
    "TAINT_LOCAL_PRIVATE",
    "TAINT_NONE",
    "TAINT_SHADOW_ROLLOUT",
    "TAINT_UNTRUSTED_WEB",
    "VERIFIED_TARGET_STORES",
    "EpistemicOrigin",
    "EpistemicViolationError",
    "EpistemicWriteBarrier",
    "ProofKind",
    "VerifierAttestation",
    "WriteBarrierDecision",
    "canonical_claim_hash",
    "check_private_egress",
    "derive_attestation_key",
    "enforce_epistemic_write_barrier",
    "has_private_taint",
    "hkdf_sha256",
    "load_or_create_persistent_identity",
    "require_local_verified_origin",
]
