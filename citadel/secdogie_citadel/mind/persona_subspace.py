"""Context-Conditioned Persona Subspace & Prior-Conditioned Pragmatic Decoding (PR-9 Pillar 2).

Replaces global 4-scalar user stereotypes with a domain-conditioned high-dimensional
partner representation bound to context coordinates :math:`c \\in \\mathbb{S}^{D-1}`:

1. **Context-Conditioned Persona Prototypes (``PersonaPrototype``)**:
   A partner exhibits distinct reasoning habits, abstraction level, logical leap rate,
   and expression offset :math:`\\Delta_{\\text{partner}}(c)` across different domains
   (e.g. kernel/systems debugging vs. open frontier research vs. casual banter).
   Each prototype binds ``(context_coord, style_offset_vec, cognitive_profile_6d)``
   and enforces ``taint_local_private = 1`` (Red Line R5).

2. **Prior-Conditioned Pragmatic Decoding (``decode_input``)**:
   Calibrates incoming raw input vectors :math:`u_{\\text{raw}}` using the context-matched
   partner offset :math:`\\Delta_{\\text{partner}}(c)` *before* lane routing, epistemic
   judgment, and dynamic memory retrieval — resolving partner-specific metaphors,
   shorthand, terseness, and coined terminology strictly in vector space (zero regex, R2).

3. **Closed-Gate PBWM & Epistemic Isolation (R5 & R6)**:
   - When ``g_gate <= 0.0`` (``AMBIENT_FAST_LANE`` banter), prototypes experience exact
     ``0.0`` mutation.
   - Only ``EpistemicOrigin.LOCAL_VERIFIED`` confirmed alignments may update offsets.
   - All prototypes and serialized snapshots carry ``taint_local_private = 1`` and
     ``TAINT_LOCAL_PRIVATE`` so ``ResearchStation.check_egress`` returns ``DENY_EGRESS``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..cortex.provenance import (
    TAINT_LOCAL_PRIVATE,
    EpistemicOrigin,
    EpistemicWriteBarrier,
    VerifierAttestation,
    enforce_epistemic_write_barrier,
    require_local_verified_origin,
)

PERSONA_PROFILE_FIELDS: tuple[str, ...] = (
    "directness_pref",
    "rigor_pref",
    "abstraction_level",
    "logical_leap_rate",
    "terseness_level",
    "metaphor_density",
)


def _clamp(val: float, lo: float, hi: float) -> float:
    x = float(val)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _unit_f32(vec: Any) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).ravel()
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return None
    n = float(np.linalg.norm(arr))
    if n <= 1e-8:
        return None
    return (arr / n).astype(np.float32)


@dataclass
class PersonaPrototype:
    """Domain-anchored high-dimensional partner prototype (strictly local-private, R5)."""

    prototype_id: str
    context_coord: np.ndarray  # unit vector c_m in S^{D-1}
    style_offset: np.ndarray  # learned pragmatic offset Delta_m = E[u_canonical - u_raw | c_m]
    profile: dict[str, float] = field(
        default_factory=lambda: {k: 0.50 for k in PERSONA_PROFILE_FIELDS}
    )
    sample_count: int = 1
    reliability: float = 0.25
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE

    def __post_init__(self) -> None:
        u = _unit_f32(self.context_coord)
        if u is None:
            raise ValueError("PersonaPrototype.context_coord must be a finite non-zero vector")
        self.context_coord = u
        off = np.asarray(self.style_offset, dtype=np.float32).ravel()
        if off.size != u.size:
            raise ValueError(f"style_offset dim {off.size} must match context_coord dim {u.size}")
        self.style_offset = off.copy()
        if int(self.taint_local_private) != 1:
            raise ValueError("PersonaPrototype.taint_local_private must remain 1 (Red Line R5)")
        self.taint_local_private = 1
        self.taint_flags = int(self.taint_flags) | TAINT_LOCAL_PRIVATE
        cleaned: dict[str, float] = {}
        for k in PERSONA_PROFILE_FIELDS:
            cleaned[k] = _clamp(float(self.profile.get(k, 0.50)), 0.0, 1.0)
        self.profile = cleaned
        self.reliability = _clamp(self.reliability, 0.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prototype_id": self.prototype_id,
            "dim": int(self.context_coord.size),
            "offset_norm": round(float(np.linalg.norm(self.style_offset)), 6),
            "profile": {k: round(float(v), 6) for k, v in self.profile.items()},
            "sample_count": int(self.sample_count),
            "reliability": round(float(self.reliability), 6),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


@dataclass(frozen=True)
class DecodedInputResult:
    """Output of prior-conditioned pragmatic decoding on an incoming input vector."""

    calibrated_vec: np.ndarray
    applied_gain: float
    matched_prototype_id: str
    context_similarity: float
    offset_norm: float
    context_profile: dict[str, float]
    taint_local_private: int = 1


@dataclass(frozen=True)
class PragmaticDecodeResult:
    """Right-frontotemporal social-pragmatic / irony decoding result (Younes 2022; Gainotti 2019; Carvajal 2020).

    Explicitly decoupled from non-conscious BLA amygdala salience tagging (Inman 2018; LeDoux 2017):
    sarcasm/irony inversion is computed from literal-vs-cortical-affective incongruence + partner
    social-semantic prototypes with bilateral material weighting (never rigid unilateral hardcoding).
    """

    calibrated_vec: np.ndarray
    literal_vs_affect_incongruence: float
    irony_probability: float
    is_sarcastic_or_ironic: bool
    pragmatic_mode: str  # "sincere" | "idiom_calibrated" | "ironic_inverted"
    matched_prototype_id: str
    frontotemporal_weight: float
    bilateral_verbal_weight: float
    amygdala_independent: bool = True
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE

    def __post_init__(self) -> None:
        if int(self.taint_local_private) != 1:
            raise ValueError("PragmaticDecodeResult.taint_local_private must remain 1 (Red Line R5)")
        if not bool(self.amygdala_independent):
            raise ValueError("PragmaticDecodeResult must remain decoupled from BLA salience tagging")


class PersonaSubspaceMemory:
    """Context-conditioned partner prototype subspace with prior-conditioned input decoding.

    - Supports multiple distinct domain anchors ``c_m`` (up to ``max_prototypes``) so the
      same partner has separate offsets & cognitive profiles across architecture, vision,
      debugging, etc.
    - ``decode_input(raw_vec, context_coord)`` calibrates incoming queries via
      ``normalize(u_raw + kappa(c) * Delta_partner(c))`` *before* routing & memory recall.
    - ``decode_social_pragmatic(...)`` models the right frontotemporal (rATL/OFC/anterior-insula)
      social-pragmatic pathway for sarcasm/irony decoding with bilateral verbal weighting,
      strictly decoupled from BLA amygdala arousal tagging.
    - Enforces ``taint_local_private = 1`` (R5) and closed-gate PBWM + ``LOCAL_VERIFIED``
      mutation rules (R6).
    """

    def __init__(
        self,
        *,
        max_prototypes: int = 16,
        merge_cosine_threshold: float = 0.65,
        decode_min_context_sim: float = 0.45,
        attention_temperature: float = 6.0,
        max_decode_gain: float = 0.90,
        max_offset_norm: float = 1.60,
        taint_local_private: int = 1,
    ) -> None:
        if int(taint_local_private) != 1:
            raise ValueError("PersonaSubspaceMemory.taint_local_private must remain 1 (Red Line R5)")
        self.max_prototypes = max(2, int(max_prototypes))
        self.merge_cosine_threshold = _clamp(merge_cosine_threshold, 0.20, 0.98)
        self.decode_min_context_sim = _clamp(decode_min_context_sim, 0.10, 0.95)
        self.attention_temperature = max(0.5, float(attention_temperature))
        self.max_decode_gain = _clamp(max_decode_gain, 0.05, 1.0)
        self.max_offset_norm = max(0.1, float(max_offset_norm))
        self.taint_local_private: int = 1
        self.taint_flags: int = TAINT_LOCAL_PRIVATE
        self._prototypes: dict[str, PersonaPrototype] = {}
        self._next_idx: int = 0
        self.updates_total: int = 0
        self.decodes_total: int = 0
        self.pragmatic_decodes_total: int = 0
        self.irony_inversions_total: int = 0

    def __len__(self) -> int:
        return len(self._prototypes)

    @property
    def prototypes(self) -> tuple[PersonaPrototype, ...]:
        return tuple(self._prototypes.values())

    def snapshot_offsets(self) -> dict[str, np.ndarray]:
        return {pid: proto.style_offset.copy() for pid, proto in self._prototypes.items()}

    def _attention_weights(self, context_coord: np.ndarray) -> tuple[list[PersonaPrototype], np.ndarray, float, str]:
        matching = [p for p in self._prototypes.values() if p.context_coord.size == context_coord.size]
        if not matching:
            return [], np.zeros((0,), dtype=np.float32), 0.0, ""
        sims = np.asarray([float(np.dot(context_coord, p.context_coord)) for p in matching], dtype=np.float64)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        best_id = matching[best_idx].prototype_id
        if best_sim < self.decode_min_context_sim:
            return matching, np.zeros((len(matching),), dtype=np.float32), best_sim, best_id

        # Temperature-sharpened softmax over context-matched prototypes (zero weight for orthogonal contexts)
        masked = np.where(sims >= self.decode_min_context_sim * 0.5, sims, -10.0)
        logits = self.attention_temperature * (masked - float(np.max(masked)))
        exps = np.exp(np.clip(logits, -40.0, 0.0))
        weights = (exps / max(1e-12, float(np.sum(exps)))).astype(np.float32)
        return matching, weights, best_sim, best_id

    def context_offset_and_profile(
        self,
        context_coord: Any,
    ) -> tuple[np.ndarray | None, dict[str, float], float, float, str]:
        """Return ``(Delta_partner(c), profile(c), reliability, best_sim, best_proto_id)``."""
        c = _unit_f32(context_coord)
        default_prof = {k: 0.50 for k in PERSONA_PROFILE_FIELDS}
        if c is None or not self._prototypes:
            return None, default_prof, 0.0, 0.0, ""
        matching, weights, best_sim, best_id = self._attention_weights(c)
        if not matching or float(np.sum(weights)) <= 1e-8:
            return np.zeros(c.size, dtype=np.float32), default_prof, 0.0, best_sim, best_id

        delta = np.zeros(c.size, dtype=np.float32)
        prof = {k: 0.0 for k in PERSONA_PROFILE_FIELDS}
        rel = 0.0
        for proto, w in zip(matching, weights.tolist(), strict=True):
            if w <= 1e-8:
                continue
            delta += float(w) * proto.style_offset
            rel += float(w) * proto.reliability
            for k in PERSONA_PROFILE_FIELDS:
                prof[k] += float(w) * proto.profile[k]
        return delta.astype(np.float32), prof, _clamp(rel, 0.0, 1.0), best_sim, best_id

    def observe_verified_alignment(
        self,
        context_coord: Any,
        raw_input_vec: Any,
        canonical_intent_vec: Any,
        *,
        g_gate: float = 0.0,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
        cognitive_profile: Mapping[str, float] | None = None,
        lr: float = 0.35,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
    ) -> PersonaPrototype | None:
        """Update or spawn a context-conditioned prototype from a verified pragmatic alignment.

        - Closed-gate PBWM default: ``g_gate <= 0.0`` returns ``None`` with exact ``0.0`` mutation.
        - Epistemic isolation: rejects non-``LOCAL_VERIFIED`` origins fail-closed.
        """
        gate = max(0.0, min(1.0, float(g_gate)))
        resolved = EpistemicOrigin(int(origin))
        if (
            resolved is EpistemicOrigin.USER_CLAIM
            or attestation is not None
            or write_barrier is not None
        ):
            enforce_epistemic_write_barrier(
                resolved,
                "verified_fact_memory",
                attestation=attestation,
                identity_or_seed=identity_or_seed,
                write_barrier=write_barrier,
            )
        require_local_verified_origin(resolved, context="PersonaSubspaceMemory.observe_verified_alignment")

        if gate <= 0.0:
            return None

        c = _unit_f32(context_coord)
        u_raw = _unit_f32(raw_input_vec)
        u_can = _unit_f32(canonical_intent_vec)
        if c is None or u_raw is None or u_can is None:
            return None
        if not (c.size == u_raw.size == u_can.size):
            raise ValueError("context_coord, raw_input_vec, and canonical_intent_vec must share dimension")

        observed_delta = (u_can - u_raw).astype(np.float32)
        d_norm = float(np.linalg.norm(observed_delta))
        if d_norm > self.max_offset_norm:
            observed_delta = (observed_delta * (self.max_offset_norm / d_norm)).astype(np.float32)

        # Match existing prototype in this domain context, or spawn a fresh domain anchor
        best_proto: PersonaPrototype | None = None
        best_sim = -1.0
        for proto in self._prototypes.values():
            if proto.context_coord.size != c.size:
                continue
            sim = float(np.dot(c, proto.context_coord))
            if sim > best_sim:
                best_sim = sim
                best_proto = proto

        eff_lr = _clamp(float(lr) * gate, 0.02, 0.65)
        if best_proto is not None and best_sim >= self.merge_cosine_threshold:
            # Smoothly update domain centroid, pragmatic offset, and context-local cognitive profile
            c_new = (1.0 - 0.10 * gate) * best_proto.context_coord + (0.10 * gate) * c
            cn = float(np.linalg.norm(c_new))
            if cn > 1e-8:
                best_proto.context_coord = (c_new / cn).astype(np.float32)
            best_proto.style_offset = (
                (1.0 - eff_lr) * best_proto.style_offset + eff_lr * observed_delta
            ).astype(np.float32)
            on = float(np.linalg.norm(best_proto.style_offset))
            if on > self.max_offset_norm:
                best_proto.style_offset = (best_proto.style_offset * (self.max_offset_norm / on)).astype(np.float32)
            if cognitive_profile:
                for k in PERSONA_PROFILE_FIELDS:
                    if k in cognitive_profile:
                        cur = best_proto.profile[k]
                        tgt = _clamp(float(cognitive_profile[k]), 0.0, 1.0)
                        best_proto.profile[k] = _clamp(cur + eff_lr * (tgt - cur), 0.0, 1.0)
            best_proto.sample_count += 1
            best_proto.reliability = _clamp(1.0 - math.exp(-0.55 * float(best_proto.sample_count)), 0.15, 0.98)
            self.updates_total += 1
            return best_proto

        # Spawn new domain prototype (evict lowest-sample prototype if at capacity)
        if len(self._prototypes) >= self.max_prototypes:
            victim_id = min(self._prototypes, key=lambda pid: self._prototypes[pid].sample_count)
            del self._prototypes[victim_id]

        pid = f"PERSONA_CTX_{self._next_idx}"
        self._next_idx += 1
        init_prof = {k: 0.50 for k in PERSONA_PROFILE_FIELDS}
        if cognitive_profile:
            for k in PERSONA_PROFILE_FIELDS:
                if k in cognitive_profile:
                    init_prof[k] = _clamp(float(cognitive_profile[k]), 0.0, 1.0)
        proto = PersonaPrototype(
            prototype_id=pid,
            context_coord=c,
            style_offset=(eff_lr * observed_delta + (1.0 - eff_lr) * observed_delta * 0.5).astype(np.float32),
            profile=init_prof,
            sample_count=1,
            reliability=_clamp(1.0 - math.exp(-0.55), 0.15, 0.98),
            taint_local_private=1,
            taint_flags=TAINT_LOCAL_PRIVATE,
        )
        self._prototypes[pid] = proto
        self.updates_total += 1
        return proto

    def decode_input(
        self,
        raw_input_vec: Any,
        *,
        context_coord: Any = None,
        gain_scale: float = 1.0,
    ) -> DecodedInputResult:
        """Prior-conditioned pragmatic decoding: calibrate ``u_raw`` using ``Delta_partner(c)``.

        Called *before* ``ContextLaneRouter``, ``EpistemicJudgmentGate``, and memory retrieval.
        If no context-matched prototype exists (or ``context_coord`` is None), returns the
        unit-normalized ``raw_input_vec`` untouched with ``applied_gain == 0.0``.
        """
        u_raw = _unit_f32(raw_input_vec)
        default_prof = {k: 0.50 for k in PERSONA_PROFILE_FIELDS}
        if u_raw is None:
            empty = np.zeros((0,), dtype=np.float32)
            return DecodedInputResult(empty, 0.0, "", 0.0, 0.0, default_prof, taint_local_private=1)

        self.decodes_total += 1
        eff_ctx = context_coord if context_coord is not None else u_raw
        delta, prof, reliability, best_sim, best_id = self.context_offset_and_profile(eff_ctx)
        if delta is None or delta.size != u_raw.size or best_sim < self.decode_min_context_sim:
            return DecodedInputResult(
                calibrated_vec=u_raw,
                applied_gain=0.0,
                matched_prototype_id=best_id if best_sim >= self.decode_min_context_sim else "",
                context_similarity=round(best_sim, 6),
                offset_norm=0.0,
                context_profile=prof,
                taint_local_private=1,
            )

        delta_norm = float(np.linalg.norm(delta))
        if delta_norm <= 1e-8:
            return DecodedInputResult(
                calibrated_vec=u_raw,
                applied_gain=0.0,
                matched_prototype_id=best_id,
                context_similarity=round(best_sim, 6),
                offset_norm=0.0,
                context_profile=prof,
                taint_local_private=1,
            )

        # Verify input actually exhibits either context proximity OR partner-idiom anti-offset alignment
        # so genuinely orthogonal banter is NEVER spuriously pulled into an active TASK_LANE
        eff_ctx_unit = _unit_f32(eff_ctx)
        raw_ctx_cos = float(np.dot(u_raw, eff_ctx_unit)) if (eff_ctx_unit is not None and eff_ctx_unit.size == u_raw.size) else 0.0
        anti_offset_unit = (-delta / delta_norm).astype(np.float32)
        idiom_cos = float(np.dot(u_raw, anti_offset_unit))
        input_relevance = max(raw_ctx_cos, idiom_cos)
        if input_relevance < 0.20:
            return DecodedInputResult(
                calibrated_vec=u_raw,
                applied_gain=0.0,
                matched_prototype_id="",
                context_similarity=round(best_sim, 6),
                offset_norm=round(delta_norm, 6),
                context_profile=prof,
                taint_local_private=1,
            )

        # Gate decoding gain smoothly by prototype reliability, context match strength, and idiom relevance
        ctx_strength = _clamp(
            (best_sim - self.decode_min_context_sim) / max(1e-6, 1.0 - self.decode_min_context_sim),
            0.0,
            1.0,
        )
        rel_strength = _clamp((input_relevance - 0.15) / 0.45, 0.25, 1.0)
        kappa = _clamp(
            self.max_decode_gain
            * reliability
            * (0.45 + 0.55 * ctx_strength)
            * rel_strength
            * _clamp(gain_scale, 0.0, 1.5),
            0.0,
            self.max_decode_gain,
        )
        calibrated = u_raw + float(kappa) * delta
        cn = float(np.linalg.norm(calibrated))
        if cn <= 1e-8:
            calibrated_unit = u_raw
        else:
            calibrated_unit = (calibrated / cn).astype(np.float32)
        return DecodedInputResult(
            calibrated_vec=calibrated_unit,
            applied_gain=round(kappa, 6),
            matched_prototype_id=best_id,
            context_similarity=round(best_sim, 6),
            offset_norm=round(delta_norm, 6),
            context_profile={k: round(float(v), 6) for k, v in prof.items()},
            taint_local_private=1,
        )

    def decode_social_pragmatic(
        self,
        raw_utterance_vec: Any,
        *,
        context_coord: Any = None,
        literal_valence_vec: Any = None,
        affective_context_vec: Any = None,
        valence_axis_vec: Any = None,
        partner_irony_prior: float | None = None,
        frontotemporal_integrity: float = 1.0,
        verbal_material_weight: float = 0.50,
        irony_threshold: float = 0.55,
    ) -> PragmaticDecodeResult:
        """Right-frontotemporal social-pragmatic & sarcasm/irony decoding (zero regex, R2/R5).

        - Strictly decoupled from BLA amygdala salience tags (``amygdala_independent = True``).
        - Computes literal-vs-cortical-affective incongruence ``max(0, -cos(v_lit, v_ctx))``.
        - Preserves sincere utterances untouched even under frontotemporal impairment
          (matching Younes et al. 2022 TASIT Sincere intact vs. Sarcastic collapse).
        - Integrates bilateral material weighting (Carvajal et al. 2020) rather than hard unilateral gating.
        """
        self.pragmatic_decodes_total += 1
        base = self.decode_input(raw_utterance_vec, context_coord=context_coord)
        cal = base.calibrated_vec
        ft_w = _clamp(frontotemporal_integrity, 0.0, 1.0)
        verb_w = _clamp(verbal_material_weight, 0.0, 1.0)
        if cal.size == 0:
            return PragmaticDecodeResult(
                calibrated_vec=cal,
                literal_vs_affect_incongruence=0.0,
                irony_probability=0.0,
                is_sarcastic_or_ironic=False,
                pragmatic_mode="sincere",
                matched_prototype_id=base.matched_prototype_id,
                frontotemporal_weight=round(ft_w, 6),
                bilateral_verbal_weight=round(verb_w, 6),
                amygdala_independent=True,
                taint_local_private=1,
            )

        v_lit = _unit_f32(literal_valence_vec)
        v_ctx = _unit_f32(affective_context_vec)
        incongruence = 0.0
        if v_lit is not None and v_ctx is not None and v_lit.size == v_ctx.size:
            cos_aff = float(np.dot(v_lit, v_ctx))
            incongruence = _clamp(-cos_aff, 0.0, 1.0)

        prior = (
            _clamp(partner_irony_prior, 0.0, 1.0)
            if partner_irony_prior is not None
            else _clamp(float(base.context_profile.get("metaphor_density", 0.50)), 0.0, 1.0)
        )
        # Frontotemporal social-pragmatic pathway scales irony detection; bilateral verbal load modulates subtly
        irony_prob = _clamp(
            ft_w * incongruence * (0.65 + 0.45 * prior + 0.15 * (1.0 - verb_w)),
            0.0,
            1.0,
        )
        is_ironic = irony_prob >= _clamp(irony_threshold, 0.20, 0.95)

        out_vec = cal
        if is_ironic:
            self.irony_inversions_total += 1
            v_axis = _unit_f32(valence_axis_vec)
            if v_axis is not None and v_axis.size == cal.size:
                # Householder reflection across semantic valence axis: flips sarcastic surface valence cleanly
                proj = float(np.dot(cal, v_axis))
                reflected = (cal - np.float32(2.0 * irony_prob * proj) * v_axis).astype(np.float32)
                rn = float(np.linalg.norm(reflected))
                out_vec = (reflected / rn).astype(np.float32) if rn > 1e-8 else cal
            elif v_ctx is not None and v_ctx.size == cal.size:
                blended = ((1.0 - 0.65 * irony_prob) * cal + (0.65 * irony_prob) * v_ctx).astype(np.float32)
                bn = float(np.linalg.norm(blended))
                out_vec = (blended / bn).astype(np.float32) if bn > 1e-8 else cal
            mode = "ironic_inverted"
        elif base.applied_gain > 1e-6:
            mode = "idiom_calibrated"
        else:
            mode = "sincere"

        return PragmaticDecodeResult(
            calibrated_vec=out_vec,
            literal_vs_affect_incongruence=round(incongruence, 6),
            irony_probability=round(irony_prob, 6),
            is_sarcastic_or_ironic=is_ironic,
            pragmatic_mode=mode,
            matched_prototype_id=base.matched_prototype_id,
            frontotemporal_weight=round(ft_w, 6),
            bilateral_verbal_weight=round(verb_w, 6),
            amygdala_independent=True,
            taint_local_private=1,
            taint_flags=TAINT_LOCAL_PRIVATE,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prototype_count": len(self._prototypes),
            "updates_total": int(self.updates_total),
            "decodes_total": int(self.decodes_total),
            "pragmatic_decodes_total": int(self.pragmatic_decodes_total),
            "irony_inversions_total": int(self.irony_inversions_total),
            "prototypes": [p.to_dict() for p in self._prototypes.values()],
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


__all__ = [
    "PERSONA_PROFILE_FIELDS",
    "DecodedInputResult",
    "PersonaPrototype",
    "PersonaSubspaceMemory",
    "PragmaticDecodeResult",
]
