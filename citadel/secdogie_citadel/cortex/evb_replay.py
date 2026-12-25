"""Waking-State EVB (Gain x Need) Sharp-Wave Ripple (SWR) Replayer (PR-10).

Implements Mattar & Daw (*Nature Neuroscience*, 2018; PMC6203620) **Expected Value of Backup**
for spontaneous waking-state memory surfacing, forward planning, and online consolidation:

.. math::

    \\text{EVB}(e_k \\mid \\mathbf{g}_t, \\hat{\\mathbf{g}}_{t+1}) =
    \\text{Gain}(e_k) \\times \\text{Need}(e_k \\mid \\mathbf{g}_t, \\hat{\\mathbf{g}}_{t+1})
    \\times r_{\\text{refractory}}(e_k, t) \\times b_{\\text{homeostasis}}(G_k, N_k)

1. **Need Term** :math:`N(e_k)`:
   Measures topological & successor-representation proximity to both the current structural
   reference frame :math:`\\mathbf{g}_t` and predicted next frame :math:`\\hat{\\mathbf{g}}_{t+1}`,
   driving **Forward Planning** replay when Need dominates.

2. **Gain Term** :math:`G(e_k)`:
   Measures expected correction to policy/belief/value from reactivating trace :math:`e_k`
   (high prediction error, unresolved conflict lesson, high salience, or elevated uncertainty
   radius :math:`\\sigma_k`), driving **Backward Consolidation** replay when Gain dominates.

3. **Pathology Safeguards (Anti-Rumination & Anti-Hallucination)**:
   - **Refractory Anti-Rumination Guard**: recently replayed traces accumulate a decaying
     refractory brake so a high-error trace cannot trap the agent in repetitive rumination.
   - **Homeostatic Need/Gain Balance**: caps extreme Gain/Need skew to prevent craving or
     ungrounded daydream drift.
   - **Epistemic Authenticity (R6)**: strictly replays only ``EpistemicOrigin.LOCAL_VERIFIED``
     traces — never promotes unverified ``USER_CLAIM`` / ``QUARANTINED`` traces into spontaneous
     waking belief.

Red Lines R1–R6: pure Python/NumPy, zero regex, zero pixels, fail-closed provenance.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .provenance import EpistemicOrigin
from .temt_memory import HippocampalKVTrace, StructuralReferenceFrame, TEMTHippocampalMemory


def _clamp(val: float, lo: float, hi: float) -> float:
    x = float(val)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


class ReplayDirection(str, Enum):
    """Unified forward/backward replay mode determined by Need vs. Gain dominance (Mattar & Daw 2018)."""

    FORWARD_PLANNING = "forward_planning"
    BACKWARD_CONSOLIDATION = "backward_consolidation"
    BALANCED_INTEGRATION = "balanced_integration"


@dataclass(frozen=True)
class SWRReplayEvent:
    """One spontaneously reactivated memory burst item surfaced by EVB = Gain x Need."""

    trace_id: str
    concept_id: str
    evb_score: float
    gain_term: float
    need_term: float
    refractory_factor: float
    direction: ReplayDirection
    trigger_reason: str
    value_vec: np.ndarray
    summary: str
    origin: EpistemicOrigin
    tick: int
    reconsolidation_opened: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "concept_id": self.concept_id,
            "evb_score": round(float(self.evb_score), 6),
            "gain_term": round(float(self.gain_term), 6),
            "need_term": round(float(self.need_term), 6),
            "refractory_factor": round(float(self.refractory_factor), 6),
            "direction": self.direction.value,
            "trigger_reason": self.trigger_reason,
            "summary": self.summary,
            "origin": self.origin.name,
            "tick": int(self.tick),
            "reconsolidation_opened": bool(self.reconsolidation_opened),
        }


@dataclass(frozen=True)
class SWRBurstReport:
    """Result of one waking-state SWR evaluation tick."""

    triggered: bool
    trigger_reason: str
    events: tuple[SWRReplayEvent, ...]
    candidates_scored: int
    rumination_suppressed_count: int
    unverified_skipped_count: int
    tick: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "triggered": bool(self.triggered),
            "trigger_reason": self.trigger_reason,
            "events": [e.to_dict() for e in self.events],
            "candidates_scored": int(self.candidates_scored),
            "rumination_suppressed_count": int(self.rumination_suppressed_count),
            "unverified_skipped_count": int(self.unverified_skipped_count),
            "tick": int(self.tick),
        }


class EVBSWRReplayer:
    """Waking-state Sharp-Wave Ripple prioritized replayer driven by ``EVB = Gain x Need``."""

    def __init__(
        self,
        *,
        temt_memory: TEMTHippocampalMemory,
        dynamic_manifold: Any = None,
        novelty_trigger_threshold: float = 0.45,
        error_jump_trigger_threshold: float = 0.25,
        evb_min_threshold: float = 0.08,
        refractory_decay: float = 1.15,
        refractory_recovery_ticks: float = 6.0,
        max_events_per_burst: int = 3,
    ) -> None:
        self.temt_memory = temt_memory
        self.dynamic_manifold = dynamic_manifold
        self.novelty_trigger_threshold = _clamp(novelty_trigger_threshold, 0.05, 1.0)
        self.error_jump_trigger_threshold = _clamp(error_jump_trigger_threshold, 0.05, 1.0)
        self.evb_min_threshold = _clamp(evb_min_threshold, 0.0, 0.80)
        self.refractory_decay = max(0.1, float(refractory_decay))
        self.refractory_recovery_ticks = max(1.0, float(refractory_recovery_ticks))
        self.max_events_per_burst = max(1, int(max_events_per_burst))

        # Lightweight online Successor Representation transition tally between concept IDs
        self._sr_transitions: dict[tuple[str, str], float] = {}
        self._last_visited_concept: str = ""
        self._recent_replay_streak: dict[str, int] = {}
        self.bursts_total: int = 0
        self.events_total: int = 0

    def observe_transition(self, from_concept: str, to_concept: str, *, weight: float = 1.0) -> None:
        """Record an experienced state/concept transition for Successor Representation Need scoring."""
        src = str(from_concept or "").strip()
        dst = str(to_concept or "").strip()
        if not src or not dst:
            return
        key = (src, dst)
        self._sr_transitions[key] = min(10.0, self._sr_transitions.get(key, 0.0) + max(0.1, float(weight)))
        self._last_visited_concept = dst

    def successor_need(self, current_concept: str, target_concept: str) -> float:
        """Return normalized Successor Representation proximity ``M_SR(curr, target)`` in ``[0, 1]``."""
        src = str(current_concept or self._last_visited_concept or "").strip()
        dst = str(target_concept or "").strip()
        if not src or not dst:
            return 0.0
        direct = self._sr_transitions.get((src, dst), 0.0)
        if direct <= 0.0:
            return 0.0
        total_out = sum(v for (s, _d), v in self._sr_transitions.items() if s == src)
        return _clamp(direct / max(1e-6, total_out), 0.0, 1.0)

    def _compute_need(
        self,
        trace: HippocampalKVTrace,
        *,
        curr_key: np.ndarray,
        pred_key: np.ndarray | None,
        current_concept: str,
    ) -> float:
        sim_curr = max(0.0, float(np.dot(trace.key_k, curr_key)))
        sim_pred = max(0.0, float(np.dot(trace.key_k, pred_key))) if pred_key is not None else sim_curr
        sr_val = self.successor_need(current_concept, trace.concept_id)
        if sr_val > 0.0:
            need = 0.45 * sim_curr + 0.35 * sim_pred + 0.20 * sr_val
        else:
            need = 0.55 * sim_curr + 0.45 * sim_pred
        return _clamp(need, 0.0, 1.0)

    def _compute_gain(
        self,
        trace: HippocampalKVTrace,
        *,
        global_error: float,
        affective_pred_error: float,
    ) -> float:
        eff_pe = max(float(trace.prediction_error), 0.50 * float(global_error) * float(trace.salience))
        base_gain = (
            0.40 * _clamp(eff_pe, 0.0, 1.0)
            + 0.25 * _clamp(trace.salience, 0.0, 1.0)
            + 0.20 * _clamp(trace.sigma, 0.0, 1.0)
            + 0.15 * _clamp(trace.conflict_lesson, 0.0, 1.0)
        )
        # Affective prediction error mildly boosts informational backup value across relevant lessons
        aff_boost = 1.0 + 0.25 * _clamp(affective_pred_error, 0.0, 1.0)
        return _clamp(base_gain * aff_boost, 0.0, 1.0)

    def _refractory_factor(self, trace: HippocampalKVTrace, current_tick: int) -> tuple[float, bool]:
        """Anti-rumination refractory brake: strongly suppresses recently replayed traces."""
        if trace.replay_count <= 0 or trace.last_replayed_tick < 0:
            return 1.0, False
        age = max(0, int(current_tick) - int(trace.last_replayed_tick))
        streak = max(1, self._recent_replay_streak.get(trace.trace_id, 1))
        # Decays sharply immediately after replay, then recovers smoothly over refractory_recovery_ticks
        penalty = (self.refractory_decay * float(streak)) / (1.0 + float(age) / self.refractory_recovery_ticks)
        factor = math.exp(-penalty)
        suppressed = factor < 0.45
        return _clamp(factor, 0.02, 1.0), suppressed

    def _homeostatic_balance(self, gain: float, need: float) -> float:
        """Prevent extreme Gain/Need skew (anti-craving & anti-rumination pathological boundary)."""
        hi = max(gain, need)
        lo = min(gain, need)
        if hi <= 1e-6:
            return 1.0
        skew = (hi - lo) / hi
        # Gentle smooth attenuation when one term approaches zero while the other saturates
        return _clamp(1.0 - 0.30 * (skew * skew), 0.70, 1.0)

    def should_trigger(
        self,
        *,
        is_idle_dmn: bool = False,
        novelty: float = 0.0,
        error_jump: float = 0.0,
        affective_pred_error: float = 0.0,
        force_swr: bool = False,
    ) -> tuple[bool, str]:
        if force_swr:
            return True, "forced_swr"
        if float(error_jump) >= self.error_jump_trigger_threshold:
            return True, "prediction_error_jump"
        if float(affective_pred_error) >= self.error_jump_trigger_threshold:
            return True, "affective_surprise_jump"
        if float(novelty) >= self.novelty_trigger_threshold:
            return True, "novelty_spike"
        if is_idle_dmn:
            return True, "waking_dmn_idle"
        return False, "none"

    def maybe_replay(
        self,
        *,
        current_frame: StructuralReferenceFrame | np.ndarray,
        predicted_next_frame: StructuralReferenceFrame | np.ndarray | None = None,
        current_concept: str = "",
        current_tick: int = 0,
        is_idle_dmn: bool = False,
        novelty: float = 0.0,
        error_jump: float = 0.0,
        global_error: float = 0.0,
        affective_pred_error: float = 0.0,
        arousal_gain: float = 1.0,
        max_events: int | None = None,
        force_swr: bool = False,
    ) -> SWRBurstReport:
        """Score latent verified traces by ``EVB = Gain x Need`` and surface top spontaneous memories."""
        do_trigger, reason = self.should_trigger(
            is_idle_dmn=is_idle_dmn,
            novelty=novelty,
            error_jump=error_jump,
            affective_pred_error=affective_pred_error,
            force_swr=force_swr,
        )
        if not do_trigger or len(self.temt_memory) == 0:
            return SWRBurstReport(
                triggered=False,
                trigger_reason=reason,
                events=(),
                candidates_scored=0,
                rumination_suppressed_count=0,
                unverified_skipped_count=0,
                tick=int(current_tick),
            )

        curr_g = (
            current_frame.combined_g
            if isinstance(current_frame, StructuralReferenceFrame)
            else current_frame
        )
        curr_key = self.temt_memory.encode_key_from_frame(curr_g, separate=True)
        pred_key: np.ndarray | None = None
        if predicted_next_frame is not None:
            pg = (
                predicted_next_frame.combined_g
                if isinstance(predicted_next_frame, StructuralReferenceFrame)
                else predicted_next_frame
            )
            pred_key = self.temt_memory.encode_key_from_frame(pg, separate=True)

        scored: list[tuple[float, float, float, float, HippocampalKVTrace]] = []
        rumination_suppressed = 0
        unverified_skipped = 0

        k_mat, _v_mat, _f_mat = self.temt_memory._ensure_trace_mats()
        sim_curr_arr = (k_mat @ curr_key).astype(np.float32)
        sim_pred_arr = (k_mat @ pred_key).astype(np.float32) if pred_key is not None else sim_curr_arr

        for idx, trace in enumerate(self.temt_memory._traces):
            # Anti-hallucination invariant (R6): NEVER spontaneously replay non-LOCAL_VERIFIED traces
            if trace.origin is not EpistemicOrigin.LOCAL_VERIFIED:
                unverified_skipped += 1
                continue
            sim_curr = max(0.0, float(sim_curr_arr[idx]))
            sim_pred = max(0.0, float(sim_pred_arr[idx]))
            sr_val = self.successor_need(current_concept, trace.concept_id)
            if sr_val > 0.0:
                need = _clamp(0.45 * sim_curr + 0.35 * sim_pred + 0.20 * sr_val, 0.0, 1.0)
            else:
                need = _clamp(0.55 * sim_curr + 0.45 * sim_pred, 0.0, 1.0)
            gain = self._compute_gain(
                trace,
                global_error=global_error,
                affective_pred_error=affective_pred_error,
            )
            ref_fac, was_suppressed = self._refractory_factor(trace, current_tick)
            if was_suppressed:
                rumination_suppressed += 1
            bal = self._homeostatic_balance(gain, need)
            evb = gain * need * ref_fac * bal
            if evb >= self.evb_min_threshold:
                scored.append((evb, gain, need, ref_fac, trace))

        scored.sort(key=lambda row: row[0], reverse=True)
        limit = self.max_events_per_burst if max_events is None else max(1, int(max_events))
        chosen = scored[:limit]

        # Reset streaks for traces not replayed in this burst when enough time elapsed
        chosen_ids = {t.trace_id for _, _, _, _, t in chosen}
        for tid in list(self._recent_replay_streak):
            if tid not in chosen_ids:
                self._recent_replay_streak[tid] = max(0, self._recent_replay_streak[tid] - 1)
                if self._recent_replay_streak[tid] == 0:
                    del self._recent_replay_streak[tid]

        events: list[SWRReplayEvent] = []
        win_ticks = max(2, int(round(6.0 * _clamp(arousal_gain, 0.5, 2.5))))
        for evb, gain, need, ref_fac, trace in chosen:
            if need > gain + 0.05:
                direction = ReplayDirection.FORWARD_PLANNING
            elif gain > need + 0.05:
                direction = ReplayDirection.BACKWARD_CONSOLIDATION
            else:
                direction = ReplayDirection.BALANCED_INTEGRATION

            trace.replay_count += 1
            trace.last_replayed_tick = int(current_tick)
            self._recent_replay_streak[trace.trace_id] = self._recent_replay_streak.get(trace.trace_id, 0) + 1

            # Open online reconsolidation window on DynamicCoordinateManifold if concept is tracked there
            recon_opened = False
            if self.dynamic_manifold is not None and hasattr(self.dynamic_manifold, "get_node"):
                node = self.dynamic_manifold.get_node(trace.concept_id)
                if node is not None and hasattr(node, "open_reconsolidation_window"):
                    node.open_reconsolidation_window(current_tick, window_ticks=win_ticks)
                    recon_opened = True

            events.append(
                SWRReplayEvent(
                    trace_id=trace.trace_id,
                    concept_id=trace.concept_id,
                    evb_score=round(evb, 6),
                    gain_term=round(gain, 6),
                    need_term=round(need, 6),
                    refractory_factor=round(ref_fac, 6),
                    direction=direction,
                    trigger_reason=reason,
                    value_vec=trace.value_x.copy(),
                    summary=trace.summary,
                    origin=trace.origin,
                    tick=int(current_tick),
                    reconsolidation_opened=recon_opened,
                    metadata=dict(trace.metadata),
                )
            )

        if events:
            self.bursts_total += 1
            self.events_total += len(events)

        return SWRBurstReport(
            triggered=bool(events),
            trigger_reason=reason,
            events=tuple(events),
            candidates_scored=len(self.temt_memory) - unverified_skipped,
            rumination_suppressed_count=rumination_suppressed,
            unverified_skipped_count=unverified_skipped,
            tick=int(current_tick),
        )


__all__ = [
    "EVBSWRReplayer",
    "ReplayDirection",
    "SWRBurstReport",
    "SWRReplayEvent",
]
