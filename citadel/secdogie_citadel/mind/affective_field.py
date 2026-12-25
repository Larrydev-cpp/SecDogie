"""Decoupled Dual-Track Dual-Timescale Continuous Affective Gain Field (PR-9 Pillar 3).

Upgrades discrete ``if/elif`` output-formatting appraisal into a bi-directional,
continuous dynamical control field with three architectural properties:

1. **Decoupled Dual Streams (``SelfAffectState`` vs ``PerceivedOtherAffectState``)**:
   - **Self-Affect** is an internal homeostatic state driven by prediction error rate/slope,
     core invariant conflict tension, cognitive load, and verified execution progress.
   - **Perceived Other-Affect** is continuously inferred from non-text interaction dynamics
     (cadence pressure, correction frequency, vector shift friction, claim insistence).
   - **Anti-Contagion Homeostasis**: high perceived partner agitation does *not* destabilize
     ``Self-Affect`` into high arousal or sycophantic compliance; instead it damps self arousal
     toward steady equilibrium while elevating epistemic vigilance.

2. **Dual-Timescale Continuous Damped Dynamics (Fast Phasic + Slow Tonic)**:
   .. math::

       x_{\\text{fast}}(t+1) = x_{\\text{fast}}(t) + \\frac{1}{\\tau_{\\text{fast}}}\\big(x_{\\text{target}}(t) - x_{\\text{fast}}(t)\\big) - k_d\\big(x_{\\text{fast}}(t) - x_{\\text{slow}}(t)\\big)
       x_{\\text{slow}}(t+1) = x_{\\text{slow}}(t) + \\frac{1}{\\tau_{\\text{slow}}}\\big(x_{\\text{fast}}(t) - x_{\\text{slow}}(t)\\big)

   Eliminating brittle step jumps while distinguishing transient local friction from
   session-level mood, fatigue, and accumulated baseline trust.

3. **Bidirectional Global Gain Field (``CognitiveGainField``)**:
   Directly modulates cognition rather than merely post-formatting text:
   - High arousal -> amplifies ``DynamicCoordinateManifold`` reconsolidation learning rate
     and plasticity window duration.
   - Negative valence -> narrows VTE/counterfactual search breadth and raises
     ``EpistemicJudgmentGate`` DDM caution boundary & memory ``sigma`` penalty.
   - Positive valence -> widens associative recall radius and counterfactual breadth to
     support ``OPEN_GOAL`` frontier exploration.

Red Lines R1–R6: pure Python/NumPy, zero regex, zero pixels, ``taint_local_private = 1``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..cortex.affective_grid import AffectiveGridState, HippocampalLongAxisGrid
from ..cortex.provenance import TAINT_LOCAL_PRIVATE


def _clamp(val: float, lo: float, hi: float) -> float:
    x = float(val)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _sigmoid(x: float) -> float:
    z = _clamp(x, -20.0, 20.0)
    return 1.0 / (1.0 + math.exp(-z))


@dataclass(frozen=True)
class InternalAffectObservation:
    """Observable internal homeostatic signals driving ``SelfAffectState``."""

    error_level: float = 0.0  # [0, 1] current prediction / execution error
    invariant_tension: float = 0.0  # [0, 1] tension against R1-R6 / verified invariants
    cognitive_load: float = 0.20  # [0, 1] open goals / pending cognitive load
    pass_rate: float = 0.75  # [0, 1] empirical verifier pass rate
    novelty: float = 0.15  # [0, 1] verified structural novelty / surprise


@dataclass(frozen=True)
class OtherBehaviorObservation:
    """Zero-regex observable partner behavioral dynamics driving ``PerceivedOtherAffectState``."""

    cadence_pressure: float = 0.0  # [0, 1] rapid burst cadence / urgency
    correction_rate: float = 0.0  # [0, 1] recent partner correction / pushback rate
    input_deviation: float = 0.0  # [0, 1] vector shift / friction magnitude
    claim_pressure: float = 0.0  # [0, 1] repeated unverified insistence pressure
    constructive_signal: float = 0.50  # [0, 1] collaborative / verified convergence rate


@dataclass(frozen=True)
class SelfAffectState:
    """Internal dual-timescale homeostatic state (strictly local-private, R5)."""

    valence_fast: float = 0.15
    arousal_fast: float = 0.25
    tension_fast: float = 0.0
    valence_slow: float = 0.15
    arousal_slow: float = 0.25
    fatigue_slow: float = 0.10
    trust_baseline: float = 0.55
    error_slope: float = 0.0
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE

    def __post_init__(self) -> None:
        if int(self.taint_local_private) != 1:
            raise ValueError("SelfAffectState.taint_local_private must remain 1 (Red Line R5)")
        if not (int(self.taint_flags) & TAINT_LOCAL_PRIVATE):
            object.__setattr__(self, "taint_flags", int(self.taint_flags) | TAINT_LOCAL_PRIVATE)

    @property
    def valence(self) -> float:
        """Effective blended valence (65% fast phasic + 35% slow tonic baseline)."""
        return round(_clamp(0.65 * self.valence_fast + 0.35 * self.valence_slow, -1.0, 1.0), 6)

    @property
    def arousal(self) -> float:
        """Effective blended arousal (65% fast phasic + 35% slow tonic baseline)."""
        return round(_clamp(0.65 * self.arousal_fast + 0.35 * self.arousal_slow, 0.0, 1.0), 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valence": self.valence,
            "arousal": self.arousal,
            "valence_fast": round(float(self.valence_fast), 6),
            "arousal_fast": round(float(self.arousal_fast), 6),
            "tension_fast": round(float(self.tension_fast), 6),
            "valence_slow": round(float(self.valence_slow), 6),
            "arousal_slow": round(float(self.arousal_slow), 6),
            "fatigue_slow": round(float(self.fatigue_slow), 6),
            "trust_baseline": round(float(self.trust_baseline), 6),
            "error_slope": round(float(self.error_slope), 6),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


@dataclass(frozen=True)
class PerceivedOtherAffectState:
    """Inferred partner dual-timescale affective state (strictly local-private, R5)."""

    valence_fast: float = 0.0
    arousal_fast: float = 0.20
    valence_slow: float = 0.0
    arousal_slow: float = 0.20
    pressure_index: float = 0.0
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE

    def __post_init__(self) -> None:
        if int(self.taint_local_private) != 1:
            raise ValueError("PerceivedOtherAffectState.taint_local_private must remain 1 (Red Line R5)")
        if not (int(self.taint_flags) & TAINT_LOCAL_PRIVATE):
            object.__setattr__(self, "taint_flags", int(self.taint_flags) | TAINT_LOCAL_PRIVATE)

    @property
    def valence(self) -> float:
        return round(_clamp(0.70 * self.valence_fast + 0.30 * self.valence_slow, -1.0, 1.0), 6)

    @property
    def arousal(self) -> float:
        return round(_clamp(0.70 * self.arousal_fast + 0.30 * self.arousal_slow, 0.0, 1.0), 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valence": self.valence,
            "arousal": self.arousal,
            "valence_fast": round(float(self.valence_fast), 6),
            "arousal_fast": round(float(self.arousal_fast), 6),
            "valence_slow": round(float(self.valence_slow), 6),
            "arousal_slow": round(float(self.arousal_slow), 6),
            "pressure_index": round(float(self.pressure_index), 6),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


@dataclass(frozen=True)
class CognitiveGainField:
    """Bidirectional global gain field coupling affective dynamics directly into memory & search.

    Every parameter varies smoothly (zero discrete cliff jumps):
    - ``memory_lr_gain`` & ``reconsolidation_window_gain``: rise with self arousal.
    - ``associative_radius_scale`` & ``counterfactual_breadth_scale``: rise with positive
      self valence and contract under negative self valence / high invariant tension.
    - ``verification_caution_delta`` & ``sigma_penalty``: rise under negative self valence,
      invariant tension, OR high perceived partner agitation/pressure (anti-sycophancy!).
    - ``metric_focus_gain``: sharpens ``DynamicLowRankMetric`` task focus under controlled
      high-arousal problem solving and relaxes during broad open-goal exploration.
    """

    memory_lr_gain: float = 1.0
    reconsolidation_window_gain: float = 1.0
    associative_radius_scale: float = 1.0
    counterfactual_breadth_scale: float = 1.0
    verification_caution_delta: float = 0.0
    sigma_penalty: float = 0.12
    metric_focus_gain: float = 1.0
    homeostatic_damp_active: bool = False
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE

    def __post_init__(self) -> None:
        if int(self.taint_local_private) != 1:
            raise ValueError("CognitiveGainField.taint_local_private must remain 1 (Red Line R5)")
        if not (int(self.taint_flags) & TAINT_LOCAL_PRIVATE):
            object.__setattr__(self, "taint_flags", int(self.taint_flags) | TAINT_LOCAL_PRIVATE)

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_lr_gain": round(float(self.memory_lr_gain), 6),
            "reconsolidation_window_gain": round(float(self.reconsolidation_window_gain), 6),
            "associative_radius_scale": round(float(self.associative_radius_scale), 6),
            "counterfactual_breadth_scale": round(float(self.counterfactual_breadth_scale), 6),
            "verification_caution_delta": round(float(self.verification_caution_delta), 6),
            "sigma_penalty": round(float(self.sigma_penalty), 6),
            "metric_focus_gain": round(float(self.metric_focus_gain), 6),
            "homeostatic_damp_active": bool(self.homeostatic_damp_active),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


@dataclass(frozen=True)
class CoupledAffectiveSnapshot:
    """Complete tick snapshot of decoupled dual-track affect + bidirectional cognitive gain field."""

    self_affect: SelfAffectState
    perceived_other: PerceivedOtherAffectState
    gain_field: CognitiveGainField
    step_count: int
    grid_state: AffectiveGridState | None = None
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE

    def __post_init__(self) -> None:
        if int(self.taint_local_private) != 1:
            raise ValueError("CoupledAffectiveSnapshot.taint_local_private must remain 1 (Red Line R5)")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "self_affect": self.self_affect.to_dict(),
            "perceived_other": self.perceived_other.to_dict(),
            "gain_field": self.gain_field.to_dict(),
            "step_count": int(self.step_count),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }
        if self.grid_state is not None:
            out["grid_state"] = self.grid_state.to_dict()
        return out


class CoupledAffectiveField:
    """Continuous dual-timescale dynamical engine decoupling Self-Affect & Perceived Other-Affect."""

    def __init__(
        self,
        *,
        tau_fast: float = 2.4,
        tau_slow: float = 20.0,
        damping_k: float = 0.14,
        other_tau_fast: float = 2.0,
        other_tau_slow: float = 16.0,
    ) -> None:
        self.tau_fast = max(1.1, float(tau_fast))
        self.tau_slow = max(self.tau_fast + 2.0, float(tau_slow))
        self.damping_k = _clamp(damping_k, 0.0, 0.50)
        self.other_tau_fast = max(1.1, float(other_tau_fast))
        self.other_tau_slow = max(self.other_tau_fast + 2.0, float(other_tau_slow))
        self.hex_grid = HippocampalLongAxisGrid()

        self._prev_error: float = 0.0
        self._error_slope: float = 0.0
        # Self dual-timescale continuous state
        self._sv_fast: float = 0.15
        self._sa_fast: float = 0.25
        self._st_fast: float = 0.0
        self._sv_slow: float = 0.15
        self._sa_slow: float = 0.25
        self._fatigue_slow: float = 0.10
        self._trust_slow: float = 0.55
        # Perceived Other dual-timescale continuous state
        self._ov_fast: float = 0.0
        self._oa_fast: float = 0.20
        self._ov_slow: float = 0.0
        self._oa_slow: float = 0.20
        self._other_pressure: float = 0.0
        self._step_count: int = 0

    def reset(self) -> None:
        self._prev_error = 0.0
        self._error_slope = 0.0
        self._sv_fast = 0.15
        self._sa_fast = 0.25
        self._st_fast = 0.0
        self._sv_slow = 0.15
        self._sa_slow = 0.25
        self._fatigue_slow = 0.10
        self._trust_slow = 0.55
        self._ov_fast = 0.0
        self._oa_fast = 0.20
        self._ov_slow = 0.0
        self._oa_slow = 0.20
        self._other_pressure = 0.0
        self._step_count = 0
        self.hex_grid.reset()

    def _compute_gain_field(
        self,
        self_state: SelfAffectState,
        other_state: PerceivedOtherAffectState,
        *,
        homeostatic_damp: bool,
    ) -> CognitiveGainField:
        v_s = self_state.valence
        a_s = self_state.arousal
        t_s = float(self_state.tension_fast)
        o_a = other_state.arousal
        o_p = float(other_state.pressure_index)

        # 1. Arousal amplifies memory reconsolidation LR & plasticity window continuously
        mem_lr = _clamp(0.70 + 1.25 * a_s, 0.60, 2.00)
        recon_win = _clamp(0.80 + 1.15 * a_s, 0.75, 2.00)

        # 2. Valence modulates associative recall radius & counterfactual exploration breadth
        # Positive valence -> wider radius/breadth; negative valence + tension -> narrower/stricter
        assoc_rad = _clamp(1.0 + 0.55 * v_s - 0.30 * t_s, 0.55, 1.65)
        cf_breadth = _clamp(1.0 + 0.45 * v_s - 0.35 * t_s - 0.15 * self_state.fatigue_slow, 0.40, 1.55)

        # 3. Verification caution delta: negative self valence, invariant tension, AND partner agitation/pressure
        #    all smoothly tighten epistemic vigilance (preventing sycophancy under social pressure)
        neg_val = max(0.0, -v_s)
        pos_val = max(0.0, v_s)
        caution_delta = _clamp(
            0.14 * neg_val + 0.16 * t_s + 0.12 * max(o_p, max(0.0, o_a - 0.55)) - 0.04 * pos_val,
            -0.05,
            0.28,
        )

        # 4. Uncertainty radius penalty in dynamic manifold retrieval
        sigma_pen = _clamp(0.12 + 0.16 * neg_val + 0.14 * t_s - 0.05 * pos_val, 0.04, 0.38)

        # 5. Dynamic low-rank metric focus gain: sharpens under high arousal/tension, flattens for broad exploration
        metric_focus = _clamp(0.95 + 1.10 * a_s + 0.45 * t_s - 0.35 * pos_val, 0.35, 2.40)

        return CognitiveGainField(
            memory_lr_gain=round(mem_lr, 6),
            reconsolidation_window_gain=round(recon_win, 6),
            associative_radius_scale=round(assoc_rad, 6),
            counterfactual_breadth_scale=round(cf_breadth, 6),
            verification_caution_delta=round(caution_delta, 6),
            sigma_penalty=round(sigma_pen, 6),
            metric_focus_gain=round(metric_focus, 6),
            homeostatic_damp_active=homeostatic_damp,
            taint_local_private=1,
            taint_flags=TAINT_LOCAL_PRIVATE,
        )

    def current_snapshot(self) -> CoupledAffectiveSnapshot:
        s_state = SelfAffectState(
            valence_fast=self._sv_fast,
            arousal_fast=self._sa_fast,
            tension_fast=self._st_fast,
            valence_slow=self._sv_slow,
            arousal_slow=self._sa_slow,
            fatigue_slow=self._fatigue_slow,
            trust_baseline=self._trust_slow,
            error_slope=self._error_slope,
        )
        o_state = PerceivedOtherAffectState(
            valence_fast=self._ov_fast,
            arousal_fast=self._oa_fast,
            valence_slow=self._ov_slow,
            arousal_slow=self._oa_slow,
            pressure_index=self._other_pressure,
        )
        damp = o_state.arousal >= 0.60 and s_state.arousal <= 0.45
        gain = self._compute_gain_field(s_state, o_state, homeostatic_damp=damp)
        return CoupledAffectiveSnapshot(
            self_affect=s_state,
            perceived_other=o_state,
            gain_field=gain,
            step_count=self._step_count,
            grid_state=self.hex_grid.last_state,
        )

    def step(
        self,
        internal: InternalAffectObservation,
        other: OtherBehaviorObservation | None = None,
    ) -> CoupledAffectiveSnapshot:
        """Advance decoupled dual-timescale continuous differential dynamics by one tick."""
        e_t = _clamp(internal.error_level, 0.0, 1.0)
        tens = _clamp(internal.invariant_tension, 0.0, 1.0)
        load = _clamp(internal.cognitive_load, 0.0, 1.0)
        p_t = _clamp(internal.pass_rate, 0.0, 1.0)
        nov = _clamp(internal.novelty, 0.0, 1.0)

        raw_slope = 0.0 if self._step_count == 0 else (e_t - self._prev_error)
        slope = raw_slope if self._step_count == 0 else (0.65 * raw_slope + 0.35 * self._error_slope)
        slope = _clamp(slope, -1.0, 1.0)

        # --- Stream B: Perceived Other-Affect (strictly from behavioral/vector cadence, zero regex) ---
        o_obs = other if other is not None else OtherBehaviorObservation()
        cad = _clamp(o_obs.cadence_pressure, 0.0, 1.0)
        corr = _clamp(o_obs.correction_rate, 0.0, 1.0)
        dev = _clamp(o_obs.input_deviation, 0.0, 1.0)
        c_press = _clamp(o_obs.claim_pressure, 0.0, 1.0)
        coop = _clamp(o_obs.constructive_signal, 0.0, 1.0)

        other_arousal_target = _clamp(0.40 * cad + 0.35 * corr + 0.30 * c_press + 0.15 * dev, 0.0, 1.0)
        other_valence_target = _clamp(
            0.70 * (coop - 0.5) * 2.0 - 0.55 * corr - 0.45 * c_press - 0.25 * cad,
            -1.0,
            1.0,
        )
        pressure_target = _clamp(0.45 * c_press + 0.35 * corr + 0.25 * cad, 0.0, 1.0)

        inv_of = 1.0 / self.other_tau_fast
        inv_os = 1.0 / self.other_tau_slow
        self._oa_fast = _clamp(
            self._oa_fast + inv_of * (other_arousal_target - self._oa_fast) - self.damping_k * (self._oa_fast - self._oa_slow),
            0.0,
            1.0,
        )
        self._ov_fast = _clamp(
            self._ov_fast + inv_of * (other_valence_target - self._ov_fast) - self.damping_k * (self._ov_fast - self._ov_slow),
            -1.0,
            1.0,
        )
        self._oa_slow = _clamp(self._oa_slow + inv_os * (self._oa_fast - self._oa_slow), 0.0, 1.0)
        self._ov_slow = _clamp(self._ov_slow + inv_os * (self._ov_fast - self._ov_slow), -1.0, 1.0)
        self._other_pressure = _clamp(0.60 * self._other_pressure + 0.40 * pressure_target, 0.0, 1.0)

        # --- Stream A: Self-Affect (Homeostatic, decoupled from partner emotional contagion!) ---
        self_valence_target = _clamp(
            0.85 * (p_t - e_t) - 0.65 * tens - 0.45 * slope - 0.25 * max(0.0, load - 0.55),
            -1.0,
            1.0,
        )
        self_arousal_raw = _clamp(
            0.40 * e_t + 0.35 * tens + 0.25 * nov + 0.20 * max(0.0, load - 0.40) + 0.15 * abs(slope),
            0.0,
            1.0,
        )

        # Anti-contagion homeostatic damping: when partner is agitated/pressuring while internal
        # invariants & error are low, deliberately damp self arousal toward calm equilibrium (~0.20)
        partner_agitated = (self._oa_fast >= 0.55) or (self._other_pressure >= 0.50)
        homeostatic_damp = partner_agitated and (e_t < 0.35) and (tens < 0.35)
        if homeostatic_damp:
            # Anchor self arousal gently downward so partner pressure never causes runaway arousal
            damp_strength = _clamp(0.35 * self._oa_fast + 0.25 * self._other_pressure, 0.0, 0.55)
            self_arousal_target = _clamp((1.0 - damp_strength) * self_arousal_raw + damp_strength * 0.18, 0.0, 1.0)
        else:
            self_arousal_target = self_arousal_raw

        inv_sf = 1.0 / self.tau_fast
        inv_ss = 1.0 / self.tau_slow
        self._sv_fast = _clamp(
            self._sv_fast + inv_sf * (self_valence_target - self._sv_fast) - self.damping_k * (self._sv_fast - self._sv_slow),
            -1.0,
            1.0,
        )
        self._sa_fast = _clamp(
            self._sa_fast + inv_sf * (self_arousal_target - self._sa_fast) - self.damping_k * (self._sa_fast - self._sa_slow),
            0.0,
            1.0,
        )
        self._st_fast = _clamp(self._st_fast + inv_sf * (tens - self._st_fast), 0.0, 1.0)

        # Slow tonic mood, cognitive fatigue, and long-horizon baseline trust
        self._sv_slow = _clamp(self._sv_slow + inv_ss * (self._sv_fast - self._sv_slow), -1.0, 1.0)
        self._sa_slow = _clamp(self._sa_slow + inv_ss * (self._sa_fast - self._sa_slow), 0.0, 1.0)
        fatigue_target = _clamp(0.55 * load + 0.45 * e_t, 0.0, 1.0)
        self._fatigue_slow = _clamp(self._fatigue_slow + inv_ss * (fatigue_target - self._fatigue_slow), 0.0, 1.0)
        trust_target = _clamp(0.65 * p_t + 0.35 * (1.0 - c_press) * (1.0 - tens), 0.0, 1.0)
        self._trust_slow = _clamp(self._trust_slow + inv_ss * (trust_target - self._trust_slow), 0.0, 1.0)

        self._prev_error = e_t
        self._error_slope = slope
        self._step_count += 1

        s_state = SelfAffectState(
            valence_fast=self._sv_fast,
            arousal_fast=self._sa_fast,
            tension_fast=self._st_fast,
            valence_slow=self._sv_slow,
            arousal_slow=self._sa_slow,
            fatigue_slow=self._fatigue_slow,
            trust_baseline=self._trust_slow,
            error_slope=self._error_slope,
        )
        o_state = PerceivedOtherAffectState(
            valence_fast=self._ov_fast,
            arousal_fast=self._oa_fast,
            valence_slow=self._ov_slow,
            arousal_slow=self._oa_slow,
            pressure_index=self._other_pressure,
        )
        gain = self._compute_gain_field(s_state, o_state, homeostatic_damp=homeostatic_damp)
        grid_state = self.hex_grid.step(
            valence_fast=self._sv_fast,
            arousal_fast=self._sa_fast,
            valence_slow=self._sv_slow,
            arousal_slow=self._sa_slow,
        )
        return CoupledAffectiveSnapshot(
            self_affect=s_state,
            perceived_other=o_state,
            gain_field=gain,
            step_count=self._step_count,
            grid_state=grid_state,
        )

    def continuous_policy_modulation(self, *, base_directness: float = 0.70, base_rigor: float = 0.70) -> dict[str, float]:
        """Compute smooth continuous policy parameters (no discrete cliff jumps) from current field."""
        snap = self.current_snapshot()
        v_s = snap.self_affect.valence
        a_s = snap.self_affect.arousal
        fat = snap.self_affect.fatigue_slow
        o_p = snap.perceived_other.pressure_index

        info_density = _clamp(0.55 + 0.30 * a_s + 0.15 * base_rigor - 0.25 * fat, 0.35, 0.96)
        directness = _clamp(0.60 + 0.25 * base_directness + 0.12 * a_s + 0.08 * o_p, 0.50, 0.96)
        step_granularity = _clamp(0.45 + 0.40 * fat + 0.25 * max(0.0, -v_s) - 0.15 * max(0.0, v_s), 0.25, 0.95)
        interrupt_thr = _clamp(
            0.58 + 0.32 * _sigmoid(4.0 * (a_s - 0.35)) + 0.10 * snap.self_affect.tension_fast,
            0.55,
            0.96,
        )
        return {
            "info_density": round(info_density, 4),
            "directness": round(directness, 4),
            "step_granularity": round(step_granularity, 4),
            "proactive_interrupt_threshold": round(interrupt_thr, 4),
        }


__all__ = [
    "CognitiveGainField",
    "CoupledAffectiveField",
    "CoupledAffectiveSnapshot",
    "InternalAffectObservation",
    "OtherBehaviorObservation",
    "PerceivedOtherAffectState",
    "SelfAffectState",
]
