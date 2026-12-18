"""PBWM / OpAL Basal Ganglia Gate + Phasic/Tonic Dopamine + Gauss-Gate LC-NE Control Kernel.

Pure Python / NumPy neuromodulatory control architecture (< 0.2 ms/tick CPU budget):

1. **Basal Ganglia Go/NoGo Gating (PBWM / OpAL)**:
   - Maintains independent non-negative striatal weights ``W_G >= 0`` and ``W_N >= w_n_min > 0``
     (hard safety floor ensures NoGo pathways can never be erased by positive reward feedback).
   - For L2-normalized feature vector ``x_t in R^D`` (``D <= 128``):
     * ``G_i = softplus(w_{G,i}^T x_t)``, ``N_i = softplus(w_{N,i}^T x_t)``
     * Tonic DA bias ``rho_t in [-1, 1]``: ``beta_G = beta_0 * (1 + rho_t)``,
       ``beta_N = beta_0 * (1 - rho_t)``
     * GPi disinhibition & thalamic gate:
       ``GPi_i = theta_tonic - beta_G * G_i + beta_N * N_i`` (with ``theta_tonic > theta_th``)
       ``g_gate_i(t) = sigmoid(g_NE * (theta_th - GPi_i))``
     * Explicit conflict score ``conflict_i = min(G_i, N_i)`` (preserves simultaneous
       high-reward & high-risk states without cancellation).
2. **Phasic & Tonic Dopamine (DA)**:
   - Phasic TD-RPE (``delta_t``) strictly enforces R6: ONLY ``EpistemicOrigin.LOCAL_VERIFIED``
     with a valid HKDF ``VerifierAttestation`` may trigger three-factor opponent weight updates
     (``INTERNAL_SIM`` / ``EXTERNAL_WEB`` / ``QUARANTINED`` raise ``EpistemicViolationError``).
   - Single-step gate calibration shift is hard-clamped to ``<= MAX_CALIBRATE_DELTA (0.03)``.
   - Tonic DA (``rho_t``) updates via slow EMA from ``SelfStateVectorV1`` (``ece_q16``,
     ``quarantine_count``, risk level) for zero-retraining defensive NoGo bias.
3. **Locus Coeruleus Norepinephrine (LC-NE) Driven by Gauss-Gate CUSUM**:
   - Feeds ``StreamingCUSUMDetector.stat`` directly as unexpected uncertainty ``u_t = S_t``:
     * Phasic LC (low ``u_t``): high ``g_NE`` & high ``beta_policy`` (exploitation, locks ``TASK_POSITIVE``).
     * Tonic LC (sustained high ``u_t``): lower ``beta_policy``, signals ``daemon.py`` hysteresis
       to shift into ``DMN`` counterfactual rollout and relaxes slow-track lock to escape stale
       attractors (while ``GateAction.ABORT`` strictly locks ``g_gate = 0`` fail-closed).

Red Lines R1–R6: zero external weights, zero PyTorch/HF, zero regex, zero pixels.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .gauss_gate_core import (
    MAX_MANIFOLD_DIM,
    CUSUMDecision,
    GateAction,
    GaussGateKernel,
    ManifoldScores,
)
from .provenance import (
    TAINT_SHADOW_ROLLOUT,
    TAINT_UNTRUSTED_WEB,
    EpistemicOrigin,
    EpistemicViolationError,
    EpistemicWriteBarrier,
    ProofKind,
    VerifierAttestation,
    require_local_verified_origin,
)
from .rsi import MAX_CALIBRATE_DELTA

DEFAULT_WN_MIN: float = 0.05
DEFAULT_THETA_TONIC: float = 1.2
DEFAULT_THETA_TH: float = 0.6


def _softplus_arr(z: np.ndarray) -> np.ndarray:
    """Numerically stable ``log(1 + exp(z))``."""
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


def _softplus_scalar(z: float) -> float:
    return math.log1p(math.exp(-abs(z))) + max(z, 0.0)


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _sigmoid_scalar(z: float) -> float:
    c = max(-40.0, min(40.0, float(z)))
    return 1.0 / (1.0 + math.exp(-c))


def _l2_normalize_f64(vec: np.ndarray | Sequence[float], dim: int) -> np.ndarray:
    if isinstance(vec, np.ndarray) and vec.ndim == 1 and vec.size == dim:
        arr = vec if vec.dtype == np.float64 else vec.astype(np.float64)
    else:
        arr = np.asarray(vec, dtype=np.float64).ravel()
        if arr.size < dim:
            out = np.zeros(dim, dtype=np.float64)
            out[: arr.size] = arr
            arr = out
        elif arr.size > dim:
            arr = arr[:dim]
    sq = float(np.dot(arr, arr))
    if not math.isfinite(sq):
        return np.full(dim, np.nan, dtype=np.float64)
    return (arr / math.sqrt(sq)) if sq > 1e-24 else np.zeros(dim, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class SlotGateState:
    """PBWM / OpAL Go-NoGo-GPi state for a single candidate slot."""

    slot_idx: int
    go_score: float
    nogo_score: float
    gpi: float
    g_gate: float
    conflict: float
    net_value: float


@dataclass(frozen=True, slots=True)
class NeuromodulatoryState:
    """Instantaneous Tonic DA + Gauss-Gate-coupled LC-NE neuromodulatory state."""

    rho_da: float
    beta_go: float
    beta_nogo: float
    cusum_u: float
    g_ne: float
    beta_policy: float
    lc_mode: str  # "phasic" | "tonic"
    gate_action: GateAction
    suggest_dmn_shift: bool
    relax_slow_lock: bool


@dataclass(frozen=True, slots=True)
class BasalGangliaStepResult:
    """Complete single-tick arbitration & neuromodulatory output."""

    slot_states: tuple[SlotGateState, ...]
    winner_idx: int
    winner_gate: float
    max_conflict: float
    neuromod: NeuromodulatoryState
    gauss_scores: ManifoldScores | None = None
    cusum_decision: CUSUMDecision | None = None
    steered_state: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class TDUpdateResult:
    """Audit output of one verified Phasic TD-RPE three-factor plasticity step."""

    slot_idx: int
    rpe_delta: float
    delta_wg_norm: float
    delta_wn_norm: float
    calibration_shift: float
    expected_value_after: float
    gate_before: float
    gate_after: float


@dataclass(frozen=True, slots=True)
class AbstentionDecision:
    """Fail-closed metacognitive abstention decision triggered by confidence, conflict, or Gauss-Gate."""

    abstain: bool
    target_mode: str  # "proceed" | "dmn"
    reasons: tuple[str, ...]
    confidence_01: float
    conflict: float
    gate_action: GateAction


class AbstentionGate:
    """Triggers ``ABSTAIN / DMN`` on low calibrated confidence, high OpAL conflict, or Gauss-Gate ``ABORT``."""

    def __init__(
        self,
        *,
        tau_abstain: float = 0.45,
        tau_conflict: float = 0.85,
    ) -> None:
        self.tau_abstain: float = max(0.0, min(1.0, float(tau_abstain)))
        self.tau_conflict: float = max(0.0, float(tau_conflict))
        self.last_decision: AbstentionDecision | None = None
        self.last_broadcast_event: Any = None
        self.broadcast_receipts: int = 0
        self.abstain_count: int = 0

    def observe_broadcast(self, event: Any) -> None:
        """GWT subscriber callback capturing latest workspace conflict & CUSUM state."""
        self.last_broadcast_event = event
        self.broadcast_receipts += 1

    def evaluate(
        self,
        *,
        confidence_01: float,
        conflict: float = 0.0,
        gate_action: GateAction | int = GateAction.PASS,
    ) -> AbstentionDecision:
        conf = max(0.0, min(1.0, float(confidence_01)))
        conf_val = float(conflict)
        action = GateAction(int(gate_action))

        reasons: list[str] = []
        if conf < self.tau_abstain:
            reasons.append("low_calibrated_confidence")
        if conf_val > self.tau_conflict:
            reasons.append("high_opal_conflict")
        if action is GateAction.ABORT:
            reasons.append("gauss_gate_abort")

        abstain = bool(reasons)
        if abstain:
            self.abstain_count += 1
        decision = AbstentionDecision(
            abstain=abstain,
            target_mode="dmn" if abstain else "proceed",
            reasons=tuple(reasons),
            confidence_01=round(conf, 6),
            conflict=round(conf_val, 6),
            gate_action=action,
        )
        self.last_decision = decision
        return decision


class BasalGangliaGate:
    """Coupled PBWM/OpAL + Phasic/Tonic DA + Gauss-Gate LC-NE Control Kernel."""

    def __init__(
        self,
        *,
        num_slots: int = 4,
        dim: int = 64,
        beta_0: float = 1.0,
        theta_tonic: float = DEFAULT_THETA_TONIC,
        theta_th: float = DEFAULT_THETA_TH,
        w_n_min: float = DEFAULT_WN_MIN,
        eta_g: float = 0.08,
        eta_n: float = 0.08,
        delta_cap: float = 0.025,
        weight_decay: float = 0.005,
        max_calibrate_delta: float = MAX_CALIBRATE_DELTA,
        rho_init: float = 0.0,
        rho_base: float = 0.10,
        rho_ema: float = 0.15,
        g_ne_phasic: float = 4.0,
        g_ne_tonic: float = 1.2,
        beta_policy_phasic: float = 6.0,
        beta_policy_tonic: float = 1.5,
        lc_tonic_threshold: float = 3.0,
        gauss_kernel: GaussGateKernel | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
        seed: int = 202612,
    ) -> None:
        if not (1 <= int(dim) <= MAX_MANIFOLD_DIM):
            raise ValueError(f"dim must be in [1, {MAX_MANIFOLD_DIM}], got {dim}")
        if int(num_slots) < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        if float(theta_tonic) <= float(theta_th):
            raise ValueError(
                f"theta_tonic ({theta_tonic}) must be strictly > theta_th ({theta_th}) for closed-gate maintenance"
            )
        if float(w_n_min) <= 0.0:
            raise ValueError(f"w_n_min must be strictly > 0, got {w_n_min}")

        self.num_slots: int = int(num_slots)
        self.dim: int = int(dim)
        self.beta_0: float = max(1e-6, float(beta_0))
        self.theta_tonic: float = float(theta_tonic)
        self.theta_th: float = float(theta_th)
        self.w_n_min: float = float(w_n_min)
        self.eta_g: float = max(0.0, float(eta_g))
        self.eta_n: float = max(0.0, float(eta_n))
        self.delta_cap: float = max(1e-6, float(delta_cap))
        self.weight_decay: float = max(0.0, min(0.5, float(weight_decay)))
        self.max_calibrate_delta: float = min(MAX_CALIBRATE_DELTA, max(1e-6, float(max_calibrate_delta)))

        # Tonic DA state
        self.rho_da: float = max(-1.0, min(1.0, float(rho_init)))
        self.rho_base: float = max(-0.5, min(0.8, float(rho_base)))
        self.rho_ema: float = max(0.01, min(1.0, float(rho_ema)))

        # LC-NE parameters & live state
        self.g_ne_phasic: float = max(0.2, float(g_ne_phasic))
        self.g_ne_tonic: float = max(0.2, float(g_ne_tonic))
        self.beta_policy_phasic: float = max(0.2, float(beta_policy_phasic))
        self.beta_policy_tonic: float = max(0.2, float(beta_policy_tonic))
        self.lc_tonic_threshold: float = max(0.5, float(lc_tonic_threshold))

        self.cusum_u: float = 0.0
        self.g_ne: float = self.g_ne_phasic
        self.beta_policy: float = self.beta_policy_phasic
        self.lc_mode: str = "phasic"
        self.last_gate_action: GateAction = GateAction.PASS
        self.suggest_dmn_shift: bool = False
        self.relax_slow_lock: bool = False

        # Coupled Gauss-Gate kernel & cryptographic provenance barrier
        self.gauss_kernel: GaussGateKernel = gauss_kernel or GaussGateKernel(dim=self.dim)
        self._identity_or_seed = identity_or_seed
        self._write_barrier = write_barrier

        # Independent non-negative striatal Go / NoGo weight matrices (W_G >= 0, W_N >= w_n_min)
        rng = np.random.default_rng(seed)
        self.W_G: np.ndarray = np.clip(rng.uniform(0.02, 0.08, size=(self.num_slots, self.dim)), 0.0, None)
        self.W_N: np.ndarray = np.clip(
            rng.uniform(self.w_n_min + 0.02, self.w_n_min + 0.08, size=(self.num_slots, self.dim)),
            self.w_n_min,
            None,
        )
        self._slot_values: np.ndarray = np.zeros(self.num_slots, dtype=np.float64)
        self.td_updates_applied: int = 0

    @property
    def beta_go(self) -> float:
        return self.beta_0 * (1.0 + self.rho_da)

    @property
    def beta_nogo(self) -> float:
        return self.beta_0 * (1.0 - self.rho_da)

    def current_neuromod_state(self) -> NeuromodulatoryState:
        return NeuromodulatoryState(
            rho_da=float(self.rho_da),
            beta_go=float(self.beta_go),
            beta_nogo=float(self.beta_nogo),
            cusum_u=float(self.cusum_u),
            g_ne=float(self.g_ne),
            beta_policy=float(self.beta_policy),
            lc_mode=self.lc_mode,
            gate_action=self.last_gate_action,
            suggest_dmn_shift=self.suggest_dmn_shift,
            relax_slow_lock=self.relax_slow_lock,
        )

    def set_slot_weights(
        self,
        slot_idx: int,
        *,
        w_g: np.ndarray | Sequence[float] | None = None,
        w_n: np.ndarray | Sequence[float] | None = None,
    ) -> None:
        """Set striatal Go/NoGo weights for a slot while strictly preserving ``W_G >= 0`` and ``W_N >= w_n_min``."""
        idx = int(slot_idx)
        if not (0 <= idx < self.num_slots):
            raise IndexError(f"slot_idx {idx} out of range [0, {self.num_slots})")
        if w_g is not None:
            arr_g = np.asarray(w_g, dtype=np.float64).ravel()[: self.dim]
            buf_g = np.zeros(self.dim, dtype=np.float64)
            buf_g[: arr_g.size] = arr_g
            self.W_G[idx] = np.maximum(0.0, buf_g)
        if w_n is not None:
            arr_n = np.asarray(w_n, dtype=np.float64).ravel()[: self.dim]
            buf_n = np.full(self.dim, self.w_n_min, dtype=np.float64)
            buf_n[: arr_n.size] = arr_n
            self.W_N[idx] = np.maximum(self.w_n_min, buf_n)

    def update_tonic_da(
        self,
        *,
        self_state: Any = None,
        ece: float | None = None,
        quarantine_count: int | None = None,
        risk_level: float = 0.0,
        steps: int = 1,
    ) -> float:
        """Slow-EMA update of Tonic DA ``rho_t in [-1, 1]`` from ``SelfStateVectorV1`` / risk telemetry.

        High risk, poor calibration (high ECE), or active quarantines drive ``rho_t -> -1``
        so ``beta_N = beta_0(1 - rho_t)`` dominates ``beta_G = beta_0(1 + rho_t)`` at inference time
        with zero weight retraining.
        """
        eff_ece = 0.0
        eff_quar = 0
        if self_state is not None:
            if hasattr(self_state, "ece"):
                eff_ece = float(self_state.ece)
            elif hasattr(self_state, "ece_q16"):
                eff_ece = float(int(self_state.ece_q16)) / 65535.0
            if hasattr(self_state, "quarantine_count"):
                eff_quar = int(self_state.quarantine_count)
        if ece is not None:
            eff_ece = float(ece)
        if quarantine_count is not None:
            eff_quar = int(quarantine_count)

        eff_ece = max(0.0, min(1.0, eff_ece))
        eff_quar = max(0, eff_quar)
        eff_risk = max(0.0, min(1.0, float(risk_level)))

        penalty = min(2.0, 2.6 * eff_ece + 0.30 * min(5, eff_quar) + 1.15 * eff_risk)
        target_rho = max(-1.0, min(1.0, self.rho_base - penalty))
        for _ in range(max(1, int(steps))):
            self.rho_da = max(-1.0, min(1.0, (1.0 - self.rho_ema) * self.rho_da + self.rho_ema * target_rho))
        return float(self.rho_da)

    def update_lc_ne(
        self,
        cusum_stat: float,
        *,
        gate_action: GateAction = GateAction.PASS,
        is_nonfinite: bool = False,
    ) -> NeuromodulatoryState:
        """Drive LC-NE gain ``g_NE`` & inverse temperature ``beta_policy`` from Gauss-Gate CUSUM ``S_t``."""
        action = GateAction.ABORT if is_nonfinite else GateAction(int(gate_action))
        if is_nonfinite or not math.isfinite(float(cusum_stat)):
            u_t = self.gauss_kernel.cusum.h_abort
        else:
            u_t = max(0.0, float(cusum_stat))

        self.cusum_u = u_t
        self.last_gate_action = action

        if action is GateAction.ABORT:
            phi_tonic = 1.0
            self.lc_mode = "tonic"
            self.suggest_dmn_shift = True
            self.relax_slow_lock = False  # ABORT locks slow gate strictly to 0.0 fail-closed
        else:
            phi_tonic = _sigmoid_scalar(1.6 * (u_t - self.lc_tonic_threshold))
            is_tonic = u_t >= self.lc_tonic_threshold
            self.lc_mode = "tonic" if is_tonic else "phasic"
            self.suggest_dmn_shift = bool(is_tonic)
            self.relax_slow_lock = bool(is_tonic)

        self.g_ne = (1.0 - phi_tonic) * self.g_ne_phasic + phi_tonic * self.g_ne_tonic
        self.beta_policy = (1.0 - phi_tonic) * self.beta_policy_phasic + phi_tonic * self.beta_policy_tonic
        return self.current_neuromod_state()

    def _compute_slot_raw(self, x_unit: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized O(S*D) computation of (G, N, GPi, g_gate, conflict)."""
        go_v = _softplus_arr(self.W_G @ x_unit)
        nogo_v = _softplus_arr(self.W_N @ x_unit)
        bg = self.beta_go
        bn = self.beta_nogo
        gpi_v = self.theta_tonic - bg * go_v + bn * nogo_v
        gate_v = _sigmoid_arr(self.g_ne * (self.theta_th - gpi_v))
        conflict_v = np.minimum(go_v, nogo_v)
        return go_v, nogo_v, gpi_v, gate_v, conflict_v

    def evaluate_slots(
        self,
        x_t: np.ndarray | Sequence[float],
        *,
        gate_action: GateAction | None = None,
    ) -> tuple[SlotGateState, ...]:
        """Evaluate PBWM/OpAL Go/NoGo/GPi/thalamic gate across all slots for L2-normalized ``x_t``."""
        x_u = _l2_normalize_f64(x_t, self.dim)
        action = self.last_gate_action if gate_action is None else GateAction(int(gate_action))
        if not math.isfinite(float(x_u[0])):
            action = GateAction.ABORT
            x_u = np.zeros(self.dim, dtype=np.float64)

        go_logits = (self.W_G @ x_u).tolist()
        nogo_logits = (self.W_N @ x_u).tolist()
        bg = self.beta_0 * (1.0 + self.rho_da)
        bn = self.beta_0 * (1.0 - self.rho_da)
        theta_tonic = self.theta_tonic
        theta_th = self.theta_th
        g_ne = self.g_ne
        is_abort = action is GateAction.ABORT
        _log1p = math.log1p
        _exp = math.exp

        states: list[SlotGateState] = []
        for i in range(self.num_slots):
            gz = go_logits[i]
            nz = nogo_logits[i]
            g_val = _log1p(_exp(-abs(gz))) + (gz if gz > 0.0 else 0.0)
            n_val = _log1p(_exp(-abs(nz))) + (nz if nz > 0.0 else 0.0)
            net_v = bg * g_val - bn * n_val
            gpi = theta_tonic - net_v
            if is_abort:
                gate = 0.0
            else:
                arg = g_ne * (theta_th - gpi)
                if arg >= 40.0:
                    gate = 1.0
                elif arg <= -40.0:
                    gate = 0.0
                else:
                    gate = 1.0 / (1.0 + _exp(-arg))
            states.append(
                SlotGateState(
                    slot_idx=i,
                    go_score=g_val,
                    nogo_score=n_val,
                    gpi=gpi,
                    g_gate=gate,
                    conflict=g_val if g_val < n_val else n_val,
                    net_value=net_v,
                )
            )
        return tuple(states)

    def evaluate_candidate(
        self,
        x_t: np.ndarray | Sequence[float],
        *,
        slot_idx: int = 0,
        salience_boost: float = 0.0,
        risk_boost: float = 0.0,
        origin: EpistemicOrigin = EpistemicOrigin.LOCAL_VERIFIED,
    ) -> SlotGateState:
        """Score a single GWT candidate vector via PBWM (G_i, N_i) with epistemic NoGo safety prior."""
        idx = max(0, min(self.num_slots - 1, int(slot_idx)))
        x_u = _l2_normalize_f64(x_t, self.dim)
        if not math.isfinite(float(x_u[0])):
            return SlotGateState(idx, 0.0, 4.0, self.theta_tonic + 4.0, 0.0, 0.0, -4.0)

        ep_nogo_prior = 0.0
        if origin is EpistemicOrigin.EXTERNAL_WEB:
            ep_nogo_prior = 0.45
        elif origin is EpistemicOrigin.INTERNAL_SIM:
            ep_nogo_prior = 0.35
        elif origin is EpistemicOrigin.QUARANTINED:
            ep_nogo_prior = 3.0

        go_logit = float(np.dot(self.W_G[idx], x_u)) + float(salience_boost)
        nogo_logit = float(np.dot(self.W_N[idx], x_u)) + float(risk_boost) + ep_nogo_prior
        g_val = _softplus_scalar(go_logit)
        n_val = _softplus_scalar(nogo_logit)
        bg = self.beta_0 * (1.0 + self.rho_da)
        bn = self.beta_0 * (1.0 - self.rho_da)
        net_v = bg * g_val - bn * n_val
        gpi = self.theta_tonic - net_v
        gate = 0.0 if (self.last_gate_action is GateAction.ABORT or origin is EpistemicOrigin.QUARANTINED) else _sigmoid_scalar(
            self.g_ne * (self.theta_th - gpi)
        )
        return SlotGateState(
            slot_idx=idx,
            go_score=g_val,
            nogo_score=n_val,
            gpi=gpi,
            g_gate=gate,
            conflict=g_val if g_val < n_val else n_val,
            net_value=net_v,
        )

    def step(
        self,
        h_t: np.ndarray | Sequence[float],
        *,
        h_prev: np.ndarray | Sequence[float] | None = None,
        self_state: Any = None,
        risk_level: float = 0.0,
    ) -> BasalGangliaStepResult:
        """Run one complete Gauss-Gate -> LC-NE -> Tonic DA -> PBWM/OpAL arbitration tick (< 0.2 ms)."""
        if self_state is not None or risk_level > 0.0:
            self.update_tonic_da(self_state=self_state, risk_level=risk_level)

        gg_out = self.gauss_kernel.step(h_t, h_prev=h_prev)
        neuromod = self.update_lc_ne(
            gg_out.cusum.stat,
            gate_action=gg_out.action,
            is_nonfinite=gg_out.scores.is_nonfinite,
        )
        slot_states = self.evaluate_slots(gg_out.h_out, gate_action=gg_out.action)
        winner = slot_states[0]
        max_conf = winner.conflict
        for s in slot_states[1:]:
            if s.conflict > max_conf:
                max_conf = s.conflict
            if (s.net_value > winner.net_value) or (
                s.net_value == winner.net_value and s.g_gate > winner.g_gate
            ):
                winner = s
        return BasalGangliaStepResult(
            slot_states=slot_states,
            winner_idx=winner.slot_idx,
            winner_gate=0.0 if gg_out.action is GateAction.ABORT else winner.g_gate,
            max_conflict=max_conf,
            neuromod=neuromod,
            gauss_scores=gg_out.scores,
            cusum_decision=gg_out.cusum,
            steered_state=gg_out.h_out,
        )

    def record_verified_outcome(
        self,
        slot_i: int,
        x_t: np.ndarray | Sequence[float],
        reward: float,
        origin: EpistemicOrigin,
        attestation: VerifierAttestation | None,
        *,
        claim_hash: str | None = None,
        identity_or_seed: Any = None,
        write_barrier: EpistemicWriteBarrier | None = None,
    ) -> TDUpdateResult:
        """Apply bounded three-factor opponent TD-RPE plasticity strictly on ``LOCAL_VERIFIED`` outcomes.

        Raises ``EpistemicViolationError`` fail-closed on ``INTERNAL_SIM``, ``EXTERNAL_WEB``,
        ``QUARANTINED``, missing attestation, tainted attestation, or invalid HKDF MAC.
        """
        require_local_verified_origin(origin, context="BasalGangliaGate.record_verified_outcome")

        if attestation is None:
            raise EpistemicViolationError("BasalGangliaGate.record_verified_outcome: missing VerifierAttestation")
        if not isinstance(attestation, VerifierAttestation):
            raise EpistemicViolationError("BasalGangliaGate.record_verified_outcome: invalid attestation type")
        if attestation.proof_kind < ProofKind.LOCAL_DETERMINISTIC:
            raise EpistemicViolationError(
                f"BasalGangliaGate.record_verified_outcome: insufficient proof_kind {attestation.proof_kind.name}"
            )
        if attestation.taint_flags & (TAINT_SHADOW_ROLLOUT | TAINT_UNTRUSTED_WEB):
            raise EpistemicViolationError("BasalGangliaGate.record_verified_outcome: tainted attestation rejected")

        barrier = write_barrier or self._write_barrier
        eff_seed = identity_or_seed if identity_or_seed is not None else self._identity_or_seed
        eff_claim_hash = claim_hash if claim_hash is not None else attestation.claim_hash

        if barrier is not None:
            decision = barrier.evaluate_write(
                claim_hash=eff_claim_hash,
                attestation=attestation,
                source_taint=attestation.taint_flags,
                origin=origin,
            )
            if not decision.allowed:
                raise EpistemicViolationError(
                    f"BasalGangliaGate.record_verified_outcome: write barrier rejected ({decision.reason})"
                )
        elif eff_seed is not None:
            if claim_hash is not None and attestation.claim_hash != claim_hash:
                raise EpistemicViolationError("BasalGangliaGate.record_verified_outcome: claim_hash mismatch")
            if not attestation.verify(eff_seed):
                raise EpistemicViolationError("BasalGangliaGate.record_verified_outcome: invalid mac_128")
        else:
            raise EpistemicViolationError(
                "BasalGangliaGate.record_verified_outcome: identity_or_seed or write_barrier required to verify MAC"
            )

        idx = int(slot_i)
        if not (0 <= idx < self.num_slots):
            raise IndexError(f"slot_i {idx} out of range [0, {self.num_slots})")

        x_u = _l2_normalize_f64(x_t, self.dim)
        if not np.all(np.isfinite(x_u)):
            raise EpistemicViolationError("BasalGangliaGate.record_verified_outcome: non-finite feature vector")

        w_g_old = self.W_G[idx].copy()
        w_n_old = self.W_N[idx].copy()
        g_old = _softplus_scalar(float(np.dot(w_g_old, x_u)))
        n_old = _softplus_scalar(float(np.dot(w_n_old, x_u)))
        bg = self.beta_go
        bn = self.beta_nogo
        gpi_old = self.theta_tonic - bg * g_old + bn * n_old
        gate_before = _sigmoid_scalar(self.g_ne * (self.theta_th - gpi_old))

        rpe = float(reward) - float(self._slot_values[idx])
        raw_dwg = np.clip(self.eta_g * rpe * g_old * x_u, -self.delta_cap, self.delta_cap)
        raw_dwn = np.clip(-self.eta_n * rpe * n_old * x_u, -self.delta_cap, self.delta_cap)

        def _candidate_weights(scale: float) -> tuple[np.ndarray, np.ndarray, float]:
            wd = self.weight_decay * scale
            wg_c = np.maximum(0.0, (1.0 - wd) * w_g_old + scale * raw_dwg)
            wn_c = np.maximum(self.w_n_min, (1.0 - wd) * w_n_old + scale * raw_dwn)
            g_c = _softplus_scalar(float(np.dot(wg_c, x_u)))
            n_c = _softplus_scalar(float(np.dot(wn_c, x_u)))
            gpi_c = self.theta_tonic - bg * g_c + bn * n_c
            gate_c = _sigmoid_scalar(self.g_ne * (self.theta_th - gpi_c))
            return wg_c, wn_c, gate_c

        wg_new, wn_new, gate_after = _candidate_weights(1.0)
        shift = abs(gate_after - gate_before)
        if shift > self.max_calibrate_delta:
            lo, hi = 0.0, 1.0
            best = (w_g_old, w_n_old, gate_before)
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                c_wg, c_wn, c_gate = _candidate_weights(mid)
                if abs(c_gate - gate_before) <= self.max_calibrate_delta:
                    best = (c_wg, c_wn, c_gate)
                    lo = mid
                else:
                    hi = mid
            wg_new, wn_new, gate_after = best
            shift = abs(gate_after - gate_before)

        self.W_G[idx] = np.maximum(0.0, wg_new)
        self.W_N[idx] = np.maximum(self.w_n_min, wn_new)
        self._slot_values[idx] = float(self._slot_values[idx] + 0.25 * rpe)
        self.td_updates_applied += 1

        return TDUpdateResult(
            slot_idx=idx,
            rpe_delta=float(rpe),
            delta_wg_norm=float(np.linalg.norm(self.W_G[idx] - w_g_old)),
            delta_wn_norm=float(np.linalg.norm(self.W_N[idx] - w_n_old)),
            calibration_shift=float(shift),
            expected_value_after=float(self._slot_values[idx]),
            gate_before=float(gate_before),
            gate_after=float(gate_after),
        )


__all__ = [
    "DEFAULT_THETA_TH",
    "DEFAULT_THETA_TONIC",
    "DEFAULT_WN_MIN",
    "MAX_CALIBRATE_DELTA",
    "AbstentionDecision",
    "AbstentionGate",
    "BasalGangliaGate",
    "BasalGangliaStepResult",
    "NeuromodulatoryState",
    "SlotGateState",
    "TDUpdateResult",
]
