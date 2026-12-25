"""vmPFC/EC 2D Hexagonal Affective Grid & Hippocampal Long-Axis Dual-Scale Coding (PR-10).

Grounded directly in Ma & Kragel (*Nature Communications*, 2026; PMC12891686 / PMC13739216):

1. **6-Fold Hexagonal Grid Reference Frame on 2D Affective Space ``(Valence, Arousal)``**:
   For each spatial scale :math:`\\lambda_s` and phase offset :math:`\\phi_{s,j} \\in \\mathbb{R}^2`:

   .. math::

       g_{s,j}(\\mathbf{z}) = \\frac{1}{3} \\sum_{m=0}^{2}
       \\cos\\!\\left(\\frac{2\\pi}{\\lambda_s}\\, \\mathbf{k}_m^\\top (\\mathbf{z} - \\phi_{s,j})\\right)

   with 60-degree separated wavevectors :math:`\\mathbf{k}_0, \\mathbf{k}_1, \\mathbf{k}_2`
   (:math:`0^\\circ, 60^\\circ, 120^\\circ`), producing genuine 6-fold hexagonal modulation.

2. **Hippocampal Long-Axis Dual-Scale Functional Division**:
   - **Posterior Hippocampus** (fine spatial scales ``lambda in (0.35, 0.55)``, short timescale):
     tracks crisp, momentary fast affective events ``(valence_fast, arousal_fast)``.
   - **Anterior Hippocampus** (coarse spatial scales ``lambda in (1.40, 2.20)``, long timescale):
     tracks macroscopic slow session affective baseline ``(valence_slow, arousal_slow)``.
   - Combined unit coordinate :math:`\\mathbf{g}_{\\text{affect}}(t)` plugs directly into the
     TEM-t structural reference frame :math:`\\mathbf{g}_t = [\\mathbf{g}_{\\text{task}}, \\mathbf{g}_{\\text{partner}}, \\mathbf{g}_{\\text{affect}}]`.

3. **Multi-Timescale Affective Transition Predictor**:
   Learns online transition statistics on ``(Valence, Arousal)`` conditioned on the
   hexagonal grid representation to predict next-step coordinates :math:`\\hat{\\mathbf{z}}_{t+1}`
   and emit affective prediction error :math:`\\delta_{\\text{aff}}(t) = \\|\\mathbf{z}_{t+1} - \\hat{\\mathbf{z}}_{t+1}\\|_2`.

Red Lines R1–R6: pure Python/NumPy, zero regex, zero pixels, ``taint_local_private = 1``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .provenance import TAINT_LOCAL_PRIVATE

DEFAULT_POSTERIOR_SCALES: tuple[float, ...] = (0.35, 0.55)
DEFAULT_ANTERIOR_SCALES: tuple[float, ...] = (1.40, 2.20)
DEFAULT_PHASES_PER_SCALE: int = 8  # 2 * 8 = 16 posterior + 2 * 8 = 16 anterior = 32D grid vector


def _clamp(val: float, lo: float, hi: float) -> float:
    x = float(val)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def hexagonal_wavevectors(orientation_rad: float = 0.0) -> np.ndarray:
    """Return the 3 unit wavevectors ``(3, 2)`` separated by 60 degrees (6-fold hexagonal symmetry)."""
    angles = (orientation_rad, orientation_rad + math.pi / 3.0, orientation_rad + 2.0 * math.pi / 3.0)
    return np.asarray([[math.cos(a), math.sin(a)] for a in angles], dtype=np.float32)


def eval_hex_grid_module(
    z_2d: np.ndarray,
    *,
    scale: float,
    phases: np.ndarray,
    wavevecs: np.ndarray,
) -> np.ndarray:
    """Evaluate 6-fold hexagonal grid units for 2D coordinate ``z_2d = (valence, arousal)``."""
    lam = max(0.05, float(scale))
    # diff: (P, 2), wavevecs: (3, 2) -> proj: (P, 3)
    diff = z_2d[None, :] - phases
    proj = (2.0 * math.pi / lam) * (diff @ wavevecs.T)
    return np.mean(np.cos(proj), axis=1).astype(np.float32)


def measure_sixfold_symmetry_ratio(
    scale: float = 0.45,
    *,
    radius: float = 0.45,
    num_angles: int = 72,
    orientation_rad: float = 0.0,
) -> dict[str, float]:
    """Quantify 6-fold vs 4-fold/5-fold rotational Fourier harmonic power around a hexagonal grid peak."""
    wv = hexagonal_wavevectors(orientation_rad)
    phase0 = np.zeros((1, 2), dtype=np.float32)
    thetas = np.linspace(0.0, 2.0 * math.pi, max(24, int(num_angles)), endpoint=False)
    vals = np.empty(thetas.size, dtype=np.float64)
    for i, th in enumerate(thetas):
        z = np.asarray([radius * math.cos(float(th)), radius * math.sin(float(th))], dtype=np.float32)
        vals[i] = float(eval_hex_grid_module(z, scale=scale, phases=phase0, wavevecs=wv)[0])

    def _harmonic_power(k: int) -> float:
        re_p = float(np.mean(vals * np.cos(k * thetas)))
        im_p = float(np.mean(vals * np.sin(k * thetas)))
        return math.sqrt(re_p * re_p + im_p * im_p)

    h4 = _harmonic_power(4)
    h5 = _harmonic_power(5)
    h6 = _harmonic_power(6)
    return {
        "harmonic_4": round(h4, 6),
        "harmonic_5": round(h5, 6),
        "harmonic_6": round(h6, 6),
        "sixfold_to_fourfold_ratio": round(h6 / max(1e-9, h4), 4),
    }


@dataclass(frozen=True)
class AffectiveGridState:
    """Dual-scale posterior/anterior hexagonal grid encoding on 2D ``(Valence, Arousal)`` (R5 private)."""

    valence_fast: float
    arousal_fast: float
    valence_slow: float
    arousal_slow: float
    posterior_code: np.ndarray  # fine-scale short-timescale grid vector (unit norm)
    anterior_code: np.ndarray  # coarse-scale long-timescale grid vector (unit norm)
    combined_grid_coord: np.ndarray  # unit g_affect(t) for TEM-t Key/Query frame
    predicted_next_va: tuple[float, float]
    affective_prediction_error: float
    step_count: int
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE

    def __post_init__(self) -> None:
        if int(self.taint_local_private) != 1:
            raise ValueError("AffectiveGridState.taint_local_private must remain 1 (Red Line R5)")
        if not (int(self.taint_flags) & TAINT_LOCAL_PRIVATE):
            object.__setattr__(self, "taint_flags", int(self.taint_flags) | TAINT_LOCAL_PRIVATE)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valence_fast": round(float(self.valence_fast), 6),
            "arousal_fast": round(float(self.arousal_fast), 6),
            "valence_slow": round(float(self.valence_slow), 6),
            "arousal_slow": round(float(self.arousal_slow), 6),
            "posterior_dim": int(self.posterior_code.size),
            "anterior_dim": int(self.anterior_code.size),
            "combined_dim": int(self.combined_grid_coord.size),
            "predicted_next_va": [round(float(self.predicted_next_va[0]), 6), round(float(self.predicted_next_va[1]), 6)],
            "affective_prediction_error": round(float(self.affective_prediction_error), 6),
            "step_count": int(self.step_count),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


class HippocampalLongAxisGrid:
    """vmPFC/EC 2D hexagonal grid + Posterior/Anterior hippocampal dual-scale transition encoder.

    - Posterior modules (fine scales) resolve acute turn-level affective changes.
    - Anterior modules (coarse scales) maintain macroscopic session affective stability.
    - Online transition weights learn ``Delta(V, A) = W_trans @ g_affect(t)`` to predict
      upcoming affective coordinates and emit real-time affective prediction error.
    """

    def __init__(
        self,
        *,
        posterior_scales: tuple[float, ...] = DEFAULT_POSTERIOR_SCALES,
        anterior_scales: tuple[float, ...] = DEFAULT_ANTERIOR_SCALES,
        phases_per_scale: int = DEFAULT_PHASES_PER_SCALE,
        posterior_weight: float = 0.55,
        anterior_weight: float = 0.45,
        transition_lr: float = 0.22,
        seed: int = 202601,
        taint_local_private: int = 1,
    ) -> None:
        if int(taint_local_private) != 1:
            raise ValueError("HippocampalLongAxisGrid.taint_local_private must remain 1 (Red Line R5)")
        self.posterior_scales = tuple(float(s) for s in posterior_scales)
        self.anterior_scales = tuple(float(s) for s in anterior_scales)
        self.phases_per_scale = max(3, int(phases_per_scale))
        pw = max(0.05, float(posterior_weight))
        aw = max(0.05, float(anterior_weight))
        total_w = pw + aw
        self.posterior_weight = pw / total_w
        self.anterior_weight = aw / total_w
        self.transition_lr = _clamp(transition_lr, 0.01, 0.60)
        self.taint_local_private: int = 1
        self.taint_flags: int = TAINT_LOCAL_PRIVATE

        rng = np.random.default_rng(int(seed))
        self._post_modules: list[tuple[float, np.ndarray, np.ndarray]] = []
        for idx, sc in enumerate(self.posterior_scales):
            wv = hexagonal_wavevectors(orientation_rad=0.17 * idx)
            # Tile phases cleanly across one hexagonal fundamental domain [0, sc) x [0, sc)
            phases = rng.uniform(0.0, sc, size=(self.phases_per_scale, 2)).astype(np.float32)
            phases[0] = np.array([0.0, 0.0], dtype=np.float32)
            self._post_modules.append((sc, phases, wv))

        self._ant_modules: list[tuple[float, np.ndarray, np.ndarray]] = []
        for idx, sc in enumerate(self.anterior_scales):
            wv = hexagonal_wavevectors(orientation_rad=0.23 * idx + 0.11)
            phases = rng.uniform(0.0, sc, size=(self.phases_per_scale, 2)).astype(np.float32)
            phases[0] = np.array([0.0, 0.0], dtype=np.float32)
            self._ant_modules.append((sc, phases, wv))

        self.posterior_dim = len(self._post_modules) * self.phases_per_scale
        self.anterior_dim = len(self._ant_modules) * self.phases_per_scale
        self.combined_dim = self.posterior_dim + self.anterior_dim

        # Pre-packed vectorized tensors for fast single-shot evaluation:
        # wv_scaled: (D, 3, 2) = (2*pi/lambda_s) * k_m, phase_bias: (D, 3) = (2*pi/lambda_s) * (phi . k_m)
        self._post_wv_scaled, self._post_phase_bias = self._pack_modules(self._post_modules)
        self._ant_wv_scaled, self._ant_phase_bias = self._pack_modules(self._ant_modules)
        self._sqrt_pw = math.sqrt(self.posterior_weight)
        self._sqrt_aw = math.sqrt(self.anterior_weight)

        # Online linear predictor W_trans: (2, combined_dim) predicting Delta(V_fast, A_fast)
        self._w_trans = np.zeros((2, self.combined_dim), dtype=np.float32)
        self._prev_z: np.ndarray | None = None
        self._prev_grid: np.ndarray | None = None
        self._prev_pred_va: tuple[float, float] = (0.0, 0.25)
        self._step_count: int = 0
        self._last_state: AffectiveGridState | None = None

    @staticmethod
    def _pack_modules(modules: list[tuple[float, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        wv_list: list[np.ndarray] = []
        bias_list: list[np.ndarray] = []
        for sc, phases, wv in modules:
            lam = max(0.05, float(sc))
            scale_fac = np.float32(2.0 * math.pi / lam)
            w_sc = (wv * scale_fac).astype(np.float32)  # (3, 2)
            # Repeat w_sc for each phase in this scale module
            p_cnt = phases.shape[0]
            wv_list.append(np.broadcast_to(w_sc[None, :, :], (p_cnt, 3, 2)).copy())
            bias_list.append((phases @ w_sc.T).astype(np.float32))  # (P, 3)
        return np.concatenate(wv_list, axis=0), np.concatenate(bias_list, axis=0)

    def reset(self) -> None:
        self._w_trans.fill(0.0)
        self._prev_z = None
        self._prev_grid = None
        self._prev_pred_va = (0.0, 0.25)
        self._step_count = 0
        self._last_state = None

    def encode_posterior(self, valence_fast: float, arousal_fast: float) -> np.ndarray:
        """Encode acute momentary ``(V_fast, A_fast)`` via fine-scale hexagonal modules."""
        vf = np.float32(_clamp(valence_fast, -1.0, 1.0))
        af = np.float32(_clamp(arousal_fast, 0.0, 1.0))
        proj = self._post_wv_scaled[:, :, 0] * vf + self._post_wv_scaled[:, :, 1] * af - self._post_phase_bias
        vec = (np.cos(proj).sum(axis=1) * np.float32(1.0 / 3.0)).astype(np.float32)
        n2 = float(np.dot(vec, vec))
        return (vec * np.float32(1.0 / math.sqrt(n2))) if n2 > 1e-16 else vec

    def encode_anterior(self, valence_slow: float, arousal_slow: float) -> np.ndarray:
        """Encode macroscopic baseline ``(V_slow, A_slow)`` via coarse-scale hexagonal modules."""
        vs = np.float32(_clamp(valence_slow, -1.0, 1.0))
        as_ = np.float32(_clamp(arousal_slow, 0.0, 1.0))
        proj = self._ant_wv_scaled[:, :, 0] * vs + self._ant_wv_scaled[:, :, 1] * as_ - self._ant_phase_bias
        vec = (np.cos(proj).sum(axis=1) * np.float32(1.0 / 3.0)).astype(np.float32)
        n2 = float(np.dot(vec, vec))
        return (vec * np.float32(1.0 / math.sqrt(n2))) if n2 > 1e-16 else vec

    def encode_combined(
        self,
        *,
        valence_fast: float,
        arousal_fast: float,
        valence_slow: float,
        arousal_slow: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(posterior_code, anterior_code, combined_unit_grid_coord)``."""
        post = self.encode_posterior(valence_fast, arousal_fast)
        ant = self.encode_anterior(valence_slow, arousal_slow)
        comb = np.empty(self.combined_dim, dtype=np.float32)
        comb[: self.posterior_dim] = self._sqrt_pw * post
        comb[self.posterior_dim :] = self._sqrt_aw * ant
        n2 = float(np.dot(comb, comb))
        if n2 > 1e-16:
            comb *= np.float32(1.0 / math.sqrt(n2))
        return post, ant, comb

    def step(
        self,
        *,
        valence_fast: float,
        arousal_fast: float,
        valence_slow: float,
        arousal_slow: float,
    ) -> AffectiveGridState:
        """Encode current dual-scale affective coordinates, evaluate prediction error, and update transitions."""
        vf = _clamp(valence_fast, -1.0, 1.0)
        af = _clamp(arousal_fast, 0.0, 1.0)
        vs = _clamp(valence_slow, -1.0, 1.0)
        as_ = _clamp(arousal_slow, 0.0, 1.0)

        curr_z = np.asarray([vf, af], dtype=np.float32)
        post, ant, comb = self.encode_combined(
            valence_fast=vf,
            arousal_fast=af,
            valence_slow=vs,
            arousal_slow=as_,
        )

        # Evaluate affective prediction error against previous tick's forecast & adapt W_trans online
        if self._prev_z is not None and self._prev_grid is not None:
            dv = vf - self._prev_pred_va[0]
            da = af - self._prev_pred_va[1]
            pred_err_norm = math.sqrt(dv * dv + da * da)
            # Normalized LMS update on W_trans: Delta_z_actual = curr_z - prev_z
            actual_dz = curr_z - self._prev_z
            pred_dz = self._w_trans @ self._prev_grid
            dz_err = actual_dz - pred_dz
            denom = float(np.dot(self._prev_grid, self._prev_grid)) + 0.25
            self._w_trans += (self.transition_lr / denom) * np.outer(dz_err, self._prev_grid).astype(np.float32)
            # Mild weight decay to prevent unbounded drift
            self._w_trans *= 0.995
        else:
            pred_err_norm = 0.0

        # Forecast next-step affective coordinate z_{t+1} = clip(z_t + W_trans @ g_affect(t))
        next_dz = self._w_trans @ comb
        pred_v = _clamp(vf + float(next_dz[0]), -1.0, 1.0)
        pred_a = _clamp(af + float(next_dz[1]), 0.0, 1.0)

        self._prev_z = curr_z
        self._prev_grid = comb
        self._prev_pred_va = (pred_v, pred_a)
        self._step_count += 1

        state = AffectiveGridState(
            valence_fast=vf,
            arousal_fast=af,
            valence_slow=vs,
            arousal_slow=as_,
            posterior_code=post,
            anterior_code=ant,
            combined_grid_coord=comb,
            predicted_next_va=(round(pred_v, 6), round(pred_a, 6)),
            affective_prediction_error=round(pred_err_norm, 6),
            step_count=self._step_count,
            taint_local_private=1,
            taint_flags=TAINT_LOCAL_PRIVATE,
        )
        self._last_state = state
        return state

    @property
    def last_state(self) -> AffectiveGridState | None:
        return self._last_state

    def to_dict(self) -> dict[str, Any]:
        return {
            "posterior_scales": list(self.posterior_scales),
            "anterior_scales": list(self.anterior_scales),
            "posterior_dim": self.posterior_dim,
            "anterior_dim": self.anterior_dim,
            "combined_dim": self.combined_dim,
            "step_count": self._step_count,
            "last_state": self._last_state.to_dict() if self._last_state is not None else None,
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


__all__ = [
    "DEFAULT_ANTERIOR_SCALES",
    "DEFAULT_PHASES_PER_SCALE",
    "DEFAULT_POSTERIOR_SCALES",
    "AffectiveGridState",
    "HippocampalLongAxisGrid",
    "eval_hex_grid_module",
    "hexagonal_wavevectors",
    "measure_sixfold_symmetry_ratio",
]
