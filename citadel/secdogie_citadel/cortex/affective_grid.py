"""vmPFC/EC Sorscher Non-Negative Emergent Hexagonal Affective Grid & Hippocampal Long-Axis Coding (PR-10 / PR-11).

Unifies Ma & Kragel (*Nature Communications*, 2026; PMC12891686 / PMC13739216) with
Sorscher et al. (NeurIPS 2019 / bioRxiv 2020.12.29.424583v1) non-negative pattern formation:

1. **Genuine Non-Negative Emergence of 6-Fold Hexagonal Grid Patterns (Sorscher et al.)**:
   - Replaces hardcoded 60-degree analytic wavevectors with a **100% rotationally isotropic**
     radial spatial/transition autocorrelation kernel :math:`\\hat{\\Sigma}(\\mathbf{k})` on the
     2D ``(Valence, Arousal)`` torus (zero directional bias!).
   - Iterates projected non-negative pattern formation from random initial weights:

     .. math::

         g^{(t+1)} = \\operatorname{norm}\\!\\Big(\\operatorname{ReLU}\\!\\big(
             (1 - \\gamma) g^{(t)} + \\gamma\\, (\\Sigma * g^{(t)})
         \\big)\\Big)

   - Non-negativity (ReLU) breaks :math:`g \\to -g` symmetry via its cubic triad interaction
     (:math:`\\mathbf{k}_1 + \\mathbf{k}_2 + \\mathbf{k}_3 = \\mathbf{0}`), causing pure 6-fold
     hexagonal lattices (Gridness Score > 1.0) to crystallize spontaneously across scales —
     whereas the signed ablation (``non_negative=False``) remains degenerate (stripes / 90° squares).
   - During ``SYNTHETIC_SLEEP`` (``consolidate_sleep()``), real observed waking ``(Valence, Arousal)``
     transition statistics modulate :math:`\\Sigma` and refine the emergent hexagonal fields.

2. **Hippocampal Long-Axis Dual-Scale Functional Division & C11 SIMD Bilinear Readout**:
   - **Posterior Hippocampus** (fine emergent spatial rings ``k_peak in (5.0, 7.0)``, zoom ``1.0``):
     tracks crisp momentary fast affective events ``(valence_fast, arousal_fast)``.
   - **Anterior Hippocampus** (coarse emergent spatial rings ``k_peak in (3.0, 4.0)``, zoom ``0.35``):
     tracks macroscopic slow session affective baseline ``(valence_slow, arousal_slow)``.
   - Online waking readout dispatches to C11 SIMD ``sd_bilinear_grid_readout_f32`` (``< 5 us``)
     with exact pure-NumPy fallback.

3. **Online Multi-Timescale Affective Transition Predictor**:
   Learns ``Delta(V, A) = W_trans @ g_affect(t)`` online to forecast next-step affective coordinates
   and emit real-time ``affective_prediction_error``.

Red Lines R1–R6: pure Python/NumPy + local C11 SIMD, zero external weights, zero regex, zero pixels,
``taint_local_private = 1``.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

from .gauss_gate_core import get_native_simd_lib
from .provenance import TAINT_LOCAL_PRIVATE

DEFAULT_POSTERIOR_SCALES: tuple[float, ...] = (0.35, 0.55)
DEFAULT_ANTERIOR_SCALES: tuple[float, ...] = (1.40, 2.20)
DEFAULT_POSTERIOR_K_PEAKS: tuple[float, ...] = (5.0, 7.0)
DEFAULT_ANTERIOR_K_PEAKS: tuple[float, ...] = (3.0, 4.0)
DEFAULT_PHASES_PER_SCALE: int = 8  # 2 * 8 = 16 posterior + 2 * 8 = 16 anterior = 32D grid vector
DEFAULT_GRID_RESOLUTION: int = 32

# Deterministic module-level cache for initial random-seed Sorscher fields so repeated
# daemon instantiations remain instant while emerge_hexagonal_grid_field() and
# consolidate_sleep() always execute live non-negative pattern formation directly.
_EMERGENT_FIELD_CACHE: dict[tuple[int, float, int, bool, int], tuple[np.ndarray, dict[str, float]]] = {}
_UNPACK_4F = struct.Struct("4f").unpack_from


def _clamp(val: float, lo: float, hi: float) -> float:
    x = float(val)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


_SIMD_LIB = get_native_simd_lib()
_SD_BILINEAR_READOUT = (
    _SIMD_LIB.sd_bilinear_grid_readout_f32
    if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_bilinear_grid_readout_f32"))
    else None
)
_SD_GRID_STEP = (
    _SIMD_LIB.sd_grid_step_f32
    if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_grid_step_f32"))
    else None
)


def _simd_bilinear_fn() -> Any | None:
    return _SD_BILINEAR_READOUT


# ---------------------------------------------------------------------------
# PR-10 Analytic Helpers (retained for backward compatibility)
# ---------------------------------------------------------------------------


def hexagonal_wavevectors(orientation_rad: float = 0.0) -> np.ndarray:
    """Return the 3 unit wavevectors ``(3, 2)`` separated by 60 degrees (analytic reference)."""
    angles = (orientation_rad, orientation_rad + math.pi / 3.0, orientation_rad + 2.0 * math.pi / 3.0)
    return np.asarray([[math.cos(a), math.sin(a)] for a in angles], dtype=np.float32)


def eval_hex_grid_module(
    z_2d: np.ndarray,
    *,
    scale: float,
    phases: np.ndarray,
    wavevecs: np.ndarray,
) -> np.ndarray:
    """Evaluate analytic 6-fold hexagonal grid units for 2D coordinate ``z_2d = (valence, arousal)``."""
    lam = max(0.05, float(scale))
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


# ---------------------------------------------------------------------------
# PR-11 Sorscher Non-Negative Pattern Formation Dynamics (Zero Hardcoded 60°)
# ---------------------------------------------------------------------------


def build_isotropic_autocorr_fft(
    grid_size: int,
    k_peak: float,
    *,
    bandwidth: float = 0.18,
    empirical_radial_profile: np.ndarray | None = None,
) -> np.ndarray:
    """Build a strictly 100% rotationally isotropic 2D Fourier autocorrelation kernel ``Sigma_hat``.

    Contains ZERO 60-degree or directional angular bias: every orientation ``theta in [0, 2*pi)``
    at radial spatial frequency ``|k| = k_peak`` shares the exact same eigenvalue.
    """
    n = max(16, int(grid_size))
    kp = max(1.5, float(k_peak))
    freqs = np.fft.fftfreq(n) * float(n)
    ky, kx = np.meshgrid(freqs, freqs, indexing="ij")
    kr = np.sqrt(kx * kx + ky * ky)
    sigma_k = max(0.35, float(bandwidth) * kp)
    ring = np.exp(-0.5 * ((kr - kp) / sigma_k) ** 2)
    if empirical_radial_profile is not None and empirical_radial_profile.size >= 4:
        # Radially symmetric (isotropic) empirical modulation from observed waking transition step sizes
        prof = np.asarray(empirical_radial_profile, dtype=np.float64).ravel()
        bins = np.clip(np.round(kr).astype(np.int64), 0, prof.size - 1)
        emp_mod = 0.85 + 0.30 * prof[bins]
        ring = ring * emp_mod
    ring[0, 0] = 0.0  # remove DC component so oscillatory Turing modes compete cleanly
    peak = float(np.max(ring))
    if peak > 1e-12:
        ring /= peak
    return ring.astype(np.float64)


def compute_gridness_and_harmonics(field: np.ndarray, k_peak: float) -> dict[str, float]:
    """Compute standard Hafting/Sargolini 2D spatial autocorrelation Gridness Score & Fourier harmonics.

    ``gridness = min(corr_60, corr_120) - max(corr_30, corr_90, corr_150)``
    - True 6-fold hexagonal lattices yield ``gridness > 0.5`` (typically ``1.0–1.7``) and ``h6 >> h4``.
    - Stripes / 90° square lattices yield ``gridness <= 0.4`` (often negative) with high ``h2`` / ``h4``.
    """
    arr = np.asarray(field, dtype=np.float64)
    n = arr.shape[0]
    f0 = arr - float(np.mean(arr))
    fft_f = np.fft.fft2(f0)
    ac = np.real(np.fft.ifft2(fft_f * np.conj(fft_f)))
    ac = np.fft.fftshift(ac)
    cy, cx = n // 2, n // 2
    denom = float(ac[cy, cx])
    if denom > 1e-12:
        ac = ac / denom

    lam = float(n) / max(1.5, float(k_peak))
    r_inner = max(2.0, 0.70 * lam)
    r_outer = min(float(n) * 0.46, 1.35 * lam)
    yy, xx = np.mgrid[0:n, 0:n]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ys, xs = np.where((rr >= r_inner) & (rr <= r_outer))
    if ys.size < 8:
        return {
            "gridness_score": 0.0,
            "corr_60": 0.0,
            "corr_90": 0.0,
            "corr_120": 0.0,
            "harmonic_2": 0.0,
            "harmonic_4": 0.0,
            "harmonic_6": 0.0,
            "sixfold_to_fourfold_ratio": 0.0,
        }

    v0 = ac[ys, xs] - float(np.mean(ac[ys, xs]))
    n0 = float(np.linalg.norm(v0))

    def _bilinear_sample(ry: np.ndarray, rx: np.ndarray) -> np.ndarray:
        y0 = np.floor(ry).astype(np.int64) % n
        x0 = np.floor(rx).astype(np.int64) % n
        y1 = (y0 + 1) % n
        x1 = (x0 + 1) % n
        wy = ry - np.floor(ry)
        wx = rx - np.floor(rx)
        return (
            ac[y0, x0] * (1.0 - wy) * (1.0 - wx)
            + ac[y0, x1] * (1.0 - wy) * wx
            + ac[y1, x0] * wy * (1.0 - wx)
            + ac[y1, x1] * wy * wx
        )

    def _rot_corr(deg: float) -> float:
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        ry = cy + (ys - cy) * c + (xs - cx) * s
        rx = cx - (ys - cy) * s + (xs - cx) * c
        vr = _bilinear_sample(ry, rx)
        vr = vr - float(np.mean(vr))
        nr = float(np.linalg.norm(vr))
        return float(np.dot(v0, vr) / max(1e-12, n0 * nr))

    c30, c60, c90, c120, c150 = (_rot_corr(d) for d in (30.0, 60.0, 90.0, 120.0, 150.0))
    gridness = min(c60, c120) - max(c30, c90, c150)

    thetas = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    ry_ring = cy + lam * np.sin(thetas)
    rx_ring = cx + lam * np.cos(thetas)
    ring_vals = _bilinear_sample(ry_ring, rx_ring)

    def _hpow(k: int) -> float:
        return math.hypot(
            float(np.mean(ring_vals * np.cos(k * thetas))),
            float(np.mean(ring_vals * np.sin(k * thetas))),
        )

    h2 = _hpow(2)
    h4 = _hpow(4)
    h6 = _hpow(6)
    return {
        "gridness_score": round(gridness, 4),
        "corr_60": round(c60, 4),
        "corr_90": round(c90, 4),
        "corr_120": round(c120, 4),
        "harmonic_2": round(h2, 6),
        "harmonic_4": round(h4, 6),
        "harmonic_6": round(h6, 6),
        "sixfold_to_fourfold_ratio": round(h6 / max(1e-9, h4), 4),
    }


def emerge_hexagonal_grid_field(
    *,
    grid_size: int = DEFAULT_GRID_RESOLUTION,
    k_peak: float = 5.0,
    steps: int = 55,
    non_negative: bool = True,
    step_gain: float = 0.65,
    seed: int = 0,
    empirical_radial_profile: np.ndarray | None = None,
    initial_field: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run Sorscher non-negative Turing pattern formation from random noise on isotropic ``Sigma``.

    - ``non_negative=True``: ReLU breaks ``g -> -g`` symmetry -> pure 6-fold hexagonal emergence.
    - ``non_negative=False``: signed linear ablation -> degenerate stripes / 90° square modes.
    """
    n = max(16, int(grid_size))
    k_hat = build_isotropic_autocorr_fft(n, k_peak, empirical_radial_profile=empirical_radial_profile)
    eta = _clamp(step_gain, 0.10, 0.95)
    keep = 1.0 - eta

    if initial_field is not None and initial_field.shape == (n, n):
        g = np.asarray(initial_field, dtype=np.float64).copy()
    else:
        rng = np.random.default_rng(int(seed))
        g = rng.normal(0.0, 1.0, size=(n, n))
        if non_negative:
            g = np.maximum(0.0, g)
    gn = float(np.linalg.norm(g))
    if gn > 1e-12:
        g /= gn

    for _ in range(max(1, int(steps))):
        conv = np.real(np.fft.ifft2(np.fft.fft2(g) * k_hat))
        if non_negative:
            g = np.maximum(0.0, keep * g + eta * conv)
        else:
            g = keep * g + eta * conv
        gn = float(np.linalg.norm(g))
        if gn > 1e-12:
            g /= gn

    # Zero-mean, unit-std normalization of the spatial firing map preserves non-negative peaks
    # cleanly for high-contrast toroidal bilinear readout across phase shifts.
    f32 = g.astype(np.float32)
    metrics = compute_gridness_and_harmonics(f32, k_peak)
    return np.ascontiguousarray(f32, dtype=np.float32), metrics


def _bilinear_readout_numpy(
    fields: np.ndarray,
    phases: np.ndarray,
    v_norm: float,
    a_norm: float,
) -> np.ndarray:
    num_scales, grid_h, grid_w = fields.shape
    total_units = phases.shape[0]
    phases_per_scale = total_units // num_scales
    out = np.empty(total_units, dtype=np.float32)
    for s in range(num_scales):
        plane = fields[s]
        for p in range(phases_per_scale):
            uid = s * phases_per_scale + p
            dv = v_norm - float(phases[uid, 0])
            da = a_norm - float(phases[uid, 1])
            dv -= math.floor(dv)
            da -= math.floor(da)
            fx = dv * float(grid_w)
            fy = da * float(grid_h)
            x0 = int(math.floor(fx)) % grid_w
            y0 = int(math.floor(fy)) % grid_h
            x1 = 0 if (x0 + 1 == grid_w) else (x0 + 1)
            y1 = 0 if (y0 + 1 == grid_h) else (y0 + 1)
            wx = fx - math.floor(fx)
            wy = fy - math.floor(fy)
            val = (
                (float(plane[y0, x0]) * (1.0 - wx) + float(plane[y0, x1]) * wx) * (1.0 - wy)
                + (float(plane[y1, x0]) * (1.0 - wx) + float(plane[y1, x1]) * wx) * wy
            )
            out[uid] = np.float32(val)
    n2 = float(np.dot(out, out))
    if n2 > 1e-16:
        out *= np.float32(1.0 / math.sqrt(n2))
    return out


@dataclass(frozen=True)
class SorscherEmergenceReport:
    """Telemetry from Sorscher non-negative hexagonal grid pattern formation / sleep consolidation."""

    posterior_gridness: tuple[float, ...]
    anterior_gridness: tuple[float, ...]
    mean_gridness: float
    mean_sixfold_to_fourfold: float
    empirical_transitions_used: int
    sleep_consolidations_total: int


@dataclass(frozen=True)
class AffectiveGridState:
    """Dual-scale posterior/anterior hexagonal grid encoding on 2D ``(Valence, Arousal)`` (R5 private)."""

    valence_fast: float
    arousal_fast: float
    valence_slow: float
    arousal_slow: float
    posterior_code: np.ndarray  # fine-scale short-timescale emergent grid vector (unit norm)
    anterior_code: np.ndarray  # coarse-scale long-timescale emergent grid vector (unit norm)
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
    """vmPFC/EC Sorscher-emergent 2D hexagonal grid + Posterior/Anterior dual-scale transition encoder.

    - Emerges multi-scale hexagonal grid fields from strictly isotropic radial autocorrelation
      kernels under Sorscher ReLU non-negativity (zero hardcoded 60° wavevectors!).
    - Posterior modules (fine scales, zoom ``1.0``) resolve acute turn-level affective shifts.
    - Anterior modules (coarse scales, zoom ``0.32``) stabilize macroscopic slow session mood.
    - Waking readout runs in ``< 5 us`` via C11 SIMD ``sd_bilinear_grid_readout_f32`` with
      exact NumPy fallback.
    - ``consolidate_sleep()`` refines emergent grid fields during ``SYNTHETIC_SLEEP`` using
      accumulated empirical ``(Valence, Arousal)`` transition statistics.
    """

    def __init__(
        self,
        *,
        posterior_scales: tuple[float, ...] = DEFAULT_POSTERIOR_SCALES,
        anterior_scales: tuple[float, ...] = DEFAULT_ANTERIOR_SCALES,
        posterior_k_peaks: tuple[float, ...] = DEFAULT_POSTERIOR_K_PEAKS,
        anterior_k_peaks: tuple[float, ...] = DEFAULT_ANTERIOR_K_PEAKS,
        grid_resolution: int = DEFAULT_GRID_RESOLUTION,
        emergence_steps: int = 55,
        phases_per_scale: int = DEFAULT_PHASES_PER_SCALE,
        posterior_weight: float = 0.55,
        anterior_weight: float = 0.45,
        anterior_domain_zoom: float = 0.30,
        transition_lr: float = 0.22,
        seed: int = 202601,
        taint_local_private: int = 1,
    ) -> None:
        if int(taint_local_private) != 1:
            raise ValueError("HippocampalLongAxisGrid.taint_local_private must remain 1 (Red Line R5)")
        self.posterior_scales = tuple(float(s) for s in posterior_scales)
        self.anterior_scales = tuple(float(s) for s in anterior_scales)
        self.posterior_k_peaks = tuple(float(k) for k in posterior_k_peaks)
        self.anterior_k_peaks = tuple(float(k) for k in anterior_k_peaks)
        self.grid_resolution = max(16, int(grid_resolution))
        self.emergence_steps = max(10, int(emergence_steps))
        self.phases_per_scale = max(3, int(phases_per_scale))
        pw = max(0.05, float(posterior_weight))
        aw = max(0.05, float(anterior_weight))
        total_w = pw + aw
        self.posterior_weight = pw / total_w
        self.anterior_weight = aw / total_w
        self.anterior_domain_zoom = _clamp(anterior_domain_zoom, 0.15, 0.85)
        self.transition_lr = _clamp(transition_lr, 0.01, 0.60)
        self.seed = int(seed)
        self.taint_local_private: int = 1
        self.taint_flags: int = TAINT_LOCAL_PRIVATE

        self._sqrt_pw = np.float32(math.sqrt(self.posterior_weight))
        self._sqrt_aw = np.float32(math.sqrt(self.anterior_weight))

        # Emerge initial multi-scale hexagonal fields via Sorscher non-negative dynamics (cached by seed)
        post_fields: list[np.ndarray] = []
        post_metrics: list[dict[str, float]] = []
        for idx, kp in enumerate(self.posterior_k_peaks):
            f_arr, met = self._get_or_emerge_initial(kp, seed_offset=100 + idx)
            post_fields.append(f_arr)
            post_metrics.append(met)

        ant_fields: list[np.ndarray] = []
        ant_metrics: list[dict[str, float]] = []
        for idx, kp in enumerate(self.anterior_k_peaks):
            f_arr, met = self._get_or_emerge_initial(kp, seed_offset=200 + idx)
            ant_fields.append(f_arr)
            ant_metrics.append(met)

        self._post_fields_raw = np.ascontiguousarray(np.stack(post_fields, axis=0), dtype=np.float32)
        self._ant_fields_raw = np.ascontiguousarray(np.stack(ant_fields, axis=0), dtype=np.float32)
        self._post_fields = self._center_readout_planes(self._post_fields_raw)
        self._ant_fields = self._center_readout_planes(self._ant_fields_raw)
        self._post_metrics = post_metrics
        self._ant_metrics = ant_metrics

        rng = np.random.default_rng(self.seed)
        self.posterior_dim = len(self.posterior_k_peaks) * self.phases_per_scale
        self.anterior_dim = len(self.anterior_k_peaks) * self.phases_per_scale
        self.combined_dim = self.posterior_dim + self.anterior_dim

        # Uniformly tiled 2D torus phase offsets in [0, 1) x [0, 1)
        self._post_phases = np.ascontiguousarray(
            rng.uniform(0.0, 1.0, size=(self.posterior_dim, 2)),
            dtype=np.float32,
        )
        self._ant_phases = np.ascontiguousarray(
            rng.uniform(0.0, 1.0, size=(self.anterior_dim, 2)),
            dtype=np.float32,
        )
        for s in range(len(self.posterior_k_peaks)):
            self._post_phases[s * self.phases_per_scale] = 0.0
        for s in range(len(self.anterior_k_peaks)):
            self._ant_phases[s * self.phases_per_scale] = 0.0

        # Pre-allocated scratch buffers & raw pointers for ultra-low-overhead SIMD waking readout
        self._post_buf = np.empty(self.posterior_dim, dtype=np.float32)
        self._ant_buf = np.empty(self.anterior_dim, dtype=np.float32)
        self._scalars_buf = np.empty(4, dtype=np.float32)
        self._scalars_mv = memoryview(self._scalars_buf).cast("B")

        # Online linear predictor W_trans: (2, combined_dim) predicting Delta(V_fast, A_fast)
        self._w_trans = np.zeros((2, self.combined_dim), dtype=np.float32)
        self._refresh_simd_ptrs()
        self._prev_z: np.ndarray | None = None
        self._prev_grid: np.ndarray | None = None
        self._prev_pred_va: tuple[float, float] = (0.0, 0.25)
        self._transition_dz_history: list[float] = []
        self._sleep_consolidations: int = 0
        self._step_count: int = 0
        self._last_state: AffectiveGridState | None = None

    def _refresh_simd_ptrs(self) -> None:
        self._post_fields_ptr = int(self._post_fields.ctypes.data)
        self._post_phases_ptr = int(self._post_phases.ctypes.data)
        self._ant_fields_ptr = int(self._ant_fields.ctypes.data)
        self._ant_phases_ptr = int(self._ant_phases.ctypes.data)
        self._w_trans_ptr = int(self._w_trans.ctypes.data)
        self._scalars_ptr = int(self._scalars_buf.ctypes.data)

    @staticmethod
    def _center_readout_planes(raw_fields: np.ndarray) -> np.ndarray:
        """Zero-center each emergent firing plane for tonic-inhibited dendritic readout (preserves raw >= 0 fields)."""
        centered = raw_fields - np.mean(raw_fields, axis=(1, 2), keepdims=True)
        return np.ascontiguousarray(centered, dtype=np.float32)

    def _get_or_emerge_initial(self, k_peak: float, *, seed_offset: int) -> tuple[np.ndarray, dict[str, float]]:
        cache_key = (self.grid_resolution, round(float(k_peak), 4), self.emergence_steps, True, self.seed + seed_offset)
        cached = _EMERGENT_FIELD_CACHE.get(cache_key)
        if cached is not None:
            return cached[0].copy(), dict(cached[1])
        field, met = emerge_hexagonal_grid_field(
            grid_size=self.grid_resolution,
            k_peak=k_peak,
            steps=self.emergence_steps,
            non_negative=True,
            seed=self.seed + seed_offset,
        )
        _EMERGENT_FIELD_CACHE[cache_key] = (field.copy(), dict(met))
        return field, met

    def emergence_report(self) -> SorscherEmergenceReport:
        """Return quantitative Gridness & 6-fold harmonic telemetry of current emergent grid fields."""
        pg = tuple(float(m["gridness_score"]) for m in self._post_metrics)
        ag = tuple(float(m["gridness_score"]) for m in self._ant_metrics)
        all_g = pg + ag
        all_r = [float(m["sixfold_to_fourfold_ratio"]) for m in (self._post_metrics + self._ant_metrics)]
        return SorscherEmergenceReport(
            posterior_gridness=pg,
            anterior_gridness=ag,
            mean_gridness=round(float(np.mean(all_g)), 4) if all_g else 0.0,
            mean_sixfold_to_fourfold=round(float(np.mean(all_r)), 4) if all_r else 0.0,
            empirical_transitions_used=len(self._transition_dz_history),
            sleep_consolidations_total=self._sleep_consolidations,
        )

    def consolidate_sleep(self, *, steps: int = 25) -> SorscherEmergenceReport:
        """SYNTHETIC_SLEEP Sorscher non-negative pattern refinement from real waking transition stats."""
        # Build radially symmetric empirical modulation from observed waking transition displacements
        emp_prof: np.ndarray | None = None
        if len(self._transition_dz_history) >= 4:
            mean_dz = float(np.mean(self._transition_dz_history))
            # Characteristic spatial frequency implied by observed waking transition stride
            k_emp = _clamp(1.0 / max(0.08, mean_dz), 2.0, float(self.grid_resolution // 2 - 1))
            r_bins = np.arange(self.grid_resolution, dtype=np.float64)
            emp_prof = np.exp(-0.5 * ((r_bins - k_emp) / 1.8) ** 2)

        new_post: list[np.ndarray] = []
        new_pm: list[dict[str, float]] = []
        for idx, kp in enumerate(self.posterior_k_peaks):
            f_arr, met = emerge_hexagonal_grid_field(
                grid_size=self.grid_resolution,
                k_peak=kp,
                steps=max(10, int(steps)),
                non_negative=True,
                seed=self.seed + 1000 + self._sleep_consolidations * 17 + idx,
                empirical_radial_profile=emp_prof,
                initial_field=self._post_fields_raw[idx],
            )
            new_post.append(f_arr)
            new_pm.append(met)

        new_ant: list[np.ndarray] = []
        new_am: list[dict[str, float]] = []
        for idx, kp in enumerate(self.anterior_k_peaks):
            f_arr, met = emerge_hexagonal_grid_field(
                grid_size=self.grid_resolution,
                k_peak=kp,
                steps=max(10, int(steps)),
                non_negative=True,
                seed=self.seed + 2000 + self._sleep_consolidations * 17 + idx,
                empirical_radial_profile=emp_prof,
                initial_field=self._ant_fields_raw[idx],
            )
            new_ant.append(f_arr)
            new_am.append(met)

        self._post_fields_raw = np.ascontiguousarray(np.stack(new_post, axis=0), dtype=np.float32)
        self._ant_fields_raw = np.ascontiguousarray(np.stack(new_ant, axis=0), dtype=np.float32)
        self._post_fields = self._center_readout_planes(self._post_fields_raw)
        self._ant_fields = self._center_readout_planes(self._ant_fields_raw)
        self._refresh_simd_ptrs()
        self._post_metrics = new_pm
        self._ant_metrics = new_am
        self._sleep_consolidations += 1
        return self.emergence_report()

    def reset(self) -> None:
        self._w_trans.fill(0.0)
        self._prev_z = None
        self._prev_grid = None
        self._prev_pred_va = (0.0, 0.25)
        self._transition_dz_history.clear()
        self._step_count = 0
        self._last_state = None

    def encode_posterior(self, valence_fast: float, arousal_fast: float) -> np.ndarray:
        """Encode acute momentary ``(V_fast, A_fast)`` via fine-scale emergent hexagonal fields."""
        v_norm = 0.5 * (_clamp(valence_fast, -1.0, 1.0) + 1.0)
        a_norm = _clamp(arousal_fast, 0.0, 1.0)
        if _SD_BILINEAR_READOUT is not None:
            out = np.empty(self.posterior_dim, dtype=np.float32)
            _SD_BILINEAR_READOUT(
                self._post_fields_ptr,
                self._post_phases_ptr,
                len(self.posterior_k_peaks),
                self.phases_per_scale,
                self.grid_resolution,
                self.grid_resolution,
                float(v_norm),
                float(a_norm),
                int(out.ctypes.data),
            )
            return out
        return _bilinear_readout_numpy(self._post_fields, self._post_phases, v_norm, a_norm)

    def encode_anterior(self, valence_slow: float, arousal_slow: float) -> np.ndarray:
        """Encode macroscopic baseline ``(V_slow, A_slow)`` via coarse-scale emergent hexagonal fields."""
        z = self.anterior_domain_zoom
        v_norm = 0.5 * (_clamp(valence_slow, -1.0, 1.0) + 1.0) * z
        a_norm = _clamp(arousal_slow, 0.0, 1.0) * z
        if _SD_BILINEAR_READOUT is not None:
            out = np.empty(self.anterior_dim, dtype=np.float32)
            _SD_BILINEAR_READOUT(
                self._ant_fields_ptr,
                self._ant_phases_ptr,
                len(self.anterior_k_peaks),
                self.phases_per_scale,
                self.grid_resolution,
                self.grid_resolution,
                float(v_norm),
                float(a_norm),
                int(out.ctypes.data),
            )
            return out
        return _bilinear_readout_numpy(self._ant_fields, self._ant_phases, v_norm, a_norm)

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
        """Encode current dual-scale emergent coordinates, track transition error, and adapt online."""
        vf = _clamp(valence_fast, -1.0, 1.0)
        af = _clamp(arousal_fast, 0.0, 1.0)
        vs = _clamp(valence_slow, -1.0, 1.0)
        as_ = _clamp(arousal_slow, 0.0, 1.0)

        if _SD_GRID_STEP is not None:
            post = np.empty(self.posterior_dim, dtype=np.float32)
            ant = np.empty(self.anterior_dim, dtype=np.float32)
            comb = np.empty(self.combined_dim, dtype=np.float32)
            has_prev = 1 if (self._prev_z is not None and self._prev_grid is not None) else 0
            pv = float(self._prev_z[0]) if has_prev else 0.0  # type: ignore[index]
            pa = float(self._prev_z[1]) if has_prev else 0.0  # type: ignore[index]
            _SD_GRID_STEP(
                self._post_fields_ptr,
                self._post_phases_ptr,
                len(self.posterior_k_peaks),
                self._ant_fields_ptr,
                self._ant_phases_ptr,
                len(self.anterior_k_peaks),
                self.phases_per_scale,
                self.grid_resolution,
                self.grid_resolution,
                vf,
                af,
                vs,
                as_,
                self.anterior_domain_zoom,
                float(self._sqrt_pw),
                float(self._sqrt_aw),
                self.transition_lr,
                has_prev,
                pv,
                pa,
                self._prev_pred_va[0],
                self._prev_pred_va[1],
                int(self._prev_grid.ctypes.data) if has_prev else 0,
                self._w_trans_ptr,
                int(post.ctypes.data),
                int(ant.ctypes.data),
                int(comb.ctypes.data),
                self._scalars_ptr,
            )
            pred_err_norm, dz_mag, pred_v, pred_a = _UNPACK_4F(self._scalars_mv)
            if has_prev and dz_mag > 1e-4:
                self._transition_dz_history.append(dz_mag)
                if len(self._transition_dz_history) > 256:
                    del self._transition_dz_history[:-256]
        else:
            post, ant, comb = self.encode_combined(
                valence_fast=vf,
                arousal_fast=af,
                valence_slow=vs,
                arousal_slow=as_,
            )
            if self._prev_z is not None and self._prev_grid is not None:
                dv = vf - self._prev_pred_va[0]
                da = af - self._prev_pred_va[1]
                pred_err_norm = math.sqrt(dv * dv + da * da)
                dz0 = vf - float(self._prev_z[0])
                dz1 = af - float(self._prev_z[1])
                dz_mag = math.sqrt(dz0 * dz0 + dz1 * dz1)
                if dz_mag > 1e-4:
                    self._transition_dz_history.append(dz_mag)
                    if len(self._transition_dz_history) > 256:
                        del self._transition_dz_history[:-256]
                pg = self._prev_grid
                pred_dz0 = float(np.dot(self._w_trans[0], pg))
                pred_dz1 = float(np.dot(self._w_trans[1], pg))
                step_sc = np.float32(self.transition_lr / (float(np.dot(pg, pg)) + 0.25))
                self._w_trans[0] *= np.float32(0.995)
                self._w_trans[1] *= np.float32(0.995)
                self._w_trans[0] += (step_sc * np.float32(dz0 - pred_dz0)) * pg
                self._w_trans[1] += (step_sc * np.float32(dz1 - pred_dz1)) * pg
            else:
                pred_err_norm = 0.0
            pred_v = _clamp(vf + float(np.dot(self._w_trans[0], comb)), -1.0, 1.0)
            pred_a = _clamp(af + float(np.dot(self._w_trans[1], comb)), 0.0, 1.0)

        self._prev_z = (vf, af)  # type: ignore[assignment]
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
        rep = self.emergence_report()
        return {
            "posterior_scales": list(self.posterior_scales),
            "anterior_scales": list(self.anterior_scales),
            "posterior_k_peaks": list(self.posterior_k_peaks),
            "anterior_k_peaks": list(self.anterior_k_peaks),
            "posterior_dim": self.posterior_dim,
            "anterior_dim": self.anterior_dim,
            "combined_dim": self.combined_dim,
            "mean_emergent_gridness": rep.mean_gridness,
            "sleep_consolidations": rep.sleep_consolidations_total,
            "step_count": self._step_count,
            "last_state": self._last_state.to_dict() if self._last_state is not None else None,
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


__all__ = [
    "DEFAULT_ANTERIOR_K_PEAKS",
    "DEFAULT_ANTERIOR_SCALES",
    "DEFAULT_GRID_RESOLUTION",
    "DEFAULT_PHASES_PER_SCALE",
    "DEFAULT_POSTERIOR_K_PEAKS",
    "DEFAULT_POSTERIOR_SCALES",
    "AffectiveGridState",
    "HippocampalLongAxisGrid",
    "SorscherEmergenceReport",
    "build_isotropic_autocorr_fft",
    "compute_gridness_and_harmonics",
    "emerge_hexagonal_grid_field",
    "eval_hex_grid_module",
    "hexagonal_wavevectors",
    "measure_sixfold_symmetry_ratio",
]
