"""Larimar One-Shot External Memory Model Adapter (PR-11; arXiv:2403.11901).

Exposes SecDogie's Gated Delta Rule-2 fast-weight memory matrix :math:`\\mathbf{S}_t \\equiv \\mathbf{M}`
directly as a training-free, one-shot episodic memory plug-in for external Transformer / LLM decoders:

.. math::

    \\mathbf{M}_t = \\mathbf{D}_t \\mathbf{M}_{t-1}
        + \\alpha_i \\big(\\mathbf{w}_i \\odot (\\mathbf{Z}_i - \\mathbf{M}_{t-1}\\mathbf{W}_i)\\big)
          \\big(\\mathbf{b}_i \\odot \\mathbf{W}_i / \\|\\mathbf{W}_i\\|_2^2\\big)^\\top

- ``alpha = +1``: exact one-shot knowledge **WRITE / UPDATE** (immediately retrievable with zero gradient steps).
- ``alpha = -1``: exact one-shot selective **FORGET / UNLEARN** (zeroes readout at ``W_i`` while preserving orthogonal memories).
- ``Z_readout = M W``: single-shot decoder memory readout injected into Transformer decoder hidden states
  ``h_dec' = h_dec + gate * proj(Z_readout)``.

Red Lines R1–R6:
- Pure Python/NumPy + local C11 SIMD (zero PyTorch/HF/external pretrained weights, R1).
- Zero regex / zero pixels (R2, R3).
- Private memory snapshots enforce ``taint_local_private = 1`` (R5).
- Strict fail-closed ``EpistemicOrigin.LOCAL_VERIFIED`` write & forget barrier (R6).
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .gauss_gate_core import _c_ptr, get_native_simd_lib
from .provenance import (
    TAINT_LOCAL_PRIVATE,
    EpistemicOrigin,
    EpistemicWriteBarrier,
    VerifierAttestation,
    enforce_epistemic_write_barrier,
    require_local_verified_origin,
)
from .temt_memory import (
    StructuralReferenceFrame,
    TEMTHippocampalMemory,
    _clamp,
    _fast_norm,
    _fit_unit_f32,
    gdn2_readout,
    gdn2_step,
)

_SIMD_LIB = get_native_simd_lib()
_SD_GEOSTEER_ROTATE = (
    _SIMD_LIB.sd_geosteer_rotate_f32
    if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_geosteer_rotate_f32"))
    else None
)


def geosteer_rotate(
    h_vec: np.ndarray,
    target_dir: np.ndarray,
    angle_rad: float,
    *,
    use_simd: bool = True,
) -> tuple[np.ndarray, bool]:
    """Norm-preserving hyperspherical geodesic rotation (GeoSteer, arXiv:2609.10658v1).

    Rotates hidden state ``h_vec`` along the great circle toward orthogonalized ``target_dir``
    by ``angle_rad``, preserving ``||h'||_2 == ||h||_2`` and RMSNorm variance strictly invariant
    (unlike naive additive ``h + alpha * v``, which breaks RMSNorm and causes rank collapse).

    Strictly fail-closed on non-finite inputs: returns ``(h_vec.copy(), False)``.
    """
    h_c = (
        h_vec
        if (isinstance(h_vec, np.ndarray) and h_vec.dtype == np.float32 and h_vec.ndim == 1 and h_vec.flags["C_CONTIGUOUS"])
        else np.ascontiguousarray(np.asarray(h_vec, dtype=np.float32).ravel())
    )
    v_c = (
        target_dir
        if (isinstance(target_dir, np.ndarray) and target_dir.dtype == np.float32 and target_dir.ndim == 1 and target_dir.flags["C_CONTIGUOUS"])
        else np.ascontiguousarray(np.asarray(target_dir, dtype=np.float32).ravel())
    )
    dim = int(h_c.size)
    if dim <= 0 or v_c.size != dim:
        return h_c.copy(), False

    if use_simd and _SD_GEOSTEER_ROTATE is not None:
        out_h = np.empty(dim, dtype=np.float32)
        rc = int(_SD_GEOSTEER_ROTATE(_c_ptr(h_c), _c_ptr(v_c), float(angle_rad), dim, _c_ptr(out_h)))
        if rc != 0:
            return h_c.copy(), False
        return out_h, True

    # Exact pure-NumPy reference path (float32 parity with sd_geosteer_rotate_f32)
    if not math.isfinite(float(angle_rad)):
        return h_c.copy(), False
    h_norm2 = float(np.dot(h_c, h_c))
    hv_dot = float(np.dot(h_c, v_c))
    v_norm2 = float(np.dot(v_c, v_c))
    if not (math.isfinite(h_norm2) and math.isfinite(hv_dot) and math.isfinite(v_norm2)):
        return h_c.copy(), False
    if h_norm2 <= 1e-16 or v_norm2 <= 1e-16 or abs(float(angle_rad)) <= 1e-8:
        return h_c.copy(), True

    proj_coef = hv_dot / h_norm2
    v_perp = (v_c - np.float32(proj_coef) * h_c).astype(np.float32)
    vp_norm2 = float(np.dot(v_perp, v_perp))
    if not math.isfinite(vp_norm2) or vp_norm2 <= 1e-16:
        return h_c.copy(), True

    h_norm = math.sqrt(h_norm2)
    c = math.cos(float(angle_rad))
    b = math.sin(float(angle_rad)) * (h_norm / math.sqrt(vp_norm2))
    a = c - b * proj_coef
    out = (np.float32(a) * h_c + np.float32(b) * v_c).astype(np.float32)
    return out, True


class BenignAnchorRidgeAligner:
    """Cross-model Ridge Regression affine aligner fit strictly on benign anchors (arXiv:2606.05290v1).

    Maps SecDogie's continuous control / episodic vectors from ``src_dim`` into any heterogeneous
    frozen LLM's hidden dimension ``tgt_dim`` via closed-form L2-regularized least squares:
    ``W = (X^T X + lambda I)^{-1} X^T Y`` (with optional centered affine intercept).
    Enforces R5 ``taint_local_private = 1`` and R6 ``LOCAL_VERIFIED`` fitting.
    """

    def __init__(
        self,
        *,
        src_dim: int,
        tgt_dim: int,
        ridge_lambda: float = 1e-2,
        include_bias: bool = True,
        taint_local_private: int = 1,
    ) -> None:
        if int(taint_local_private) != 1:
            raise ValueError("BenignAnchorRidgeAligner.taint_local_private must remain 1 (Red Line R5)")
        self.src_dim = max(2, int(src_dim))
        self.tgt_dim = max(2, int(tgt_dim))
        self.ridge_lambda = max(1e-6, float(ridge_lambda))
        self.include_bias = bool(include_bias)
        self.taint_local_private: int = 1
        self.taint_flags: int = TAINT_LOCAL_PRIVATE
        self._w_align: np.ndarray | None = None  # (src_dim, tgt_dim) float32
        self._b_align: np.ndarray = np.zeros(self.tgt_dim, dtype=np.float32)
        self.fitted: bool = False
        self.fit_anchor_count: int = 0
        self.fit_mean_cosine: float = 0.0

    def fit(
        self,
        src_anchors: np.ndarray,
        tgt_anchors: np.ndarray,
        *,
        ridge_lambda: float | None = None,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
    ) -> float:
        """Fit closed-form Ridge alignment from verified benign paired anchor activations."""
        resolved = EpistemicOrigin(int(origin))
        require_local_verified_origin(resolved, context="BenignAnchorRidgeAligner.fit")

        x = np.asarray(src_anchors, dtype=np.float64)
        y = np.asarray(tgt_anchors, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
            raise ValueError(f"Anchor batch shape mismatch: src={x.shape}, tgt={y.shape}")
        if x.shape[1] != self.src_dim or y.shape[1] != self.tgt_dim:
            raise ValueError(
                f"Expected dims ({self.src_dim} -> {self.tgt_dim}), got ({x.shape[1]} -> {y.shape[1]})"
            )
        if x.shape[0] < 2 or not (bool(np.all(np.isfinite(x))) and bool(np.all(np.isfinite(y)))):
            raise ValueError("Benign anchors must contain >= 2 finite paired rows")

        lam = self.ridge_lambda if ridge_lambda is None else max(1e-6, float(ridge_lambda))
        if self.include_bias:
            x_mean = np.mean(x, axis=0)
            y_mean = np.mean(y, axis=0)
            xc = x - x_mean
            yc = y - y_mean
        else:
            x_mean = np.zeros(self.src_dim, dtype=np.float64)
            y_mean = np.zeros(self.tgt_dim, dtype=np.float64)
            xc = x
            yc = y

        gram = xc.T @ xc + lam * np.eye(self.src_dim, dtype=np.float64)
        rhs = xc.T @ yc
        w_f64 = np.linalg.solve(gram, rhs)
        b_f64 = (y_mean - x_mean @ w_f64) if self.include_bias else np.zeros(self.tgt_dim, dtype=np.float64)

        self._w_align = np.ascontiguousarray(w_f64.astype(np.float32))
        self._b_align = np.ascontiguousarray(b_f64.astype(np.float32))
        self.fitted = True
        self.fit_anchor_count = int(x.shape[0])

        preds = (x @ w_f64) + b_f64
        cos_vals: list[float] = []
        for idx in range(x.shape[0]):
            pn = float(np.linalg.norm(preds[idx]))
            yn = float(np.linalg.norm(y[idx]))
            if pn > 1e-8 and yn > 1e-8:
                cos_vals.append(float(np.dot(preds[idx], y[idx]) / (pn * yn)))
        self.fit_mean_cosine = float(np.mean(cos_vals)) if cos_vals else 0.0
        return self.fit_mean_cosine

    def align_vector(self, v_src: np.ndarray, *, apply_bias: bool = False) -> np.ndarray:
        """Align a direction/state vector from ``src_dim`` into ``tgt_dim``."""
        if not self.fitted or self._w_align is None:
            raise RuntimeError("BenignAnchorRidgeAligner must be fitted before align_vector()")
        v = np.asarray(v_src, dtype=np.float32).ravel()
        if v.size != self.src_dim:
            raise ValueError(f"Expected src_dim={self.src_dim}, got {v.size}")
        out = (v @ self._w_align).astype(np.float32)
        if apply_bias and self.include_bias:
            out = (out + self._b_align).astype(np.float32)
        return np.ascontiguousarray(out, dtype=np.float32)

    def align_batch(self, mat_src: np.ndarray, *, apply_bias: bool = True) -> np.ndarray:
        if not self.fitted or self._w_align is None:
            raise RuntimeError("BenignAnchorRidgeAligner must be fitted before align_batch()")
        m = np.asarray(mat_src, dtype=np.float32)
        if m.ndim != 2 or m.shape[1] != self.src_dim:
            raise ValueError(f"Expected shape (N, {self.src_dim}), got {m.shape}")
        out = (m @ self._w_align).astype(np.float32)
        if apply_bias and self.include_bias:
            out = (out + self._b_align[None, :]).astype(np.float32)
        return np.ascontiguousarray(out, dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_dim": self.src_dim,
            "tgt_dim": self.tgt_dim,
            "ridge_lambda": self.ridge_lambda,
            "fitted": self.fitted,
            "fit_anchor_count": self.fit_anchor_count,
            "fit_mean_cosine": round(self.fit_mean_cosine, 6),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


class OrthogonalPolicyBasis:
    """Order-independent, idempotent orthogonal multi-attribute control basis (arXiv:2610.37517v2).

    Extends ``k`` linearly independent continuous policy vectors into an orthonormal subspace
    ``Q`` (``Q @ Q.T == I_k``) so setting attribute polarities ``p_i in [-1, 1]`` composes
    without cross-attribute interference or application-order dependence.
    """

    def __init__(self, attribute_vectors: Mapping[str, np.ndarray]) -> None:
        if not attribute_vectors:
            raise ValueError("attribute_vectors must contain at least one attribute")
        # Deterministic canonical order by attribute name guarantees identical basis regardless of dict order
        names = tuple(sorted(str(k) for k in attribute_vectors))
        raw_rows: list[np.ndarray] = []
        dim: int | None = None
        for name in names:
            v = np.asarray(attribute_vectors[name], dtype=np.float64).ravel()
            if dim is None:
                dim = int(v.size)
            elif int(v.size) != dim:
                raise ValueError(f"Attribute {name!r} has dim {v.size}, expected {dim}")
            if dim == 0 or not bool(np.all(np.isfinite(v))) or float(np.linalg.norm(v)) <= 1e-8:
                raise ValueError(f"Attribute {name!r} must be a finite non-zero vector")
            raw_rows.append(v / float(np.linalg.norm(v)))

        assert dim is not None
        if len(raw_rows) > dim:
            raise ValueError(f"Cannot orthogonalize {len(raw_rows)} attributes in dim={dim}")
        # Polar / symmetric Lowdin orthogonalization (U (U^T U)^{-1/2}): completely permutation-invariant!
        u_mat = np.stack(raw_rows, axis=0)  # (k, dim)
        gram = u_mat @ u_mat.T  # (k, k)
        eigvals, eigvecs = np.linalg.eigh(gram)
        if float(np.min(eigvals)) <= 1e-8:
            raise ValueError("Attribute policy vectors are linearly dependent (rank-deficient)")
        inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        q_mat = (inv_sqrt @ u_mat).astype(np.float32)  # (k, dim), orthonormal & order-invariant!

        self.dim: int = dim
        self.attribute_names: tuple[str, ...] = names
        self._name_to_idx: dict[str, int] = {n: idx for idx, n in enumerate(names)}
        self._q_mat: np.ndarray = np.ascontiguousarray(q_mat, dtype=np.float32)

    @property
    def basis_matrix(self) -> np.ndarray:
        return self._q_mat.copy()

    def compose_control_direction(self, polarities: Mapping[str, float]) -> np.ndarray:
        """Compose an order-independent unit policy steering direction from ``polarities``."""
        if not polarities:
            return np.zeros(self.dim, dtype=np.float32)
        coeffs = np.zeros(len(self.attribute_names), dtype=np.float32)
        for name, val in polarities.items():
            idx = self._name_to_idx.get(str(name))
            if idx is not None and math.isfinite(float(val)):
                coeffs[idx] = np.float32(_clamp(float(val), -1.0, 1.0))
        vec = (coeffs @ self._q_mat).astype(np.float32)
        n = _fast_norm(vec)
        return (vec * np.float32(1.0 / n)).astype(np.float32) if n > 1e-8 else np.zeros(self.dim, dtype=np.float32)

    def project_attributes(self, h_vec: np.ndarray) -> dict[str, float]:
        """Read current continuous attribute coordinates ``Q @ normalize(h)``."""
        u = _fit_unit_f32(h_vec, self.dim)
        coords = (self._q_mat @ u).astype(np.float32)
        return {name: round(float(coords[idx]), 6) for idx, name in enumerate(self.attribute_names)}

    def apply_idempotent_polarities(
        self,
        h_vec: np.ndarray,
        polarities: Mapping[str, float],
        *,
        strength: float = 0.35,
    ) -> np.ndarray:
        """Idempotently set subspace coordinates along ``Q`` while strictly preserving ``||h||_2``."""
        h_c = np.ascontiguousarray(np.asarray(h_vec, dtype=np.float32).ravel())
        if h_c.size != self.dim or not bool(np.all(np.isfinite(h_c))):
            return h_c.copy()
        h_norm = _fast_norm(h_c)
        if h_norm <= 1e-8 or not polarities:
            return h_c.copy()
        # Decompose h = h_sub + h_perp; set targeted coordinates in Q directly (idempotent!)
        h_u = (h_c * np.float32(1.0 / h_norm)).astype(np.float32)
        cur_coords = (self._q_mat @ h_u).astype(np.float32)
        h_perp = (h_u - (cur_coords @ self._q_mat)).astype(np.float32)
        tgt_coords = cur_coords.copy()
        eff_s = _clamp(strength, 0.0, 0.85)
        active_indices: list[int] = []
        for name, val in polarities.items():
            idx = self._name_to_idx.get(str(name))
            if idx is not None and math.isfinite(float(val)):
                tgt_coords[idx] = np.float32(_clamp(float(val), -1.0, 1.0) * eff_s)
                active_indices.append(idx)
        if not active_indices:
            return h_c.copy()
        sub_norm2 = float(np.dot(tgt_coords, tgt_coords))
        if sub_norm2 >= 0.96:
            scale = math.sqrt(0.96 / sub_norm2)
            tgt_coords *= np.float32(scale)
            sub_norm2 = 0.96
        perp_norm = _fast_norm(h_perp)
        rem_norm = math.sqrt(max(0.0, 1.0 - sub_norm2))
        if perp_norm > 1e-8:
            h_perp_scaled = (h_perp * np.float32(rem_norm / perp_norm)).astype(np.float32)
        else:
            h_perp_scaled = np.zeros(self.dim, dtype=np.float32)
        h_new_u = ((tgt_coords @ self._q_mat) + h_perp_scaled).astype(np.float32)
        nn = _fast_norm(h_new_u)
        if nn <= 1e-8:
            return h_c.copy()
        return np.ascontiguousarray(h_new_u * np.float32(h_norm / nn), dtype=np.float32)


class DirecterPlausibilityGate:
    """Per-token factual plausibility lock (Directer, arXiv:2603.06745v1).

    Computes token factual certainty ``p_tok in [0, 1]`` from raw logits (softmax top-1 mass)
    or an explicit certainty scalar. When ``p_tok >= beta`` (high-confidence factual token),
    hard-skips policy rewriting (``effective_angle = 0.0``) so factual accuracy is never harmed.
    """

    def __init__(self, plausibility_beta: float = 0.85, max_angle_rad: float = 0.45) -> None:
        self.plausibility_beta = _clamp(plausibility_beta, 0.20, 0.999)
        self.max_angle_rad = _clamp(max_angle_rad, 0.05, 1.20)

    @staticmethod
    def plausibility_from_logits(token_logits: np.ndarray) -> float:
        arr = np.asarray(token_logits, dtype=np.float64).ravel()
        if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
            return 1.0  # fail-closed: lock token on corrupted logits
        shifted = arr - float(np.max(arr))
        exps = np.exp(np.clip(shifted, -60.0, 0.0))
        top1_prob = float(np.max(exps) / max(1e-12, float(np.sum(exps))))
        return _clamp(top1_prob, 0.0, 1.0)

    def compute_angle(
        self,
        *,
        base_strength: float = 1.0,
        token_logits: np.ndarray | None = None,
        token_plausibility: float | None = None,
        beta_override: float | None = None,
        max_angle_override: float | None = None,
    ) -> tuple[float, float, bool]:
        """Return ``(effective_angle_rad, plausibility_score, skipped_factual_lock)``."""
        beta = self.plausibility_beta if beta_override is None else _clamp(beta_override, 0.20, 0.999)
        max_ang = self.max_angle_rad if max_angle_override is None else _clamp(max_angle_override, 0.01, 1.20)
        if token_plausibility is not None:
            p_tok = 1.0 if not math.isfinite(float(token_plausibility)) else _clamp(float(token_plausibility), 0.0, 1.0)
        elif token_logits is not None:
            p_tok = self.plausibility_from_logits(token_logits)
        else:
            p_tok = 0.0

        if p_tok >= beta:
            return 0.0, p_tok, True

        ratio = p_tok / max(1e-6, beta)
        damp = max(0.0, 1.0 - ratio * ratio)
        eff_angle = _clamp(max_ang * _clamp(base_strength, 0.0, 1.0) * damp, 0.0, max_ang)
        return eff_angle, p_tok, False


@dataclass(frozen=True)
class PolicyRewriteResult:
    """Output of cross-model GeoSteer + Directer dynamic language policy rewriting."""

    hidden_out: np.ndarray
    model_id: str
    effective_angle_rad: float
    token_plausibility: float
    skipped_factual_lock: bool
    norm_before: float
    norm_after: float
    rms_delta: float
    elapsed_us: float
    taint_local_private: int = 1


@dataclass(frozen=True)
class KVCacheRewriteResult:
    """Output of one-shot post-prefill KV-cache GeoSteer policy modulation (Belitsky & Kopiczko 2025)."""

    k_cache_out: np.ndarray
    v_cache_out: np.ndarray
    tokens_steered: int
    tokens_factual_locked: int
    max_norm_delta: float
    elapsed_us: float


@dataclass(frozen=True)
class LarimarWriteReceipt:
    """Deterministic audit receipt of one Larimar one-shot write (``alpha = +1``)."""

    ok: bool
    alpha_sign: float
    residual_norm_before: float
    residual_norm_after: float
    readout_cosine_after: float
    elapsed_us: float
    origin: EpistemicOrigin
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE

    def __post_init__(self) -> None:
        if int(self.taint_local_private) != 1:
            raise ValueError("LarimarWriteReceipt.taint_local_private must remain 1 (Red Line R5)")


@dataclass(frozen=True)
class LarimarForgetReceipt:
    """Deterministic audit receipt of one Larimar one-shot selective forget (``alpha = -1``)."""

    ok: bool
    alpha_sign: float
    pre_forget_norm: float
    post_forget_norm: float
    erasure_ratio: float
    elapsed_us: float
    origin: EpistemicOrigin
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE

    def __post_init__(self) -> None:
        if int(self.taint_local_private) != 1:
            raise ValueError("LarimarForgetReceipt.taint_local_private must remain 1 (Red Line R5)")


@dataclass(frozen=True)
class LarimarInjectionResult:
    """Output of injecting Larimar ``Z_readout = M W`` into an external Transformer decoder layer."""

    hidden_out: np.ndarray
    z_readout: np.ndarray
    readout_norm: float
    effective_gate: float
    elapsed_us: float


class LarimarMemoryAdapter:
    """Training-free Larimar one-shot Read/Write/Forget adapter directly sharing ``TEMTHippocampalMemory.S_kv``.

    Provides a drop-in external episodic memory interface for frontier Transformer models:
    - Any hidden state / key query ``W`` (either pre-encoded ``(D_k,)`` or ``StructuralReferenceFrame``)
      reads directly from the shared Gated Delta Rule-2 fast-weight matrix ``M = memory.S_kv``.
    - One-shot ``write_one_shot`` (``alpha = +1``) and ``forget_one_shot`` (``alpha = -1``)
      operate directly on ``M`` in ``< 5 us`` via C11 SIMD with strict R6 provenance gating.
    """

    def __init__(
        self,
        memory: TEMTHippocampalMemory,
        *,
        decoder_dim: int | None = None,
        default_gate: float = 0.50,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
        seed: int = 202403,
        taint_local_private: int = 1,
    ) -> None:
        if int(taint_local_private) != 1:
            raise ValueError("LarimarMemoryAdapter.taint_local_private must remain 1 (Red Line R5)")
        self.memory = memory
        self.key_dim = memory.key_dim
        self.value_dim = memory.value_dim
        self.decoder_dim = memory.value_dim if decoder_dim is None else max(4, int(decoder_dim))
        self.default_gate = _clamp(default_gate, 0.0, 1.0)
        self.write_barrier = write_barrier
        self.identity_or_seed = identity_or_seed
        self.taint_local_private: int = 1
        self.taint_flags: int = TAINT_LOCAL_PRIVATE

        # Deterministic orthogonal output adapter P_out: (value_dim, decoder_dim) when dims differ
        if self.decoder_dim == self.value_dim:
            self._p_out: np.ndarray | None = None
        else:
            rng = np.random.default_rng(int(seed))
            hi = max(self.value_dim, self.decoder_dim)
            q_mat, _ = np.linalg.qr(rng.standard_normal((hi, hi)).astype(np.float32))
            self._p_out = np.ascontiguousarray(q_mat[: self.value_dim, : self.decoder_dim], dtype=np.float32)

        self._aligners: dict[str, BenignAnchorRidgeAligner] = {}
        self._policy_bases: dict[str, OrthogonalPolicyBasis] = {}
        self.plausibility_gate = DirecterPlausibilityGate(plausibility_beta=0.85, max_angle_rad=0.45)

        self.writes_total: int = 0
        self.forgets_total: int = 0
        self.readouts_total: int = 0
        self.policy_rewrites_total: int = 0
        self.factual_locks_total: int = 0

    @property
    def memory_matrix(self) -> np.ndarray:
        """Shared Gated Delta Rule-2 / Larimar episodic matrix ``M`` of shape ``(value_dim, key_dim)``."""
        return self.memory.S_kv

    def register_model_alignment(
        self,
        model_id: str,
        src_anchors: np.ndarray,
        tgt_anchors: np.ndarray,
        *,
        ridge_lambda: float = 1e-2,
        include_bias: bool = True,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
    ) -> BenignAnchorRidgeAligner:
        """Fit and register a benign-anchor Ridge aligner for a heterogeneous frozen LLM family."""
        mid = str(model_id or "").strip()
        if not mid:
            raise ValueError("model_id must be non-empty")
        src = np.asarray(src_anchors, dtype=np.float32)
        tgt = np.asarray(tgt_anchors, dtype=np.float32)
        if src.ndim != 2 or tgt.ndim != 2:
            raise ValueError("src_anchors and tgt_anchors must be 2D matrices")
        aligner = BenignAnchorRidgeAligner(
            src_dim=int(src.shape[1]),
            tgt_dim=int(tgt.shape[1]),
            ridge_lambda=ridge_lambda,
            include_bias=include_bias,
            taint_local_private=1,
        )
        aligner.fit(src, tgt, ridge_lambda=ridge_lambda, origin=origin)
        self._aligners[mid] = aligner
        return aligner

    def get_model_alignment(self, model_id: str) -> BenignAnchorRidgeAligner | None:
        return self._aligners.get(str(model_id))

    def register_policy_basis(
        self,
        model_id: str,
        attribute_vectors: Mapping[str, np.ndarray],
        *,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
    ) -> OrthogonalPolicyBasis:
        """Register an order-independent orthogonal multi-attribute control basis for ``model_id``."""
        resolved = EpistemicOrigin(int(origin))
        require_local_verified_origin(resolved, context="LarimarMemoryAdapter.register_policy_basis")
        mid = str(model_id or "default").strip() or "default"
        basis = OrthogonalPolicyBasis(attribute_vectors)
        self._policy_bases[mid] = basis
        return basis

    def get_policy_basis(self, model_id: str = "default") -> OrthogonalPolicyBasis | None:
        return self._policy_bases.get(str(model_id))

    def _project_to_target_dim(self, vec_v: np.ndarray, *, target_dim: int, model_id: str = "default") -> np.ndarray:
        aligner = self._aligners.get(str(model_id))
        if aligner is not None and aligner.fitted and aligner.src_dim == vec_v.size and aligner.tgt_dim == target_dim:
            return aligner.align_vector(vec_v, apply_bias=False)
        if vec_v.size == target_dim:
            return np.ascontiguousarray(vec_v, dtype=np.float32)
        if self._p_out is not None and self._p_out.shape == (vec_v.size, target_dim):
            return np.ascontiguousarray((vec_v @ self._p_out).astype(np.float32))
        raise ValueError(
            f"No alignment or projection registered for model_id={model_id!r}: src_dim={vec_v.size} -> tgt_dim={target_dim}"
        )

    def _resolve_key(self, key_w: StructuralReferenceFrame | np.ndarray, *, is_encoded_key: bool = False) -> np.ndarray:
        if isinstance(key_w, StructuralReferenceFrame):
            return self.memory.encode_key_from_frame(key_w.combined_g, separate=True)
        arr = np.asarray(key_w, dtype=np.float32).ravel()
        if is_encoded_key or arr.size == self.key_dim:
            return _fit_unit_f32(arr, self.key_dim)
        if arr.size == self.memory.frame_dim:
            return self.memory.encode_key_from_frame(arr, separate=True)
        return _fit_unit_f32(arr, self.key_dim)

    def write_one_shot(
        self,
        key_w: StructuralReferenceFrame | np.ndarray,
        value_z: np.ndarray,
        *,
        alpha: float = 1.0,
        alpha_decay: np.ndarray | None = None,
        b_erase: np.ndarray | None = None,
        w_write: np.ndarray | None = None,
        beta_erase: float = 1.0,
        gamma_write: float = 1.0,
        is_encoded_key: bool = False,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
        use_simd: bool = True,
    ) -> LarimarWriteReceipt:
        """One-shot knowledge WRITE / UPDATE (``alpha = +1``) directly onto shared matrix ``M``."""
        resolved = EpistemicOrigin(int(origin))
        eff_barrier = write_barrier if write_barrier is not None else self.write_barrier
        eff_ident = identity_or_seed if identity_or_seed is not None else self.identity_or_seed
        if (
            resolved is EpistemicOrigin.USER_CLAIM
            or attestation is not None
            or (eff_barrier is not None and resolved is not EpistemicOrigin.LOCAL_VERIFIED)
        ):
            enforce_epistemic_write_barrier(
                resolved,
                "verified_fact_memory",
                attestation=attestation,
                identity_or_seed=eff_ident,
                write_barrier=eff_barrier,
            )
        require_local_verified_origin(resolved, context="LarimarMemoryAdapter.write_one_shot")

        t0 = time.perf_counter()
        k_vec = self._resolve_key(key_w, is_encoded_key=is_encoded_key)
        z_vec = _fit_unit_f32(value_z, self.value_dim)
        if _fast_norm(k_vec) <= 1e-8 or _fast_norm(z_vec) <= 1e-8:
            return LarimarWriteReceipt(
                ok=False,
                alpha_sign=abs(float(alpha)),
                residual_norm_before=0.0,
                residual_norm_after=0.0,
                readout_cosine_after=0.0,
                elapsed_us=(time.perf_counter() - t0) * 1e6,
                origin=resolved,
            )

        a_pos = max(0.01, abs(float(alpha)))
        _r_pre, res_before, ok = gdn2_step(
            self.memory.S_kv,
            k_vec,
            z_vec,
            alpha_decay=alpha_decay,
            b_erase=b_erase,
            w_write=w_write,
            alpha_sign=a_pos,
            beta_erase=beta_erase,
            gamma_write=gamma_write,
            use_simd=use_simd,
        )
        if not ok:
            return LarimarWriteReceipt(
                ok=False,
                alpha_sign=a_pos,
                residual_norm_before=0.0,
                residual_norm_after=0.0,
                readout_cosine_after=0.0,
                elapsed_us=(time.perf_counter() - t0) * 1e6,
                origin=resolved,
            )

        np.copyto(self.memory.W_sd, self.memory.S_kv)
        np.copyto(self.memory.W_ds, self.memory.S_kv.T)

        r_after = gdn2_readout(self.memory.S_kv, k_vec, use_simd=use_simd)
        res_after = _fast_norm(z_vec - r_after)
        rn = _fast_norm(r_after)
        zn = _fast_norm(z_vec)
        cos_after = float(np.dot(r_after, z_vec) / max(1e-8, rn * zn))
        self.writes_total += 1
        return LarimarWriteReceipt(
            ok=True,
            alpha_sign=a_pos,
            residual_norm_before=round(res_before, 6),
            residual_norm_after=round(res_after, 6),
            readout_cosine_after=round(cos_after, 6),
            elapsed_us=round((time.perf_counter() - t0) * 1e6, 3),
            origin=resolved,
        )

    def forget_one_shot(
        self,
        key_w: StructuralReferenceFrame | np.ndarray,
        *,
        alpha: float = -1.0,
        b_erase: np.ndarray | None = None,
        w_write: np.ndarray | None = None,
        beta_erase: float = 1.0,
        gamma_write: float = 1.0,
        is_encoded_key: bool = False,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
        use_simd: bool = True,
    ) -> LarimarForgetReceipt:
        """One-shot selective FORGET / UNLEARN (``alpha = -1``) erasing ``M @ W -> 0`` without touching orthogonal keys."""
        resolved = EpistemicOrigin(int(origin))
        eff_barrier = write_barrier if write_barrier is not None else self.write_barrier
        eff_ident = identity_or_seed if identity_or_seed is not None else self.identity_or_seed
        if (
            resolved is EpistemicOrigin.USER_CLAIM
            or attestation is not None
            or (eff_barrier is not None and resolved is not EpistemicOrigin.LOCAL_VERIFIED)
        ):
            enforce_epistemic_write_barrier(
                resolved,
                "verified_fact_memory",
                attestation=attestation,
                identity_or_seed=eff_ident,
                write_barrier=eff_barrier,
            )
        require_local_verified_origin(resolved, context="LarimarMemoryAdapter.forget_one_shot")

        t0 = time.perf_counter()
        k_vec = self._resolve_key(key_w, is_encoded_key=is_encoded_key)
        if _fast_norm(k_vec) <= 1e-8:
            return LarimarForgetReceipt(
                ok=False,
                alpha_sign=-abs(float(alpha)),
                pre_forget_norm=0.0,
                post_forget_norm=0.0,
                erasure_ratio=0.0,
                elapsed_us=(time.perf_counter() - t0) * 1e6,
                origin=resolved,
            )

        a_neg = -max(0.01, abs(float(alpha)))
        r_pre, _res, ok = gdn2_step(
            self.memory.S_kv,
            k_vec,
            None,
            b_erase=b_erase,
            w_write=w_write,
            alpha_sign=a_neg,
            beta_erase=beta_erase,
            gamma_write=gamma_write,
            use_simd=use_simd,
        )
        if not ok:
            return LarimarForgetReceipt(
                ok=False,
                alpha_sign=a_neg,
                pre_forget_norm=0.0,
                post_forget_norm=0.0,
                erasure_ratio=0.0,
                elapsed_us=(time.perf_counter() - t0) * 1e6,
                origin=resolved,
            )

        np.copyto(self.memory.W_sd, self.memory.S_kv)
        np.copyto(self.memory.W_ds, self.memory.S_kv.T)

        r_post = gdn2_readout(self.memory.S_kv, k_vec, use_simd=use_simd)
        pre_n = _fast_norm(r_pre)
        post_n = _fast_norm(r_post)
        erasure = _clamp(1.0 - post_n / max(1e-8, pre_n), 0.0, 1.0) if pre_n > 1e-8 else 1.0
        self.forgets_total += 1
        return LarimarForgetReceipt(
            ok=True,
            alpha_sign=a_neg,
            pre_forget_norm=round(pre_n, 6),
            post_forget_norm=round(post_n, 6),
            erasure_ratio=round(erasure, 6),
            elapsed_us=round((time.perf_counter() - t0) * 1e6, 3),
            origin=resolved,
        )

    def readout(
        self,
        query_w: StructuralReferenceFrame | np.ndarray,
        *,
        is_encoded_key: bool = False,
        use_simd: bool = True,
    ) -> np.ndarray:
        """Exact Larimar readout ``Z_readout = M @ W`` via C11 SIMD ``sd_gdn2_readout_f32``."""
        self.readouts_total += 1
        k_vec = self._resolve_key(query_w, is_encoded_key=is_encoded_key)
        return gdn2_readout(self.memory.S_kv, k_vec, use_simd=use_simd)

    def readout_batch(self, keys_w: np.ndarray) -> np.ndarray:
        """Batch Transformer sequence readout ``(T, D_k) @ M^T -> (T, D_v)``."""
        arr = np.asarray(keys_w, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.key_dim:
            raise ValueError(f"keys_w must have shape (T, {self.key_dim}), got {arr.shape}")
        self.readouts_total += int(arr.shape[0])
        return (arr @ self.memory.S_kv.T).astype(np.float32)

    def inject_decoder_hidden(
        self,
        h_decoder: np.ndarray,
        query_w: StructuralReferenceFrame | np.ndarray,
        *,
        gate_lambda: float | None = None,
        is_encoded_key: bool = False,
        preserve_norm: bool = False,
        max_angle_rad: float = 0.45,
        use_simd: bool = True,
    ) -> LarimarInjectionResult:
        """Inject ``Z_readout = M @ W`` into external Transformer decoder hidden state ``h_decoder``.

        When ``preserve_norm=True``, uses **GeoSteer** norm-preserving hyperspherical rotation
        so ``||h_out||_2 == ||h_decoder||_2`` and RMSNorm stays strictly invariant.
        """
        t0 = time.perf_counter()
        h_arr = np.asarray(h_decoder, dtype=np.float32)
        z_out = self.readout(query_w, is_encoded_key=is_encoded_key, use_simd=use_simd)
        r_norm = _fast_norm(z_out)
        # Adaptive confidence gate: automatically goes to 0 when key was forgotten or unstored!
        base_g = self.default_gate if gate_lambda is None else _clamp(gate_lambda, 0.0, 1.0)
        eff_g = base_g * math.tanh(r_norm)

        if self._p_out is not None:
            proj = (z_out @ self._p_out).astype(np.float32)
        else:
            proj = z_out

        if h_arr.shape[-1] != proj.size:
            raise ValueError(
                f"Decoder hidden last dim ({h_arr.shape[-1]}) does not match adapter decoder_dim ({proj.size})"
            )
        if preserve_norm:
            angle = eff_g * _clamp(max_angle_rad, 0.01, 1.20)
            if h_arr.ndim == 1:
                h_out, _ok = geosteer_rotate(h_arr, proj, angle, use_simd=use_simd)
            else:
                flat = h_arr.reshape(-1, h_arr.shape[-1])
                rows = [geosteer_rotate(flat[i], proj, angle, use_simd=use_simd)[0] for i in range(flat.shape[0])]
                h_out = np.stack(rows, axis=0).reshape(h_arr.shape).astype(np.float32)
        else:
            h_out = (h_arr + np.float32(eff_g) * proj).astype(np.float32)
        return LarimarInjectionResult(
            hidden_out=h_out,
            z_readout=z_out,
            readout_norm=round(r_norm, 6),
            effective_gate=round(eff_g, 6),
            elapsed_us=round((time.perf_counter() - t0) * 1e6, 3),
        )

    def rewrite_policy_hidden(
        self,
        h_decoder: np.ndarray,
        *,
        query_w: StructuralReferenceFrame | np.ndarray | None = None,
        policy_polarities: Mapping[str, float] | None = None,
        control_vec: np.ndarray | None = None,
        model_id: str = "default",
        token_logits: np.ndarray | None = None,
        token_plausibility: float | None = None,
        plausibility_beta: float | None = None,
        max_angle_rad: float | None = None,
        base_strength: float = 1.0,
        memory_weight: float = 0.50,
        is_encoded_key: bool = False,
        use_simd: bool = True,
    ) -> PolicyRewriteResult:
        """Cross-model dynamic language policy rewriter (Ridge Align + Orthogonal Basis + GeoSteer + Directer).

        1. Aligns SecDogie episodic readout ``M @ W`` and/or continuous control vector into the
           target frozen LLM hidden space via ``BenignAnchorRidgeAligner``.
        2. Composes multi-attribute policy steering via ``OrthogonalPolicyBasis`` (order-independent).
        3. Evaluates ``DirecterPlausibilityGate``: skips high-confidence factual tokens (``p >= beta``).
        4. Applies **GeoSteer** norm-preserving hyperspherical rotation via C11 SIMD so RMSNorm never collapses.
        """
        t0 = time.perf_counter()
        h_c = np.ascontiguousarray(np.asarray(h_decoder, dtype=np.float32).ravel())
        dim = int(h_c.size)
        norm_before = _fast_norm(h_c)
        rms_before = norm_before / math.sqrt(max(1, dim))

        eff_angle, p_tok, locked = self.plausibility_gate.compute_angle(
            base_strength=base_strength,
            token_logits=token_logits,
            token_plausibility=token_plausibility,
            beta_override=plausibility_beta,
            max_angle_override=max_angle_rad,
        )
        if locked or eff_angle <= 1e-8 or norm_before <= 1e-8:
            if locked:
                self.factual_locks_total += 1
            return PolicyRewriteResult(
                hidden_out=h_c.copy(),
                model_id=str(model_id),
                effective_angle_rad=0.0,
                token_plausibility=round(p_tok, 6),
                skipped_factual_lock=locked,
                norm_before=round(norm_before, 6),
                norm_after=round(norm_before, 6),
                rms_delta=0.0,
                elapsed_us=round((time.perf_counter() - t0) * 1e6, 3),
                taint_local_private=1,
            )

        target_dir = np.zeros(dim, dtype=np.float32)
        has_signal = False
        mw = _clamp(memory_weight, 0.0, 1.0)

        # (a) Optional Larimar episodic memory readout aligned into target model space
        if query_w is not None:
            z_out = self.readout(query_w, is_encoded_key=is_encoded_key, use_simd=use_simd)
            if _fast_norm(z_out) > 1e-8:
                aligned_z = self._project_to_target_dim(z_out, target_dim=dim, model_id=model_id)
                az_n = _fast_norm(aligned_z)
                if az_n > 1e-8:
                    target_dir += np.float32(mw / az_n) * aligned_z
                    has_signal = True

        # (b) Optional orthogonal multi-attribute control vector (in target space or aligned from src)
        if policy_polarities:
            basis = self._policy_bases.get(str(model_id)) or self._policy_bases.get("default")
            if basis is not None:
                p_vec = basis.compose_control_direction(policy_polarities)
                if _fast_norm(p_vec) > 1e-8:
                    if p_vec.size != dim:
                        p_vec = self._project_to_target_dim(p_vec, target_dim=dim, model_id=model_id)
                    pn = _fast_norm(p_vec)
                    if pn > 1e-8:
                        w_pol = (1.0 - mw) if has_signal else 1.0
                        target_dir += np.float32(w_pol / pn) * p_vec
                        has_signal = True

        # (c) Optional direct continuous control vector (e.g. from SecDogie PolicyRegister / PersonaSubspace)
        if control_vec is not None:
            cv = np.asarray(control_vec, dtype=np.float32).ravel()
            if _fast_norm(cv) > 1e-8:
                if cv.size != dim:
                    cv = self._project_to_target_dim(cv, target_dim=dim, model_id=model_id)
                cn = _fast_norm(cv)
                if cn > 1e-8:
                    target_dir += np.float32(1.0 / cn) * cv
                    has_signal = True

        if not has_signal or _fast_norm(target_dir) <= 1e-8:
            return PolicyRewriteResult(
                hidden_out=h_c.copy(),
                model_id=str(model_id),
                effective_angle_rad=0.0,
                token_plausibility=round(p_tok, 6),
                skipped_factual_lock=False,
                norm_before=round(norm_before, 6),
                norm_after=round(norm_before, 6),
                rms_delta=0.0,
                elapsed_us=round((time.perf_counter() - t0) * 1e6, 3),
                taint_local_private=1,
            )

        h_out, ok = geosteer_rotate(h_c, target_dir, eff_angle, use_simd=use_simd)
        norm_after = _fast_norm(h_out)
        rms_after = norm_after / math.sqrt(max(1, dim))
        if ok:
            self.policy_rewrites_total += 1
        return PolicyRewriteResult(
            hidden_out=h_out,
            model_id=str(model_id),
            effective_angle_rad=round(eff_angle if ok else 0.0, 6),
            token_plausibility=round(p_tok, 6),
            skipped_factual_lock=False,
            norm_before=round(norm_before, 6),
            norm_after=round(norm_after, 6),
            rms_delta=round(abs(rms_after - rms_before), 8),
            elapsed_us=round((time.perf_counter() - t0) * 1e6, 3),
            taint_local_private=1,
        )

    def apply_kv_cache_policy_once(
        self,
        k_cache: np.ndarray,
        v_cache: np.ndarray,
        *,
        policy_dir: np.ndarray,
        token_plausibilities: np.ndarray | None = None,
        plausibility_beta: float = 0.85,
        angle_rad: float = 0.25,
        rotate_keys: bool = False,
        use_simd: bool = True,
    ) -> KVCacheRewriteResult:
        """One-shot post-prefill KV-cache policy modulation with Directer lock + GeoSteer norm preservation."""
        t0 = time.perf_counter()
        k_in = np.ascontiguousarray(np.asarray(k_cache, dtype=np.float32))
        v_in = np.ascontiguousarray(np.asarray(v_cache, dtype=np.float32))
        if k_in.ndim != 2 or v_in.ndim != 2 or k_in.shape[0] != v_in.shape[0]:
            raise ValueError(f"KV caches must be 2D with matching seq_len, got K={k_in.shape}, V={v_in.shape}")
        p_dir = np.ascontiguousarray(np.asarray(policy_dir, dtype=np.float32).ravel())
        seq_len, v_dim = v_in.shape
        if p_dir.size != v_dim:
            raise ValueError(f"policy_dir dim {p_dir.size} must match V-cache dim {v_dim}")

        k_out = k_in.copy()
        v_out = v_in.copy()
        steered = 0
        locked = 0
        max_nd = 0.0
        for t in range(seq_len):
            p_tok = float(token_plausibilities[t]) if (token_plausibilities is not None and t < len(token_plausibilities)) else 0.0
            eff_ang, _p, is_locked = self.plausibility_gate.compute_angle(
                base_strength=1.0,
                token_plausibility=p_tok,
                beta_override=plausibility_beta,
                max_angle_override=angle_rad,
            )
            if is_locked or eff_ang <= 1e-8:
                locked += 1
                continue
            n0 = _fast_norm(v_in[t])
            v_rot, ok = geosteer_rotate(v_in[t], p_dir, eff_ang, use_simd=use_simd)
            if ok:
                v_out[t] = v_rot
                n1 = _fast_norm(v_rot)
                max_nd = max(max_nd, abs(n1 - n0))
                if rotate_keys and k_in.shape[1] == v_dim:
                    k_rot, ok_k = geosteer_rotate(k_in[t], p_dir, 0.5 * eff_ang, use_simd=use_simd)
                    if ok_k:
                        k_out[t] = k_rot
                steered += 1

        return KVCacheRewriteResult(
            k_cache_out=k_out,
            v_cache_out=v_out,
            tokens_steered=steered,
            tokens_factual_locked=locked,
            max_norm_delta=round(max_nd, 8),
            elapsed_us=round((time.perf_counter() - t0) * 1e6, 3),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key_dim": self.key_dim,
            "value_dim": self.value_dim,
            "decoder_dim": self.decoder_dim,
            "writes_total": self.writes_total,
            "forgets_total": self.forgets_total,
            "readouts_total": self.readouts_total,
            "policy_rewrites_total": self.policy_rewrites_total,
            "factual_locks_total": self.factual_locks_total,
            "aligned_models": sorted(self._aligners),
            "policy_bases": sorted(self._policy_bases),
            "matrix_frobenius_norm": round(float(np.linalg.norm(self.memory.S_kv)), 6),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


__all__ = [
    "BenignAnchorRidgeAligner",
    "DirecterPlausibilityGate",
    "KVCacheRewriteResult",
    "LarimarForgetReceipt",
    "LarimarInjectionResult",
    "LarimarMemoryAdapter",
    "LarimarWriteReceipt",
    "OrthogonalPolicyBasis",
    "PolicyRewriteResult",
    "geosteer_rotate",
]
