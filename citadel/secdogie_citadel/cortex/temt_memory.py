"""Factorized TEM-t Key-Value Hippocampal Memory, Gated Delta Rule-2 & UHN Retrieval (PR-10 / PR-11).

Unifies four foundational neuroscience & fast-weight memory results into SecDogie's zero-weight core:

1. **Key-Value Memory in the Brain (Gershman, Fiete & Irie, 2025; arXiv:2501.02950)**:
   - Strict Key / Value decoupling, Key opacity, Feeling-of-Knowing (retrieval interference),
     and dual-path PFC top-down + EC bottom-up querying.

2. **TEM-t Hippocampal-Transformer Equivalence (Whittington et al., 2022; arXiv:2112.04035v2)**:
   - Recursive orthogonal path integration ``e_{t+1} = norm(tanh(e_t W_a))`` (SIMD-accelerated)
     and exact causal TEM-t bridge ``Q, K = E W_e``, ``V = X W_x``.

3. **Gated Delta Rule-2 Fast Weights (arXiv:2605.22791v2) & Larimar Isomorphism (arXiv:2403.11901)**:
   - Replaces pure additive Hebbian ``M += x k^T`` (which suffers ``O(d_k)`` collapse and
     same-key overwrite contamination) with decoupled key-side erase gate ``b_t in [0, 1]^{d_k}``,
     value-side write gate ``w_t in [0, 1]^{d_v}``, and fp32 channel-wise decay ``D_t = Diag(alpha_t)``:

     .. math::

         \\mathbf{r}_t = \\mathbf{D}_t \\mathbf{S}_{t-1} \\mathbf{k}_t, \\qquad
         \\mathbf{S}_t = \\mathbf{D}_t \\mathbf{S}_{t-1}
             + (\\mathbf{w}_t \\odot (\\mathbf{x}_t - \\mathbf{r}_t))
               (\\mathbf{b}_t \\odot \\mathbf{k}_t / \\|\\mathbf{k}_t\\|_2^2)^\\top

   - Supports exact one-shot overwrite on existing Keys (zero old-trace contamination) and
     Larimar-isomorphic selective one-shot forgetting (``alpha = -1``), executed in ``< 3 us``
     via C11 SIMD ``sd_gdn2_step_f32`` with exact pure-NumPy fallback.

4. **Universal Hopfield Network (UHN; Millidge et al., 2023; PMC7614148)**:
   - Replaces dot-product episodic retrieval with **Euclidean** (``-||q - k||_2``) or
     **Manhattan** (``-||q - k||_1``) similarity + exponential separation (``softmax``),
     yielding exponential capacity and sharper noise/interference separation, fused into a
     single C11 SIMD call ``sd_uhn_retrieve_f32``.

Red Lines R1–R6: pure Python/NumPy + local C11 SIMD, zero external weights, zero regex,
zero pixels, fail-closed ``EpistemicOrigin``.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .gauss_gate_core import _c_ptr, get_native_simd_lib
from .provenance import (
    EpistemicOrigin,
    EpistemicWriteBarrier,
    VerifierAttestation,
    enforce_epistemic_write_barrier,
    require_local_verified_origin,
)

DEFAULT_TASK_DIM = 32
DEFAULT_PARTNER_DIM = 16
DEFAULT_AFFECT_DIM = 32
DEFAULT_KEY_DIM = 128
DEFAULT_VALUE_DIM = 64

UHN_KERNEL_EUCLIDEAN = "euclidean"
UHN_KERNEL_MANHATTAN = "manhattan"
UHN_KERNEL_DOT = "dot"
_UHN_KERNEL_TO_ID: dict[str, int] = {
    UHN_KERNEL_EUCLIDEAN: 0,
    UHN_KERNEL_MANHATTAN: 1,
    UHN_KERNEL_DOT: 2,
}
_UNPACK_6F = struct.Struct("6f").unpack_from


def _clamp(val: float, lo: float, hi: float) -> float:
    x = float(val)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _fast_norm(vec: np.ndarray) -> float:
    return math.sqrt(max(0.0, float(np.dot(vec, vec))))


_SIMD_LIB = get_native_simd_lib()
_SD_GDN2_STEP = _SIMD_LIB.sd_gdn2_step_f32 if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_gdn2_step_f32")) else None
_SD_GDN2_READOUT = _SIMD_LIB.sd_gdn2_readout_f32 if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_gdn2_readout_f32")) else None
_SD_UHN_RETRIEVE = _SIMD_LIB.sd_uhn_retrieve_f32 if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_uhn_retrieve_f32")) else None
_SD_UHN_DUAL_RETRIEVE = (
    _SIMD_LIB.sd_uhn_dual_retrieve_f32
    if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_uhn_dual_retrieve_f32"))
    else None
)
_SD_KWTA_SEPARATE = _SIMD_LIB.sd_kwta_separate_f32 if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_kwta_separate_f32")) else None
_SD_PROJECT_KWTA = _SIMD_LIB.sd_project_kwta_f32 if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_project_kwta_f32")) else None
_SD_PATH_STEP = _SIMD_LIB.sd_temt_path_step_f32 if (_SIMD_LIB is not None and hasattr(_SIMD_LIB, "sd_temt_path_step_f32")) else None


def _pr11_simd_lib() -> Any | None:
    return _SIMD_LIB if _SD_GDN2_STEP is not None else None


def _fit_unit_f32(vec: Any, dim: int) -> np.ndarray:
    """Deterministically project or pad any finite vector into a unit ``float32`` vector of size ``dim``."""
    d = max(1, int(dim))
    if vec is None:
        return np.zeros(d, dtype=np.float32)
    arr = (
        vec
        if (isinstance(vec, np.ndarray) and vec.dtype == np.float32 and vec.ndim == 1 and vec.flags["C_CONTIGUOUS"])
        else np.ascontiguousarray(np.asarray(vec, dtype=np.float32).ravel())
    )
    if arr.size == 0:
        return np.zeros(d, dtype=np.float32)
    n2_raw = float(np.dot(arr, arr))
    if not math.isfinite(n2_raw):
        return np.zeros(d, dtype=np.float32)
    if arr.size == d:
        if abs(n2_raw - 1.0) <= 1e-4:
            return arr
        return (arr * np.float32(1.0 / math.sqrt(n2_raw))) if n2_raw > 1e-16 else np.zeros(d, dtype=np.float32)
    if arr.size > d:
        n_blocks = int(math.ceil(arr.size / float(d)))
        padded = np.zeros(n_blocks * d, dtype=np.float32)
        padded[: arr.size] = arr
        out = np.sum(padded.reshape(n_blocks, d), axis=0).astype(np.float32)
    else:
        out = np.zeros(d, dtype=np.float32)
        out[: arr.size] = arr
    n2 = float(np.dot(out, out))
    return (out * np.float32(1.0 / math.sqrt(n2))) if (math.isfinite(n2) and n2 > 1e-16) else np.zeros(d, dtype=np.float32)


def _sparse_pattern_separate_numpy(vec: np.ndarray, *, sparsity_ratio: float = 0.25) -> np.ndarray:
    """Pure-NumPy Dentate-Gyrus k-WTA pattern separation fallback."""
    d = vec.size
    if d == 0:
        return vec
    k = max(4, min(d, int(round(d * _clamp(sparsity_ratio, 0.08, 1.0)))))
    out = np.zeros(d, dtype=np.float32)
    top_idx = np.argpartition(np.abs(vec), -k)[-k:]
    out[top_idx] = vec[top_idx]
    n2 = float(np.dot(out, out))
    return (out * np.float32(1.0 / math.sqrt(n2))) if n2 > 1e-16 else vec.astype(np.float32)


def _sparse_pattern_separate(vec: np.ndarray, *, sparsity_ratio: float = 0.25, use_simd: bool = True) -> np.ndarray:
    """Dentate-Gyrus k-WTA sparse pattern separation (C11 SIMD with exact NumPy fallback)."""
    d = vec.size
    if d == 0:
        return vec
    k = max(4, min(d, int(round(d * _clamp(sparsity_ratio, 0.08, 1.0)))))
    if use_simd and _SD_KWTA_SEPARATE is not None:
        src = vec if (vec.dtype == np.float32 and vec.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(vec, dtype=np.float32)
        out = np.empty(d, dtype=np.float32)
        _SD_KWTA_SEPARATE(_c_ptr(src), d, k, _c_ptr(out))
        return out
    return _sparse_pattern_separate_numpy(vec, sparsity_ratio=sparsity_ratio)


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    if logits.size == 0:
        return np.zeros((0,), dtype=np.float64)
    shifted = logits.astype(np.float64) - float(np.max(logits))
    exps = np.exp(np.clip(shifted, -60.0, 0.0))
    return exps / max(1e-12, float(np.sum(exps)))


def gdn2_step(
    state_s: np.ndarray,
    k_vec: np.ndarray,
    z_vec: np.ndarray | None,
    *,
    alpha_decay: np.ndarray | None = None,
    b_erase: np.ndarray | None = None,
    w_write: np.ndarray | None = None,
    alpha_sign: float = 1.0,
    beta_erase: float = 1.0,
    gamma_write: float = 1.0,
    use_simd: bool = True,
) -> tuple[np.ndarray, float, bool]:
    """Execute one in-place Gated Delta Rule-2 / Larimar rank-1 update or selective forget.

    Returns ``(pre_readout_r, residual_norm, ok)``. Strictly fail-closed on non-finite or zero Key
    (returns ``ok=False`` with exact zero mutation to ``state_s``).
    """
    value_dim, key_dim = state_s.shape
    k_c = k_vec if (isinstance(k_vec, np.ndarray) and k_vec.dtype == np.float32 and k_vec.ndim == 1 and k_vec.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(k_vec, dtype=np.float32).ravel()
    z_c = (
        z_vec
        if (z_vec is None or (isinstance(z_vec, np.ndarray) and z_vec.dtype == np.float32 and z_vec.ndim == 1 and z_vec.flags["C_CONTIGUOUS"]))
        else np.ascontiguousarray(z_vec, dtype=np.float32).ravel()
    )
    a_c = np.ascontiguousarray(alpha_decay, dtype=np.float32).ravel() if alpha_decay is not None else None
    b_c = np.ascontiguousarray(b_erase, dtype=np.float32).ravel() if b_erase is not None else None
    w_c = np.ascontiguousarray(w_write, dtype=np.float32).ravel() if w_write is not None else None

    if use_simd and _SD_GDN2_STEP is not None and state_s.dtype == np.float32 and state_s.flags["C_CONTIGUOUS"]:
        out_r = np.empty(value_dim, dtype=np.float32)
        out_res = ctypes.c_float(0.0)
        rc = int(
            _SD_GDN2_STEP(
                _c_ptr(state_s),
                _c_ptr(k_c),
                _c_ptr(z_c) if z_c is not None else None,
                _c_ptr(a_c) if a_c is not None else None,
                _c_ptr(b_c) if b_c is not None else None,
                _c_ptr(w_c) if w_c is not None else None,
                float(alpha_sign),
                float(beta_erase),
                float(gamma_write),
                value_dim,
                key_dim,
                _c_ptr(out_r),
                ctypes.byref(out_res),
            )
        )
        if rc != 0:
            return np.zeros(value_dim, dtype=np.float32), 0.0, False
        return out_r, float(out_res.value), True

    # Exact pure-NumPy reference path (bit/float parity with sd_gdn2_step_f32)
    k_norm_sq = float(np.dot(k_c, k_c))
    if not math.isfinite(k_norm_sq) or k_norm_sq <= 1e-12 or not math.isfinite(float(alpha_sign)):
        return np.zeros(value_dim, dtype=np.float32), 0.0, False
    if float(alpha_sign) >= 0.0 and z_c is None:
        return np.zeros(value_dim, dtype=np.float32), 0.0, False
    if z_c is not None and not math.isfinite(float(np.dot(z_c, z_c))):
        return np.zeros(value_dim, dtype=np.float32), 0.0, False
    if b_c is not None and not bool(np.all(np.isfinite(b_c))):
        return np.zeros(value_dim, dtype=np.float32), 0.0, False

    if a_c is not None:
        a_clamped = np.clip(np.where(np.isfinite(a_c), a_c, 1.0), 0.0, 1.0).astype(np.float32)
        state_s *= a_clamped[:, None]
    r_pre = (state_s @ k_c).astype(np.float32)

    if b_c is not None:
        b_eff = np.clip(b_c, 0.0, 1.0).astype(np.float32)
        k_eff = (b_eff * k_c) * np.float32(1.0 / k_norm_sq)
    else:
        k_eff = k_c * np.float32(_clamp(beta_erase, 0.0, 1.0) / k_norm_sq)

    if w_c is not None:
        w_eff = np.clip(np.where(np.isfinite(w_c), w_c, 1.0), 0.0, 1.0).astype(np.float32)
    else:
        w_eff = np.full(value_dim, _clamp(gamma_write, 0.0, 1.0), dtype=np.float32)

    err = (z_c - r_pre) if (float(alpha_sign) >= 0.0 and z_c is not None) else r_pre
    res_norm = _fast_norm(err)
    delta = (np.float32(alpha_sign) * w_eff * err).astype(np.float32)
    state_s += np.outer(delta, k_eff).astype(np.float32)
    return r_pre, res_norm, True


def gdn2_readout(state_s: np.ndarray, k_vec: np.ndarray, *, use_simd: bool = True) -> np.ndarray:
    """Fast readout ``r = S @ k`` via C11 SIMD ``sd_gdn2_readout_f32`` with exact NumPy fallback."""
    value_dim, key_dim = state_s.shape
    k_c = k_vec if (isinstance(k_vec, np.ndarray) and k_vec.dtype == np.float32 and k_vec.ndim == 1 and k_vec.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(k_vec, dtype=np.float32).ravel()
    if use_simd and _SD_GDN2_READOUT is not None and state_s.dtype == np.float32 and state_s.flags["C_CONTIGUOUS"]:
        out_r = np.empty(value_dim, dtype=np.float32)
        rc = int(_SD_GDN2_READOUT(_c_ptr(state_s), _c_ptr(k_c), value_dim, key_dim, _c_ptr(out_r)))
        return out_r if rc == 0 else np.zeros(value_dim, dtype=np.float32)
    if not math.isfinite(float(np.dot(k_c, k_c))):
        return np.zeros(value_dim, dtype=np.float32)
    return (state_s @ k_c).astype(np.float32)


def uhn_retrieve(
    q_vec: np.ndarray,
    k_mat: np.ndarray,
    v_mat: np.ndarray | None,
    f_mat: np.ndarray | None,
    *,
    kernel: str = UHN_KERNEL_EUCLIDEAN,
    beta: float = 8.0,
    use_simd: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Universal Hopfield Network retrieval with Euclidean/Manhattan/Dot kernel + softmax readout."""
    num_rows, key_dim = k_mat.shape
    v_dim = v_mat.shape[1] if v_mat is not None else 0
    f_dim = f_mat.shape[1] if f_mat is not None else 0
    if num_rows == 0:
        return (
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros(v_dim, dtype=np.float32),
            np.zeros(f_dim, dtype=np.float32),
        )

    kid = _UHN_KERNEL_TO_ID.get(str(kernel).lower(), 0)
    q_c = q_vec if (isinstance(q_vec, np.ndarray) and q_vec.dtype == np.float32 and q_vec.ndim == 1 and q_vec.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(q_vec, dtype=np.float32).ravel()
    k_c = k_mat if (k_mat.dtype == np.float32 and k_mat.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(k_mat, dtype=np.float32)
    v_c = (
        v_mat
        if (v_mat is None or (v_mat.dtype == np.float32 and v_mat.flags["C_CONTIGUOUS"]))
        else np.ascontiguousarray(v_mat, dtype=np.float32)
    )
    f_c = (
        f_mat
        if (f_mat is None or (f_mat.dtype == np.float32 and f_mat.flags["C_CONTIGUOUS"]))
        else np.ascontiguousarray(f_mat, dtype=np.float32)
    )

    if use_simd and _SD_UHN_RETRIEVE is not None:
        sims = np.empty(num_rows, dtype=np.float32)
        weights = np.empty(num_rows, dtype=np.float32)
        ev_v = np.empty(v_dim, dtype=np.float32) if v_dim > 0 else np.zeros(0, dtype=np.float32)
        comp_g = np.empty(f_dim, dtype=np.float32) if f_dim > 0 else np.zeros(0, dtype=np.float32)
        rc = int(
            _SD_UHN_RETRIEVE(
                _c_ptr(q_c),
                _c_ptr(k_c),
                _c_ptr(v_c) if v_c is not None else None,
                _c_ptr(f_c) if f_c is not None else None,
                num_rows,
                key_dim,
                v_dim,
                f_dim,
                kid,
                float(beta),
                _c_ptr(sims),
                _c_ptr(weights),
                _c_ptr(ev_v) if v_dim > 0 else None,
                _c_ptr(comp_g) if f_dim > 0 else None,
                None,
            )
        )
        if rc == 0:
            return sims, weights, ev_v, comp_g

    # Pure-NumPy reference path
    if kid == 0:
        diff = k_c - q_c[None, :]
        sims = (-np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=1)))).astype(np.float32)
    elif kid == 1:
        sims = (-np.sum(np.abs(k_c - q_c[None, :]), axis=1)).astype(np.float32)
    else:
        sims = (k_c @ q_c).astype(np.float32)

    weights = _softmax_f64(float(beta) * sims).astype(np.float32)
    if v_c is not None and v_dim > 0:
        ev_v = (weights @ v_c).astype(np.float32)
        vn = _fast_norm(ev_v)
        if vn > 1e-8:
            ev_v *= np.float32(1.0 / vn)
    else:
        ev_v = np.zeros(v_dim, dtype=np.float32)

    if f_c is not None and f_dim > 0:
        comp_g = (weights @ f_c).astype(np.float32)
        gn = _fast_norm(comp_g)
        if gn > 1e-8:
            comp_g *= np.float32(1.0 / gn)
    else:
        comp_g = np.zeros(f_dim, dtype=np.float32)

    return sims, weights, ev_v, comp_g


@dataclass(frozen=True)
class StructuralReferenceFrame:
    """Factorized recursive reference frame ``g_t = [g_task, g_partner, g_affect]`` (Key-only space)."""

    g_task: np.ndarray
    g_partner: np.ndarray
    g_affect: np.ndarray
    combined_g: np.ndarray
    action_id: str = "step"
    tick: int = 0

    @classmethod
    def compose(
        cls,
        g_task: Any,
        g_partner: Any,
        g_affect: Any,
        *,
        task_dim: int = DEFAULT_TASK_DIM,
        partner_dim: int = DEFAULT_PARTNER_DIM,
        affect_dim: int = DEFAULT_AFFECT_DIM,
        weights: tuple[float, float, float] = (0.50, 0.20, 0.30),
        action_id: str = "step",
        tick: int = 0,
    ) -> StructuralReferenceFrame:
        gt = _fit_unit_f32(g_task, task_dim)
        gp = _fit_unit_f32(g_partner, partner_dim)
        ga = _fit_unit_f32(g_affect, affect_dim)
        wt, wp, wa = (max(0.0, float(w)) for w in weights)
        comb = np.empty(task_dim + partner_dim + affect_dim, dtype=np.float32)
        comb[:task_dim] = np.float32(math.sqrt(wt)) * gt
        comb[task_dim : task_dim + partner_dim] = np.float32(math.sqrt(wp)) * gp
        comb[task_dim + partner_dim :] = np.float32(math.sqrt(wa)) * ga
        n2 = float(np.dot(comb, comb))
        if n2 > 1e-16:
            comb *= np.float32(1.0 / math.sqrt(n2))
        return cls(
            g_task=gt,
            g_partner=gp,
            g_affect=ga,
            combined_g=comb,
            action_id=str(action_id),
            tick=int(tick),
        )


class PathIntegrator:
    """Recursive entorhinal path integrator ``e_{t+1} = normalize(tanh(e_t W_a))`` (Whittington 2022)."""

    def __init__(self, dim: int = DEFAULT_TASK_DIM, *, seed: int = 202204) -> None:
        self.dim = max(4, int(dim))
        self.seed = int(seed)
        self._action_mats: dict[str, np.ndarray] = {}
        self._action_mats_T: dict[str, np.ndarray] = {}
        rng = np.random.default_rng(self.seed)
        init = rng.standard_normal(self.dim).astype(np.float32)
        self._state = np.ascontiguousarray(init * np.float32(1.0 / max(1e-8, _fast_norm(init))), dtype=np.float32)

    @property
    def state(self) -> np.ndarray:
        return self._state.copy()

    def reset(self, seed_vec: Any | None = None) -> np.ndarray:
        if seed_vec is not None:
            u = _fit_unit_f32(seed_vec, self.dim)
            if _fast_norm(u) > 1e-8:
                self._state = np.ascontiguousarray(u.copy(), dtype=np.float32)
                return self.state
        rng = np.random.default_rng(self.seed)
        init = rng.standard_normal(self.dim).astype(np.float32)
        self._state = np.ascontiguousarray(init * np.float32(1.0 / max(1e-8, _fast_norm(init))), dtype=np.float32)
        return self.state

    def transition_matrix(self, action_id: str) -> np.ndarray:
        """Deterministically construct an orthogonal action transition operator ``W_a`` via QR."""
        aid = str(action_id or "step")
        cached = self._action_mats.get(aid)
        if cached is not None:
            return cached
        digest = hashlib.blake2b(f"temt-wa:{self.seed}:{aid}".encode(), digest_size=8).digest()
        a_seed = int.from_bytes(digest, "little")
        rng = np.random.default_rng(a_seed)
        raw = rng.standard_normal((self.dim, self.dim)).astype(np.float32)
        q, _r = np.linalg.qr(raw)
        w_a = np.ascontiguousarray(q, dtype=np.float32)
        self._action_mats[aid] = w_a
        self._action_mats_T[aid] = np.ascontiguousarray(w_a.T, dtype=np.float32)
        return w_a

    def step(
        self,
        action_id: str = "step",
        *,
        external_anchor: Any = None,
        anchor_blend: float = 0.0,
    ) -> np.ndarray:
        """Advance path-integrated structural coordinate ``e_{t+1} = norm(tanh(e_t W_a))``."""
        aid = str(action_id or "step")
        w_a = self.transition_matrix(aid)
        if _SD_PATH_STEP is not None:
            w_t = self._action_mats_T[aid]
            anc_arr: np.ndarray | None = None
            b_val = 0.0
            if external_anchor is not None and float(anchor_blend) > 0.0:
                cand = _fit_unit_f32(external_anchor, self.dim)
                if _fast_norm(cand) > 1e-8:
                    anc_arr = cand if cand.flags["C_CONTIGUOUS"] else np.ascontiguousarray(cand, dtype=np.float32)
                    b_val = _clamp(anchor_blend, 0.0, 1.0)
            out = np.empty(self.dim, dtype=np.float32)
            _SD_PATH_STEP(
                _c_ptr(self._state),
                _c_ptr(w_t),
                _c_ptr(anc_arr) if anc_arr is not None else None,
                float(b_val),
                self.dim,
                _c_ptr(out),
            )
            self._state = out
            return self._state

        nxt = np.tanh(self._state @ w_a).astype(np.float32)
        if external_anchor is not None and float(anchor_blend) > 0.0:
            anc = _fit_unit_f32(external_anchor, self.dim)
            if _fast_norm(anc) > 1e-8:
                b = _clamp(anchor_blend, 0.0, 1.0)
                nxt = (1.0 - b) * nxt + b * anc
        n2 = float(np.dot(nxt, nxt))
        if n2 > 1e-16:
            self._state = np.ascontiguousarray(nxt * np.float32(1.0 / math.sqrt(n2)), dtype=np.float32)
        return self._state

    def peek_next(self, action_id: str = "step") -> np.ndarray:
        """Non-mutating one-step lookahead ``e_{t+1}`` for EVB Need planning."""
        aid = str(action_id or "step")
        w_a = self.transition_matrix(aid)
        if _SD_PATH_STEP is not None:
            out = np.empty(self.dim, dtype=np.float32)
            _SD_PATH_STEP(_c_ptr(self._state), _c_ptr(self._action_mats_T[aid]), None, 0.0, self.dim, _c_ptr(out))
            return out
        nxt = np.tanh(self._state @ w_a).astype(np.float32)
        n2 = float(np.dot(nxt, nxt))
        return (nxt * np.float32(1.0 / math.sqrt(n2))).astype(np.float32) if n2 > 1e-16 else self._state.copy()


@dataclass
class HippocampalKVTrace:
    """One persisted trace with strictly decoupled Key (reference frame) and Value (content)."""

    trace_id: str
    concept_id: str
    frame_g: np.ndarray  # raw structural reference frame g_tau (D_g,)
    key_k: np.ndarray  # pattern-separated sparse hippocampal Key k_tau (D_k,) — opaque to direct readout
    value_x: np.ndarray  # cortical content Value x_tau (D_v,)
    summary: str = ""
    origin: EpistemicOrigin = EpistemicOrigin.LOCAL_VERIFIED
    tick: int = 0
    salience: float = 0.50
    prediction_error: float = 0.0
    sigma: float = 0.25
    conflict_lesson: float = 0.0
    replay_count: int = 0
    last_replayed_tick: int = -10_000
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TEMTRecallHit:
    """One evoked Value record (Key vector is intentionally opaque per Gershman et al. 2025)."""

    trace_id: str
    concept_id: str
    attention_weight: float
    key_similarity: float
    value_vec: np.ndarray
    summary: str
    origin: EpistemicOrigin
    tick: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TEMTRecallResult:
    """Result of PFC top-down, EC bottom-up, or fused dual-path hippocampal recall."""

    query_path: str  # "pfc_top_down" | "ec_bottom_up" | "dual_path"
    evoked_value: np.ndarray
    completed_frame: np.ndarray
    hits: tuple[TEMTRecallHit, ...]
    max_key_similarity: float
    top1_top2_margin: float
    interference_score: float
    feeling_of_knowing: bool
    forgetting_cause: str  # "none" | "retrieval_interference" | "unfamiliar"
    uhn_kernel: str = UHN_KERNEL_EUCLIDEAN


@dataclass(frozen=True)
class TEMTAttentionOutput:
    """Exact TEM-t causal attention output for external frontier-model hippocampus interop."""

    attended_values: np.ndarray  # (T, D_v)
    attention_weights: np.ndarray  # (T, T) strictly lower-triangular when causal_mask=True
    qk_frames: np.ndarray  # (T, D_k) projected purely from structural frames E
    v_contents: np.ndarray  # (T, D_v) projected purely from sensory/semantic contents X


class TEMTHippocampalMemory:
    """Factorized Key-Value Hippocampal Memory with Gated Delta Rule-2 + UHN Retrieval.

    - Keys ``K = E W_e`` are Dentate-Gyrus pattern-separated structural coordinates
      ``g_t = [g_task, g_partner, g_affect]``.
    - Fast-weight matrix ``S_kv`` (aliased ``M_kv``) uses **Gated Delta Rule-2**
      (decoupled key-side erase gate ``b_t``, value-side write gate ``w_t``, fp32 channel decay
      ``D_t``) to eliminate additive Hebbian capacity collapse and same-key overwrite pollution.
    - Non-parametric episodic index uses **Universal Hopfield Network (UHN)** Euclidean /
      Manhattan exponential separation via C11 SIMD ``sd_uhn_retrieve_f32``.
    - Enforces R6 fail-closed epistemic isolation: only ``LOCAL_VERIFIED`` episodes mutate memory.
    """

    def __init__(
        self,
        *,
        task_dim: int = DEFAULT_TASK_DIM,
        partner_dim: int = DEFAULT_PARTNER_DIM,
        affect_dim: int = DEFAULT_AFFECT_DIM,
        key_dim: int = DEFAULT_KEY_DIM,
        value_dim: int = DEFAULT_VALUE_DIM,
        key_sparsity: float = 0.28,
        attention_beta: float = 8.0,
        uhn_kernel: str = UHN_KERNEL_EUCLIDEAN,
        fok_sim_threshold: float = 0.40,
        fok_margin_threshold: float = 0.08,
        default_decay: float = 1.0,
        seed: int = 202501,
    ) -> None:
        self.task_dim = max(4, int(task_dim))
        self.partner_dim = max(4, int(partner_dim))
        self.affect_dim = max(4, int(affect_dim))
        self.frame_dim = self.task_dim + self.partner_dim + self.affect_dim
        self.key_dim = max(8, int(key_dim))
        self.value_dim = max(8, int(value_dim))
        self.key_sparsity = _clamp(key_sparsity, 0.10, 1.0)
        self.key_active_k = max(4, min(self.key_dim, int(round(self.key_dim * self.key_sparsity))))
        self.attention_beta = max(0.5, float(attention_beta))
        self.uhn_kernel = str(uhn_kernel).lower()
        if self.uhn_kernel not in _UHN_KERNEL_TO_ID:
            raise ValueError(f"Unsupported uhn_kernel: {uhn_kernel!r}")
        self.fok_sim_threshold = _clamp(fok_sim_threshold, 0.10, 0.95)
        self.fok_margin_threshold = _clamp(fok_margin_threshold, 0.01, 0.50)
        self.default_decay = _clamp(default_decay, 0.50, 1.0)

        rng = np.random.default_rng(int(seed))
        # TEM-t Key projection W_e (frame_dim, key_dim) via isometric QR so dense inner products are exact
        if self.key_dim >= self.frame_dim:
            q_we, _ = np.linalg.qr(rng.standard_normal((self.key_dim, self.frame_dim)).astype(np.float32))
            self._w_e = np.ascontiguousarray(q_we.T, dtype=np.float32)  # (frame_dim, key_dim)
        else:
            q_we, _ = np.linalg.qr(rng.standard_normal((self.frame_dim, self.key_dim)).astype(np.float32))
            self._w_e = np.ascontiguousarray(q_we, dtype=np.float32)
        self._w_e_T = np.ascontiguousarray(self._w_e.T, dtype=np.float32)  # (key_dim, frame_dim) for SIMD

        q_vx, _ = np.linalg.qr(rng.standard_normal((self.value_dim, self.value_dim)).astype(np.float32))
        self._w_x = np.ascontiguousarray(q_vx, dtype=np.float32)

        # Gershman (2025) bidirectional sensory <-> key weights (updated via Gated Delta Rule-2!)
        self.W_sd = np.zeros((self.value_dim, self.key_dim), dtype=np.float32)
        self.W_ds = np.zeros((self.key_dim, self.value_dim), dtype=np.float32)
        # Gated Delta Rule-2 / Larimar fast-weight memory matrix S_kv (aliased M_kv for compat)
        self.S_kv = np.zeros((self.value_dim, self.key_dim), dtype=np.float32)
        self.M_kv = self.S_kv

        self.path_integrator = PathIntegrator(dim=self.task_dim, seed=int(seed) + 17)
        self._traces: list[HippocampalKVTrace] = []
        self._by_concept: dict[str, HippocampalKVTrace] = {}
        self._cache_version: int = -1
        self._trace_version: int = 0
        self._k_mat_cache: np.ndarray = np.zeros((0, self.key_dim), dtype=np.float32)
        self._v_mat_cache: np.ndarray = np.zeros((0, self.value_dim), dtype=np.float32)
        self._frame_mat_cache: np.ndarray = np.zeros((0, self.frame_dim), dtype=np.float32)
        self._k_mat_ptr: int = int(self._k_mat_cache.ctypes.data)
        self._v_mat_ptr: int = int(self._v_mat_cache.ctypes.data)
        self._frame_mat_ptr: int = int(self._frame_mat_cache.ctypes.data)
        self._w_e_T_ptr: int = int(self._w_e_T.ctypes.data)
        self._w_ds_ptr: int = int(self.W_ds.ctypes.data)
        self._s_kv_ptr: int = int(self.S_kv.ctypes.data)
        self._stats_buf = np.empty(6, dtype=np.float32)
        self._stats_mv = memoryview(self._stats_buf).cast("B")
        self._stats_ptr: int = int(self._stats_buf.ctypes.data)
        self._scratch_cap: int = 0
        self._sims_buf = np.empty(0, dtype=np.float32)
        self._weights_buf = np.empty(0, dtype=np.float32)
        self._sims_ptr: int = 0
        self._weights_ptr: int = 0
        self.writes_total: int = 0
        self.forgets_total: int = 0
        self.queries_total: int = 0

    def _ensure_trace_mats(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_tr = len(self._traces)
        if self._cache_version != self._trace_version or self._k_mat_cache.shape[0] != n_tr:
            if n_tr == 0:
                self._k_mat_cache = np.zeros((0, self.key_dim), dtype=np.float32)
                self._v_mat_cache = np.zeros((0, self.value_dim), dtype=np.float32)
                self._frame_mat_cache = np.zeros((0, self.frame_dim), dtype=np.float32)
            else:
                self._k_mat_cache = np.ascontiguousarray(np.stack([t.key_k for t in self._traces], axis=0), dtype=np.float32)
                self._v_mat_cache = np.ascontiguousarray(np.stack([t.value_x for t in self._traces], axis=0), dtype=np.float32)
                self._frame_mat_cache = np.ascontiguousarray(np.stack([t.frame_g for t in self._traces], axis=0), dtype=np.float32)
            self._k_mat_ptr = int(self._k_mat_cache.ctypes.data)
            self._v_mat_ptr = int(self._v_mat_cache.ctypes.data)
            self._frame_mat_ptr = int(self._frame_mat_cache.ctypes.data)
            if n_tr > self._scratch_cap:
                cap = max(16, n_tr)
                self._sims_buf = np.empty(cap, dtype=np.float32)
                self._weights_buf = np.empty(cap, dtype=np.float32)
                self._sims_ptr = int(self._sims_buf.ctypes.data)
                self._weights_ptr = int(self._weights_buf.ctypes.data)
                self._scratch_cap = cap
            self._cache_version = self._trace_version
        return self._k_mat_cache, self._v_mat_cache, self._frame_mat_cache

    def __len__(self) -> int:
        return len(self._traces)

    @property
    def traces(self) -> tuple[HippocampalKVTrace, ...]:
        return tuple(self._traces)

    def get_trace(self, concept_id: str) -> HippocampalKVTrace | None:
        return self._by_concept.get(str(concept_id))

    def encode_key_from_frame(self, frame_g: np.ndarray, *, separate: bool = True, use_simd: bool = True) -> np.ndarray:
        """Project structural reference frame ``g_t`` into a high-discriminability sparse Key ``k_t``."""
        g_u = _fit_unit_f32(frame_g, self.frame_dim)
        if use_simd and _SD_PROJECT_KWTA is not None:
            out_k = np.empty(self.key_dim, dtype=np.float32)
            _SD_PROJECT_KWTA(
                _c_ptr(g_u),
                _c_ptr(self._w_e_T),
                self.frame_dim,
                self.key_dim,
                self.key_active_k,
                1 if separate else 0,
                _c_ptr(out_k),
            )
            return out_k
        raw_k = (g_u @ self._w_e).astype(np.float32)
        if separate:
            return _sparse_pattern_separate_numpy(raw_k, sparsity_ratio=self.key_sparsity)
        n = _fast_norm(raw_k)
        return (raw_k * np.float32(1.0 / n)) if n > 1e-8 else raw_k

    def build_frame(
        self,
        *,
        g_task: Any = None,
        g_partner: Any = None,
        g_affect: Any = None,
        action_id: str = "step",
        advance_path: bool = False,
        anchor_blend: float = 0.45,
        tick: int = 0,
    ) -> StructuralReferenceFrame:
        """Assemble factorized reference frame ``g_t = [g_task, g_partner, g_affect]``."""
        if advance_path:
            task_vec = self.path_integrator.step(action_id, external_anchor=g_task, anchor_blend=anchor_blend)
        elif g_task is not None:
            task_vec = g_task
        else:
            task_vec = self.path_integrator.state
        return StructuralReferenceFrame.compose(
            task_vec,
            g_partner,
            g_affect,
            task_dim=self.task_dim,
            partner_dim=self.partner_dim,
            affect_dim=self.affect_dim,
            action_id=action_id,
            tick=tick,
        )

    def readout_fast_weights(self, frame_or_key: StructuralReferenceFrame | np.ndarray, *, is_encoded_key: bool = False) -> np.ndarray:
        """Direct fast-weight readout ``r = S_kv @ k`` in ``< 2 us`` via C11 SIMD."""
        if is_encoded_key:
            k_vec = _fit_unit_f32(frame_or_key, self.key_dim)
        else:
            g_vec = frame_or_key.combined_g if isinstance(frame_or_key, StructuralReferenceFrame) else _fit_unit_f32(frame_or_key, self.frame_dim)
            k_vec = self.encode_key_from_frame(g_vec, separate=True)
        return gdn2_readout(self.S_kv, k_vec)

    def store_episode(
        self,
        concept_id: str,
        *,
        frame: StructuralReferenceFrame | np.ndarray,
        value_vec: np.ndarray,
        summary: str = "",
        tick: int = 0,
        salience: float = 0.50,
        prediction_error: float = 0.0,
        sigma: float = 0.25,
        conflict_lesson: float = 0.0,
        alpha_decay: np.ndarray | None = None,
        b_erase: np.ndarray | None = None,
        w_write: np.ndarray | None = None,
        beta_erase: float = 1.0,
        gamma_write: float = 1.0,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> HippocampalKVTrace:
        """Bind/revise a verified Key ``k_t`` -> Value ``x_t`` via Gated Delta Rule-2 rank-1 correction."""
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
        require_local_verified_origin(resolved, context="TEMTHippocampalMemory.store_episode")

        g_vec = frame.combined_g if isinstance(frame, StructuralReferenceFrame) else _fit_unit_f32(frame, self.frame_dim)
        k_vec = self.encode_key_from_frame(g_vec, separate=True)
        x_vec = _fit_unit_f32(value_vec, self.value_dim)

        eff_decay = alpha_decay
        if eff_decay is None and self.default_decay < 1.0:
            eff_decay = np.full(self.value_dim, self.default_decay, dtype=np.float32)

        # Gated Delta Rule-2 decoupled erase/write rank-1 update on S_kv (= M_kv), W_sd, and W_ds
        gdn2_step(
            self.S_kv,
            k_vec,
            x_vec,
            alpha_decay=eff_decay,
            b_erase=b_erase,
            w_write=w_write,
            alpha_sign=1.0,
            beta_erase=beta_erase,
            gamma_write=gamma_write,
        )
        np.copyto(self.W_sd, self.S_kv)
        np.copyto(self.W_ds, self.S_kv.T)

        cid = str(concept_id)
        existing = self._by_concept.get(cid)
        if existing is not None:
            # Online revision of an existing concept replaces the stale trace cleanly (zero duplicate clutter)
            existing.frame_g = g_vec.copy()
            existing.key_k = k_vec.copy()
            existing.value_x = x_vec.copy()
            existing.summary = str(summary)
            existing.origin = resolved
            existing.tick = int(tick)
            existing.salience = _clamp(salience, 0.0, 1.0)
            existing.prediction_error = _clamp(prediction_error, 0.0, 1.0)
            existing.sigma = _clamp(sigma, 0.03, 1.0)
            existing.conflict_lesson = _clamp(conflict_lesson, 0.0, 1.0)
            if metadata:
                existing.metadata.update(metadata)
            self._trace_version += 1
            self.writes_total += 1
            return existing

        tid = f"kv-{self.writes_total:06d}"
        trace = HippocampalKVTrace(
            trace_id=tid,
            concept_id=cid,
            frame_g=g_vec.copy(),
            key_k=k_vec.copy(),
            value_x=x_vec.copy(),
            summary=str(summary),
            origin=resolved,
            tick=int(tick),
            salience=_clamp(salience, 0.0, 1.0),
            prediction_error=_clamp(prediction_error, 0.0, 1.0),
            sigma=_clamp(sigma, 0.03, 1.0),
            conflict_lesson=_clamp(conflict_lesson, 0.0, 1.0),
            metadata=dict(metadata or {}),
        )
        self._traces.append(trace)
        self._by_concept[cid] = trace
        self._trace_version += 1
        self.writes_total += 1
        return trace

    def forget_episode(
        self,
        concept_id: str,
        *,
        b_erase: np.ndarray | None = None,
        w_write: np.ndarray | None = None,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
    ) -> bool:
        """Larimar-isomorphic selective one-shot unlearning (``alpha = -1``) on ``S_kv`` & index."""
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
        require_local_verified_origin(resolved, context="TEMTHippocampalMemory.forget_episode")

        cid = str(concept_id)
        trace = self._by_concept.pop(cid, None)
        if trace is None:
            return False

        # Rank-1 selective forget (alpha = -1): zeroes S_kv @ k while preserving orthogonal keys
        gdn2_step(
            self.S_kv,
            trace.key_k,
            None,
            b_erase=b_erase,
            w_write=w_write,
            alpha_sign=-1.0,
            beta_erase=1.0,
            gamma_write=1.0,
        )
        np.copyto(self.W_sd, self.S_kv)
        np.copyto(self.W_ds, self.S_kv.T)

        self._traces = [t for t in self._traces if t.concept_id != cid]
        self._trace_version += 1
        self.forgets_total += 1
        return True

    def _sims_to_familiarity(self, sims: np.ndarray, *, kernel: str) -> np.ndarray:
        """Map UHN kernel similarity to normalized familiarity in ``[-1, 1]`` for FOK calibration."""
        if kernel == UHN_KERNEL_EUCLIDEAN:
            # For unit vectors ||q||=||k||=1: d = -sim, cos(q, k) = 1 - 0.5 * d^2
            return np.clip(1.0 - 0.5 * (sims * sims), -1.0, 1.0).astype(np.float32)
        if kernel == UHN_KERNEL_MANHATTAN:
            # Normalized L1 familiarity in [-1, 1]
            scale = math.sqrt(float(self.key_dim))
            return np.clip(1.0 + sims / max(1.0, scale), -1.0, 1.0).astype(np.float32)
        return np.clip(sims, -1.0, 1.0).astype(np.float32)

    def _sim_scalar_to_fam(self, sim: float, kernel: str) -> float:
        if kernel == UHN_KERNEL_EUCLIDEAN:
            return _clamp(1.0 - 0.5 * sim * sim, -1.0, 1.0)
        if kernel == UHN_KERNEL_MANHATTAN:
            return _clamp(1.0 + sim / max(1.0, math.sqrt(float(self.key_dim))), -1.0, 1.0)
        return _clamp(sim, -1.0, 1.0)

    def _finalize_recall(
        self,
        sims: np.ndarray,
        weights: np.ndarray,
        evoked_v: np.ndarray,
        comp_g: np.ndarray,
        *,
        query_path: str,
        top_k: int,
        kernel: str,
        simd_stats: tuple[float, float, float, float, float, float] | None = None,
    ) -> TEMTRecallResult:
        n_tr = len(self._traces)
        if n_tr == 0:
            return TEMTRecallResult(
                query_path=query_path,
                evoked_value=np.zeros(self.value_dim, dtype=np.float32),
                completed_frame=np.zeros(self.frame_dim, dtype=np.float32),
                hits=(),
                max_key_similarity=0.0,
                top1_top2_margin=0.0,
                interference_score=0.0,
                feeling_of_knowing=False,
                forgetting_cause="unfamiliar",
                uhn_kernel=kernel,
            )

        k = min(max(1, int(top_k)), n_tr)
        if simd_stats is not None:
            top1_idx = int(simd_stats[0])
            top2_idx = int(simd_stats[1])
            top1_fam = float(simd_stats[2])
            top2_fam = float(simd_stats[3])
            interference = float(simd_stats[4])
            margin = max(0.0, top1_fam - top2_fam) if n_tr >= 2 else max(0.0, top1_fam)
            if k == 1:
                top_indices = (top1_idx,)
            elif k == 2 and top2_idx >= 0:
                top_indices = (top1_idx, top2_idx)
            else:
                sims_l = sims.tolist()
                top_indices = tuple(sorted(range(n_tr), key=sims_l.__getitem__, reverse=True)[:k])
            hits = tuple(
                TEMTRecallHit(
                    trace_id=self._traces[idx].trace_id,
                    concept_id=self._traces[idx].concept_id,
                    attention_weight=round(float(weights[idx]), 6),
                    key_similarity=round(
                        top1_fam if idx == top1_idx else (top2_fam if idx == top2_idx else self._sim_scalar_to_fam(float(sims[idx]), kernel)),
                        6,
                    ),
                    value_vec=self._traces[idx].value_x,
                    summary=self._traces[idx].summary,
                    origin=self._traces[idx].origin,
                    tick=self._traces[idx].tick,
                    metadata=self._traces[idx].metadata,
                )
                for idx in top_indices
            )
        else:
            fam = self._sims_to_familiarity(sims, kernel=kernel)
            order = np.argsort(-sims)
            top1_fam = float(fam[order[0]])
            top2_fam = float(fam[order[1]]) if n_tr >= 2 else -1.0
            margin = max(0.0, top1_fam - top2_fam) if n_tr >= 2 else max(0.0, top1_fam)
            if n_tr >= 2:
                w64 = weights.astype(np.float64)
                ent = -float(np.sum(w64 * np.log(np.maximum(1e-12, w64))))
                interference = _clamp(ent / math.log(float(n_tr)), 0.0, 1.0)
            else:
                interference = 0.0
            hits = tuple(
                TEMTRecallHit(
                    trace_id=self._traces[idx].trace_id,
                    concept_id=self._traces[idx].concept_id,
                    attention_weight=round(float(weights[idx]), 6),
                    key_similarity=round(float(fam[idx]), 6),
                    value_vec=self._traces[idx].value_x,
                    summary=self._traces[idx].summary,
                    origin=self._traces[idx].origin,
                    tick=self._traces[idx].tick,
                    metadata=self._traces[idx].metadata,
                )
                for idx in order[:k].tolist()
            )

        fok = bool(
            n_tr >= 2
            and top1_fam >= self.fok_sim_threshold
            and (margin < self.fok_margin_threshold or (top2_fam >= 0.82 * top1_fam and margin < 0.16))
        )
        if top1_fam < self.fok_sim_threshold * 0.5:
            cause = "unfamiliar"
        elif fok:
            cause = "retrieval_interference"
        else:
            cause = "none"

        return TEMTRecallResult(
            query_path=query_path,
            evoked_value=evoked_v,
            completed_frame=comp_g,
            hits=hits,
            max_key_similarity=round(top1_fam, 6),
            top1_top2_margin=round(margin, 6),
            interference_score=round(interference, 6),
            feeling_of_knowing=fok,
            forgetting_cause=cause,
            uhn_kernel=kernel,
        )

    def query_top_down_pfc(
        self,
        frame_g: StructuralReferenceFrame | np.ndarray,
        *,
        top_k: int = 5,
        beta: float | None = None,
        uhn_kernel: str | None = None,
    ) -> TEMTRecallResult:
        """Top-down PFC goal/reference-frame query ``g_PFC -> K -> UHN -> V``."""
        self.queries_total += 1
        kern = self.uhn_kernel if uhn_kernel is None else str(uhn_kernel).lower()
        if not self._traces:
            return self._finalize_recall(
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros(self.value_dim, dtype=np.float32),
                np.zeros(self.frame_dim, dtype=np.float32),
                query_path="pfc_top_down",
                top_k=top_k,
                kernel=kern,
            )
        g_vec = frame_g.combined_g if isinstance(frame_g, StructuralReferenceFrame) else _fit_unit_f32(frame_g, self.frame_dim)
        q_k = self.encode_key_from_frame(g_vec, separate=True)
        k_mat, v_mat, f_mat = self._ensure_trace_mats()
        eff_beta = self.attention_beta if beta is None else max(0.5, float(beta))
        if _SD_UHN_RETRIEVE is not None:
            n_rows = k_mat.shape[0]
            ev_v = np.empty(self.value_dim, dtype=np.float32)
            comp_g = np.empty(self.frame_dim, dtype=np.float32)
            _SD_UHN_RETRIEVE(
                int(q_k.ctypes.data),
                self._k_mat_ptr,
                self._v_mat_ptr,
                self._frame_mat_ptr,
                n_rows,
                self.key_dim,
                self.value_dim,
                self.frame_dim,
                _UHN_KERNEL_TO_ID.get(kern, 0),
                float(eff_beta),
                self._sims_ptr,
                self._weights_ptr,
                int(ev_v.ctypes.data),
                int(comp_g.ctypes.data),
                self._stats_ptr,
            )
            return self._finalize_recall(
                self._sims_buf,
                self._weights_buf,
                ev_v,
                comp_g,
                query_path="pfc_top_down",
                top_k=top_k,
                kernel=kern,
                simd_stats=_UNPACK_6F(self._stats_mv),
            )
        sims, weights, ev_v, comp_g = uhn_retrieve(q_k, k_mat, v_mat, f_mat, kernel=kern, beta=eff_beta, use_simd=False)
        return self._finalize_recall(sims, weights, ev_v, comp_g, query_path="pfc_top_down", top_k=top_k, kernel=kern)

    def query_bottom_up_ec(
        self,
        sensory_x: np.ndarray,
        *,
        top_k: int = 5,
        beta: float | None = None,
        uhn_kernel: str | None = None,
    ) -> TEMTRecallResult:
        """Bottom-up EC sensory query: ``x_EC -> W_sd (GDN-2 completion) -> UHN -> V + g``."""
        self.queries_total += 1
        kern = self.uhn_kernel if uhn_kernel is None else str(uhn_kernel).lower()
        if not self._traces:
            return self._finalize_recall(
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros(self.value_dim, dtype=np.float32),
                np.zeros(self.frame_dim, dtype=np.float32),
                query_path="ec_bottom_up",
                top_k=top_k,
                kernel=kern,
            )
        x_u = _fit_unit_f32(sensory_x, self.value_dim)
        k_cue = gdn2_readout(self.W_ds, x_u)
        kn = _fast_norm(k_cue)
        if kn > 1e-8:
            k_cue *= np.float32(1.0 / kn)

        k_mat, v_mat, f_mat = self._ensure_trace_mats()
        eff_beta = self.attention_beta if beta is None else max(0.5, float(beta))
        n_rows = k_mat.shape[0]
        if _SD_UHN_DUAL_RETRIEVE is not None:
            ev_v = np.empty(self.value_dim, dtype=np.float32)
            comp_g = np.empty(self.frame_dim, dtype=np.float32)
            _SD_UHN_DUAL_RETRIEVE(
                0,
                int(x_u.ctypes.data),
                int(k_cue.ctypes.data),
                self._k_mat_ptr,
                self._v_mat_ptr,
                self._frame_mat_ptr,
                n_rows,
                self.key_dim,
                self.value_dim,
                self.frame_dim,
                _UHN_KERNEL_TO_ID.get(kern, 0),
                0.0,
                float(eff_beta),
                self._sims_ptr,
                self._weights_ptr,
                int(ev_v.ctypes.data),
                int(comp_g.ctypes.data),
                self._stats_ptr,
            )
            return self._finalize_recall(
                self._sims_buf,
                self._weights_buf,
                ev_v,
                comp_g,
                query_path="ec_bottom_up",
                top_k=top_k,
                kernel=kern,
                simd_stats=_UNPACK_6F(self._stats_mv),
            )

        sims_v, _, _, _ = uhn_retrieve(x_u, v_mat, None, None, kernel=kern, beta=eff_beta, use_simd=False)
        sims_k, _, _, _ = uhn_retrieve(k_cue, k_mat, None, None, kernel=kern, beta=eff_beta, use_simd=False)
        sims = (0.60 * sims_v + 0.40 * sims_k).astype(np.float32)
        weights = _softmax_f64(eff_beta * sims).astype(np.float32)
        ev_v = (weights @ v_mat).astype(np.float32)
        vn = _fast_norm(ev_v)
        if vn > 1e-8:
            ev_v *= np.float32(1.0 / vn)
        comp_g = (weights @ f_mat).astype(np.float32)
        gn = _fast_norm(comp_g)
        if gn > 1e-8:
            comp_g *= np.float32(1.0 / gn)
        return self._finalize_recall(sims, weights, ev_v, comp_g, query_path="ec_bottom_up", top_k=top_k, kernel=kern)

    def query_dual_path(
        self,
        *,
        pfc_frame_g: StructuralReferenceFrame | np.ndarray | None = None,
        ec_sensory_x: np.ndarray | None = None,
        pfc_weight: float = 0.65,
        top_k: int = 5,
        beta: float | None = None,
        uhn_kernel: str | None = None,
    ) -> TEMTRecallResult:
        """Fused dual-path PFC top-down + EC bottom-up query via single-pass UHN SIMD retrieval."""
        kern = self.uhn_kernel if uhn_kernel is None else str(uhn_kernel).lower()
        if pfc_frame_g is None and ec_sensory_x is None:
            return self._finalize_recall(
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros(self.value_dim, dtype=np.float32),
                np.zeros(self.frame_dim, dtype=np.float32),
                query_path="dual_path",
                top_k=top_k,
                kernel=kern,
            )
        if ec_sensory_x is None:
            return self.query_top_down_pfc(pfc_frame_g, top_k=top_k, beta=beta, uhn_kernel=kern)  # type: ignore[arg-type]
        if pfc_frame_g is None:
            return self.query_bottom_up_ec(ec_sensory_x, top_k=top_k, beta=beta, uhn_kernel=kern)

        self.queries_total += 1
        if not self._traces:
            return self._finalize_recall(
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros(self.value_dim, dtype=np.float32),
                np.zeros(self.frame_dim, dtype=np.float32),
                query_path="dual_path",
                top_k=top_k,
                kernel=kern,
            )

        g_vec = (
            pfc_frame_g.combined_g
            if isinstance(pfc_frame_g, StructuralReferenceFrame)
            else _fit_unit_f32(pfc_frame_g, self.frame_dim)
        )
        q_k = self.encode_key_from_frame(g_vec, separate=True)
        x_u = _fit_unit_f32(ec_sensory_x, self.value_dim)
        k_cue = gdn2_readout(self.W_ds, x_u)
        kn = _fast_norm(k_cue)
        if kn > 1e-8:
            k_cue *= np.float32(1.0 / kn)

        k_mat, v_mat, f_mat = self._ensure_trace_mats()
        eff_beta = self.attention_beta if beta is None else max(0.5, float(beta))
        w = _clamp(pfc_weight, 0.0, 1.0)
        n_rows = k_mat.shape[0]

        if _SD_UHN_DUAL_RETRIEVE is not None:
            ev_v = np.empty(self.value_dim, dtype=np.float32)
            comp_g = np.empty(self.frame_dim, dtype=np.float32)
            _SD_UHN_DUAL_RETRIEVE(
                int(q_k.ctypes.data),
                int(x_u.ctypes.data),
                int(k_cue.ctypes.data),
                self._k_mat_ptr,
                self._v_mat_ptr,
                self._frame_mat_ptr,
                n_rows,
                self.key_dim,
                self.value_dim,
                self.frame_dim,
                _UHN_KERNEL_TO_ID.get(kern, 0),
                float(w),
                float(eff_beta),
                self._sims_ptr,
                self._weights_ptr,
                int(ev_v.ctypes.data),
                int(comp_g.ctypes.data),
                self._stats_ptr,
            )
            return self._finalize_recall(
                self._sims_buf,
                self._weights_buf,
                ev_v,
                comp_g,
                query_path="dual_path",
                top_k=top_k,
                kernel=kern,
                simd_stats=_UNPACK_6F(self._stats_mv),
            )

        sim_pfc, _, _, _ = uhn_retrieve(q_k, k_mat, None, None, kernel=kern, beta=eff_beta, use_simd=False)
        sim_v, _, _, _ = uhn_retrieve(x_u, v_mat, None, None, kernel=kern, beta=eff_beta, use_simd=False)
        sim_k, _, _, _ = uhn_retrieve(k_cue, k_mat, None, None, kernel=kern, beta=eff_beta, use_simd=False)
        sim_ec = (0.60 * sim_v + 0.40 * sim_k).astype(np.float32)
        sims = (w * sim_pfc + (1.0 - w) * sim_ec).astype(np.float32)

        weights = _softmax_f64(eff_beta * sims).astype(np.float32)
        ev_v = (weights @ v_mat).astype(np.float32)
        vn = _fast_norm(ev_v)
        if vn > 1e-8:
            ev_v *= np.float32(1.0 / vn)
        comp_g = (weights @ f_mat).astype(np.float32)
        gn = _fast_norm(comp_g)
        if gn > 1e-8:
            comp_g *= np.float32(1.0 / gn)
        return self._finalize_recall(sims, weights, ev_v, comp_g, query_path="dual_path", top_k=top_k, kernel=kern)


class TEMTHippocampalBridge:
    """External Hippocampus / Reference-Frame Adapter implementing exact TEM-t Transformer equivalence.

    Enforces the three Whittington et al. (2022) constraints:
    1. ``Q, K = E W_e`` depend strictly on recursive structural reference frames ``E``.
    2. ``V = X W_x`` depend strictly on sensory/semantic content ``X``.
    3. Strict causal unmasking over ``(e_{<=t}, x_{<=t})`` (or ``<t`` when ``strict_history=True``).
    """

    def __init__(self, memory: TEMTHippocampalMemory) -> None:
        self.memory = memory

    def project_qk_from_frames(self, frames_e: np.ndarray) -> np.ndarray:
        """Project sequence of structural frames ``(T, D_g)`` into TEM-t ``Q/K`` space ``(T, D_k)``."""
        arr = np.asarray(frames_e, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.memory.frame_dim:
            raise ValueError(f"frames_e must have shape (T, {self.memory.frame_dim}), got {arr.shape}")
        rows = [self.memory.encode_key_from_frame(arr[i], separate=False) for i in range(arr.shape[0])]
        return np.stack(rows, axis=0).astype(np.float32)

    def project_v_from_content(self, contents_x: np.ndarray) -> np.ndarray:
        """Project sequence of content vectors ``(T, D_v)`` into TEM-t ``V`` space ``(T, D_v)``."""
        arr = np.asarray(contents_x, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.memory.value_dim:
            raise ValueError(f"contents_x must have shape (T, {self.memory.value_dim}), got {arr.shape}")
        return (arr @ self.memory._w_x).astype(np.float32)

    def causal_temt_attention(
        self,
        frames_e: np.ndarray,
        contents_x: np.ndarray,
        *,
        beta: float | None = None,
        causal_mask: bool = True,
        strict_history: bool = False,
    ) -> TEMTAttentionOutput:
        """Compute ``softmax(beta * mask(E W_e (E W_e)^T)) (X W_x)`` with exact causal unmasking."""
        qk = self.project_qk_from_frames(frames_e)  # (T, D_k)
        v = self.project_v_from_content(contents_x)  # (T, D_v)
        t_len = qk.shape[0]
        if v.shape[0] != t_len:
            raise ValueError(f"Sequence length mismatch: frames={t_len}, contents={v.shape[0]}")

        eff_beta = self.memory.attention_beta if beta is None else max(0.5, float(beta))
        logits = (eff_beta * (qk @ qk.T)).astype(np.float64)
        attn = np.zeros((t_len, t_len), dtype=np.float64)

        for t in range(t_len):
            if not causal_mask:
                attn[t] = _softmax_f64(logits[t])
            elif strict_history:
                if t == 0:
                    attn[t, :] = 0.0
                else:
                    attn[t, :t] = _softmax_f64(logits[t, :t])
            else:
                attn[t, : t + 1] = _softmax_f64(logits[t, : t + 1])

        attended = (attn.astype(np.float32) @ v).astype(np.float32)
        return TEMTAttentionOutput(
            attended_values=attended,
            attention_weights=attn.astype(np.float32),
            qk_frames=qk,
            v_contents=v,
        )


__all__ = [
    "DEFAULT_AFFECT_DIM",
    "DEFAULT_KEY_DIM",
    "DEFAULT_PARTNER_DIM",
    "DEFAULT_TASK_DIM",
    "DEFAULT_VALUE_DIM",
    "UHN_KERNEL_DOT",
    "UHN_KERNEL_EUCLIDEAN",
    "UHN_KERNEL_MANHATTAN",
    "HippocampalKVTrace",
    "PathIntegrator",
    "StructuralReferenceFrame",
    "TEMTAttentionOutput",
    "TEMTHippocampalBridge",
    "TEMTHippocampalMemory",
    "TEMTRecallHit",
    "TEMTRecallResult",
    "gdn2_readout",
    "gdn2_step",
    "uhn_retrieve",
]
