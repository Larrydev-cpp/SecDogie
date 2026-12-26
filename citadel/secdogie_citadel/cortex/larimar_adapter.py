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
from dataclasses import dataclass
from typing import Any

import numpy as np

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

        self.writes_total: int = 0
        self.forgets_total: int = 0
        self.readouts_total: int = 0

    @property
    def memory_matrix(self) -> np.ndarray:
        """Shared Gated Delta Rule-2 / Larimar episodic matrix ``M`` of shape ``(value_dim, key_dim)``."""
        return self.memory.S_kv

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
        use_simd: bool = True,
    ) -> LarimarInjectionResult:
        """Inject ``Z_readout = M @ W`` into external Transformer decoder hidden state ``h_decoder``."""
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
        h_out = (h_arr + np.float32(eff_g) * proj).astype(np.float32)
        return LarimarInjectionResult(
            hidden_out=h_out,
            z_readout=z_out,
            readout_norm=round(r_norm, 6),
            effective_gate=round(eff_g, 6),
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
            "matrix_frobenius_norm": round(float(np.linalg.norm(self.memory.S_kv)), 6),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
        }


__all__ = [
    "LarimarForgetReceipt",
    "LarimarInjectionResult",
    "LarimarMemoryAdapter",
    "LarimarWriteReceipt",
]
