"""Factorized TEM-t Key-Value Hippocampal Memory & Dual-Path PFC/EC Query (PR-10).

Unifies two foundational neuroscience frameworks into SecDogie's zero-weight, zero-regex core:

1. **Key-Value Memory in the Brain (Gershman, Fiete & Irie, 2025; arXiv:2501.02950)**:
   - **Forgetting as Retrieval Interference**: persisted traces are never erased; failures arise
     from Key matching collisions, resolvable via disambiguating structural/affective cues.
   - **Strict Key / Value Decoupling**:
     * Hippocampus encodes sparse, high-discriminability **Keys** (pattern separation via k-WTA).
     * Neocortex encodes high-fidelity **Values** (semantic/sensory content ``x_t``).
     * Bidirectional Hebbian association weights across sensory/dense layers:
       ``W_sd = sum_n s_n^T d_n``, ``W_ds = sum_n d_n^T s_n``.
   - **Key Opacity & Feeling-of-Knowing (FOK)**: Keys cannot be read out as raw content;
     high query-key familiarity with low top-1/top-2 margin surfaces an explicit
     ``feeling_of_knowing`` / ``retrieval_interference`` diagnostic.
   - **Dual-Path Querying (PFC Top-Down + EC Bottom-Up)**: supports PFC goal/reference-frame
     queries, EC raw sensory-triggered pattern completion, and fused dual-path attention.

2. **TEM-t Hippocampal-Transformer Equivalence (Whittington et al., 2022; arXiv:2112.04035v2)**:
   - **Path-Integrated Structural Reference Frame**:
     ``g_t = [g_task(t), g_partner(t), g_affect(t)]`` evolves recursively via action transition
     matrices ``e_{t+1} = sigma(e_t W_a)`` rather than static 1D positional indices.
   - **Exact Causal TEM-t Attention Interface (``TEMTHippocampalBridge``)**:
     ``Q, K = E W_e`` (purely from reference frames ``g``), ``V = X W_x`` (purely from
     content ``x``), with causal unmasking over ``(e_{<t}, x_{<t})`` — providing a clean
     external hippocampus/reference-frame replacement interface for frontier models.

Red Lines R1–R6: pure Python/NumPy, zero regex, zero pixels, fail-closed ``EpistemicOrigin``.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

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


def _clamp(val: float, lo: float, hi: float) -> float:
    x = float(val)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _fast_norm(vec: np.ndarray) -> float:
    return math.sqrt(max(0.0, float(np.dot(vec, vec))))


def _fit_unit_f32(vec: Any, dim: int) -> np.ndarray:
    """Deterministically project or pad any finite vector into a unit ``float32`` vector of size ``dim``."""
    d = max(1, int(dim))
    if vec is None:
        return np.zeros(d, dtype=np.float32)
    arr = vec if (isinstance(vec, np.ndarray) and vec.dtype == np.float32 and vec.ndim == 1) else np.asarray(vec, dtype=np.float32).ravel()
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
        # Deterministic folded block projection preserving norm energy cleanly
        n_blocks = int(math.ceil(arr.size / float(d)))
        padded = np.zeros(n_blocks * d, dtype=np.float32)
        padded[: arr.size] = arr
        out = np.sum(padded.reshape(n_blocks, d), axis=0).astype(np.float32)
    else:
        out = np.zeros(d, dtype=np.float32)
        out[: arr.size] = arr
    n2 = float(np.dot(out, out))
    return (out * np.float32(1.0 / math.sqrt(n2))) if (math.isfinite(n2) and n2 > 1e-16) else np.zeros(d, dtype=np.float32)


def _sparse_pattern_separate(vec: np.ndarray, *, sparsity_ratio: float = 0.25) -> np.ndarray:
    """Dentate-Gyrus k-WTA pattern separation: sparsifies and unit-normalizes Key for discriminability."""
    d = vec.size
    if d == 0:
        return vec
    k = max(4, min(d, int(round(d * _clamp(sparsity_ratio, 0.08, 1.0)))))
    out = np.zeros(d, dtype=np.float32)
    top_idx = np.argpartition(np.abs(vec), -k)[-k:]
    out[top_idx] = vec[top_idx]
    n2 = float(np.dot(out, out))
    return (out * np.float32(1.0 / math.sqrt(n2))) if n2 > 1e-16 else vec.astype(np.float32)


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    if logits.size == 0:
        return np.zeros((0,), dtype=np.float64)
    shifted = logits.astype(np.float64) - float(np.max(logits))
    exps = np.exp(np.clip(shifted, -60.0, 0.0))
    return exps / max(1e-12, float(np.sum(exps)))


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
        rng = np.random.default_rng(self.seed)
        init = rng.standard_normal(self.dim).astype(np.float32)
        self._state = (init * np.float32(1.0 / max(1e-8, _fast_norm(init)))).astype(np.float32)

    @property
    def state(self) -> np.ndarray:
        return self._state.copy()

    def reset(self, seed_vec: Any | None = None) -> np.ndarray:
        if seed_vec is not None:
            u = _fit_unit_f32(seed_vec, self.dim)
            if _fast_norm(u) > 1e-8:
                self._state = u.copy()
                return self.state
        rng = np.random.default_rng(self.seed)
        init = rng.standard_normal(self.dim).astype(np.float32)
        self._state = (init * np.float32(1.0 / max(1e-8, _fast_norm(init)))).astype(np.float32)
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
        w_a = q.astype(np.float32)
        self._action_mats[aid] = w_a
        return w_a

    def step(
        self,
        action_id: str = "step",
        *,
        external_anchor: Any = None,
        anchor_blend: float = 0.0,
    ) -> np.ndarray:
        """Advance path-integrated structural coordinate ``e_{t+1} = norm(tanh(e_t W_a))``."""
        w_a = self.transition_matrix(action_id)
        nxt = np.tanh(self._state @ w_a).astype(np.float32)
        if external_anchor is not None and float(anchor_blend) > 0.0:
            anc = _fit_unit_f32(external_anchor, self.dim)
            if _fast_norm(anc) > 1e-8:
                b = _clamp(anchor_blend, 0.0, 1.0)
                nxt = (1.0 - b) * nxt + b * anc
        n2 = float(np.dot(nxt, nxt))
        if n2 > 1e-16:
            self._state = (nxt * np.float32(1.0 / math.sqrt(n2))).astype(np.float32)
        return self._state

    def peek_next(self, action_id: str = "step") -> np.ndarray:
        """Non-mutating one-step lookahead ``e_{t+1}`` for EVB Need planning."""
        w_a = self.transition_matrix(action_id)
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


@dataclass(frozen=True)
class TEMTAttentionOutput:
    """Exact TEM-t causal attention output for external frontier-model hippocampus interop."""

    attended_values: np.ndarray  # (T, D_v)
    attention_weights: np.ndarray  # (T, T) strictly lower-triangular when causal_mask=True
    qk_frames: np.ndarray  # (T, D_k) projected purely from structural frames E
    v_contents: np.ndarray  # (T, D_v) projected purely from sensory/semantic contents X


class TEMTHippocampalMemory:
    """Factorized Key-Value Hippocampal Memory implementing Gershman (2025) & TEM-t (2022).

    - Keys ``K = E W_e`` are pattern-separated structural coordinates ``g_t = [g_task, g_partner, g_affect]``.
    - Values ``V = X W_x`` are cortical content vectors ``x_t``.
    - Maintains bidirectional Hebbian association weights ``W_sd = sum(s^T d)`` & ``W_ds = sum(d^T s)``
      plus fast-weight binding ``M_kv = sum(x_tau k_tau^T)`` for Hopfield pattern completion.
    - Enforces R6 fail-closed epistemic isolation: only ``LOCAL_VERIFIED`` episodes enter memory.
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
        fok_sim_threshold: float = 0.40,
        fok_margin_threshold: float = 0.08,
        seed: int = 202501,
    ) -> None:
        self.task_dim = max(4, int(task_dim))
        self.partner_dim = max(4, int(partner_dim))
        self.affect_dim = max(4, int(affect_dim))
        self.frame_dim = self.task_dim + self.partner_dim + self.affect_dim
        self.key_dim = max(8, int(key_dim))
        self.value_dim = max(8, int(value_dim))
        self.key_sparsity = _clamp(key_sparsity, 0.10, 1.0)
        self.attention_beta = max(0.5, float(attention_beta))
        self.fok_sim_threshold = _clamp(fok_sim_threshold, 0.10, 0.95)
        self.fok_margin_threshold = _clamp(fok_margin_threshold, 0.01, 0.50)

        rng = np.random.default_rng(int(seed))
        # TEM-t Key projection W_e (frame_dim, key_dim) via isometric QR so dense inner products are exact
        if self.key_dim >= self.frame_dim:
            q_we, _ = np.linalg.qr(rng.standard_normal((self.key_dim, self.frame_dim)).astype(np.float32))
            self._w_e = q_we.T.astype(np.float32)  # (frame_dim, key_dim), W_e @ W_e.T == I
        else:
            q_we, _ = np.linalg.qr(rng.standard_normal((self.frame_dim, self.key_dim)).astype(np.float32))
            self._w_e = q_we.astype(np.float32)  # (frame_dim, key_dim), W_e.T @ W_e == I
        q_vx, _ = np.linalg.qr(rng.standard_normal((self.value_dim, self.value_dim)).astype(np.float32))
        self._w_x = q_vx.astype(np.float32)

        # Gershman (2025) bidirectional Hebbian sensory <-> dense/key weights: W_sd, W_ds
        self.W_sd = np.zeros((self.value_dim, self.key_dim), dtype=np.float32)
        self.W_ds = np.zeros((self.key_dim, self.value_dim), dtype=np.float32)
        # TEM-t Hebbian outer-product binding matrix M_kv = sum(x_tau k_tau^T)
        self.M_kv = np.zeros((self.value_dim, self.key_dim), dtype=np.float32)

        self.path_integrator = PathIntegrator(dim=self.task_dim, seed=int(seed) + 17)
        self._traces: list[HippocampalKVTrace] = []
        self._by_concept: dict[str, HippocampalKVTrace] = {}
        self._cache_len: int = -1
        self._k_mat_cache: np.ndarray = np.zeros((0, self.key_dim), dtype=np.float32)
        self._v_mat_cache: np.ndarray = np.zeros((0, self.value_dim), dtype=np.float32)
        self._frame_mat_cache: np.ndarray = np.zeros((0, self.frame_dim), dtype=np.float32)
        self.writes_total: int = 0
        self.queries_total: int = 0

    def _ensure_trace_mats(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_tr = len(self._traces)
        if self._cache_len != n_tr:
            if n_tr == 0:
                self._k_mat_cache = np.zeros((0, self.key_dim), dtype=np.float32)
                self._v_mat_cache = np.zeros((0, self.value_dim), dtype=np.float32)
                self._frame_mat_cache = np.zeros((0, self.frame_dim), dtype=np.float32)
            else:
                self._k_mat_cache = np.stack([t.key_k for t in self._traces], axis=0)
                self._v_mat_cache = np.stack([t.value_x for t in self._traces], axis=0)
                self._frame_mat_cache = np.stack([t.frame_g for t in self._traces], axis=0)
            self._cache_len = n_tr
        return self._k_mat_cache, self._v_mat_cache, self._frame_mat_cache

    def __len__(self) -> int:
        return len(self._traces)

    @property
    def traces(self) -> tuple[HippocampalKVTrace, ...]:
        return tuple(self._traces)

    def get_trace(self, concept_id: str) -> HippocampalKVTrace | None:
        return self._by_concept.get(str(concept_id))

    def encode_key_from_frame(self, frame_g: np.ndarray, *, separate: bool = True) -> np.ndarray:
        """Project structural reference frame ``g_t`` into a high-discriminability sparse Key ``k_t``."""
        g_u = _fit_unit_f32(frame_g, self.frame_dim)
        raw_k = (g_u @ self._w_e).astype(np.float32)
        if separate:
            return _sparse_pattern_separate(raw_k, sparsity_ratio=self.key_sparsity)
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
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> HippocampalKVTrace:
        """Bind a verified structural Key ``k_t`` to cortical content Value ``x_t`` via Hebbian outer product."""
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

        # Gershman (2025) bidirectional Hebbian updates: W_sd += s^T d, W_ds += d^T s
        self.W_sd += np.outer(x_vec, k_vec).astype(np.float32)
        self.W_ds += np.outer(k_vec, x_vec).astype(np.float32)
        # TEM-t Hebbian outer-product binding matrix M_kv += x k^T
        self.M_kv += np.outer(x_vec, k_vec).astype(np.float32)

        tid = f"kv-{self.writes_total:06d}"
        trace = HippocampalKVTrace(
            trace_id=tid,
            concept_id=str(concept_id),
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
        self._by_concept[trace.concept_id] = trace
        self._cache_len = -1
        self.writes_total += 1
        return trace

    def _assemble_recall(
        self,
        sims: np.ndarray,
        *,
        query_path: str,
        top_k: int,
        beta: float | None = None,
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
            )

        eff_beta = self.attention_beta if beta is None else max(0.5, float(beta))
        weights = _softmax_f64(eff_beta * sims)

        # Evoked Value & completed structural Frame via continuous Hopfield / TEM-t softmax readout
        _k_mat, val_mat, frame_mat = self._ensure_trace_mats()
        w32 = weights.astype(np.float32)
        evoked_v = (w32 @ val_mat).astype(np.float32)
        vn = _fast_norm(evoked_v)
        if vn > 1e-8:
            evoked_v *= np.float32(1.0 / vn)
        comp_g = (w32 @ frame_mat).astype(np.float32)
        gn = _fast_norm(comp_g)
        if gn > 1e-8:
            comp_g *= np.float32(1.0 / gn)

        order = np.argsort(-sims)
        top1_sim = float(sims[order[0]])
        top2_sim = float(sims[order[1]]) if n_tr >= 2 else -1.0
        margin = max(0.0, top1_sim - top2_sim) if n_tr >= 2 else max(0.0, top1_sim)

        # Normalized Shannon entropy of attention weights measures retrieval interference
        if n_tr >= 2:
            ent = -float(np.sum(weights * np.log(np.maximum(1e-12, weights))))
            interference = _clamp(ent / math.log(float(n_tr)), 0.0, 1.0)
        else:
            interference = 0.0

        # Gershman (2025) Feeling-of-Knowing: high familiarity + narrow margin (Key collision!)
        fok = bool(n_tr >= 2 and top1_sim >= self.fok_sim_threshold and margin < self.fok_margin_threshold)
        if top1_sim < self.fok_sim_threshold * 0.5:
            cause = "unfamiliar"
        elif fok:
            cause = "retrieval_interference"
        else:
            cause = "none"

        k = min(max(1, int(top_k)), n_tr)
        hits = tuple(
            TEMTRecallHit(
                trace_id=self._traces[idx].trace_id,
                concept_id=self._traces[idx].concept_id,
                attention_weight=round(float(weights[idx]), 6),
                key_similarity=round(float(sims[idx]), 6),
                value_vec=self._traces[idx].value_x.copy(),
                summary=self._traces[idx].summary,
                origin=self._traces[idx].origin,
                tick=self._traces[idx].tick,
                metadata=dict(self._traces[idx].metadata),
            )
            for idx in order[:k].tolist()
        )
        return TEMTRecallResult(
            query_path=query_path,
            evoked_value=evoked_v,
            completed_frame=comp_g,
            hits=hits,
            max_key_similarity=round(top1_sim, 6),
            top1_top2_margin=round(margin, 6),
            interference_score=round(interference, 6),
            feeling_of_knowing=fok,
            forgetting_cause=cause,
        )

    def query_top_down_pfc(
        self,
        frame_g: StructuralReferenceFrame | np.ndarray,
        *,
        top_k: int = 5,
        beta: float | None = None,
    ) -> TEMTRecallResult:
        """Top-down PFC goal/reference-frame query ``g_PFC -> K -> V``."""
        self.queries_total += 1
        if not self._traces:
            return self._assemble_recall(np.zeros((0,), dtype=np.float32), query_path="pfc_top_down", top_k=top_k, beta=beta)
        g_vec = frame_g.combined_g if isinstance(frame_g, StructuralReferenceFrame) else _fit_unit_f32(frame_g, self.frame_dim)
        q_k = self.encode_key_from_frame(g_vec, separate=True)
        k_mat, _v_mat, _f_mat = self._ensure_trace_mats()
        sims = (k_mat @ q_k).astype(np.float32)
        return self._assemble_recall(sims, query_path="pfc_top_down", top_k=top_k, beta=beta)

    def query_bottom_up_ec(
        self,
        sensory_x: np.ndarray,
        *,
        top_k: int = 5,
        beta: float | None = None,
    ) -> TEMTRecallResult:
        """Bottom-up EC sensory query: ``x_EC -> W_sd (Hebbian completion) -> K -> V + g``."""
        self.queries_total += 1
        if not self._traces:
            return self._assemble_recall(np.zeros((0,), dtype=np.float32), query_path="ec_bottom_up", top_k=top_k, beta=beta)
        x_u = _fit_unit_f32(sensory_x, self.value_dim)
        # Hebbian sensory-to-key pattern completion via W_sd (s @ W_sd -> dense Key cue)
        k_cue = (x_u @ self.W_sd).astype(np.float32)
        kn = _fast_norm(k_cue)
        if kn > 1e-8:
            k_cue *= np.float32(1.0 / kn)
        k_mat, v_mat, _f_mat = self._ensure_trace_mats()
        # Combine direct content similarity & Hebbian completed-key similarity
        sims = (0.60 * (v_mat @ x_u) + 0.40 * (k_mat @ k_cue)).astype(np.float32)
        return self._assemble_recall(sims, query_path="ec_bottom_up", top_k=top_k, beta=beta)

    def query_dual_path(
        self,
        *,
        pfc_frame_g: StructuralReferenceFrame | np.ndarray | None = None,
        ec_sensory_x: np.ndarray | None = None,
        pfc_weight: float = 0.65,
        top_k: int = 5,
        beta: float | None = None,
    ) -> TEMTRecallResult:
        """Fused dual-path PFC top-down + EC bottom-up query integrated via self-attention."""
        if pfc_frame_g is None and ec_sensory_x is None:
            return self._assemble_recall(np.zeros((0,), dtype=np.float32), query_path="dual_path", top_k=top_k, beta=beta)
        if ec_sensory_x is None:
            return self.query_top_down_pfc(pfc_frame_g, top_k=top_k, beta=beta)  # type: ignore[arg-type]
        if pfc_frame_g is None:
            return self.query_bottom_up_ec(ec_sensory_x, top_k=top_k, beta=beta)

        self.queries_total += 1
        if not self._traces:
            return self._assemble_recall(np.zeros((0,), dtype=np.float32), query_path="dual_path", top_k=top_k, beta=beta)

        g_vec = (
            pfc_frame_g.combined_g
            if isinstance(pfc_frame_g, StructuralReferenceFrame)
            else _fit_unit_f32(pfc_frame_g, self.frame_dim)
        )
        q_k = self.encode_key_from_frame(g_vec, separate=True)
        x_u = _fit_unit_f32(ec_sensory_x, self.value_dim)
        k_cue = (x_u @ self.W_sd).astype(np.float32)
        kn = _fast_norm(k_cue)
        if kn > 1e-8:
            k_cue *= np.float32(1.0 / kn)

        k_mat, v_mat, _f_mat = self._ensure_trace_mats()
        sim_pfc = (k_mat @ q_k).astype(np.float32)
        sim_ec = (0.60 * (v_mat @ x_u) + 0.40 * (k_mat @ k_cue)).astype(np.float32)
        w = _clamp(pfc_weight, 0.0, 1.0)
        sims = (w * sim_pfc + (1.0 - w) * sim_ec).astype(np.float32)
        return self._assemble_recall(sims, query_path="dual_path", top_k=top_k, beta=beta)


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
    "HippocampalKVTrace",
    "PathIntegrator",
    "StructuralReferenceFrame",
    "TEMTAttentionOutput",
    "TEMTHippocampalBridge",
    "TEMTHippocampalMemory",
    "TEMTRecallHit",
    "TEMTRecallResult",
]
