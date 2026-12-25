"""Dynamic Coordinate Memory Manifold (PR-9 Pillar 1).

Upgrades static write-once ``SDMEM001`` coordinate points into a physically grounded
particle manifold on the unit hypersphere :math:`\\mathbb{S}^{D-1}`:

1. **Particle State ``(p_i(t), v_i(t), sigma_i(t))``**:
   - ``position`` ``p_i(t)``: unit coordinate vector in :math:`\\mathbb{S}^{D-1}`.
   - ``velocity`` ``v_i(t)``: damped tangent drift velocity.
   - ``sigma`` ``sigma_i(t)``: bounded uncertainty / confidence radius.
   - Verified co-activation induces tangent gravitational attraction (attractor merging)
     and contracts ``sigma_i``.
   - ``HARD_CONTRADICTION`` or falsification induces orthogonal tangent repulsion and
     expands ``sigma_i``.

2. **Dynamic Low-Rank Metric ``M(t)`` (strictly :math:`O(DK)`)**:
   .. math::

       M(t) = \\alpha_{\\text{iso}} I_D + \\sum_{k=1}^{K} w_k(t)\\, u_k(t) u_k(t)^\\top

   modulated by the active ``TASK_LANE`` centroid and continuous affective focus gain,
   elevating context-relevant memory topography without ever materializing a :math:`D \\times D`
   matrix.

3. **Retrieval-Induced Reconsolidation Window**:
   Recalled memories open a bounded plasticity window ``[t_recall, t_recall + W]`` whose
   duration and step size are modulated by affective arousal gain. Only ``EpistemicOrigin.LOCAL_VERIFIED``
   feedback (passing ``enforce_epistemic_write_barrier``) may update coordinates inside the
   open window; unverified ``USER_CLAIM`` / ``EXTERNAL_WEB`` / ``INTERNAL_SIM`` / ``QUARANTINED``
   origins are rejected fail-closed with exact ``0.0`` mutation.

Red Lines R1–R6: pure Python/NumPy, zero regex, zero pixels, fail-closed provenance.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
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

MAX_METRIC_RANK_K = 8
DEFAULT_SIGMA_INIT = 0.25
SIGMA_MIN = 0.03
SIGMA_MAX = 1.00
DEFAULT_RECONSOLIDATION_WINDOW = 6


def _clamp(val: float, lo: float, hi: float) -> float:
    x = float(val)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def _as_unit_f32(vec: Any, dim: int | None = None) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    if dim is not None and arr.size != int(dim):
        raise ValueError(f"Expected vector dim {dim}, got {arr.size}")
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("Vector must be non-empty and strictly finite")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        raise ValueError("Vector norm must be strictly positive")
    return (arr / norm).astype(np.float32)


def _deterministic_orthogonal_unit(p: np.ndarray) -> np.ndarray:
    """Construct a deterministic unit vector strictly orthogonal to unit vector ``p``."""
    d = p.size
    e = np.zeros(d, dtype=np.float32)
    min_idx = int(np.argmin(np.abs(p)))
    e[min_idx] = 1.0
    orth = e - float(np.dot(e, p)) * p
    n = float(np.linalg.norm(orth))
    if n <= 1e-8:
        e[min_idx] = 0.0
        e[(min_idx + 1) % d] = 1.0
        orth = e - float(np.dot(e, p)) * p
        n = max(1e-8, float(np.linalg.norm(orth)))
    return (orth / n).astype(np.float32)


def _clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    lim = max(1e-6, float(max_norm))
    n = float(np.linalg.norm(v))
    if n <= lim:
        return v
    return (v * (lim / n)).astype(np.float32)


@dataclass
class DynamicCoordinateNode:
    """Particle coordinate node ``(p_i(t), v_i(t), sigma_i(t))`` on the unit hypersphere."""

    concept_id: str
    position: np.ndarray
    velocity: np.ndarray
    sigma: float = DEFAULT_SIGMA_INIT
    salience: float = 1.0
    origin: EpistemicOrigin = EpistemicOrigin.LOCAL_VERIFIED
    created_tick: int = 0
    last_updated_tick: int = 0
    last_recalled_tick: int = -10_000
    reconsolidation_until_tick: int = -10_000
    reconsolidation_count: int = 0
    contradiction_count: int = 0
    taint_local_private: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.position = _as_unit_f32(self.position)
        vel = np.asarray(self.velocity, dtype=np.float32).ravel()
        if vel.size != self.position.size:
            raise ValueError(f"Velocity dim {vel.size} must match position dim {self.position.size}")
        self.velocity = vel.copy()
        self.sigma = _clamp(self.sigma, SIGMA_MIN, SIGMA_MAX)

    def in_reconsolidation_window(self, current_tick: int) -> bool:
        return int(current_tick) <= int(self.reconsolidation_until_tick) and int(self.last_recalled_tick) >= 0

    def open_reconsolidation_window(self, current_tick: int, *, window_ticks: int) -> None:
        t = int(current_tick)
        w = max(1, int(window_ticks))
        self.last_recalled_tick = t
        self.reconsolidation_until_tick = max(int(self.reconsolidation_until_tick), t + w)

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "dim": int(self.position.size),
            "sigma": round(float(self.sigma), 6),
            "salience": round(float(self.salience), 6),
            "velocity_norm": round(float(np.linalg.norm(self.velocity)), 6),
            "origin": self.origin.name,
            "last_recalled_tick": int(self.last_recalled_tick),
            "reconsolidation_until_tick": int(self.reconsolidation_until_tick),
            "reconsolidation_count": int(self.reconsolidation_count),
            "contradiction_count": int(self.contradiction_count),
            "taint_local_private": int(self.taint_local_private),
            "taint_flags": TAINT_LOCAL_PRIVATE if int(self.taint_local_private) == 1 else 0,
        }


@dataclass(frozen=True)
class DynamicLowRankMetric:
    """Context- and affect-modulated SPD metric ``M(t) = alpha_iso * I + U^T diag(w) U`` in ``O(DK)``.

    Rows of ``basis`` (shape ``(K, D)``, ``K <= 8``) are orthonormal float32 vectors.
    ``weights`` (shape ``(K,)``) are non-negative anisotropic directional gains.
    """

    dim: int
    basis: np.ndarray  # shape (K, D), float32, orthonormal rows
    weights: np.ndarray  # shape (K,), float32, >= 0
    alpha_iso: float = 1.0

    def __post_init__(self) -> None:
        if self.alpha_iso <= 0.0:
            raise ValueError("alpha_iso must be strictly positive")
        b = np.asarray(self.basis, dtype=np.float32)
        w = np.asarray(self.weights, dtype=np.float32).ravel()
        if b.ndim != 2 or b.shape[1] != int(self.dim):
            raise ValueError(f"basis must have shape (K, {self.dim}), got {b.shape}")
        if b.shape[0] > MAX_METRIC_RANK_K:
            raise ValueError(f"basis rank K={b.shape[0]} exceeds MAX_METRIC_RANK_K={MAX_METRIC_RANK_K}")
        if w.size != b.shape[0]:
            raise ValueError(f"weights size {w.size} must match basis rows {b.shape[0]}")
        if np.any(w < 0.0):
            raise ValueError("Metric weights must be non-negative")

    @classmethod
    def isotropic(cls, dim: int, *, alpha_iso: float = 1.0) -> DynamicLowRankMetric:
        return cls(
            dim=int(dim),
            basis=np.zeros((0, int(dim)), dtype=np.float32),
            weights=np.zeros((0,), dtype=np.float32),
            alpha_iso=float(alpha_iso),
        )

    @classmethod
    def from_focus_directions(
        cls,
        directions: Sequence[np.ndarray],
        *,
        dim: int,
        focus_gain: float = 1.0,
        alpha_iso: float = 1.0,
        decay: float = 0.65,
    ) -> DynamicLowRankMetric:
        """Build an orthonormal low-rank SPD metric from active task/focus directions via Gram-Schmidt."""
        d = int(dim)
        gain = max(0.0, float(focus_gain))
        ortho_rows: list[np.ndarray] = []
        raw_weights: list[float] = []
        cur_w = gain
        for raw_dir in directions:
            if len(ortho_rows) >= MAX_METRIC_RANK_K:
                break
            arr = np.asarray(raw_dir, dtype=np.float32).ravel()
            if arr.size != d or not bool(np.all(np.isfinite(arr))):
                continue
            v = arr.copy()
            for prev in ortho_rows:
                v = v - float(np.dot(v, prev)) * prev
            n = float(np.linalg.norm(v))
            if n <= 1e-6:
                continue
            ortho_rows.append((v / n).astype(np.float32))
            raw_weights.append(cur_w)
            cur_w *= _clamp(decay, 0.1, 1.0)

        if not ortho_rows:
            return cls.isotropic(d, alpha_iso=alpha_iso)
        return cls(
            dim=d,
            basis=np.stack(ortho_rows, axis=0).astype(np.float32),
            weights=np.asarray(raw_weights, dtype=np.float32),
            alpha_iso=float(alpha_iso),
        )

    def inner_product(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute ``x^T M(t) y`` in ``O(DK)`` without forming ``M(t)``."""
        xa = np.asarray(x, dtype=np.float32).ravel()
        ya = np.asarray(y, dtype=np.float32).ravel()
        base = float(self.alpha_iso) * float(np.dot(xa, ya))
        if self.basis.shape[0] == 0:
            return base
        px = self.basis @ xa
        py = self.basis @ ya
        return base + float(np.dot(self.weights, px * py))

    def norm(self, x: np.ndarray) -> float:
        val = self.inner_product(x, x)
        return math.sqrt(max(0.0, val))

    def distance(self, q: np.ndarray, p: np.ndarray) -> float:
        """Compute Mahalanobis/Riemannian metric distance ``sqrt((q - p)^T M(t) (q - p))`` in ``O(DK)``."""
        diff = np.asarray(q, dtype=np.float32).ravel() - np.asarray(p, dtype=np.float32).ravel()
        return self.norm(diff)

    def similarity(self, q: np.ndarray, p: np.ndarray) -> float:
        """Metric cosine similarity ``<q, p>_{M(t)} / (||q||_{M(t)} ||p||_{M(t)})``."""
        nq = self.norm(q)
        np_ = self.norm(p)
        if nq <= 1e-8 or np_ <= 1e-8:
            return 0.0
        return _clamp(self.inner_product(q, p) / (nq * np_), -1.0, 1.0)

    def batch_similarity_and_distance(
        self,
        q: np.ndarray,
        positions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized ``O(NDK)`` similarity & distance between query ``q (D,)`` and ``positions (N, D)``."""
        qa = np.asarray(q, dtype=np.float32).ravel()
        pos = np.asarray(positions, dtype=np.float32)
        if pos.size == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        iso = float(self.alpha_iso)
        q_dot_p = pos @ qa  # (N,)
        q_norm2_euc = float(np.dot(qa, qa))
        p_norm2_euc = np.einsum("ij,ij->i", pos, pos)

        if self.basis.shape[0] == 0:
            inner = iso * q_dot_p
            q_n2 = iso * q_norm2_euc
            p_n2 = iso * p_norm2_euc
        else:
            pq = self.basis @ qa  # (K,)
            pp = pos @ self.basis.T  # (N, K)
            wpq = self.weights * pq  # (K,)
            inner = iso * q_dot_p + (pp @ wpq)
            q_n2 = iso * q_norm2_euc + float(np.dot(self.weights, pq * pq))
            p_n2 = iso * p_norm2_euc + ((pp * pp) @ self.weights)

        denom = np.sqrt(np.maximum(1e-12, q_n2 * np.maximum(1e-12, p_n2)))
        sims = np.clip(inner / denom, -1.0, 1.0).astype(np.float32)
        dist2 = np.maximum(0.0, q_n2 + p_n2 - 2.0 * inner)
        dists = np.sqrt(dist2).astype(np.float32)
        return sims, dists


@dataclass(frozen=True)
class DynamicRecallHit:
    """One dynamically scored memory coordinate hit from ``DynamicCoordinateManifold.query()``."""

    concept_id: str
    score: float
    metric_similarity: float
    cosine_similarity: float
    metric_distance: float
    sigma: float
    salience: float
    reconsolidation_open: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReconsolidationResult:
    """Outcome of attempting retrieval-induced coordinate reconsolidation on a memory node."""

    concept_id: str
    updated: bool
    reason: str
    position_shift_norm: float = 0.0
    sigma_before: float = 0.0
    sigma_after: float = 0.0
    reconsolidation_count: int = 0


class DynamicCoordinateManifold:
    """Particle-dynamics coordinate memory with ``O(DK)`` dynamic metric and reconsolidation."""

    def __init__(
        self,
        *,
        dim: int = 64,
        velocity_damping: float = 0.65,
        max_step_norm: float = 0.35,
        base_reconsolidation_window: int = DEFAULT_RECONSOLIDATION_WINDOW,
        base_reconsolidation_lr: float = 0.16,
    ) -> None:
        self.dim = max(2, int(dim))
        self.velocity_damping = _clamp(velocity_damping, 0.0, 0.98)
        self.max_step_norm = _clamp(max_step_norm, 0.02, 0.80)
        self.base_reconsolidation_window = max(1, int(base_reconsolidation_window))
        self.base_reconsolidation_lr = _clamp(base_reconsolidation_lr, 0.01, 0.50)
        self._nodes: dict[str, DynamicCoordinateNode] = {}
        self.active_metric: DynamicLowRankMetric = DynamicLowRankMetric.isotropic(self.dim)
        self.attraction_steps: int = 0
        self.repulsion_steps: int = 0
        self.reconsolidation_steps: int = 0

    def __len__(self) -> int:
        return len(self._nodes)

    def get_node(self, concept_id: str) -> DynamicCoordinateNode | None:
        return self._nodes.get(str(concept_id))

    def concept_ids(self) -> tuple[str, ...]:
        return tuple(self._nodes.keys())

    def set_focus_metric(
        self,
        focus_directions: Sequence[np.ndarray],
        *,
        focus_gain: float = 1.0,
        alpha_iso: float = 1.0,
    ) -> DynamicLowRankMetric:
        """Update the active ``O(DK)`` low-rank retrieval metric from current task & affective focus."""
        self.active_metric = DynamicLowRankMetric.from_focus_directions(
            focus_directions,
            dim=self.dim,
            focus_gain=focus_gain,
            alpha_iso=alpha_iso,
        )
        return self.active_metric

    def _guard_verified_mutation(
        self,
        origin: EpistemicOrigin | int,
        *,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
        context: str = "DynamicCoordinateManifold",
    ) -> EpistemicOrigin:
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
        require_local_verified_origin(resolved, context=context)
        return resolved

    def insert_node(
        self,
        concept_id: str,
        coord_vec: np.ndarray,
        *,
        sigma: float = DEFAULT_SIGMA_INIT,
        salience: float = 1.0,
        tick: int = 0,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
        taint_local_private: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> DynamicCoordinateNode:
        """Insert or update a verified particle coordinate node (fail-closed on non-LOCAL_VERIFIED)."""
        resolved = self._guard_verified_mutation(
            origin,
            attestation=attestation,
            write_barrier=write_barrier,
            identity_or_seed=identity_or_seed,
            context="DynamicCoordinateManifold.insert_node",
        )
        pos = _as_unit_f32(coord_vec, dim=self.dim)
        cid = str(concept_id)
        existing = self._nodes.get(cid)
        if existing is not None:
            existing.position = pos
            existing.sigma = _clamp(sigma, SIGMA_MIN, SIGMA_MAX)
            existing.salience = max(0.0, float(salience))
            existing.last_updated_tick = int(tick)
            if metadata:
                existing.metadata.update(metadata)
            return existing
        node = DynamicCoordinateNode(
            concept_id=cid,
            position=pos,
            velocity=np.zeros(self.dim, dtype=np.float32),
            sigma=_clamp(sigma, SIGMA_MIN, SIGMA_MAX),
            salience=max(0.0, float(salience)),
            origin=resolved,
            created_tick=int(tick),
            last_updated_tick=int(tick),
            taint_local_private=1 if int(taint_local_private) == 1 else 0,
            metadata=dict(metadata or {}),
        )
        self._nodes[cid] = node
        return node

    def _step_particle_tangent(
        self,
        node: DynamicCoordinateNode,
        tangent_force: np.ndarray,
        *,
        lr: float,
        tick: int,
    ) -> float:
        old_pos = node.position.copy()
        # Project velocity + force strictly into tangent space T_p S^{D-1}
        vel = self.velocity_damping * node.velocity + float(lr) * tangent_force
        vel = vel - float(np.dot(vel, old_pos)) * old_pos
        step = _clip_norm(vel, self.max_step_norm)
        moved = old_pos + step
        norm = float(np.linalg.norm(moved))
        if norm > 1e-8:
            new_pos = (moved / norm).astype(np.float32)
        else:
            new_pos = old_pos
        # Parallel-transport damped residual velocity to new tangent plane
        node.position = new_pos
        node.velocity = (step - float(np.dot(step, new_pos)) * new_pos).astype(np.float32)
        node.last_updated_tick = int(tick)
        return float(np.linalg.norm(new_pos - old_pos))

    def apply_verified_attraction(
        self,
        concept_a: str,
        concept_b: str,
        *,
        tick: int = 0,
        strength: float = 0.20,
        arousal_gain: float = 1.0,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
    ) -> tuple[float, float]:
        """Pull two co-activated verified coordinates closer along the hypersphere & tighten ``sigma``."""
        self._guard_verified_mutation(
            origin,
            attestation=attestation,
            write_barrier=write_barrier,
            identity_or_seed=identity_or_seed,
            context="DynamicCoordinateManifold.apply_verified_attraction",
        )
        na = self._nodes.get(str(concept_a))
        nb = self._nodes.get(str(concept_b))
        if na is None or nb is None:
            raise KeyError(f"Unknown concept(s) for attraction: {concept_a!r}, {concept_b!r}")
        if na is nb:
            return 1.0, 1.0

        cos_before = float(np.dot(na.position, nb.position))
        eff_lr = _clamp(float(strength) * _clamp(arousal_gain, 0.3, 2.5), 0.01, 0.45)

        pa = na.position.copy()
        pb = nb.position.copy()
        force_a = pb - float(np.dot(pb, pa)) * pa
        force_b = pa - float(np.dot(pa, pb)) * pb
        if float(np.linalg.norm(force_a)) <= 1e-8 and cos_before < -0.99:
            orth = _deterministic_orthogonal_unit(pa)
            force_a = orth
            force_b = -orth

        self._step_particle_tangent(na, force_a, lr=eff_lr, tick=tick)
        self._step_particle_tangent(nb, force_b, lr=eff_lr, tick=tick)

        # Mutual verified corroboration contracts uncertainty radii
        shrink = _clamp(0.12 * _clamp(arousal_gain, 0.4, 2.0), 0.02, 0.30)
        na.sigma = _clamp(na.sigma * (1.0 - shrink), SIGMA_MIN, SIGMA_MAX)
        nb.sigma = _clamp(nb.sigma * (1.0 - shrink), SIGMA_MIN, SIGMA_MAX)
        self.attraction_steps += 1
        cos_after = float(np.dot(na.position, nb.position))
        return round(cos_before, 6), round(cos_after, 6)

    def apply_contradiction_repulsion(
        self,
        concept_id: str,
        contradicting_vec: np.ndarray,
        *,
        tick: int = 0,
        strength: float = 0.24,
        sigma_expand: float = 0.18,
        arousal_gain: float = 1.0,
    ) -> tuple[float, float, float]:
        """Repel a contradicted/falsified coordinate orthogonally away and expand its uncertainty ``sigma``."""
        node = self._nodes.get(str(concept_id))
        if node is None:
            raise KeyError(f"Unknown concept for repulsion: {concept_id!r}")
        c_vec = _as_unit_f32(contradicting_vec, dim=self.dim)
        cos_before = float(np.dot(node.position, c_vec))

        # Push strictly away from the contradicting vector along tangent space; if aligned, split orthogonally
        proj_c = float(np.dot(c_vec, node.position))
        tangent_toward_c = c_vec - proj_c * node.position
        tn = float(np.linalg.norm(tangent_toward_c))
        if tn > 1e-5:
            repel_dir = (-tangent_toward_c / tn).astype(np.float32)
        else:
            repel_dir = _deterministic_orthogonal_unit(node.position)

        eff_lr = _clamp(float(strength) * _clamp(arousal_gain, 0.5, 2.2), 0.02, 0.45)
        self._step_particle_tangent(node, repel_dir, lr=eff_lr, tick=tick)
        node.sigma = _clamp(node.sigma + max(0.01, float(sigma_expand)), SIGMA_MIN, SIGMA_MAX)
        node.contradiction_count += 1
        self.repulsion_steps += 1
        cos_after = float(np.dot(node.position, c_vec))
        return round(cos_before, 6), round(cos_after, 6), round(node.sigma, 6)

    def query(
        self,
        query_vec: np.ndarray,
        *,
        top_k: int = 5,
        metric: DynamicLowRankMetric | None = None,
        current_tick: int = 0,
        arousal_gain: float = 1.0,
        associative_radius_scale: float = 1.0,
        sigma_penalty: float = 0.12,
        open_reconsolidation: bool = True,
    ) -> tuple[DynamicRecallHit, ...]:
        """Query coordinates under ``M(t)``, applying uncertainty penalty & opening reconsolidation windows."""
        if not self._nodes:
            return ()
        q = _as_unit_f32(query_vec, dim=self.dim)
        eff_metric = metric if metric is not None else self.active_metric

        # Positive associative_radius_scale softens metric anisotropy to widen cross-domain recall
        rad = _clamp(associative_radius_scale, 0.5, 2.0)
        if rad != 1.0 and eff_metric.basis.shape[0] > 0:
            eff_metric = DynamicLowRankMetric(
                dim=eff_metric.dim,
                basis=eff_metric.basis,
                weights=(eff_metric.weights / rad).astype(np.float32),
                alpha_iso=eff_metric.alpha_iso,
            )

        nodes = list(self._nodes.values())
        pos_mat = np.stack([n.position for n in nodes], axis=0)
        euc_sims = (pos_mat @ q).astype(np.float32)
        m_sims, m_dists = eff_metric.batch_similarity_and_distance(q, pos_mat)
        sigmas = np.asarray([n.sigma for n in nodes], dtype=np.float32)
        # Positive valence / wider associative radius also slightly relaxes sigma penalty for exploration
        eff_pen = max(0.0, float(sigma_penalty)) / math.sqrt(rad)
        scores = m_sims - eff_pen * sigmas

        k = min(max(1, int(top_k)), len(nodes))
        order = np.argsort(-scores)[:k]

        window_ticks = max(1, int(round(self.base_reconsolidation_window * _clamp(arousal_gain, 0.5, 2.5))))
        hits: list[DynamicRecallHit] = []
        for idx in order.tolist():
            node = nodes[idx]
            if open_reconsolidation:
                node.open_reconsolidation_window(current_tick, window_ticks=window_ticks)
            hits.append(
                DynamicRecallHit(
                    concept_id=node.concept_id,
                    score=round(float(scores[idx]), 6),
                    metric_similarity=round(float(m_sims[idx]), 6),
                    cosine_similarity=round(float(euc_sims[idx]), 6),
                    metric_distance=round(float(m_dists[idx]), 6),
                    sigma=round(float(node.sigma), 6),
                    salience=round(float(node.salience), 6),
                    reconsolidation_open=node.in_reconsolidation_window(current_tick),
                    metadata=dict(node.metadata),
                )
            )
        return tuple(hits)

    def reconsolidate(
        self,
        concept_id: str,
        feedback_vec: np.ndarray,
        *,
        current_tick: int,
        origin: EpistemicOrigin | int = EpistemicOrigin.LOCAL_VERIFIED,
        attestation: VerifierAttestation | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
        arousal_gain: float = 1.0,
        verified_match: bool = True,
    ) -> ReconsolidationResult:
        """Apply retrieval-induced coordinate plasticity strictly inside the active reconsolidation window."""
        self._guard_verified_mutation(
            origin,
            attestation=attestation,
            write_barrier=write_barrier,
            identity_or_seed=identity_or_seed,
            context="DynamicCoordinateManifold.reconsolidate",
        )
        node = self._nodes.get(str(concept_id))
        if node is None:
            return ReconsolidationResult(str(concept_id), False, "node_not_found")
        if not node.in_reconsolidation_window(current_tick):
            return ReconsolidationResult(
                concept_id=node.concept_id,
                updated=False,
                reason="outside_reconsolidation_window",
                position_shift_norm=0.0,
                sigma_before=round(node.sigma, 6),
                sigma_after=round(node.sigma, 6),
                reconsolidation_count=node.reconsolidation_count,
            )

        f_vec = _as_unit_f32(feedback_vec, dim=self.dim)
        sigma_before = float(node.sigma)
        if verified_match:
            eff_lr = _clamp(self.base_reconsolidation_lr * _clamp(arousal_gain, 0.5, 2.5), 0.02, 0.45)
            tangent = f_vec - float(np.dot(f_vec, node.position)) * node.position
            shift = self._step_particle_tangent(node, tangent, lr=eff_lr, tick=current_tick)
            shrink = _clamp(0.14 * _clamp(arousal_gain, 0.5, 2.0), 0.03, 0.30)
            node.sigma = _clamp(node.sigma * (1.0 - shrink), SIGMA_MIN, SIGMA_MAX)
            node.reconsolidation_count += 1
            self.reconsolidation_steps += 1
            return ReconsolidationResult(
                concept_id=node.concept_id,
                updated=True,
                reason="reconsolidated_verified",
                position_shift_norm=round(shift, 6),
                sigma_before=round(sigma_before, 6),
                sigma_after=round(node.sigma, 6),
                reconsolidation_count=node.reconsolidation_count,
            )

        # Falsified during reconsolidation window -> orthogonal repulsion & uncertainty expansion
        old_pos = node.position.copy()
        self.apply_contradiction_repulsion(
            node.concept_id,
            f_vec,
            tick=current_tick,
            strength=self.base_reconsolidation_lr,
            sigma_expand=0.16,
            arousal_gain=arousal_gain,
        )
        shift = float(np.linalg.norm(node.position - old_pos))
        node.reconsolidation_count += 1
        self.reconsolidation_steps += 1
        return ReconsolidationResult(
            concept_id=node.concept_id,
            updated=True,
            reason="reconsolidated_falsified_repelled",
            position_shift_norm=round(shift, 6),
            sigma_before=round(sigma_before, 6),
            sigma_after=round(node.sigma, 6),
            reconsolidation_count=node.reconsolidation_count,
        )

    def sleep_relax_velocities(self, *, damping: float = 0.25) -> int:
        """Damp residual particle drift velocities during Synthetic Sleep so attractors settle cleanly."""
        d = _clamp(damping, 0.0, 0.95)
        relaxed = 0
        for node in self._nodes.values():
            if float(np.linalg.norm(node.velocity)) > 1e-8:
                node.velocity = (node.velocity * d).astype(np.float32)
                relaxed += 1
        return relaxed


__all__ = [
    "DEFAULT_RECONSOLIDATION_WINDOW",
    "DEFAULT_SIGMA_INIT",
    "MAX_METRIC_RANK_K",
    "SIGMA_MAX",
    "SIGMA_MIN",
    "DynamicCoordinateManifold",
    "DynamicCoordinateNode",
    "DynamicLowRankMetric",
    "DynamicRecallHit",
    "ReconsolidationResult",
]
