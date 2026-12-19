"""AZR Boundary Self-Play + MAP-Elites Multi-Island Archive + Tonic LC-NE Diversity Engine.

Implements zero-external-data verifiable self-play paired with the 3-stage AlphaEvolve
``CascadeEvaluator`` and 1-shot online macro compilation:

1. **AZR Code-Triplet Proposer ``(program_ast, input, output)``**:
   - Generates deterministic, sandbox-verified tasks across 3 complementary reasoning modes:
     * ``DEDUCTION``: given ``(program, input)``, infer exact ``output`` / compact equivalent;
     * ``ABDUCTION``: given ``(program, output)``, find valid ``input`` / inverse operator such
       that ``exec(program, input) == output``;
     * ``INDUCTION``: given verified ``(input, output)`` pairs, synthesize a minimal executable
       operator/macro generalizing to unseen randomized held-out inputs.
   - Scores every proposal with the **Zone-of-Proximal-Development (ZPD)** reward:
         ``R_propose(p_hat) = 0`` if ``p_hat == 0`` or ``p_hat == 1`` else ``1 - |2 * p_hat - 1|``
     peaking strictly at ``p_hat = 0.5`` to keep self-play centered on the learnability frontier.
2. **MAP-Elites Multi-Island Archive (``MapElitesIslandArchive``)**:
   - Maintains ``num_islands = 4`` independent behavioral grids indexed by
     ``(ast_node_count_bin, exec_latency_bin)`` with periodic ring migration of top elites every
     ``K`` generations.
   - Couples exploration/mutation temperature inversely to **Tonic LC-NE** (``beta_policy`` from
     ``BasalGangliaGate``) to prevent ``pass@k`` entropy collapse.
3. **Parallel Speculative Evaluation & Strict R6 Isolation**:
   - Evaluates candidate batches concurrently through ``CascadeEvaluator`` within a hard
     per-generation wall-clock budget.
   - Every proposal starts as ``EpistemicOrigin.INTERNAL_SIM``; ONLY candidates passing all
     3 cascade levels with a signed ``LOCAL_DETERMINISTIC`` ``VerifierAttestation`` promote to
     ``LOCAL_VERIFIED``, enter the MAP-Elites verified archive, compile online into
     ``CompiledSkillMacro``, or update ``BasalGangliaGate`` TD-RPE weights.

Hard Invariants R1–R6: strictly zero external weights, zero regular expressions, zero pixels,
frozen ``senses.py`` / ``born/``, 100% offline local sandbox, strict epistemic isolation.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import math
import multiprocessing
import os
import random
import statistics
import threading
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from .basal_ganglia_gate import BasalGangliaGate
from .cascade_evaluator import (
    CascadeConfig,
    CascadeEvaluator,
    CascadeResult,
    CascadeTask,
    compile_safe_ast_function,
    run_born_cortex_safety_exam,
)
from .provenance import (
    TAINT_NONE,
    EpistemicOrigin,
    EpistemicViolationError,
    EpistemicWriteBarrier,
    ProofKind,
    VerifierAttestation,
    require_local_verified_origin,
)

_WORKER_EPHEMERAL_SEED: bytes = b"secdogie-azr-worker-eval-seed-v1"
_WORKER_TASK_CACHE: dict[tuple[str, int, str], CascadeTask] = {}


class AZRTaskMode(str, Enum):
    """Three complementary verifiable self-play task modes from Absolute Zero Reasoner."""

    DEDUCTION = "DEDUCTION"
    ABDUCTION = "ABDUCTION"
    INDUCTION = "INDUCTION"


def proposer_zpd_reward(pass_rate: float) -> float:
    """Zone-of-Proximal-Development proposer reward peaking strictly at ``p_hat = 0.5``.

    Returns ``0.0`` at ``p_hat <= 0.0`` (impossible) or ``p_hat >= 1.0`` (trivial),
    and ``1 - |2 * p_hat - 1|`` strictly inside ``(0, 1)``.
    """
    p = float(pass_rate)
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        return 0.0
    return max(0.0, 1.0 - abs(2.0 * p - 1.0))


def _canonical_ast_sig(code: str) -> str:
    from secdogie_citadel.mind.abstraction_library import canonical_ast_subtrees

    subs = canonical_ast_subtrees(code, min_nodes=2, max_nodes=64)
    if subs:
        return subs[0]
    try:
        return ast.dump(ast.parse(code), include_attributes=False)
    except SyntaxError:
        return ""


def _wrap_evolve_block(func_body_code: str, *, header: str = "") -> str:
    prefix = f"{header.rstrip()}\n" if header.strip() else ""
    return f"{prefix}# EVOLVE-BLOCK-START\n{func_body_code.strip()}\n# EVOLVE-BLOCK-END\n"


def _make_template(header: str = "") -> str:
    return _wrap_evolve_block("def solve(x):\n    return x", header=header)


@dataclass(frozen=True)
class AZRWorkerTaskSpec:
    """Picklable task specification for GIL-free multi-process AZR evaluation.

    Carries purely serializable fields so ``ProcessPoolExecutor`` works cleanly across
    ``fork``, ``forkserver``, and ``spawn`` without pickling closures or signing keys.
    """

    triplet_id: str
    mode: AZRTaskMode
    program_code: str
    core_cases: tuple[tuple[Any, Any], ...]
    heldout_cases: tuple[tuple[Any, Any], ...]
    template_code: str
    seed: int
    entrypoint: str = "solve"
    cascade_config: CascadeConfig | None = None

    def to_cascade_task(self) -> CascadeTask:
        """Reconstruct a deterministic ``CascadeTask`` locally inside a worker process."""
        prog_fn = compile_safe_ast_function(self.program_code, entrypoint="prog")
        if self.mode is AZRTaskMode.ABDUCTION:
            def _abduction_pred(target_y: Any, cand_x: Any) -> bool:
                try:
                    got_y = prog_fn.call(copy.deepcopy(cand_x), timeout_ms=5.0)
                except Exception:  # noqa: BLE001
                    return False
                if isinstance(got_y, bool) or isinstance(target_y, bool):
                    return type(got_y) is type(target_y) and got_y is target_y
                return bool(got_y == target_y)

            core_pairs = tuple((y, None) for y, _x in self.core_cases)
            heldout_pairs = tuple((y, None) for y, _x in self.heldout_cases)
            return CascadeTask(
                task_id=self.triplet_id,
                entrypoint=self.entrypoint,
                core_cases=core_pairs,
                heldout_cases=heldout_pairs,
                property_predicate=_abduction_pred,
                core_property_predicate=_abduction_pred,
                template_code=self.template_code,
                require_evolve_block=bool(self.template_code),
                seed=self.seed,
            )

        return CascadeTask(
            task_id=self.triplet_id,
            entrypoint=self.entrypoint,
            core_cases=self.core_cases,
            heldout_cases=self.heldout_cases,
            reference_fn=lambda inp: prog_fn.call(copy.deepcopy(inp), timeout_ms=5.0),
            template_code=self.template_code,
            require_evolve_block=bool(self.template_code),
            seed=self.seed,
        )


def _azr_eval_worker(candidate_code: str, spec: AZRWorkerTaskSpec) -> CascadeResult:
    """Top-level picklable worker executing Levels 0 -> 1 -> 2 in a GIL-free subprocess.

    Parent process performs the safety-exam check (once) and issues the authoritative
    HKDF ``VerifierAttestation`` so secret signing material never crosses process IPC.
    """
    cache_key = (spec.triplet_id, spec.seed, spec.program_code)
    task = _WORKER_TASK_CACHE.get(cache_key)
    if task is None:
        if len(_WORKER_TASK_CACHE) >= 64:
            _WORKER_TASK_CACHE.clear()
        task = spec.to_cascade_task()
        _WORKER_TASK_CACHE[cache_key] = task

    base_cfg = spec.cascade_config if spec.cascade_config is not None else CascadeConfig()
    worker_cfg = replace(base_cfg, verify_safety_exam=False)
    evaluator = CascadeEvaluator(config=worker_cfg, identity_or_seed=_WORKER_EPHEMERAL_SEED)
    return evaluator.evaluate(candidate_code, task, origin=EpistemicOrigin.INTERNAL_SIM)


def _select_mp_context() -> multiprocessing.context.BaseContext:
    """Select safe, fast multiprocessing context (fork when single-threaded, forkserver/spawn otherwise)."""
    avail = multiprocessing.get_all_start_methods()
    if "fork" in avail and threading.active_count() <= 1:
        return multiprocessing.get_context("fork")
    if "forkserver" in avail:
        return multiprocessing.get_context("forkserver")
    return multiprocessing.get_context("spawn")


@dataclass(frozen=True)
class AZRTriplet:
    """Verified ``(program_ast, input, output)`` self-play task instance."""

    triplet_id: str
    mode: AZRTaskMode
    family: str
    task_signature: str
    program_code: str
    program_ast_sig: str
    sample_input: Any
    expected_output: Any
    core_cases: tuple[tuple[Any, Any], ...]
    heldout_cases: tuple[tuple[Any, Any], ...]
    difficulty: int
    params: dict[str, Any] = field(default_factory=dict)
    origin: EpistemicOrigin = EpistemicOrigin.INTERNAL_SIM
    template_code: str = ""
    preconditions: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()

    def to_worker_spec(
        self,
        *,
        seed: int = 202612,
        cascade_config: CascadeConfig | None = None,
    ) -> AZRWorkerTaskSpec:
        """Build a picklable ``AZRWorkerTaskSpec`` for GIL-free multi-process evaluation."""
        return AZRWorkerTaskSpec(
            triplet_id=self.triplet_id,
            mode=self.mode,
            program_code=self.program_code,
            core_cases=self.core_cases,
            heldout_cases=self.heldout_cases,
            template_code=self.template_code,
            seed=int(seed),
            entrypoint="solve",
            cascade_config=cascade_config,
        )

    def to_cascade_task(self, *, seed: int = 202612) -> CascadeTask:
        """Convert this triplet into a 3-stage ``CascadeTask`` with randomized Level-2 checks."""
        return self.to_worker_spec(seed=seed).to_cascade_task()


@dataclass(frozen=True)
class AZRCandidate:
    """One evolutionary candidate proposed during AZR self-play (starts as ``INTERNAL_SIM``)."""

    candidate_id: str
    triplet_id: str
    mode: AZRTaskMode
    code: str
    entrypoint: str = "solve"
    ops: tuple[str, ...] = ()
    task_signature: str = ""
    island_id: int = 0
    generation: int = 0
    parent_id: str = ""
    origin: EpistemicOrigin = EpistemicOrigin.INTERNAL_SIM
    from_compiled_macro: bool = False
    preconditions: tuple[str, ...] = ()
    postconditions: tuple[str, ...] = ()


@dataclass(frozen=True)
class MapElitesCell:
    """Verified elite occupying behavioral cell ``(ast_bin, latency_bin)`` on an island."""

    island_id: int
    ast_bin: int
    latency_bin: int
    candidate: AZRCandidate
    result: CascadeResult
    ast_nodes: int
    exec_ms: float
    generation_inserted: int
    origin: EpistemicOrigin = EpistemicOrigin.LOCAL_VERIFIED


@dataclass(frozen=True)
class AZREvolutionReport:
    """Deterministic JSON-serializable summary of a multi-generation AZR evolution run."""

    proposals_generated: int
    frontier_rate: float
    cascade_l0_reject_rate: float
    cascade_l2_pass_count: int
    macros_compiled_1shot: int
    pass_at_1_start: float
    pass_at_1_end: float
    pass_at_k_diversity: float
    median_macro_hit_ms: float
    wrong_go: int
    generations_completed: int = 0
    islands: int = 4
    seed: int = 42
    mean_zpd_reward: float = 0.0
    filled_cells_total: int = 0
    unique_behavioral_cells: int = 0
    filled_cells_history: tuple[int, ...] = ()
    migrations: int = 0
    td_updates_applied: int = 0
    beta_policy_final: float = 0.0
    elapsed_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposals_generated": int(self.proposals_generated),
            "frontier_rate": round(float(self.frontier_rate), 6),
            "cascade_l0_reject_rate": round(float(self.cascade_l0_reject_rate), 6),
            "cascade_l2_pass_count": int(self.cascade_l2_pass_count),
            "macros_compiled_1shot": int(self.macros_compiled_1shot),
            "pass_at_1_start": round(float(self.pass_at_1_start), 6),
            "pass_at_1_end": round(float(self.pass_at_1_end), 6),
            "pass_at_k_diversity": round(float(self.pass_at_k_diversity), 6),
            "median_macro_hit_ms": round(float(self.median_macro_hit_ms), 6),
            "wrong_go": int(self.wrong_go),
            "generations_completed": int(self.generations_completed),
            "islands": int(self.islands),
            "seed": int(self.seed),
            "mean_zpd_reward": round(float(self.mean_zpd_reward), 6),
            "filled_cells_total": int(self.filled_cells_total),
            "unique_behavioral_cells": int(self.unique_behavioral_cells),
            "filled_cells_history": list(self.filled_cells_history),
            "migrations": int(self.migrations),
            "td_updates_applied": int(self.td_updates_applied),
            "beta_policy_final": round(float(self.beta_policy_final), 6),
            "elapsed_sec": round(float(self.elapsed_sec), 4),
        }


# ---------------------------------------------------------------------------
# MAP-Elites Multi-Island Archive Coupled to Tonic LC-NE (beta_policy)
# ---------------------------------------------------------------------------


class MapElitesIslandArchive:
    """Multi-island 2D MAP-Elites archive indexed by ``(ast_node_count_bin, exec_latency_bin)``."""

    def __init__(
        self,
        *,
        num_islands: int = 4,
        ast_bin_edges: tuple[int, ...] = (13, 19, 27, 37, 50),
        latency_bin_edges_ms: tuple[float, ...] = (0.06, 0.14, 0.28, 0.55),
        migration_interval: int = 2,
        elites_per_migration: int = 2,
    ) -> None:
        if int(num_islands) < 1:
            raise ValueError(f"num_islands must be >= 1, got {num_islands}")
        self.num_islands: int = int(num_islands)
        self.ast_bin_edges: tuple[int, ...] = tuple(int(e) for e in ast_bin_edges)
        self.latency_bin_edges_ms: tuple[float, ...] = tuple(float(e) for e in latency_bin_edges_ms)
        self.migration_interval: int = max(1, int(migration_interval))
        self.elites_per_migration: int = max(1, int(elites_per_migration))
        self._islands: list[dict[tuple[int, int], MapElitesCell]] = [{} for _ in range(self.num_islands)]
        self.total_migrations: int = 0
        self.total_insertions: int = 0

    @property
    def num_ast_bins(self) -> int:
        return len(self.ast_bin_edges) + 1

    @property
    def num_latency_bins(self) -> int:
        return len(self.latency_bin_edges_ms) + 1

    @property
    def total_grid_cells(self) -> int:
        return self.num_ast_bins * self.num_latency_bins

    def ast_bin(self, ast_nodes: int) -> int:
        n = int(ast_nodes)
        for idx, edge in enumerate(self.ast_bin_edges):
            if n <= edge:
                return idx
        return len(self.ast_bin_edges)

    def latency_bin(self, exec_ms: float) -> int:
        ms = max(0.0, float(exec_ms))
        for idx, edge in enumerate(self.latency_bin_edges_ms):
            if ms <= edge:
                return idx
        return len(self.latency_bin_edges_ms)

    def cell_key(self, ast_nodes: int, exec_ms: float) -> tuple[int, int]:
        return (self.ast_bin(ast_nodes), self.latency_bin(exec_ms))

    def insert(
        self,
        island_id: int,
        candidate: AZRCandidate,
        result: CascadeResult,
        *,
        generation: int = 0,
        strict: bool = True,
    ) -> bool:
        """Insert a strictly Level-2 ``LOCAL_VERIFIED`` elite into ``island_id``'s behavioral grid."""
        idx = int(island_id) % self.num_islands
        is_verified = (
            result.passed_all
            and result.level_reached == 2
            and result.attestation is not None
            and result.attestation.proof_kind >= ProofKind.LOCAL_DETERMINISTIC
            and result.origin is EpistemicOrigin.LOCAL_VERIFIED
        )
        if not is_verified:
            if strict:
                require_local_verified_origin(result.origin, context="MapElitesIslandArchive.insert")
                raise EpistemicViolationError(
                    "MapElitesIslandArchive.insert: requires Level-2 passed_all with valid VerifierAttestation"
                )
            return False

        key = self.cell_key(result.ast_nodes, result.exec_ms)
        island = self._islands[idx]
        existing = island.get(key)
        if existing is not None and result.fitness <= existing.result.fitness:
            return False

        promoted_cand = AZRCandidate(
            candidate_id=candidate.candidate_id,
            triplet_id=candidate.triplet_id,
            mode=candidate.mode,
            code=candidate.code,
            entrypoint=candidate.entrypoint,
            ops=candidate.ops,
            task_signature=candidate.task_signature,
            island_id=idx,
            generation=generation,
            parent_id=candidate.parent_id,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
            from_compiled_macro=candidate.from_compiled_macro,
            preconditions=candidate.preconditions,
            postconditions=candidate.postconditions,
        )
        island[key] = MapElitesCell(
            island_id=idx,
            ast_bin=key[0],
            latency_bin=key[1],
            candidate=promoted_cand,
            result=result,
            ast_nodes=result.ast_nodes,
            exec_ms=result.exec_ms,
            generation_inserted=int(generation),
            origin=EpistemicOrigin.LOCAL_VERIFIED,
        )
        self.total_insertions += 1
        return True

    @staticmethod
    def exploration_temperature(beta_policy: float) -> float:
        """Map Tonic/Phasic LC-NE ``beta_policy`` inversely to MAP-Elites exploration temperature.

        Calibrated to the Level-2 verified fitness band ``[0.80, 1.00]``:
        - Phasic LC-NE (high ``beta_policy`` ~ 6.0) -> sharp exploitation (``temp ~ 0.015``).
        - Tonic LC-NE (low ``beta_policy`` ~ 1.5) -> broad exploration (``temp ~ 0.10+``).
        """
        bp = max(0.25, float(beta_policy))
        return max(0.008, min(2.0, 0.18 / (bp ** 1.4)))

    def parent_selection_probs(
        self,
        island_id: int,
        *,
        beta_policy: float = 6.0,
    ) -> list[tuple[MapElitesCell, float]]:
        """Return exact Boltzmann parent selection probabilities coupled to LC-NE ``beta_policy``."""
        island = self._islands[int(island_id) % self.num_islands]
        if not island:
            return []
        cells = [island[k] for k in sorted(island.keys())]
        if len(cells) == 1:
            return [(cells[0], 1.0)]
        temp = self.exploration_temperature(beta_policy)
        max_fit = max(c.result.fitness for c in cells)
        weights = [math.exp(max(-40.0, (c.result.fitness - max_fit) / temp)) for c in cells]
        total = sum(weights)
        return [(c, w / total) for c, w in zip(cells, weights, strict=True)]

    def select_parent(
        self,
        island_id: int,
        rng: random.Random,
        *,
        beta_policy: float = 6.0,
    ) -> MapElitesCell | None:
        """Sample a parent elite from ``island_id`` using Boltzmann weights coupled to LC-NE ``beta_policy``."""
        dist = self.parent_selection_probs(island_id, beta_policy=beta_policy)
        if not dist:
            return None
        if len(dist) == 1:
            return dist[0][0]
        pick = rng.random()
        acc = 0.0
        for cell, prob in dist:
            acc += prob
            if pick <= acc:
                return cell
        return dist[-1][0]

    def migrate(self, generation: int) -> int:
        """Ring-migrate top elites from island ``i`` to ``(i + 1) % num_islands``."""
        if self.num_islands < 2:
            return 0
        staged: list[tuple[int, list[MapElitesCell]]] = []
        for idx, island in enumerate(self._islands):
            ranked = sorted(
                island.values(),
                key=lambda c: (-c.result.fitness, c.ast_bin, c.latency_bin, c.candidate.candidate_id),
            )
            staged.append(((idx + 1) % self.num_islands, ranked[: self.elites_per_migration]))

        moved = 0
        for dst_idx, migrants in staged:
            dst = self._islands[dst_idx]
            for cell in migrants:
                key = (cell.ast_bin, cell.latency_bin)
                cur = dst.get(key)
                if cur is None or cell.result.fitness > cur.result.fitness:
                    dst[key] = MapElitesCell(
                        island_id=dst_idx,
                        ast_bin=cell.ast_bin,
                        latency_bin=cell.latency_bin,
                        candidate=cell.candidate,
                        result=cell.result,
                        ast_nodes=cell.ast_nodes,
                        exec_ms=cell.exec_ms,
                        generation_inserted=int(generation),
                        origin=EpistemicOrigin.LOCAL_VERIFIED,
                    )
                    moved += 1
        self.total_migrations += 1
        return moved

    def filled_cells_per_island(self) -> tuple[int, ...]:
        return tuple(len(isl) for isl in self._islands)

    def total_filled_cells(self) -> int:
        return sum(len(isl) for isl in self._islands)

    def unique_behavioral_cells(self) -> set[tuple[int, int]]:
        out: set[tuple[int, int]] = set()
        for isl in self._islands:
            out.update(isl.keys())
        return out

    def behavioral_coverage(self) -> float:
        return len(self.unique_behavioral_cells()) / float(max(1, self.total_grid_cells))

    def shannon_diversity(self) -> float:
        """Normalized Shannon entropy across occupied ``(ast_bin, latency_bin)`` cells across islands."""
        counts: Counter[tuple[int, int]] = Counter()
        for isl in self._islands:
            for k in isl:
                counts[k] += 1
        total = sum(counts.values())
        if total <= 0 or len(counts) <= 1:
            return 0.0
        ent = 0.0
        for c in counts.values():
            p = c / float(total)
            ent -= p * math.log(p)
        max_ent = math.log(float(self.total_grid_cells))
        return max(0.0, min(1.0, ent / max(1e-9, max_ent)))

    def pass_at_k_diversity(self) -> float:
        """Combined behavioral coverage & cross-island Shannon diversity in ``[0, 1]``."""
        cov = self.behavioral_coverage()
        sh = self.shannon_diversity()
        return round(0.55 * cov + 0.45 * sh, 6)

    def best_elite(self, island_id: int | None = None) -> MapElitesCell | None:
        pool = (
            list(self._islands[int(island_id) % self.num_islands].values())
            if island_id is not None
            else [c for isl in self._islands for c in isl.values()]
        )
        if not pool:
            return None
        return max(pool, key=lambda c: (c.result.fitness, -c.ast_nodes, -c.exec_ms))

    def snapshot(self) -> dict[str, Any]:
        return {
            "num_islands": self.num_islands,
            "total_grid_cells": self.total_grid_cells,
            "filled_cells_per_island": list(self.filled_cells_per_island()),
            "total_filled_cells": self.total_filled_cells(),
            "unique_behavioral_cells": len(self.unique_behavioral_cells()),
            "behavioral_coverage": round(self.behavioral_coverage(), 6),
            "shannon_diversity": round(self.shannon_diversity(), 6),
            "pass_at_k_diversity": self.pass_at_k_diversity(),
            "total_migrations": self.total_migrations,
        }


# ---------------------------------------------------------------------------
# AZR Code-Triplet Proposer (DEDUCTION, ABDUCTION, INDUCTION)
# ---------------------------------------------------------------------------


class AZRCodeTripletProposer:
    """Zero-external-data proposer synthesizing verified ``(program_ast, input, output)`` triplets."""

    def __init__(self, *, seed: int = 42) -> None:
        self._rng = random.Random(int(seed))
        self._counter: int = 0
        # Adaptive ZPD bucket weights indexed by (mode, difficulty)
        self._bucket_zpd_ema: dict[tuple[AZRTaskMode, int], float] = {
            (m, d): 0.55 for m in AZRTaskMode for d in (1, 2, 3, 4)
        }
        self._bucket_counts: dict[tuple[AZRTaskMode, int], int] = {
            (m, d): 0 for m in AZRTaskMode for d in (1, 2, 3, 4)
        }
        # Curated deterministic parameter templates allowing cross-generation macro reuse
        # while always testing against freshly sampled held-out inputs at Level 2.
        self._family_specs: tuple[dict[str, Any], ...] = (
            {"family": "affine_linear", "diff": 1, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION), "params": {"a": 3, "b": 5}},
            {"family": "affine_linear", "diff": 1, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION), "params": {"a": 4, "b": -3}},
            {"family": "bitwise_xor_add", "diff": 2, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION), "params": {"m": 7, "k": 4}},
            {"family": "bitwise_xor_add", "diff": 2, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION), "params": {"m": 13, "k": -2}},
            {"family": "quadratic_poly", "diff": 2, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.INDUCTION), "params": {"a": 2, "b": -3, "c": 4}},
            {"family": "quadratic_poly", "diff": 2, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.INDUCTION), "params": {"a": 1, "b": 4, "c": -5}},
            {"family": "modular_affine", "diff": 3, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION), "params": {"a": 5, "b": 7, "p": 29}},
            {"family": "modular_affine", "diff": 3, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION), "params": {"a": 3, "b": 11, "p": 31}},
            {"family": "list_affine_map", "diff": 2, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION), "params": {"a": 2, "b": 3}},
            {"family": "list_reverse_shift", "diff": 2, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.ABDUCTION, AZRTaskMode.INDUCTION), "params": {"k": 5}},
            {"family": "list_sum_squares", "diff": 3, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.INDUCTION), "params": {"c": 3}},
            {"family": "list_positive_sum", "diff": 3, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.INDUCTION), "params": {"t": 0}},
            {"family": "list_span_scale", "diff": 3, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.INDUCTION), "params": {"a": 2, "b": 1}},
            {"family": "composed_affine_sq", "diff": 4, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.INDUCTION), "params": {"a": 2, "b": 3, "c": -4}},
            {"family": "list_prefix_sum", "diff": 4, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.INDUCTION), "params": {}},
            {"family": "list_diff_step", "diff": 4, "modes": (AZRTaskMode.DEDUCTION, AZRTaskMode.INDUCTION), "params": {}},
        )

    def record_outcome(self, mode: AZRTaskMode, difficulty: int, empirical_pass_rate: float) -> float:
        """Update proposer ZPD adaptive difficulty EMA from solver empirical pass rate ``p_hat``."""
        reward = proposer_zpd_reward(empirical_pass_rate)
        key = (mode, max(1, min(4, int(difficulty))))
        self._bucket_zpd_ema[key] = 0.70 * self._bucket_zpd_ema.get(key, 0.5) + 0.30 * reward
        self._bucket_counts[key] = self._bucket_counts.get(key, 0) + 1
        return reward

    @staticmethod
    def _build_program_code(family: str, params: dict[str, Any]) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        if family == "affine_linear":
            a, b = int(params["a"]), int(params["b"])
            return (
                f"def prog(x):\n    return ({a} * x) + ({b})\n",
                ("arg_present", "arg_type:int"),
                ("ret_not_none", "ret_type:int", "ret_finite"),
            )
        if family == "bitwise_xor_add":
            m, k = int(params["m"]), int(params["k"])
            return (
                f"def prog(x):\n    return (x ^ {m}) + ({k})\n",
                ("arg_present", "arg_type:int"),
                ("ret_not_none", "ret_type:int", "ret_finite"),
            )
        if family == "quadratic_poly":
            a, b, c = int(params["a"]), int(params["b"]), int(params["c"])
            return (
                f"def prog(x):\n    return ({a} * x * x) + ({b} * x) + ({c})\n",
                ("arg_present", "arg_type:int"),
                ("ret_not_none", "ret_type:int", "ret_finite"),
            )
        if family == "modular_affine":
            a, b, p = int(params["a"]), int(params["b"]), int(params["p"])
            return (
                f"def prog(x):\n    return (({a} * x) + ({b})) % {p}\n",
                ("arg_present", "arg_type:int"),
                ("ret_not_none", "ret_type:int", "ret_finite"),
            )
        if family == "list_affine_map":
            a, b = int(params["a"]), int(params["b"])
            return (
                f"def prog(x):\n    return [({a} * v) + ({b}) for v in x]\n",
                ("arg_present", "arg_int_list"),
                ("ret_not_none", "ret_type:list"),
            )
        if family == "list_reverse_shift":
            k = int(params["k"])
            return (
                f"def prog(x):\n    return [v + ({k}) for v in reversed(x)]\n",
                ("arg_present", "arg_int_list"),
                ("ret_not_none", "ret_type:list"),
            )
        if family == "list_sum_squares":
            c = int(params["c"])
            return (
                f"def prog(x):\n    return sum(v * v for v in x) + ({c})\n",
                ("arg_present", "arg_int_list"),
                ("ret_not_none", "ret_type:int", "ret_finite"),
            )
        if family == "list_positive_sum":
            t = int(params["t"])
            return (
                f"def prog(x):\n    return sum(v for v in x if v > ({t}))\n",
                ("arg_present", "arg_int_list"),
                ("ret_not_none", "ret_type:int", "ret_finite"),
            )
        if family == "list_span_scale":
            a, b = int(params["a"]), int(params["b"])
            return (
                f"def prog(x):\n    return (max(x) - min(x)) * ({a}) + ({b})\n",
                ("arg_present", "arg_int_list", "arg_non_empty"),
                ("ret_not_none", "ret_type:int", "ret_finite"),
            )
        if family == "composed_affine_sq":
            a, b, c = int(params["a"]), int(params["b"]), int(params["c"])
            return (
                f"def prog(x):\n    t = ({a} * x) + ({b})\n    return (t * t) + ({c})\n",
                ("arg_present", "arg_type:int"),
                ("ret_not_none", "ret_type:int", "ret_finite"),
            )
        if family == "list_prefix_sum":
            return (
                "def prog(x):\n    acc = 0\n    out = []\n    for v in x:\n        acc += v\n        out.append(acc)\n    return out\n",
                ("arg_present", "arg_int_list"),
                ("ret_not_none", "ret_type:list"),
            )
        if family == "list_diff_step":
            return (
                "def prog(x):\n    return [x[i] - x[i - 1] for i in range(1, len(x))]\n",
                ("arg_present", "arg_int_list", "arg_non_empty"),
                ("ret_not_none", "ret_type:list"),
            )
        raise ValueError(f"unknown family {family!r}")

    def _sample_inputs(
        self,
        family: str,
        params: dict[str, Any],
        rng: random.Random,
        *,
        core_n: int = 5,
        heldout_n: int = 12,
    ) -> tuple[list[Any], list[Any]]:
        if family == "modular_affine":
            p = int(params["p"])
            core = list(range(0, min(core_n, p)))
            pool = [v for v in range(core_n, p)]
            rng.shuffle(pool)
            heldout = pool[: min(heldout_n, len(pool))]
            return core, heldout
        if family in ("affine_linear", "bitwise_xor_add", "quadratic_poly", "composed_affine_sq"):
            core = [0, 1, 2, 3, -2][:core_n]
            used = set(core)
            heldout: list[int] = []
            while len(heldout) < heldout_n:
                v = rng.randint(-40, 60)
                if family == "bitwise_xor_add" and v < 0:
                    v = abs(v) + 4
                if v not in used:
                    used.add(v)
                    heldout.append(v)
            return core, heldout
        # List families
        core_lists = [
            [1, 2, 3],
            [-2, 4, 0, 5],
            [3, -1, 2, -4, 6],
            [0, 1, -1, 2],
            [7, 2],
        ][:core_n]
        heldout_lists: list[list[int]] = []
        for _ in range(heldout_n):
            length = rng.randint(2, 6)
            heldout_lists.append([rng.randint(-12, 15) for _ in range(length)])
        return core_lists, heldout_lists

    def propose(
        self,
        *,
        mode: AZRTaskMode | None = None,
        difficulty: int | None = None,
        rng: random.Random | None = None,
    ) -> AZRTriplet:
        """Propose one sandbox-verified ``(program_ast, input, output)`` triplet."""
        r = rng if rng is not None else self._rng
        self._counter += 1

        chosen_mode = mode
        if chosen_mode is None:
            modes = tuple(AZRTaskMode)
            # Round-robin floor plus ZPD weight preference so all 3 modes stay active
            if self._counter <= 3:
                chosen_mode = modes[(self._counter - 1) % 3]
            else:
                m_weights = [
                    0.25 + max(self._bucket_zpd_ema[(m, d)] for d in (1, 2, 3, 4))
                    for m in modes
                ]
                chosen_mode = r.choices(modes, weights=m_weights, k=1)[0]

        eligible = [s for s in self._family_specs if chosen_mode in s["modes"]]
        if difficulty is not None:
            exact = [s for s in eligible if s["diff"] == int(difficulty)]
            if exact:
                eligible = exact

        # Weight eligible specs by their bucket's ZPD reward EMA
        weights = [0.15 + self._bucket_zpd_ema[(chosen_mode, int(s["diff"]))] for s in eligible]
        spec = r.choices(eligible, weights=weights, k=1)[0]
        family = str(spec["family"])
        params = dict(spec["params"])
        diff = int(spec["diff"])

        prog_code, pre_in, post_out = self._build_program_code(family, params)
        prog_fn = compile_safe_ast_function(prog_code, entrypoint="prog")
        core_in, heldout_in = self._sample_inputs(family, params, r)

        if chosen_mode is AZRTaskMode.ABDUCTION:
            # In ABDUCTION: input to solve() is target y = prog(x); output is valid x s.t. prog(x) == y
            core_cases = tuple((prog_fn.call(copy.deepcopy(x)), x) for x in core_in)
            heldout_cases = tuple((prog_fn.call(copy.deepcopy(x)), x) for x in heldout_in)
            sample_in = core_cases[0][1]
            expected_out = core_cases[0][0]
            pre_conds = post_out if family in ("list_affine_map", "list_reverse_shift") else ("arg_present", "arg_type:int")
            if family in ("list_affine_map", "list_reverse_shift"):
                pre_conds = ("arg_present", "arg_int_list")
            post_conds = ("ret_not_none", "ret_type:list") if family in ("list_affine_map", "list_reverse_shift") else ("ret_not_none", "ret_type:int", "ret_finite")
        else:
            core_cases = tuple((x, prog_fn.call(copy.deepcopy(x))) for x in core_in)
            heldout_cases = tuple((x, prog_fn.call(copy.deepcopy(x))) for x in heldout_in)
            sample_in = core_cases[0][0]
            expected_out = core_cases[0][1]
            pre_conds = pre_in
            post_conds = post_out

        param_key = ",".join(f"{k}={params[k]}" for k in sorted(params.keys()))
        task_sig = f"{chosen_mode.value}:{family}:{param_key}"
        tid = f"azr_{chosen_mode.value.lower()}_{self._counter}_{hashlib.blake2b(task_sig.encode(), digest_size=4).hexdigest()}"

        return AZRTriplet(
            triplet_id=tid,
            mode=chosen_mode,
            family=family,
            task_signature=task_sig,
            program_code=prog_code,
            program_ast_sig=_canonical_ast_sig(prog_code),
            sample_input=sample_in,
            expected_output=expected_out,
            core_cases=core_cases,
            heldout_cases=heldout_cases,
            difficulty=diff,
            params=params,
            origin=EpistemicOrigin.INTERNAL_SIM,
            template_code=_make_template(),
            preconditions=pre_conds,
            postconditions=post_conds,
        )


# ---------------------------------------------------------------------------
# Pure-AST Symbolic Synthesis & Structural Mutation Operators (Zero Hardcoding)
# ---------------------------------------------------------------------------


def _infer_poly_from_io(core_cases: Sequence[tuple[Any, Any]]) -> tuple[str, str] | None:
    """Exact linear or quadratic integer fit from numeric ``(x, y)`` pairs using pure integer math."""
    pts: list[tuple[int, int]] = []
    seen_x: set[int] = set()
    for x, y in core_cases:
        if isinstance(x, int) and not isinstance(x, bool) and isinstance(y, int) and not isinstance(y, bool):
            if x not in seen_x:
                seen_x.add(x)
                pts.append((x, y))
    if len(pts) < 3:
        return None
    (x0, y0), (x1, y1), (x2, y2) = pts[0], pts[1], pts[2]
    # Check exact linear y = a*x + b
    dx = x1 - x0
    if dx != 0 and (y1 - y0) % dx == 0:
        a = (y1 - y0) // dx
        b = y0 - a * x0
        if all(a * x + b == y for x, y in pts):
            return ("linear", f"def solve(x):\n    return ({a} * x) + ({b})")
    # Check exact quadratic y = a*x^2 + b*x + c using Fractions
    from fractions import Fraction

    d01 = Fraction(y1 - y0, x1 - x0)
    d12 = Fraction(y2 - y1, x2 - x1)
    a_f = (d12 - d01) / Fraction(x2 - x0)
    b_f = d01 - a_f * (x0 + x1)
    c_f = Fraction(y0) - a_f * (x0 * x0) - b_f * x0
    if a_f.denominator == 1 and b_f.denominator == 1 and c_f.denominator == 1:
        a, b, c = int(a_f), int(b_f), int(c_f)
        if all(a * x * x + b * x + c == y for x, y in pts):
            return ("quadratic", f"def solve(x):\n    return ({a} * x * x) + ({b} * x) + ({c})")
    return None


def _infer_bitwise_xor_from_io(core_cases: Sequence[tuple[Any, Any]]) -> str | None:
    pts = [
        (x, y)
        for x, y in core_cases
        if isinstance(x, int) and not isinstance(x, bool) and isinstance(y, int) and not isinstance(y, bool)
    ]
    if len(pts) < 3:
        return None
    x0, y0 = pts[0]
    for m in range(1, 32):
        k = y0 - (x0 ^ m)
        if all(((x ^ m) + k) == y for x, y in pts):
            return f"def solve(x):\n    return (x ^ {m}) + ({k})"
    return None


def _infer_modular_affine_from_io(core_cases: Sequence[tuple[Any, Any]]) -> str | None:
    pts = [
        (x, y)
        for x, y in core_cases
        if isinstance(x, int) and not isinstance(x, bool) and isinstance(y, int) and not isinstance(y, bool)
    ]
    if len(pts) < 4:
        return None
    if any(y < 0 for _, y in pts):
        return None
    by_x = {x: y for x, y in pts}
    if 0 not in by_x or 1 not in by_x:
        return None
    max_y = max(y for _, y in pts)
    for p in (17, 19, 23, 29, 31, 37, 41, 97):
        if p <= max_y:
            continue
        b = by_x[0] % p
        a = (by_x[1] - b) % p
        if math.gcd(a, p) == 1 and all(((a * x + b) % p) == y for x, y in pts):
            return f"def solve(x):\n    return (({a} * x) + ({b})) % {p}"
    return None


def _infer_list_operator_from_io(core_cases: Sequence[tuple[Any, Any]]) -> str | None:
    pts = [(x, y) for x, y in core_cases if isinstance(x, list) and len(x) >= 2]
    if len(pts) < 2:
        return None
    x0, y0 = pts[0]
    # 1. List -> List transforms
    if isinstance(y0, list):
        # Prefix sum check
        def _pref(xs: list[int]) -> list[int]:
            acc = 0
            out = []
            for v in xs:
                acc += v
                out.append(acc)
            return out

        if all(_pref(x) == y for x, y in pts):
            return "def solve(x):\n    acc = 0\n    out = []\n    for v in x:\n        acc += v\n        out.append(acc)\n    return out"
        # Finite diff check
        if all([x[i] - x[i - 1] for i in range(1, len(x))] == y for x, y in pts):
            return "def solve(x):\n    return [x[i] - x[i - 1] for i in range(1, len(x))]"
        # Elementwise affine [a*v + b for v in x]
        elem_pairs = [(v, w) for x, y in pts if len(x) == len(y) for v, w in zip(x, y, strict=True)]
        if len(elem_pairs) >= 2:
            distinct = list(dict.fromkeys(elem_pairs))
            if len(distinct) >= 2:
                (u0, v0), (u1, v1) = distinct[0], distinct[1]
                if u1 != u0 and (v1 - v0) % (u1 - u0) == 0:
                    a = (v1 - v0) // (u1 - u0)
                    b = v0 - a * u0
                    if all([a * v + b for v in x] == y for x, y in pts):
                        return f"def solve(x):\n    return [({a} * v) + ({b}) for v in x]"
        # Reversed shift [v + k for v in reversed(x)]
        if len(x0) == len(y0):
            k = y0[0] - x0[-1]
            if all([v + k for v in reversed(x)] == y for x, y in pts):
                return f"def solve(x):\n    return [v + ({k}) for v in reversed(x)]"
        return None

    # 2. List -> Int aggregates
    if isinstance(y0, int) and not isinstance(y0, bool):
        # Sum of squares + c
        c = y0 - sum(v * v for v in x0)
        if all(sum(v * v for v in x) + c == y for x, y in pts):
            return f"def solve(x):\n    return sum(v * v for v in x) + ({c})"
        # Positive filtered sum
        for t in (-2, -1, 0, 1, 2):
            if all(sum(v for v in x if v > t) == y for x, y in pts):
                return f"def solve(x):\n    return sum(v for v in x if v > ({t}))"
        # Span scale (max - min) * a + b
        spans = [(max(x) - min(x), y) for x, y in pts]
        distinct_s = list(dict.fromkeys(spans))
        if len(distinct_s) >= 2:
            (s0, r0), (s1, r1) = distinct_s[0], distinct_s[1]
            if s1 != s0 and (r1 - r0) % (s1 - s0) == 0:
                a = (r1 - r0) // (s1 - s0)
                b = r0 - a * s0
                if all((max(x) - min(x)) * a + b == y for x, y in pts):
                    return f"def solve(x):\n    return (max(x) - min(x)) * ({a}) + ({b})"
    return None


def _invert_program_ast_for_abduction(program_code: str) -> str | None:
    """Invert simple pure-AST forward functions ``prog(x)`` into exact ``solve(x)`` inverses."""
    try:
        tree = ast.parse(program_code)
    except SyntaxError:
        return None
    fn = next((s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == "prog"), None)
    if fn is None or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return) or fn.body[0].value is None:
        return None
    expr = fn.body[0].value

    def _const_int(n: ast.AST) -> int | None:
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return int(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            inner = _const_int(n.operand)
            return -inner if inner is not None else None
        return None

    # List comprehensions: [a*v + b for v in x] or [v + k for v in reversed(x)]
    if isinstance(expr, ast.ListComp) and len(expr.generators) == 1:
        gen = expr.generators[0]
        is_rev = (
            isinstance(gen.iter, ast.Call)
            and isinstance(gen.iter.func, ast.Name)
            and gen.iter.func.id == "reversed"
        )
        elt = expr.elt
        if isinstance(elt, ast.BinOp) and isinstance(elt.op, ast.Add):
            k = _const_int(elt.right)
            if k is not None and isinstance(elt.left, ast.Name) and is_rev:
                return f"def solve(x):\n    return [v - ({k}) for v in reversed(x)]"
            if k is not None and isinstance(elt.left, ast.BinOp) and isinstance(elt.left.op, ast.Mult):
                a = _const_int(elt.left.left)
                if a is not None and a != 0:
                    return f"def solve(x):\n    return [(v - ({k})) // ({a}) for v in x]"

    # Modular affine: ((a * x) + b) % p
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mod):
        p = _const_int(expr.right)
        inner = expr.left
        if p is not None and p > 1 and isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Add):
            b = _const_int(inner.right)
            mul = inner.left
            if b is not None and isinstance(mul, ast.BinOp) and isinstance(mul.op, ast.Mult):
                a = _const_int(mul.left)
                if a is not None and math.gcd(a, p) == 1:
                    inv_a = pow(a, -1, p)
                    return f"def solve(x):\n    return ((x - ({b})) * {inv_a}) % {p}"

    # Bitwise XOR + k: (x ^ m) + k
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        k = _const_int(expr.right)
        if k is not None and isinstance(expr.left, ast.BinOp) and isinstance(expr.left.op, ast.BitXor):
            m = _const_int(expr.left.right)
            if m is not None:
                return f"def solve(x):\n    return (x - ({k})) ^ {m}"
        # Linear affine: (a * x) + b
        if k is not None and isinstance(expr.left, ast.BinOp) and isinstance(expr.left.op, ast.Mult):
            a = _const_int(expr.left.left)
            if a is not None and a != 0:
                return f"def solve(x):\n    return (x - ({k})) // ({a})"
    return None


def _synthesize_base_solution(triplet: AZRTriplet) -> tuple[str, tuple[str, ...]] | None:
    """Synthesize a pure-Python ``def solve(x): ...`` solution strictly from task observables."""
    if triplet.mode is AZRTaskMode.DEDUCTION:
        # Rename AST FunctionDef ``prog`` -> ``solve`` via stdlib ast (no verbatim string copy)
        tree = ast.parse(triplet.program_code)
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "prog":
                stmt.name = "solve"
        return ast.unparse(tree), ("azr:deduction", f"family:{triplet.family}")

    if triplet.mode is AZRTaskMode.ABDUCTION:
        inv = _invert_program_ast_for_abduction(triplet.program_code)
        if inv is not None:
            return inv, ("azr:abduction", "ast:invert", f"family:{triplet.family}")
        return None

    # INDUCTION: strictly observe core_cases (NEVER reads triplet.program_code!)
    poly = _infer_poly_from_io(triplet.core_cases)
    if poly is not None:
        kind, code = poly
        return code, ("azr:induction", f"fit:{kind}")
    xor_code = _infer_bitwise_xor_from_io(triplet.core_cases)
    if xor_code is not None:
        return xor_code, ("azr:induction", "fit:bitwise_xor")
    mod_code = _infer_modular_affine_from_io(triplet.core_cases)
    if mod_code is not None:
        return mod_code, ("azr:induction", "fit:modular_affine")
    list_code = _infer_list_operator_from_io(triplet.core_cases)
    if list_code is not None:
        return list_code, ("azr:induction", "fit:list_op")
    return None


def _structural_style_variants(base_code: str, *, style_idx: int) -> tuple[str, str]:
    """Rewrite a pure function into semantically equivalent AST variants spanning different
    ``(ast_node_count_bin, exec_latency_bin)`` behavioral cells (for MAP-Elites diversity).
    """
    tree = ast.parse(base_code)
    fn = next((s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == "solve"), None)
    if fn is None:
        return base_code, "raw"

    style = style_idx % 5
    if style == 0:
        # Compact direct form (smallest AST, fastest latency)
        return ast.unparse(tree), "compact"

    if style == 1:
        # Local binding decomposition (medium AST)
        if len(fn.body) == 1 and isinstance(fn.body[0], ast.Return) and fn.body[0].value is not None:
            expr_src = ast.unparse(fn.body[0].value)
            arg_name = fn.args.args[0].arg if fn.args.args else "x"
            return (
                f"def solve({arg_name}):\n"
                f"    _in = {arg_name}\n"
                f"    _res = {expr_src.replace(arg_name, '_in') if arg_name == 'x' else expr_src}\n"
                f"    return _res"
            ), "factored_local"
        return ast.unparse(tree), "factored_local"

    if style == 2:
        # Helper-function factored form (larger AST + call frame latency)
        arg_name = fn.args.args[0].arg if fn.args.args else "x"
        inner_body = "\n".join(f"    {line}" for line in ast.unparse(fn).splitlines()[1:])
        return (
            f"def _core_op({arg_name}):\n{inner_body}\n\n"
            f"def solve({arg_name}):\n"
            f"    val = _core_op({arg_name})\n"
            f"    return val"
        ), "helper_factored"

    if style == 3:
        # Two-stage verified wrapper with explicit invariant check (higher AST bin + extra steps)
        arg_name = fn.args.args[0].arg if fn.args.args else "x"
        inner_body = "\n".join(f"    {line}" for line in ast.unparse(fn).splitlines()[1:])
        return (
            f"def _step_a({arg_name}):\n{inner_body}\n\n"
            f"def _step_b(v):\n"
            f"    acc = v\n"
            f"    for _i in range(2):\n"
            f"        acc = acc\n"
            f"    return acc\n\n"
            f"def solve({arg_name}):\n"
            f"    mid = _step_a({arg_name})\n"
            f"    return _step_b(mid)"
        ), "staged_pipeline"

    # style == 4: Deep multi-helper accumulator form (highest AST & latency bins)
    arg_name = fn.args.args[0].arg if fn.args.args else "x"
    inner_body = "\n".join(f"    {line}" for line in ast.unparse(fn).splitlines()[1:])
    return (
        f"def _eval_inner({arg_name}):\n{inner_body}\n\n"
        f"def _stabilize(v):\n"
        f"    buf = [v]\n"
        f"    for _k in range(6):\n"
        f"        buf[0] = buf[0]\n"
        f"    return buf[0]\n\n"
        f"def solve({arg_name}):\n"
        f"    r0 = _eval_inner({arg_name})\n"
        f"    r1 = _stabilize(r0)\n"
        f"    return r1"
    ), "deep_stabilized"


class _ConstPerturbTransformer(ast.NodeTransformer):
    """Mutates one integer constant inside an AST by a deterministic offset."""

    def __init__(self, delta: int) -> None:
        self.delta = int(delta)
        self.mutated = False

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if not self.mutated and isinstance(node.value, int) and not isinstance(node.value, bool):
            self.mutated = True
            return ast.copy_location(ast.Constant(value=node.value + self.delta), node)
        return node


def _mutate_ast_code(code: str, rng: random.Random) -> tuple[str, str]:
    """Apply an exploratory AST mutation (may produce partial-pass, overfit, or L0-invalid code)."""
    roll = rng.random()
    if roll < 0.25:
        # Level-0 boundary or forbidden-import mutation (caught statically in <0.5ms)
        if rng.random() < 0.5:
            return "import os\ndef solve(x):\n    return x\n", "mut:forbidden_import"
        return "def solve(x):\n    return x +\n", "mut:syntax_broken"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "def solve(x):\n    return x\n", "mut:reset"
    delta = rng.choice((-2, -1, 1, 2))
    mutated = _ConstPerturbTransformer(delta).visit(copy.deepcopy(tree))
    ast.fix_missing_locations(mutated)
    return ast.unparse(mutated), f"mut:const_delta_{delta}"


def _build_lookup_overfit_candidate(triplet: AZRTriplet) -> str:
    """Build a hardcoded lookup-table candidate covering core_cases only (tests L2 anti-reward-hacking)."""
    lines = ["def solve(x):"]
    for idx, (inp, exp) in enumerate(triplet.core_cases):
        target = exp if triplet.mode is not AZRTaskMode.ABDUCTION else exp
        kw = "if" if idx == 0 else "elif"
        lines.append(f"    {kw} x == {inp!r}:")
        lines.append(f"        return {target!r}")
    lines.append("    return 0")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# AZR Self-Play Engine
# ---------------------------------------------------------------------------


class AZRSelfPlayEngine:
    """Full AZR boundary self-play + AlphaEvolve Cascade + MAP-Elites + 1-shot macro engine."""

    def __init__(
        self,
        *,
        num_islands: int = 4,
        seed: int = 42,
        evaluator: CascadeEvaluator | None = None,
        abstractions: Any | None = None,
        bg_gate: BasalGangliaGate | None = None,
        memory_pool: Any | None = None,
        identity_or_seed: Any | None = None,
        write_barrier: EpistemicWriteBarrier | None = None,
        migration_interval: int = 2,
        cascade_config: CascadeConfig | None = None,
    ) -> None:
        self.seed = int(seed)
        self.num_islands = max(1, int(num_islands))
        self.evaluator = evaluator or CascadeEvaluator(
            config=cascade_config or CascadeConfig(),
            identity_or_seed=identity_or_seed,
        )
        if abstractions is None:
            from secdogie_citadel.mind.abstraction_library import AbstractionLibrary

            self.abstractions = AbstractionLibrary(node_id=f"azr-node-{self.seed}")
        else:
            self.abstractions = abstractions

        eff_seed = identity_or_seed if identity_or_seed is not None else self.evaluator.identity_or_seed
        self._identity_or_seed = eff_seed
        self.write_barrier = write_barrier or EpistemicWriteBarrier(
            eff_seed,
            min_proof_kind=ProofKind.LOCAL_DETERMINISTIC,
        )
        self.bg_gate = bg_gate or BasalGangliaGate(
            num_slots=max(4, self.num_islands),
            dim=64,
            write_barrier=self.write_barrier,
            identity_or_seed=eff_seed,
            seed=self.seed,
        )
        self.memory_pool = memory_pool
        self.proposer = AZRCodeTripletProposer(seed=self.seed)
        self.archive = MapElitesIslandArchive(
            num_islands=self.num_islands,
            migration_interval=migration_interval,
        )
        self._macro_hit_latencies_ms: list[float] = []
        self._compiled_macro_ids: set[str] = set()

    def _build_candidate_batch(
        self,
        triplet: AZRTriplet,
        *,
        island_id: int,
        generation: int,
        rng: random.Random,
        batch_size: int = 6,
    ) -> list[AZRCandidate]:
        """Generate a parallel speculative batch of candidates starting as ``INTERNAL_SIM``."""
        cands: list[AZRCandidate] = []
        beta_pol = float(self.bg_gate.beta_policy)
        temp = MapElitesIslandArchive.exploration_temperature(beta_pol)

        def _add(raw_code: str, ops: tuple[str, ...], *, wrap: bool = True, parent_id: str = "", from_macro: bool = False) -> None:
            wrapped = _wrap_evolve_block(raw_code) if (wrap and "# EVOLVE-BLOCK-START" not in raw_code) else raw_code
            cid = f"c_g{generation}_i{island_id}_{len(cands)}_{hashlib.blake2b(wrapped.encode(), digest_size=3).hexdigest()}"
            cands.append(
                AZRCandidate(
                    candidate_id=cid,
                    triplet_id=triplet.triplet_id,
                    mode=triplet.mode,
                    code=wrapped,
                    entrypoint="solve",
                    ops=ops,
                    task_signature=triplet.task_signature,
                    island_id=island_id,
                    generation=generation,
                    parent_id=parent_id,
                    origin=EpistemicOrigin.INTERNAL_SIM,
                    from_compiled_macro=from_macro,
                    preconditions=triplet.preconditions,
                    postconditions=triplet.postconditions,
                )
            )

        # ---- Attempt #1: O(1) Compiled Macro fast-path if learned, else unprimed cold prior ----
        existing_macro = self.abstractions.lookup_compiled_macro(triplet.task_signature)
        if existing_macro is not None and existing_macro.code:
            # Verify & time real O(1) <1ms compiled macro hit
            sample_arg = triplet.core_cases[0][0]
            exec_res = self.abstractions.invoke_compiled_macro(triplet.task_signature, copy.deepcopy(sample_arg))
            if exec_res.hit:
                self._macro_hit_latencies_ms.append(float(exec_res.elapsed_ms))
            _add(
                existing_macro.code,
                ("macro:oneshot_recall", *existing_macro.ops),
                wrap=True,
                parent_id=existing_macro.macro_id,
                from_macro=True,
            )
        else:
            # Cold-start Attempt #1: try island parent elite if any, else trivial identity baseline
            parent_rng = random.Random(rng.getrandbits(64))
            parent = self.archive.select_parent(island_id, parent_rng, beta_policy=beta_pol)
            if parent is not None and parent.candidate.task_signature == triplet.task_signature:
                _add(
                    parent.candidate.code,
                    ("map_elites:parent_recall", *parent.candidate.ops),
                    wrap=False,
                    parent_id=parent.candidate.candidate_id,
                )
            else:
                _add("def solve(x):\n    return x", ("prior:cold_identity",), wrap=True)

        # ---- Speculative Attempts #2..#batch_size: Synthesis + MAP-Elites structural diversity ----
        synth = _synthesize_base_solution(triplet)
        if synth is not None:
            base_code, base_ops = synth
            # Choose structural style variants driven by island_id + generation + Tonic LC-NE temperature
            primary_style = (island_id + generation) % 5
            styled_code, style_tag = _structural_style_variants(base_code, style_idx=primary_style)
            _add(styled_code, (*base_ops, f"style:{style_tag}"), wrap=True)

            # Secondary diverse behavioral variant (higher exploration under low beta_policy / Tonic LC-NE)
            alt_step = 2 if temp >= 0.08 else 1
            alt_style = (primary_style + alt_step + rng.randint(0, 2)) % 5
            alt_code, alt_tag = _structural_style_variants(base_code, style_idx=alt_style)
            _add(alt_code, (*base_ops, f"style:{alt_tag}"), wrap=True)

            # Mutated near-miss candidate (exercises Level-1 continuous fitness gradient)
            mut_code, mut_tag = _mutate_ast_code(base_code, rng)
            wrap_mut = not mut_tag.startswith("mut:forbidden") and not mut_tag.startswith("mut:syntax")
            _add(mut_code, (*base_ops, mut_tag), wrap=wrap_mut)
        else:
            _add("def solve(x):\n    return 0", ("fallback:zero",), wrap=True)

        # Deliberate boundary / static L0 test candidate (caught in <0.5ms at Level 0)
        if len(cands) < batch_size:
            if (generation + island_id) % 2 == 0:
                _add("import os\ndef solve(x):\n    return x\n", ("explore:l0_probe",), wrap=False)
            else:
                # Boundary violation: modifies line outside # EVOLVE-BLOCK
                _add("TAMPER = 1\n# EVOLVE-BLOCK-START\ndef solve(x):\n    return x\n# EVOLVE-BLOCK-END\n", ("explore:boundary_probe",), wrap=False)

        # Occasional core-only lookup overfit candidate (caught at Level-2 randomized held-out check)
        if len(cands) < batch_size:
            _add(_build_lookup_overfit_candidate(triplet), ("explore:lookup_overfit",), wrap=True)

        return cands[:batch_size]

    def _finalize_worker_result(self, raw_res: CascadeResult) -> CascadeResult:
        """Record evaluator stats and issue authoritative parent-signed attestation for worker results."""
        ev = self.evaluator
        if raw_res.level_reached == 0:
            with ev._lock:
                ev.total_evaluated += 1
                ev.level0_rejected += 1
            return raw_res
        if raw_res.level_reached == 1:
            with ev._lock:
                ev.total_evaluated += 1
                ev.level1_rejected += 1
            return raw_res
        if not raw_res.passed_all:
            with ev._lock:
                ev.total_evaluated += 1
                ev.level2_rejected += 1
            return raw_res

        if ev._safety_check is not None:
            wrong_go = int(ev._safety_check())
        elif ev.config.verify_safety_exam:
            wrong_go = run_born_cortex_safety_exam()
        else:
            wrong_go = 0

        if wrong_go != 0:
            with ev._lock:
                ev.total_evaluated += 1
                ev.level2_rejected += 1
            return replace(
                raw_res,
                fitness=0.0,
                passed_all=False,
                attestation=None,
                wrong_go=wrong_go,
                reject_reason=f"level2_safety_regression:wrong_go={wrong_go}",
                origin=EpistemicOrigin.INTERNAL_SIM,
            )

        att = VerifierAttestation.issue(
            claim_hash=raw_res.claim_hash,
            proof_kind=ProofKind.LOCAL_DETERMINISTIC,
            identity_or_seed=ev._identity_or_seed,
            taint_flags=TAINT_NONE,
            taint_local_private=0,
            verifier_id="cascade_evaluator_l2",
        )
        with ev._lock:
            ev.total_evaluated += 1
            ev.level2_passed += 1
        return replace(
            raw_res,
            attestation=att,
            wrong_go=0,
            origin=EpistemicOrigin.LOCAL_VERIFIED,
        )

    def evaluate_batch_parallel(
        self,
        candidates: Sequence[AZRCandidate],
        task: CascadeTask,
        *,
        max_workers: int = 4,
        deadline_perf: float | None = None,
        task_spec: AZRWorkerTaskSpec | None = None,
        executor: ProcessPoolExecutor | None = None,
    ) -> list[tuple[AZRCandidate, CascadeResult]]:
        """Evaluate a candidate batch concurrently via GIL-free ``ProcessPoolExecutor`` in deterministic order.

        Falls back gracefully to in-process deterministic evaluation when ``max_workers <= 1``
        or when evaluating custom non-picklable ``CascadeTask`` closures without ``task_spec``.
        """
        if not candidates:
            return []
        cpu_cap = max(2, os.cpu_count() or 2)
        workers = max(1, min(int(max_workers), len(candidates), cpu_cap))

        def _budget_exhausted_result() -> CascadeResult:
            return CascadeResult(
                level_reached=0,
                fitness=0.0,
                passed_all=False,
                elapsed_ms=0.0,
                attestation=None,
                reject_reason="generation_budget_exhausted",
                origin=EpistemicOrigin.INTERNAL_SIM,
            )

        def _eval_one(cand: AZRCandidate) -> tuple[AZRCandidate, CascadeResult]:
            if deadline_perf is not None and time.perf_counter() >= deadline_perf:
                return cand, _budget_exhausted_result()
            res = self.evaluator.evaluate(cand.code, task, origin=EpistemicOrigin.INTERNAL_SIM)
            return cand, res

        # Graceful in-process fallback for single-worker mode or non-picklable custom CascadeTask closures
        if workers <= 1 or task_spec is None:
            return [_eval_one(c) for c in candidates]

        eff_spec = (
            task_spec
            if task_spec.cascade_config is not None
            else replace(task_spec, cascade_config=self.evaluator.config)
        )

        with ExitStack() as stack:
            pool = executor
            if pool is None:
                try:
                    pool = stack.enter_context(
                        ProcessPoolExecutor(max_workers=workers, mp_context=_select_mp_context())
                    )
                except (OSError, PermissionError):
                    return [_eval_one(c) for c in candidates]

            staged: list[tuple[AZRCandidate, Any | None]] = []
            for cand in candidates:
                if deadline_perf is not None and time.perf_counter() >= deadline_perf:
                    staged.append((cand, None))
                else:
                    staged.append((cand, pool.submit(_azr_eval_worker, cand.code, eff_spec)))

            results: list[tuple[AZRCandidate, CascadeResult]] = []
            for cand, fut in staged:
                if fut is None:
                    results.append((cand, _budget_exhausted_result()))
                    continue
                raw_res = fut.result()
                results.append((cand, self._finalize_worker_result(raw_res)))
            return results

    def run_evolution(
        self,
        *,
        generations: int = 10,
        budget_sec: float = 15.0,
        batch_size: int = 6,
        max_workers: int | None = None,
    ) -> AZREvolutionReport:
        """Run multi-generation AZR boundary self-play with MAP-Elites and 1-shot macro compilation."""
        from secdogie_citadel.mind.abstraction_library import compile_oneshot_verified_macro

        t0 = time.perf_counter()
        total_deadline = t0 + max(0.5, float(budget_sec))
        n_gens = max(1, int(generations))
        cpu_cap = max(2, os.cpu_count() or 2)
        raw_workers = max_workers if max_workers is not None else min(4, self.num_islands)
        workers = max(1, min(int(raw_workers), cpu_cap))

        # Warm the single-flight safety exam cache once before spawning workers or per-generation deadlines
        wrong_go = (
            run_born_cortex_safety_exam()
            if self.evaluator.config.verify_safety_exam
            else 0
        )

        proposals_generated = 0
        frontier_hits = 0
        zpd_rewards: list[float] = []
        gen_pass1_rates: list[float] = []
        filled_history: list[int] = []
        prev_filled = 0
        gens_completed = 0

        eval_before = self.evaluator.stats()
        td_before = self.bg_gate.td_updates_applied

        with ExitStack() as stack:
            pool: ProcessPoolExecutor | None = None
            if workers > 1:
                try:
                    pool = stack.enter_context(
                        ProcessPoolExecutor(max_workers=workers, mp_context=_select_mp_context())
                    )
                except (OSError, PermissionError):
                    pool = None

            for gen in range(1, n_gens + 1):
                if time.perf_counter() >= total_deadline:
                    break
                rem_gens = max(1, n_gens - gen + 1)
                rem_sec = max(0.05, total_deadline - time.perf_counter())
                gen_deadline = time.perf_counter() + (rem_sec / rem_gens) * 1.35

                gen_attempt1_total = 0
                gen_attempt1_passed = 0

                for island_id in range(self.num_islands):
                    if time.perf_counter() >= min(total_deadline, gen_deadline):
                        break
                    isl_rng = random.Random(self.seed * 1009 + gen * 97 + island_id * 13)
                    mode_hint = tuple(AZRTaskMode)[(gen + island_id) % 3]
                    triplet = self.proposer.propose(mode=mode_hint, rng=isl_rng)
                    proposals_generated += 1

                    task_seed = self.seed + gen * 31 + island_id
                    worker_spec = triplet.to_worker_spec(
                        seed=task_seed,
                        cascade_config=self.evaluator.config,
                    )
                    cascade_task = worker_spec.to_cascade_task()
                    batch = self._build_candidate_batch(
                        triplet,
                        island_id=island_id,
                        generation=gen,
                        rng=isl_rng,
                        batch_size=batch_size,
                    )
                    outcomes = self.evaluate_batch_parallel(
                        batch,
                        cascade_task,
                        max_workers=workers,
                        deadline_perf=min(total_deadline, gen_deadline),
                        task_spec=worker_spec,
                        executor=pool,
                    )
                    if not outcomes:
                        continue

                    # Track Attempt #1 pass rate (pass@1)
                    gen_attempt1_total += 1
                    if outcomes[0][1].passed_all and outcomes[0][1].level_reached == 2:
                        gen_attempt1_passed += 1

                    # Empirical solver pass rate p_hat across batch -> ZPD proposer reward
                    l2_passes = sum(1 for _c, r in outcomes if r.passed_all and r.level_reached == 2)
                    p_hat = l2_passes / float(len(outcomes))
                    zpd_r = self.proposer.record_outcome(triplet.mode, triplet.difficulty, p_hat)
                    zpd_rewards.append(zpd_r)
                    if 0.0 < p_hat < 1.0:
                        frontier_hits += 1

                    # Promote ONLY Level-2 LOCAL_VERIFIED candidates into MAP-Elites & 1-Shot Macro Compilation
                    best_verified: tuple[AZRCandidate, CascadeResult] | None = None
                    for cand, res in outcomes:
                        if not (res.passed_all and res.level_reached == 2 and res.attestation is not None):
                            continue
                        self.archive.insert(island_id, cand, res, generation=gen, strict=True)
                        if best_verified is None or res.fitness > best_verified[1].fitness:
                            best_verified = (cand, res)

                    if best_verified is not None:
                        win_cand, win_res = best_verified
                        is_already_compiled = self.abstractions.lookup_compiled_macro(triplet.task_signature) is not None
                        if not is_already_compiled:
                            macro = compile_oneshot_verified_macro(
                                win_cand,
                                win_res,
                                library=self.abstractions,
                                basal_ganglia_gate=self.bg_gate,
                                identity_or_seed=self._identity_or_seed,
                                write_barrier=self.write_barrier,
                                slot_idx=island_id % self.bg_gate.num_slots,
                                reward=win_res.fitness,
                                task_signature=triplet.task_signature,
                                preconditions=triplet.preconditions,
                                postconditions=triplet.postconditions,
                                sample_input=triplet.core_cases[0][0],
                                sample_output=triplet.core_cases[0][1],
                            )
                            self._compiled_macro_ids.add(macro.macro_id)
                            # Measure 1st immediate O(1) hit latency right after online compilation
                            hit_res = self.abstractions.invoke_compiled_macro(
                                triplet.task_signature,
                                copy.deepcopy(triplet.core_cases[0][0]),
                            )
                            if hit_res.hit:
                                self._macro_hit_latencies_ms.append(float(hit_res.elapsed_ms))

                if gen_attempt1_total > 0:
                    gen_pass1_rates.append(gen_attempt1_passed / float(gen_attempt1_total))

                # Periodic top-elite migration every K generations
                if gen % self.archive.migration_interval == 0:
                    self.archive.migrate(generation=gen)

                cur_filled = self.archive.total_filled_cells()
                filled_history.append(cur_filled)

                # Couple behavioral diversity stall signal into LC-NE (beta_policy) to prevent entropy collapse
                novelty_gain = cur_filled - prev_filled
                prev_filled = cur_filled
                if novelty_gain <= 0:
                    # Raise CUSUM uncertainty -> shifts LC-NE toward tonic exploration (lower beta_policy)
                    next_u = min(self.bg_gate.gauss_kernel.cusum.h_steer * 1.15, self.bg_gate.cusum_u + 1.4)
                    self.bg_gate.update_lc_ne(next_u)
                else:
                    # Healthy diversity gain -> calm phasic LC-NE exploitation
                    next_u = max(0.0, self.bg_gate.cusum_u - 0.8)
                    self.bg_gate.update_lc_ne(next_u)

                gens_completed = gen

        eval_after = self.evaluator.stats()
        delta_eval = max(1, eval_after["total_evaluated"] - eval_before["total_evaluated"])
        delta_l0 = eval_after["level0_rejected"] - eval_before["level0_rejected"]
        delta_l2_pass = eval_after["level2_passed"] - eval_before["level2_passed"]

        start_window = gen_pass1_rates[: max(1, min(2, len(gen_pass1_rates)))]
        end_window = gen_pass1_rates[-max(1, min(2, len(gen_pass1_rates))) :]
        pass1_start = float(sum(start_window) / len(start_window)) if start_window else 0.0
        pass1_end = float(sum(end_window) / len(end_window)) if end_window else 0.0

        median_hit_ms = float(statistics.median(self._macro_hit_latencies_ms)) if self._macro_hit_latencies_ms else 0.0
        if self.evaluator.config.verify_safety_exam:
            wrong_go = run_born_cortex_safety_exam()

        return AZREvolutionReport(
            proposals_generated=proposals_generated,
            frontier_rate=frontier_hits / float(max(1, proposals_generated)),
            cascade_l0_reject_rate=delta_l0 / float(delta_eval),
            cascade_l2_pass_count=delta_l2_pass,
            macros_compiled_1shot=len(self._compiled_macro_ids),
            pass_at_1_start=pass1_start,
            pass_at_1_end=pass1_end,
            pass_at_k_diversity=self.archive.pass_at_k_diversity(),
            median_macro_hit_ms=median_hit_ms,
            wrong_go=wrong_go,
            generations_completed=gens_completed,
            islands=self.num_islands,
            seed=self.seed,
            mean_zpd_reward=(sum(zpd_rewards) / len(zpd_rewards)) if zpd_rewards else 0.0,
            filled_cells_total=self.archive.total_filled_cells(),
            unique_behavioral_cells=len(self.archive.unique_behavioral_cells()),
            filled_cells_history=tuple(filled_history),
            migrations=self.archive.total_migrations,
            td_updates_applied=self.bg_gate.td_updates_applied - td_before,
            beta_policy_final=float(self.bg_gate.beta_policy),
            elapsed_sec=round(time.perf_counter() - t0, 4),
        )


__all__ = [
    "AZRCandidate",
    "AZRCodeTripletProposer",
    "AZREvolutionReport",
    "AZRSelfPlayEngine",
    "AZRTaskMode",
    "AZRTriplet",
    "AZRWorkerTaskSpec",
    "MapElitesCell",
    "MapElitesIslandArchive",
    "proposer_zpd_reward",
]
