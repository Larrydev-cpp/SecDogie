#!/usr/bin/env python3
"""PR-10 Benchmark: TEM-t Key-Value Hippocampus, vmPFC/EC Hexagonal Grid & Waking EVB SWR Replay.

Quantifies all three neuroscience-grounded pillars and verifies strict zero-regression thresholds:
1. vmPFC/EC 6-Fold Hexagonal Symmetry Ratio & Posterior/Anterior Long-Axis Dual-Scale Separation
   + Online Affective Transition Error Reduction.
2. Gershman (2025) Feeling-of-Knowing Interference Detection + Disambiguation Recovery,
   Dual-Path PFC/EC Pattern Completion, and Whittington (2022) TEM-t Causal Unmasking / Q-K Invariance.
3. Mattar & Daw (2018) Waking EVB (Gain x Need) Forward/Backward Direction Accuracy,
   Anti-Rumination Suppression, Anti-Hallucination R6 Block Rate, and Per-Tick Latency.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for sub in ("citadel", "life", "identity", "transport", "node"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from secdogie_citadel.cortex.affective_grid import (  # noqa: E402
    HippocampalLongAxisGrid,
    measure_sixfold_symmetry_ratio,
)
from secdogie_citadel.cortex.evb_replay import EVBSWRReplayer, ReplayDirection  # noqa: E402
from secdogie_citadel.cortex.provenance import EpistemicOrigin  # noqa: E402
from secdogie_citadel.cortex.temt_memory import (  # noqa: E402
    HippocampalKVTrace,
    TEMTHippocampalBridge,
    TEMTHippocampalMemory,
)


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def run_benchmark() -> dict[str, object]:
    rng = np.random.default_rng(20261099)

    # --- Pillar 1: vmPFC/EC Hexagonal Grid & Long-Axis Dual-Scale Coding ---
    sym = measure_sixfold_symmetry_ratio(scale=0.45, radius=0.45, num_angles=72)
    grid = HippocampalLongAxisGrid(transition_lr=0.30)

    p0 = grid.encode_posterior(0.10, 0.30)
    p1 = grid.encode_posterior(0.22, 0.40)
    a0 = grid.encode_anterior(0.10, 0.30)
    a1 = grid.encode_anterior(0.22, 0.40)
    post_shift = 1.0 - float(np.dot(p0, p1))
    ant_shift = 1.0 - float(np.dot(a0, a1))
    long_axis_ratio = post_shift / max(1e-9, ant_shift)

    cycle = [(0.20, 0.20), (0.55, 0.40), (0.10, 0.70), (-0.35, 0.50)]
    epoch_errs = []
    for _ in range(12):
        errs = [grid.step(valence_fast=v, arousal_fast=a, valence_slow=0.10, arousal_slow=0.45).affective_prediction_error for v, a in cycle]
        epoch_errs.append(float(np.mean(errs)))
    err_reduction_pct = 100.0 * (1.0 - epoch_errs[-1] / max(1e-9, epoch_errs[1]))

    # --- Pillar 2: TEM-t Key-Value Decoupling, FOK Disambiguation & Causal Bridge ---
    mem = TEMTHippocampalMemory(
        task_dim=32,
        partner_dim=16,
        affect_dim=grid.combined_dim,
        key_dim=128,
        value_dim=64,
        fok_sim_threshold=0.35,
        fok_margin_threshold=0.10,
    )
    shared_task = _unit_vec(rng, 32)
    shared_partner = _unit_vec(rng, 16)
    _, _, g_aff_a = grid.encode_combined(valence_fast=0.75, arousal_fast=0.15, valence_slow=0.65, arousal_slow=0.20)
    _, _, g_aff_b = grid.encode_combined(valence_fast=-0.80, arousal_fast=0.90, valence_slow=-0.60, arousal_slow=0.80)
    val_a = _unit_vec(rng, 64)
    val_b = _unit_vec(rng, 64)
    val_b -= float(np.dot(val_b, val_a)) * val_a
    val_b = (val_b / float(np.linalg.norm(val_b))).astype(np.float32)

    frame_a = mem.build_frame(g_task=shared_task, g_partner=shared_partner, g_affect=g_aff_a, tick=1)
    frame_b = mem.build_frame(g_task=shared_task, g_partner=shared_partner, g_affect=g_aff_b, tick=2)
    mem.store_episode("fok_a", frame=frame_a, value_vec=val_a, salience=0.55, prediction_error=0.15)
    mem.store_episode("fok_b", frame=frame_b, value_vec=val_b, salience=0.95, prediction_error=0.90, sigma=0.85, conflict_lesson=0.90)

    ambig_res = mem.query_top_down_pfc(mem.build_frame(g_task=shared_task, g_partner=shared_partner, g_affect=None))
    disamb_a = mem.query_top_down_pfc(frame_a)
    ec_rec = mem.query_bottom_up_ec(val_a)

    # TEM-t Causal Bridge zero future leakage & strict Q/K invariance to X
    bridge = TEMTHippocampalBridge(mem)
    seq_e = np.stack(
        [
            mem.build_frame(g_partner=_unit_vec(rng, 16), g_affect=g_aff_a, action_id=f"a{i % 3}", advance_path=True).combined_g
            for i in range(10)
        ],
        axis=0,
    )
    seq_x1 = np.stack([_unit_vec(rng, 64) for _ in range(10)], axis=0)
    seq_x2 = np.stack([_unit_vec(rng, 64) for _ in range(10)], axis=0)
    att1 = bridge.causal_temt_attention(seq_e, seq_x1, causal_mask=True)
    att2 = bridge.causal_temt_attention(seq_e, seq_x2, causal_mask=True)
    future_leak = float(np.max(np.abs(np.triu(att1.attention_weights, k=1))))
    qk_content_invariance = bool(np.array_equal(att1.attention_weights, att2.attention_weights))

    # --- Pillar 3: Waking-State EVB (Gain x Need) SWR Replayer ---
    replayer = EVBSWRReplayer(temt_memory=mem, evb_min_threshold=0.05, refractory_decay=1.5)
    replayer.observe_transition("s0", "fok_a", weight=3.0)
    mem._traces.append(
        HippocampalKVTrace(
            trace_id="kv-corrupt-bench",
            concept_id="unverified_ghost",
            frame_g=frame_a.combined_g.copy(),
            key_k=mem.encode_key_from_frame(frame_a.combined_g, separate=True),
            value_x=_unit_vec(rng, 64),
            origin=EpistemicOrigin.EXTERNAL_WEB,
            salience=1.0,
            prediction_error=1.0,
            sigma=1.0,
            conflict_lesson=1.0,
        )
    )
    b1 = replayer.maybe_replay(current_frame=frame_a, predicted_next_frame=frame_a, current_concept="s0", current_tick=1, is_idle_dmn=True, max_events=2)
    b2 = replayer.maybe_replay(current_frame=frame_a, predicted_next_frame=frame_a, current_concept="s0", current_tick=2, is_idle_dmn=True, max_events=1)

    by_id = {ev.concept_id: ev for ev in b1.events}
    forward_ok = "fok_a" in by_id and by_id["fok_a"].direction is ReplayDirection.FORWARD_PLANNING
    backward_ok = "fok_b" in by_id and by_id["fok_b"].direction is ReplayDirection.BACKWARD_CONSOLIDATION
    anti_rumination_ok = b2.rumination_suppressed_count >= 1
    anti_hallucination_ok = b1.unverified_skipped_count == 1 and all(ev.origin is EpistemicOrigin.LOCAL_VERIFIED for ev in b1.events)

    # --- Per-Tick Overhead Micro-Benchmark (500 cycles) ---
    mem._traces.pop()  # remove fault-injected trace for steady-state timing
    t0 = time.perf_counter()
    for step in range(500):
        st = grid.step(valence_fast=0.15, arousal_fast=0.35, valence_slow=0.10, arousal_slow=0.30)
        fr = mem.build_frame(g_partner=shared_partner, g_affect=st.combined_grid_coord, action_id="step", advance_path=True, tick=step)
        mem.query_dual_path(pfc_frame_g=fr, ec_sensory_x=val_a, top_k=2)
        replayer.maybe_replay(current_frame=fr, current_tick=step + 10, is_idle_dmn=True, max_events=2)
    mean_tick_ms = ((time.perf_counter() - t0) * 1000.0) / 500.0

    thresholds = {
        "sixfold_to_fourfold_ratio_ge_10": sym["sixfold_to_fourfold_ratio"] >= 10.0,
        "long_axis_post_over_ant_ge_3": long_axis_ratio >= 3.0,
        "affective_transition_err_reduction_ge_55pct": err_reduction_pct >= 55.0,
        "fok_interference_detected": ambig_res.feeling_of_knowing is True,
        "fok_disambiguation_cosine_ge_0_90": float(np.dot(disamb_a.evoked_value, val_a)) >= 0.90,
        "ec_bottom_up_frame_completion_ge_0_90": float(np.dot(ec_rec.completed_frame, frame_a.combined_g)) >= 0.90,
        "temt_causal_future_leak_eq_0": future_leak == 0.0,
        "temt_qk_content_invariance": qk_content_invariance,
        "evb_forward_and_backward_unified": forward_ok and backward_ok,
        "evb_anti_rumination_active": anti_rumination_ok,
        "evb_anti_hallucination_r6_block": anti_hallucination_ok,
        "mean_tick_ms_lt_0_50": mean_tick_ms < 0.50,
    }
    return {
        "benchmark": "pr10_temt_hexgrid_evb",
        "metrics": {
            "sixfold_to_fourfold_ratio": sym["sixfold_to_fourfold_ratio"],
            "harmonic_6": sym["harmonic_6"],
            "harmonic_4": sym["harmonic_4"],
            "long_axis_post_to_ant_ratio": round(long_axis_ratio, 4),
            "affective_transition_err_reduction_pct": round(err_reduction_pct, 2),
            "fok_interference_detected": ambig_res.feeling_of_knowing,
            "fok_disambiguation_value_cosine": round(float(np.dot(disamb_a.evoked_value, val_a)), 6),
            "ec_bottom_up_frame_cosine": round(float(np.dot(ec_rec.completed_frame, frame_a.combined_g)), 6),
            "temt_causal_future_leak": future_leak,
            "temt_qk_content_invariance": qk_content_invariance,
            "evb_forward_planning_ok": forward_ok,
            "evb_backward_consolidation_ok": backward_ok,
            "evb_anti_rumination_ok": anti_rumination_ok,
            "evb_anti_hallucination_r6_ok": anti_hallucination_ok,
            "mean_tick_ms": round(mean_tick_ms, 4),
        },
        "thresholds": thresholds,
        "all_thresholds_passed": all(thresholds.values()),
    }


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["all_thresholds_passed"] else 1)
