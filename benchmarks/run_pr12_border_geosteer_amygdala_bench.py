#!/usr/bin/env python3
"""PR-12 Quantitative Benchmark: Border-Cell Reset + Topological Map, GeoSteer/Directer Policy Rewriter,
and Amygdala-Hippocampus Dual-Band Gating + Frontotemporal Pragmatic Decoupling.

Verifies all three neuroscience & AI-systems pillars plus C11 SIMD latency (< 0.05 ms combined hotpath).
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for sub in ("citadel", "life", "identity", "transport", "node"):
    p = str(REPO_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from secdogie_citadel.cortex.evb_replay import (  # noqa: E402
    COSTA_OPTIMAL_THETA_PHASE_RAD,
    EVBSWRReplayer,
    evaluate_dual_band_separation,
)
from secdogie_citadel.cortex.gauss_gate_core import is_native_simd_available, native_simd_backend  # noqa: E402
from secdogie_citadel.cortex.larimar_adapter import (  # noqa: E402
    LarimarMemoryAdapter,
    geosteer_rotate,
)
from secdogie_citadel.cortex.provenance import EpistemicOrigin  # noqa: E402
from secdogie_citadel.cortex.temt_memory import (  # noqa: E402
    PathIntegrator,
    TEMTHippocampalMemory,
    border_reset_step,
)
from secdogie_citadel.mind.persona_subspace import PersonaSubspaceMemory  # noqa: E402


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def _rms(vec: np.ndarray) -> float:
    return float(np.sqrt(np.mean(vec.astype(np.float64) ** 2)))


def run_benchmark() -> dict[str, object]:
    rng = np.random.default_rng(20261299)

    # --- Pillar 1: Supramodal Border-Cell Reset & Hybrid Topological Map ---
    dim_t = 32
    pi_true = PathIntegrator(dim=dim_t, seed=909)
    pi_noisy = PathIntegrator(dim=dim_t, seed=909)
    north = np.zeros(dim_t, dtype=np.float32)
    north[0] = 1.0
    east = np.zeros(dim_t, dtype=np.float32)
    east[1] = 1.0
    for _ in range(35):
        pi_true.step("north")
        pi_noisy.step("north", drift_noise_vec=(0.08 * rng.standard_normal(dim_t)).astype(np.float32))
    pi_noisy.register_border_anchor("north_wall", north, pi_true.state, reset_gain=0.92)
    ortho_ev = pi_noisy.apply_border_reset(east)
    hit_ev = pi_noisy.apply_border_reset(north, observed_boundary_normal=north)

    mem = TEMTHippocampalMemory(task_dim=32, partner_dim=16, affect_dim=32, key_dim=128, value_dim=64)
    for pid in ("p0", "p1", "p2", "p3"):
        mem.topological_graph.register_place(pid, _unit_vec(rng, 32))
    mem.topological_graph.add_edge("p0", "p1", metric_cost=1.0)
    mem.topological_graph.add_edge("p1", "p2", metric_cost=1.0)
    mem.topological_graph.add_edge("p2", "p3", metric_cost=1.0)
    mem.topological_graph.add_edge("p0", "p3", action_label="wormhole", metric_cost=0.25, is_wormhole=True)
    worm_route = mem.plan_hybrid_route("p0", "p3")

    # --- Pillar 2: Cross-Model Ridge Alignment + GeoSteer + Directer ---
    adapter = LarimarMemoryAdapter(mem, decoder_dim=64)
    q_proj, _ = np.linalg.qr(rng.standard_normal((256, 64)).astype(np.float64))
    true_w = q_proj.T * 1.25
    x_anc = rng.standard_normal((160, 64)).astype(np.float32)
    y_anc = (x_anc @ true_w + rng.normal(0.0, 0.015, size=(160, 256))).astype(np.float32)
    aligner = adapter.register_model_alignment("bench-llm-256", x_anc, y_anc, origin=EpistemicOrigin.LOCAL_VERIFIED)
    x_eval = rng.standard_normal((50, 64)).astype(np.float32)
    y_eval = (x_eval @ true_w).astype(np.float32)
    transfer_cos = float(
        np.mean(
            [
                float(np.dot(aligner.align_vector(x_eval[i]), y_eval[i]) / (np.linalg.norm(aligner.align_vector(x_eval[i])) * np.linalg.norm(y_eval[i])))
                for i in range(50)
            ]
        )
    )
    adapter.register_policy_basis(
        "bench-llm-256",
        {"directness": _unit_vec(rng, 256), "anti_sycophancy": _unit_vec(rng, 256)},
    )
    h_dec = (rng.standard_normal(256) * 2.0).astype(np.float32)
    res_lock = adapter.rewrite_policy_hidden(
        h_dec,
        policy_polarities={"directness": 1.0},
        model_id="bench-llm-256",
        token_logits=np.array([15.0, 1.0, 0.5, 0.0], dtype=np.float32),
    )
    res_steer = adapter.rewrite_policy_hidden(
        h_dec,
        policy_polarities={"directness": 1.0, "anti_sycophancy": 0.9},
        model_id="bench-llm-256",
        token_logits=np.array([1.0, 0.9, 0.8, 0.7], dtype=np.float32),
    )
    naive_rms_delta = abs(_rms(h_dec + np.float32(1.5) * _unit_vec(rng, 256)) - _rms(h_dec))

    # --- Pillar 3: Amygdala-Hippocampus Dual-Band Gating & Frontotemporal Pragmatic Decoupling ---
    t_pos = EVBSWRReplayer.compute_amygdala_salience_tag(arousal=0.80, valence=+0.80)
    t_neg = EVBSWRReplayer.compute_amygdala_salience_tag(arousal=0.80, valence=-0.80)
    arousal_valence_diff = abs(t_pos.priority_boost - t_neg.priority_boost)

    replayer = EVBSWRReplayer(temt_memory=mem, dual_band_base_margin=0.08, evb_min_threshold=0.05)
    t0_vec = _unit_vec(rng, 32)
    p0_vec = _unit_vec(rng, 16)
    a0_vec = _unit_vec(rng, 32)
    f_tgt = mem.build_frame(g_task=t0_vec, g_partner=p0_vec, g_affect=a0_vec)
    t_lure = (t0_vec + 0.28 * _unit_vec(rng, 32)).astype(np.float32)
    t_lure /= float(np.linalg.norm(t_lure))
    f_lure = mem.build_frame(g_task=t_lure, g_partner=p0_vec, g_affect=a0_vec)
    mem.store_episode("tgt", frame=f_tgt, value_vec=_unit_vec(rng, 64), salience=0.90, prediction_error=0.85)
    mem.store_episode("lure", frame=f_lure, value_vec=_unit_vec(rng, 64), salience=0.85, prediction_error=0.80)

    b_theta = replayer.maybe_replay(
        current_frame=f_tgt,
        current_tick=1,
        amygdala_tag=EVBSWRReplayer.compute_amygdala_salience_tag(0.80, theta_coherence=0.90, alpha_suppression=0.05, theta_phase_rad=COSTA_OPTIMAL_THETA_PHASE_RAD),
        max_events=1,
    )
    t_mid = (0.52 * t0_vec + 0.48 * t_lure).astype(np.float32)
    t_mid /= float(np.linalg.norm(t_mid))
    f_ambig = mem.build_frame(g_task=t_mid, g_partner=p0_vec, g_affect=a0_vec)
    b_alpha = replayer.maybe_replay(
        current_frame=f_ambig,
        current_tick=25,
        amygdala_tag=EVBSWRReplayer.compute_amygdala_salience_tag(0.85, theta_coherence=0.10, alpha_suppression=0.95),
        max_events=2,
    )

    subspace = PersonaSubspaceMemory()
    val_axis = np.zeros(32, dtype=np.float32)
    val_axis[0] = 1.0
    topic = np.zeros(32, dtype=np.float32)
    topic[1] = 1.0
    subspace.observe_verified_alignment(topic, topic, topic, g_gate=1.0, cognitive_profile={"metaphor_density": 0.85})
    u_praise = (0.60 * topic + 0.80 * val_axis).astype(np.float32)
    sarc_intact = subspace.decode_social_pragmatic(
        u_praise,
        context_coord=topic,
        literal_valence_vec=np.array([1.0, 0.2], dtype=np.float32),
        affective_context_vec=np.array([-0.95, 0.2], dtype=np.float32),
        valence_axis_vec=val_axis,
    )
    sarc_lesion = subspace.decode_social_pragmatic(
        u_praise,
        context_coord=topic,
        literal_valence_vec=np.array([1.0, 0.2], dtype=np.float32),
        affective_context_vec=np.array([-0.95, 0.2], dtype=np.float32),
        valence_axis_vec=val_axis,
        frontotemporal_integrity=0.0,
    )
    sincere_lesion = subspace.decode_social_pragmatic(
        u_praise,
        context_coord=topic,
        literal_valence_vec=np.array([1.0, 0.2], dtype=np.float32),
        affective_context_vec=np.array([0.95, 0.2], dtype=np.float32),
        valence_axis_vec=val_axis,
        frontotemporal_integrity=0.0,
    )

    # --- Combined PR-12 3-Kernel C11 SIMD Hotpath Latency ---
    v_dir_256 = _unit_vec(rng, 256)
    e32 = _unit_vec(rng, 32)
    a32 = _unit_vec(rng, 32)
    for _ in range(100):
        geosteer_rotate(h_dec, v_dir_256, 0.25, use_simd=True)
        border_reset_step(e32, a32, north, north, use_simd=True)
        evaluate_dual_band_separation(0.85, 0.70, theta_coherence=0.85, alpha_suppression=0.10, use_simd=True)

    simd_ms = []
    np_ms = []
    for _ in range(1000):
        t0 = time.perf_counter()
        geosteer_rotate(h_dec, v_dir_256, 0.25, use_simd=True)
        border_reset_step(e32, a32, north, north, use_simd=True)
        evaluate_dual_band_separation(0.85, 0.70, theta_coherence=0.85, alpha_suppression=0.10, use_simd=True)
        simd_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        geosteer_rotate(h_dec, v_dir_256, 0.25, use_simd=False)
        border_reset_step(e32, a32, north, north, use_simd=False)
        evaluate_dual_band_separation(0.85, 0.70, theta_coherence=0.85, alpha_suppression=0.10, use_simd=False)
        np_ms.append((time.perf_counter() - t1) * 1000.0)

    med_simd_ms = float(statistics.median(simd_ms))
    med_np_ms = float(statistics.median(np_ms))
    speedup = med_np_ms / max(1e-9, med_simd_ms)

    metrics = {
        "border_reset_drift_reduction": round(hit_ev.drift_reduction_ratio, 4),
        "border_ortho_false_trigger": bool(ortho_ev.triggered),
        "topological_wormhole_cost": round(worm_route.total_cost, 4),
        "ridge_cross_model_transfer_cos": round(transfer_cos, 4),
        "geosteer_rms_delta": round(res_steer.rms_delta, 8),
        "naive_additive_rms_delta": round(naive_rms_delta, 6),
        "directer_factual_locked": bool(res_lock.skipped_factual_lock and np.array_equal(res_lock.hidden_out, h_dec)),
        "amygdala_arousal_valence_diff": round(arousal_valence_diff, 8),
        "theta_vivid_remember_ok": bool(b_theta.triggered and b_theta.events[0].remember_quality == "vivid_remember"),
        "alpha_false_memory_blocked": int(b_alpha.false_memory_blocked_count),
        "frontotemporal_sarcasm_inverted": bool(sarc_intact.is_sarcastic_or_ironic and float(np.dot(sarc_intact.calibrated_vec, val_axis)) < -0.5),
        "frontotemporal_double_dissociation_ok": bool((not sarc_lesion.is_sarcastic_or_ironic) and (sincere_lesion.pragmatic_mode == "sincere")),
        "pr12_simd_hotpath_median_ms": round(med_simd_ms, 5),
        "pr12_numpy_hotpath_median_ms": round(med_np_ms, 5),
        "pr12_simd_vs_numpy_speedup": round(speedup, 2),
    }
    thresholds = {
        "native_simd_active": bool(is_native_simd_available()),
        "border_reset_reduces_drift_ge_75pct": hit_ev.drift_reduction_ratio >= 0.75,
        "border_ortho_zero_false_triggers": not ortho_ev.triggered,
        "topological_wormhole_shortcut_used": bool(worm_route.found and worm_route.uses_wormhole),
        "ridge_transfer_cos_ge_0_96": transfer_cos >= 0.96,
        "geosteer_rms_delta_lt_1e_5": res_steer.rms_delta < 1e-5,
        "directer_factual_lock_exact": bool(metrics["directer_factual_locked"]),
        "amygdala_valence_invariant": arousal_valence_diff < 1e-9,
        "theta_vivid_remember_active": bool(metrics["theta_vivid_remember_ok"]),
        "alpha_blocks_false_memory_lures": b_alpha.false_memory_blocked_count >= 1 and len(b_alpha.events) == 0,
        "frontotemporal_sarcasm_and_double_dissociation": bool(
            metrics["frontotemporal_sarcasm_inverted"] and metrics["frontotemporal_double_dissociation_ok"]
        ),
        "pr12_simd_hotpath_lt_0_05ms": med_simd_ms < 0.05,
    }
    return {
        "benchmark": "pr12_border_geosteer_amygdala_dualband",
        "simd_backend": native_simd_backend(),
        "metrics": metrics,
        "thresholds": thresholds,
        "all_thresholds_passed": all(thresholds.values()),
    }


if __name__ == "__main__":
    result = run_benchmark()
    print(json.dumps(result, indent=2))
    if not result["all_thresholds_passed"]:
        sys.exit(1)
