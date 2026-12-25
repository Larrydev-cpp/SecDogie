#!/usr/bin/env python3
"""PR-11 Benchmark: Gated Delta Rule-2 + UHN + Sorscher Emergent HexGrid + C11 SIMD + Larimar Adapter.

Quantifies all three PR-11 upgrades against strict engineering thresholds:
1. Gated Delta Rule-2 same-key overwrite purity (eliminating additive Hebbian contamination) +
   UHN Euclidean / Manhattan top-1 accuracy at 2x key_dim capacity (N=256, d_k=128).
2. Sorscher Non-Negative Pattern Formation hexagonal Gridness Score vs. signed ablation on
   strictly isotropic autocorrelation kernels (zero hardcoded 60-degree wavevectors).
3. C11 SIMD 3-kernel hotpath latency (< 0.08 ms/tick, >= 5x speedup over PR-10's 0.4502 ms/tick)
   + Larimar training-free one-shot write/forget accuracy and zero collateral erasure.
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

from secdogie_citadel.cortex.affective_grid import emerge_hexagonal_grid_field  # noqa: E402
from secdogie_citadel.cortex.gauss_gate_core import is_native_simd_available, native_simd_backend  # noqa: E402
from secdogie_citadel.cortex.larimar_adapter import LarimarMemoryAdapter  # noqa: E402
from secdogie_citadel.cortex.temt_memory import (  # noqa: E402
    UHN_KERNEL_DOT,
    UHN_KERNEL_EUCLIDEAN,
    UHN_KERNEL_MANHATTAN,
    TEMTHippocampalMemory,
    gdn2_readout,
    gdn2_step,
    uhn_retrieve,
)


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def _orthonormal_rows(rng: np.random.Generator, count: int, dim: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((dim, count)).astype(np.float32))
    return np.ascontiguousarray(q.T, dtype=np.float32)


def run_benchmark() -> dict[str, object]:
    rng = np.random.default_rng(20261199)

    # --- Pillar 1: Gated Delta Rule-2 Overwrite Purity + UHN 2x-Capacity Retrieval ---
    s_gdn2 = np.zeros((64, 128), dtype=np.float32)
    k0 = _unit_vec(rng, 128)
    z_old = _unit_vec(rng, 64)
    z_new = _unit_vec(rng, 64)
    z_new -= float(np.dot(z_new, z_old)) * z_old
    z_new = (z_new / float(np.linalg.norm(z_new))).astype(np.float32)
    gdn2_step(s_gdn2, k0, z_old, alpha_sign=1.0)
    gdn2_step(s_gdn2, k0, z_new, alpha_sign=1.0)
    r_gdn2 = gdn2_readout(s_gdn2, k0)
    gdn2_new_cos = float(np.dot(r_gdn2, z_new) / max(1e-8, float(np.linalg.norm(r_gdn2))))
    gdn2_old_leak = abs(float(np.dot(r_gdn2, z_old) / max(1e-8, float(np.linalg.norm(r_gdn2)))))

    # UHN Euclidean / Manhattan at N = 256 (2x key_dim = 128)
    k_mat = np.stack([_unit_vec(rng, 128) for _ in range(256)], axis=0).astype(np.float32)
    v_mat = np.stack([_unit_vec(rng, 64) for _ in range(256)], axis=0).astype(np.float32)
    euc_ok = 0
    man_ok = 0
    euc_w_sum = 0.0
    dot_w_sum = 0.0
    for idx in range(100):
        q = k_mat[idx] + 0.25 * _unit_vec(rng, 128)
        q = (q / float(np.linalg.norm(q))).astype(np.float32)
        _, we, eve, _ = uhn_retrieve(q, k_mat, v_mat, None, kernel=UHN_KERNEL_EUCLIDEAN, beta=12.0)
        _, wm, evm, _ = uhn_retrieve(q, k_mat, v_mat, None, kernel=UHN_KERNEL_MANHATTAN, beta=3.0)
        _, wd, _, _ = uhn_retrieve(q, k_mat, v_mat, None, kernel=UHN_KERNEL_DOT, beta=12.0)
        if int(np.argmax(we)) == idx and float(np.dot(eve, v_mat[idx])) > 0.98:
            euc_ok += 1
        if int(np.argmax(wm)) == idx and float(np.dot(evm, v_mat[idx])) > 0.98:
            man_ok += 1
        euc_w_sum += float(we[idx])
        dot_w_sum += float(wd[idx])

    # --- Pillar 2: Sorscher Non-Negative Hexagonal Emergence vs. Signed Ablation ---
    nn_g: list[float] = []
    sg_g: list[float] = []
    nn_ratio: list[float] = []
    for s in range(6):
        _, m_nn = emerge_hexagonal_grid_field(grid_size=32, k_peak=5.0, steps=55, non_negative=True, seed=s)
        _, m_sg = emerge_hexagonal_grid_field(grid_size=32, k_peak=5.0, steps=55, non_negative=False, seed=s)
        nn_g.append(m_nn["gridness_score"])
        sg_g.append(m_sg["gridness_score"])
        nn_ratio.append(m_nn["sixfold_to_fourfold_ratio"])
    sorscher_mean_gridness = float(np.mean(nn_g))
    signed_mean_gridness = float(np.mean(sg_g))
    sorscher_mean_h6_h4 = float(np.mean(nn_ratio))

    # --- Pillar 3: Larimar One-Shot Write/Forget + C11 SIMD Hotpath Latency (< 0.08 ms/tick) ---
    mem = TEMTHippocampalMemory(key_dim=128, value_dim=64)
    adapter = LarimarMemoryAdapter(mem, decoder_dim=256)
    orth_keys = _orthonormal_rows(rng, 24, 128)
    orth_vals = np.stack([_unit_vec(rng, 64) for _ in range(24)], axis=0).astype(np.float32)
    write_coses = []
    for i in range(24):
        wrec = adapter.write_one_shot(orth_keys[i], orth_vals[i], alpha=1.0, is_encoded_key=True)
        write_coses.append(wrec.readout_cosine_after)
    fg = adapter.forget_one_shot(orth_keys[7], alpha=-1.0, is_encoded_key=True)
    collateral_cos = [
        float(np.dot(adapter.readout(orth_keys[i], is_encoded_key=True), orth_vals[i]))
        for i in range(24)
        if i != 7
    ]

    # Seed 16 episodic traces and benchmark 1,500 ticks of SIMD vs NumPy hotpath
    for i in range(16):
        fr = mem.build_frame(g_task=_unit_vec(rng, 32), g_partner=_unit_vec(rng, 16), g_affect=_unit_vec(rng, 32))
        mem.store_episode(f"b{i}", frame=fr, value_vec=_unit_vec(rng, 64))
    km, vm, fm = mem._ensure_trace_mats()
    gq = mem.build_frame(g_task=_unit_vec(rng, 32), g_partner=_unit_vec(rng, 16), g_affect=_unit_vec(rng, 32)).combined_g
    zq = _unit_vec(rng, 64)

    for _ in range(50):
        kq = mem.encode_key_from_frame(gq, separate=True, use_simd=True)
        gdn2_step(mem.S_kv, kq, zq, use_simd=True)
        uhn_retrieve(kq, km, vm, fm, kernel=UHN_KERNEL_EUCLIDEAN, beta=8.0, use_simd=True)

    simd_times_ms: list[float] = []
    for _ in range(1500):
        t0 = time.perf_counter()
        kq = mem.encode_key_from_frame(gq, separate=True, use_simd=True)
        gdn2_step(mem.S_kv, kq, zq, use_simd=True)
        uhn_retrieve(kq, km, vm, fm, kernel=UHN_KERNEL_EUCLIDEAN, beta=8.0, use_simd=True)
        simd_times_ms.append((time.perf_counter() - t0) * 1000.0)

    np_times_ms: list[float] = []
    for _ in range(300):
        t0 = time.perf_counter()
        kq = mem.encode_key_from_frame(gq, separate=True, use_simd=False)
        gdn2_step(mem.S_kv, kq, zq, use_simd=False)
        uhn_retrieve(kq, km, vm, fm, kernel=UHN_KERNEL_EUCLIDEAN, beta=8.0, use_simd=False)
        np_times_ms.append((time.perf_counter() - t0) * 1000.0)

    simd_med_ms = statistics.median(simd_times_ms)
    np_med_ms = statistics.median(np_times_ms)
    speedup_vs_pr10 = 0.4502 / max(1e-6, simd_med_ms)

    thresholds = {
        "native_simd_active": is_native_simd_available(),
        "gdn2_overwrite_cosine_ge_0_99": gdn2_new_cos >= 0.99,
        "gdn2_old_trace_leak_lt_0_02": gdn2_old_leak < 0.02,
        "uhn_euclidean_2x_capacity_acc_ge_0_98": (euc_ok / 100.0) >= 0.98,
        "uhn_manhattan_2x_capacity_acc_ge_0_98": (man_ok / 100.0) >= 0.98,
        "uhn_euclidean_sharper_than_dot": (euc_w_sum / 100.0) > (dot_w_sum / 100.0),
        "sorscher_emergent_gridness_gt_1_10": sorscher_mean_gridness > 1.10,
        "sorscher_beats_signed_ablation_by_0_75": (sorscher_mean_gridness - signed_mean_gridness) > 0.75,
        "larimar_one_shot_write_mean_cos_ge_0_99": float(np.mean(write_coses)) >= 0.99,
        "larimar_selective_forget_erasure_ge_0_999": fg.erasure_ratio >= 0.999,
        "larimar_zero_collateral_min_cos_ge_0_99": min(collateral_cos) >= 0.99,
        "simd_hotpath_median_ms_lt_0_08": simd_med_ms < 0.08,
    }
    return {
        "benchmark": "pr11_gdn2_uhn_sorscher_larimar",
        "simd_backend": native_simd_backend(),
        "metrics": {
            "gdn2_same_key_new_cosine": round(gdn2_new_cos, 6),
            "gdn2_same_key_old_leak": round(gdn2_old_leak, 6),
            "uhn_euclidean_2x_cap_acc": round(euc_ok / 100.0, 4),
            "uhn_manhattan_2x_cap_acc": round(man_ok / 100.0, 4),
            "uhn_euclidean_mean_top1_weight": round(euc_w_sum / 100.0, 4),
            "uhn_dot_mean_top1_weight": round(dot_w_sum / 100.0, 4),
            "sorscher_non_negative_mean_gridness": round(sorscher_mean_gridness, 4),
            "sorscher_signed_ablation_mean_gridness": round(signed_mean_gridness, 4),
            "sorscher_mean_sixfold_to_fourfold": round(sorscher_mean_h6_h4, 4),
            "larimar_one_shot_write_mean_cos": round(float(np.mean(write_coses)), 6),
            "larimar_forget_erasure_ratio": fg.erasure_ratio,
            "larimar_collateral_min_cos": round(min(collateral_cos), 6),
            "simd_hotpath_median_ms": round(simd_med_ms, 5),
            "numpy_hotpath_median_ms": round(np_med_ms, 5),
            "simd_vs_numpy_speedup": round(np_med_ms / max(1e-6, simd_med_ms), 2),
            "simd_vs_pr10_tick_speedup": round(speedup_vs_pr10, 2),
        },
        "thresholds": thresholds,
        "all_thresholds_passed": all(thresholds.values()),
    }


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["all_thresholds_passed"] else 1)
