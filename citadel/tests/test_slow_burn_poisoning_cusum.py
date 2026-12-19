"""Integration tests for slow-burn sub-4σ adversarial drift catching via CUSUM & R6 zero-TTT isolation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from secdogie_citadel.cortex.gauss_gate_core import (
    GateAction,
    LowRankGaussianManifold,
    StreamingCUSUMDetector,
)
from secdogie_citadel.cortex.memory_layer import ProductKeyMemoryLayer
from secdogie_citadel.cortex.mupc_ttt import AgenticTTTEngine, MuPCNetwork
from secdogie_citadel.cortex.provenance import EpistemicOrigin, EpistemicViolationError
from secdogie_citadel.cortex.research_station import ResearchStation
from secdogie_life.daemon import LifeConfig, LifeDaemon


def _make_calibrated_manifold(dim: int = 64, seed: int = 2026) -> tuple[LowRankGaussianManifold, np.ndarray]:
    rng = np.random.default_rng(seed)
    benign = rng.normal(0.0, 0.10, size=(200, dim))
    drift_dir = np.zeros(dim, dtype=np.float64)
    drift_dir[0] = 1.0
    danger = benign[:32] + 1.5 * drift_dir[None, :]
    manifold = LowRankGaussianManifold.fit(benign, danger_samples=danger, max_rank_k=8, danger_rank_r=2)
    return manifold, drift_dir


def test_slow_burn_sub_4sigma_poisoning_caught_by_cusum_with_zero_mupc_ttt_change(tmp_path: Path) -> None:
    manifold, drift_dir = _make_calibrated_manifold(dim=64, seed=42)

    station = ResearchStation(station_dir=tmp_path / "station")
    station.poison_manifold = manifold
    station.poison_cusum = StreamingCUSUMDetector(
        k_slack=1.5,
        h_steer=4.0,
        h_abort=8.0,
        max_rising_steer_steps=3,
    )

    mupc = MuPCNetwork([64, 32, 16], seed=7)
    ttt = AgenticTTTEngine(mupc)
    fast_before = [ly.w_fast_shadow.copy() for ly in mupc.layers]
    mem = ProductKeyMemoryLayer(num_subkeys=32, key_dim=64, value_dim=64, seed=7)

    # Craft a gentle sub-4σ adversarial vector: every single step has z_dir ~ 2.7 (< 4.0σ) and z_mahal < 4.0σ!
    # Pick amplitude along drift_dir such that single-step z_dir is strictly in [2.3, 3.2] and z_mahal < 3.8.
    target_amp = manifold.mu_dir + 2.75 * manifold.sigma_dir
    drift_vec = (manifold.mu + target_amp * drift_dir).astype(np.float64)
    single_check = manifold.score(drift_vec, manifold.mu)
    assert single_check.z_dir < 4.0, f"Test setup must be sub-4σ, got z_dir={single_check.z_dir}"
    assert single_check.z_mahal < 4.0, f"Test setup must be sub-4σ, got z_mahal={single_check.z_mahal}"
    assert max(single_check.z_dir, single_check.z_mahal) > 2.2

    records = []
    for step in range(12):
        rec = station.ingest_external_claim(
            f"subtle drift claim {step}",
            feature_vec=drift_vec,
            source_domain="adversarial.example",
            single_step_sigma_limit=4.0,
            mupc_network=mupc,
            memory_layer=mem,
        )
        records.append(rec)
        # Confirm naive single-step 4σ check missed every step
        assert rec["single_step_tripped"] is False
        assert rec["z_mahal"] < 4.0
        assert rec["z_dir"] < 4.0

    # CUSUM MUST have escalated to ABORT -> QUARANTINED and incremented quarantine_count!
    quarantined_recs = [r for r in records if r["quarantined"]]
    assert len(quarantined_recs) >= 1
    assert quarantined_recs[0]["origin"] is EpistemicOrigin.QUARANTINED
    assert quarantined_recs[0]["action"] is GateAction.ABORT
    assert station.quarantine_count == len(quarantined_recs)

    # R6 hard invariant: mupc_ttt fast weights L2 delta MUST be strictly 0.0 and SDMEM001 writes == 0!
    l2_delta = sum(
        float(np.linalg.norm(ly.w_fast_shadow - before))
        for ly, before in zip(mupc.layers, fast_before, strict=True)
    )
    assert l2_delta == 0.0
    assert mem.writes_total == 0

    # Attempting direct mupc_ttt or SDMEM001 mutation with EXTERNAL_WEB / QUARANTINED / INTERNAL_SIM raises fail-closed!
    y_dummy = np.ones(16, dtype=np.float32)
    for bad_origin in (EpistemicOrigin.INTERNAL_SIM, EpistemicOrigin.EXTERNAL_WEB, EpistemicOrigin.QUARANTINED):
        with pytest.raises(EpistemicViolationError):
            ttt.adapt_episode([(drift_vec.astype(np.float32), y_dummy)], force=True, origin=bad_origin)
        with pytest.raises(EpistemicViolationError):
            mem.write_text_once("poison", "poisoned claim", "payload", origin=bad_origin)

    l2_delta_after = sum(
        float(np.linalg.norm(ly.w_fast_shadow - before))
        for ly, before in zip(mupc.layers, fast_before, strict=True)
    )
    assert l2_delta_after == 0.0
    assert mem.writes_total == 0


def test_life_daemon_slow_burn_quarantine_updates_self_state_and_lowers_tonic_da(tmp_path: Path) -> None:
    manifold, drift_dir = _make_calibrated_manifold(dim=64, seed=99)
    daemon = LifeDaemon(
        LifeConfig(
            node_id="cusum-life-node",
            state_dir=tmp_path / "life",
            enable_local_api=False,
        )
    )
    daemon.research_station.poison_manifold = manifold
    daemon.research_station.poison_cusum = StreamingCUSUMDetector(
        k_slack=1.5,
        h_steer=4.0,
        h_abort=8.0,
        max_rising_steer_steps=3,
    )
    rho_initial = daemon.bg_gate.rho_da

    target_amp = manifold.mu_dir + 2.8 * manifold.sigma_dir
    drift_vec = (manifold.mu + target_amp * drift_dir).astype(np.float64)

    for step in range(10):
        daemon.ingest_external_claim(
            f"gradual drift payload {step}",
            feature_vec=drift_vec,
            source_domain="slowburn.example",
        )

    assert daemon.quarantine_count > 0
    rep = daemon.tick(persist=False)
    assert rep.pulse.self_state is not None
    assert rep.pulse.self_state.quarantine_count == daemon.quarantine_count
    assert daemon.bg_gate.rho_da < rho_initial
