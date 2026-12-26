"""PR-11 Suite 2: Sorscher Non-Negative Pattern Formation Hexagonal Grid Emergence & Sleep Consolidation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from secdogie_citadel.cortex.affective_grid import (
    HippocampalLongAxisGrid,
    build_isotropic_autocorr_fft,
    emerge_hexagonal_grid_field,
)
from secdogie_citadel.cortex.provenance import EGRESS_DENY
from secdogie_citadel.cortex.research_station import ResearchStation
from secdogie_life.daemon import LifeConfig, LifeDaemon


def test_isotropic_autocorr_kernel_has_zero_60_degree_hardcoding() -> None:
    """Autocorrelation kernel Sigma_hat must be strictly rotationally isotropic (90-degree symmetric)."""
    for k_peak in (3.0, 5.0, 7.0):
        k_hat = build_isotropic_autocorr_fft(32, k_peak)
        # Shift DC to center for clean 90-degree symmetry check on interior frequencies
        shifted = np.fft.fftshift(k_hat)[1:, 1:]
        assert np.allclose(shifted, np.rot90(shifted), atol=1e-10)
        assert float(k_hat[0, 0]) == 0.0  # DC suppressed


def test_sorscher_non_negative_emergence_vs_signed_ablation() -> None:
    """ReLU non-negativity breaks g -> -g symmetry to emerge 6-fold hexagonal lattices; signed ablation is degenerate."""
    nn_gridness: list[float] = []
    nn_h6_h4: list[float] = []
    sg_gridness: list[float] = []

    for seed in range(6):
        field_nn, met_nn = emerge_hexagonal_grid_field(
            grid_size=32,
            k_peak=5.0,
            steps=55,
            non_negative=True,
            seed=seed,
        )
        field_sg, met_sg = emerge_hexagonal_grid_field(
            grid_size=32,
            k_peak=5.0,
            steps=55,
            non_negative=False,
            seed=seed,
        )

        # Genuine non-negative firing field constraint
        assert float(np.min(field_nn)) >= 0.0
        assert float(np.max(field_nn)) > 0.0
        # Signed ablation contains negative regions
        assert float(np.min(field_sg)) < -0.01

        nn_gridness.append(met_nn["gridness_score"])
        nn_h6_h4.append(met_nn["sixfold_to_fourfold_ratio"])
        sg_gridness.append(met_sg["gridness_score"])

    mean_nn = float(np.mean(nn_gridness))
    mean_sg = float(np.mean(sg_gridness))
    assert mean_nn > 1.10
    assert min(nn_gridness) > 0.80
    assert float(np.mean(nn_h6_h4)) > 3.5
    # Non-negative symmetry breaking beats signed degenerate baseline by a huge margin
    assert mean_nn - mean_sg > 0.75


def test_multiscale_posterior_and_anterior_emergence_and_sleep_consolidation(tmp_path: Path) -> None:
    """HippocampalLongAxisGrid emerges multi-scale hexagonal fields and refines them in SYNTHETIC_SLEEP."""
    grid = HippocampalLongAxisGrid()
    init_rep = grid.emergence_report()
    assert init_rep.mean_gridness > 1.0
    assert all(g > 0.50 for g in init_rep.posterior_gridness)
    assert all(g > 0.50 for g in init_rep.anterior_gridness)
    assert init_rep.sleep_consolidations_total == 0

    # Feed real waking affective trajectory transitions, then consolidate during SYNTHETIC_SLEEP
    daemon = LifeDaemon(LifeConfig(state_dir=tmp_path / "life_sorscher", enable_autonomous_discovery=False))
    errors = [0.05, 0.35, 0.70, 0.25, 0.85, 0.15, 0.55, 0.10]
    for err in errors:
        daemon.tick(appraisal_error=err, appraisal_pass_rate=1.0 - err, persist=False)

    # Trigger SYNTHETIC_SLEEP -> automatically executes daemon.affective_grid.consolidate_sleep()
    daemon.tick(force_sleep=True, persist=False)
    sleep_rep = daemon.affective_grid.emergence_report()
    assert sleep_rep.sleep_consolidations_total >= 1
    assert sleep_rep.empirical_transitions_used >= 4
    assert sleep_rep.mean_gridness > 1.0

    # Strict R5 local-private taint preserved after sleep consolidation
    station = ResearchStation(station_dir=tmp_path / "station")
    assert station.check_egress(daemon.affective_grid) == EGRESS_DENY
    assert daemon.affective_grid.last_state is not None
    assert station.check_egress(daemon.affective_grid.last_state) == EGRESS_DENY
