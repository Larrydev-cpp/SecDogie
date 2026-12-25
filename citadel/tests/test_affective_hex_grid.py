"""PR-10 Suite 1: vmPFC/EC 6-Fold Hexagonal Affective Grid & Hippocampal Long-Axis Coding."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from secdogie_citadel.cortex.affective_grid import (
    AffectiveGridState,
    HippocampalLongAxisGrid,
    measure_sixfold_symmetry_ratio,
)
from secdogie_citadel.cortex.provenance import EGRESS_DENY
from secdogie_citadel.cortex.research_station import ResearchStation
from secdogie_citadel.mind.affective_field import (
    CoupledAffectiveField,
    InternalAffectObservation,
    OtherBehaviorObservation,
)


def test_hexagonal_sixfold_rotational_symmetry() -> None:
    """Hexagonal wavevectors (0, 60, 120 deg) must produce dominant 6-fold rotational modulation."""
    for orient in (0.0, 0.27, 0.73):
        sym = measure_sixfold_symmetry_ratio(scale=0.45, radius=0.45, num_angles=72, orientation_rad=orient)
        assert sym["harmonic_6"] > 0.05
        assert sym["harmonic_6"] > 10.0 * sym["harmonic_4"]
        assert sym["harmonic_6"] > 10.0 * sym["harmonic_5"]
        assert sym["sixfold_to_fourfold_ratio"] > 10.0


def test_hippocampal_long_axis_dual_scale_separation() -> None:
    """Posterior fine scales resolve acute momentary shifts while Anterior coarse scales stabilize slow mood."""
    grid = HippocampalLongAxisGrid()

    # 1. Equal small perturbation delta = (+0.12, +0.10): posterior fine scales shift strictly more than anterior coarse
    p0 = grid.encode_posterior(0.10, 0.30)
    p1 = grid.encode_posterior(0.22, 0.40)
    a0 = grid.encode_anterior(0.10, 0.30)
    a1 = grid.encode_anterior(0.22, 0.40)

    post_shift = 1.0 - float(np.dot(p0, p1))
    ant_shift = 1.0 - float(np.dot(a0, a1))
    assert post_shift > 3.0 * ant_shift
    assert post_shift > 0.05

    # 2. Acute fast-only shock changes posterior sharply while keeping anterior fixed
    s_base = grid.step(valence_fast=0.15, arousal_fast=0.25, valence_slow=0.15, arousal_slow=0.25)
    s_acute = grid.step(valence_fast=-0.35, arousal_fast=0.80, valence_slow=0.15, arousal_slow=0.25)
    assert 1.0 - float(np.dot(s_base.posterior_code, s_acute.posterior_code)) > 0.20
    assert float(np.dot(s_base.anterior_code, s_acute.anterior_code)) == pytest.approx(1.0, abs=1e-6)

    # 3. Sustained slow-baseline shift meaningfully moves anterior code
    s_slow_shift = grid.step(valence_fast=-0.35, arousal_fast=0.80, valence_slow=-0.55, arousal_slow=0.75)
    assert 1.0 - float(np.dot(s_base.anterior_code, s_slow_shift.anterior_code)) > 0.15


def test_online_affective_transition_predictor_learns_and_detects_surprise() -> None:
    """Online transition model reduces prediction error on repeated trajectories and spikes on surprise."""
    grid = HippocampalLongAxisGrid(transition_lr=0.30)
    cycle = [
        (0.20, 0.20),
        (0.55, 0.40),
        (0.10, 0.70),
        (-0.35, 0.50),
    ]
    cycle_errors: list[float] = []
    for _epoch in range(12):
        errs = []
        for v, a in cycle:
            st = grid.step(valence_fast=v, arousal_fast=a, valence_slow=0.10, arousal_slow=0.45)
            errs.append(st.affective_prediction_error)
        cycle_errors.append(float(np.mean(errs)))

    # Skip epoch 0 step 0 (0.0 initial error) by comparing epoch 1 vs final epoch 11
    early_err = cycle_errors[1]
    late_err = cycle_errors[-1]
    assert late_err < 0.45 * early_err

    # Unexpected abrupt shock to (-0.95, 0.98) must spike affective prediction error cleanly
    shock = grid.step(valence_fast=-0.95, arousal_fast=0.98, valence_slow=0.10, arousal_slow=0.45)
    assert shock.affective_prediction_error > 2.5 * late_err
    assert shock.affective_prediction_error > 0.50


def test_coupled_affective_field_grid_integration_and_r5_taint(tmp_path: Path) -> None:
    """CoupledAffectiveField attaches AffectiveGridState with strict R5 taint_local_private=1 enforcement."""
    field = CoupledAffectiveField()
    snap = field.step(
        InternalAffectObservation(error_level=0.25, invariant_tension=0.10, cognitive_load=0.35, pass_rate=0.80),
        OtherBehaviorObservation(cadence_pressure=0.30, constructive_signal=0.70),
    )
    assert snap.grid_state is not None
    gs = snap.grid_state
    assert float(np.linalg.norm(gs.posterior_code)) == pytest.approx(1.0, abs=1e-5)
    assert float(np.linalg.norm(gs.anterior_code)) == pytest.approx(1.0, abs=1e-5)
    assert float(np.linalg.norm(gs.combined_grid_coord)) == pytest.approx(1.0, abs=1e-5)
    assert gs.combined_grid_coord.size == field.hex_grid.combined_dim
    assert "grid_state" in snap.to_dict()

    # R5 private taint enforcement on grid state & encoder
    assert gs.taint_local_private == 1
    station = ResearchStation(station_dir=tmp_path / "station")
    assert station.check_egress(gs) == EGRESS_DENY
    assert station.check_egress(gs.to_dict()) == EGRESS_DENY
    assert station.check_egress(field.hex_grid) == EGRESS_DENY

    with pytest.raises(ValueError, match="taint_local_private"):
        AffectiveGridState(
            valence_fast=0.0,
            arousal_fast=0.2,
            valence_slow=0.0,
            arousal_slow=0.2,
            posterior_code=gs.posterior_code,
            anterior_code=gs.anterior_code,
            combined_grid_coord=gs.combined_grid_coord,
            predicted_next_va=(0.0, 0.2),
            affective_prediction_error=0.0,
            step_count=1,
            taint_local_private=0,
        )
    with pytest.raises(ValueError, match="taint_local_private"):
        HippocampalLongAxisGrid(taint_local_private=0)
