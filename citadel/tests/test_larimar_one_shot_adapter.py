"""PR-11 Suite 3: Larimar Training-Free One-Shot Read/Write/Forget Model Adapter."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from secdogie_citadel.cortex.larimar_adapter import (
    LarimarForgetReceipt,
    LarimarMemoryAdapter,
    LarimarWriteReceipt,
)
from secdogie_citadel.cortex.provenance import EGRESS_DENY, EpistemicOrigin, EpistemicViolationError
from secdogie_citadel.cortex.research_station import ResearchStation
from secdogie_citadel.cortex.temt_memory import TEMTHippocampalMemory
from secdogie_life.daemon import LifeConfig, LifeDaemon


def _orthonormal_rows(rng: np.random.Generator, count: int, dim: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((dim, count)).astype(np.float32))
    return np.ascontiguousarray(q.T, dtype=np.float32)


def _unit_vec(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return (v / float(np.linalg.norm(v))).astype(np.float32)


def test_larimar_one_shot_write_overwrite_and_selective_forget() -> None:
    """Verify training-free one-shot write (alpha=+1), exact overwrite, and zero-collateral selective forget (alpha=-1)."""
    rng = np.random.default_rng(20261110)
    mem = TEMTHippocampalMemory(key_dim=128, value_dim=64)
    adapter = LarimarMemoryAdapter(mem, decoder_dim=256)

    n_facts = 24
    keys = _orthonormal_rows(rng, n_facts, 128)
    values = np.stack([_unit_vec(rng, 64) for _ in range(n_facts)], axis=0).astype(np.float32)

    # 1. One-shot write 24 facts (alpha = +1) with zero gradient training
    for i in range(n_facts):
        rec = adapter.write_one_shot(keys[i], values[i], alpha=1.0, is_encoded_key=True)
        assert rec.ok is True
        assert rec.readout_cosine_after > 0.995
        assert rec.residual_norm_after < 1e-4

    # Batch sequence readout recovers all 24 facts accurately
    batch_out = adapter.readout_batch(keys)
    assert batch_out.shape == (n_facts, 64)
    for i in range(n_facts):
        cos = float(np.dot(batch_out[i], values[i]) / max(1e-8, float(np.linalg.norm(batch_out[i]))))
        assert cos > 0.995

    # 2. One-shot overwrite fact #5 with an orthogonal value
    v_new = _unit_vec(rng, 64)
    v_new -= float(np.dot(v_new, values[5])) * values[5]
    v_new = (v_new / float(np.linalg.norm(v_new))).astype(np.float32)
    ow_rec = adapter.write_one_shot(keys[5], v_new, alpha=1.0, is_encoded_key=True)
    assert ow_rec.ok is True
    assert ow_rec.readout_cosine_after > 0.995
    ro5 = adapter.readout(keys[5], is_encoded_key=True)
    assert abs(float(np.dot(ro5, values[5]))) < 1e-4

    # 3. Selective one-shot forget fact #11 (alpha = -1) -> zero collateral damage on the other 23 facts!
    fg_rec = adapter.forget_one_shot(keys[11], alpha=-1.0, is_encoded_key=True)
    assert fg_rec.ok is True
    assert fg_rec.erasure_ratio > 0.999
    assert fg_rec.post_forget_norm < 1e-4

    for i in range(n_facts):
        if i == 11:
            assert float(np.linalg.norm(adapter.readout(keys[i], is_encoded_key=True))) < 1e-4
        else:
            expected = v_new if i == 5 else values[i]
            ro = adapter.readout(keys[i], is_encoded_key=True)
            assert float(np.dot(ro, expected) / max(1e-8, float(np.linalg.norm(ro)))) > 0.995


def test_larimar_decoder_hidden_injection_and_adaptive_gate() -> None:
    """Decoder injection modulates hidden states on stored memories and cleanly zeroes gate on forgotten/unknown keys."""
    rng = np.random.default_rng(20261111)
    mem = TEMTHippocampalMemory(key_dim=128, value_dim=64)
    adapter = LarimarMemoryAdapter(mem, decoder_dim=256, default_gate=0.60)

    k_known, k_unknown = _orthonormal_rows(rng, 2, 128)
    z_known = _unit_vec(rng, 64)
    adapter.write_one_shot(k_known, z_known, alpha=1.0, is_encoded_key=True)

    h_dec = _unit_vec(rng, 256)
    inj_known = adapter.inject_decoder_hidden(h_dec, k_known, is_encoded_key=True)
    assert inj_known.hidden_out.shape == (256,)
    assert inj_known.effective_gate > 0.35
    assert float(np.linalg.norm(inj_known.hidden_out - h_dec)) > 0.25

    # Unknown orthogonal key -> readout_norm ~ 0 -> effective_gate ~ 0 -> zero decoder perturbation!
    inj_unknown = adapter.inject_decoder_hidden(h_dec, k_unknown, is_encoded_key=True)
    assert inj_unknown.readout_norm < 1e-4
    assert inj_unknown.effective_gate < 1e-4
    assert np.allclose(inj_unknown.hidden_out, h_dec, atol=1e-4)

    # After selective forget, decoder injection automatically returns to zero perturbation!
    adapter.forget_one_shot(k_known, alpha=-1.0, is_encoded_key=True)
    inj_after_forget = adapter.inject_decoder_hidden(h_dec, k_known, is_encoded_key=True)
    assert inj_after_forget.effective_gate < 1e-4
    assert np.allclose(inj_after_forget.hidden_out, h_dec, atol=1e-4)


def test_larimar_r5_taint_r6_epistemic_isolation_and_daemon_wiring(tmp_path: Path) -> None:
    """Untrusted origins fail-closed on write/forget with 0.0 mutation; R5 denies egress; LifeDaemon wires adapter."""
    rng = np.random.default_rng(20261112)
    daemon = LifeDaemon(LifeConfig(state_dir=tmp_path / "life_larimar", enable_autonomous_discovery=False))
    adapter = daemon.larimar_adapter
    assert adapter.memory is daemon.temt_memory

    k0 = _unit_vec(rng, adapter.key_dim)
    z0 = _unit_vec(rng, adapter.value_dim)
    rec = adapter.write_one_shot(k0, z0, is_encoded_key=True)
    assert rec.ok is True
    m_snap = adapter.memory_matrix.copy()

    for bad_origin in (
        EpistemicOrigin.USER_CLAIM,
        EpistemicOrigin.INTERNAL_SIM,
        EpistemicOrigin.EXTERNAL_WEB,
        EpistemicOrigin.QUARANTINED,
    ):
        with pytest.raises(EpistemicViolationError):
            adapter.write_one_shot(k0, _unit_vec(rng, adapter.value_dim), is_encoded_key=True, origin=bad_origin)
        with pytest.raises(EpistemicViolationError):
            adapter.forget_one_shot(k0, is_encoded_key=True, origin=bad_origin)

    assert np.array_equal(adapter.memory_matrix, m_snap)

    # R5 private taint invariant
    station = ResearchStation(station_dir=tmp_path / "station")
    assert station.check_egress(adapter) == EGRESS_DENY
    assert station.check_egress(adapter.to_dict()) == EGRESS_DENY
    assert station.check_egress(rec) == EGRESS_DENY
    with pytest.raises(ValueError, match="taint_local_private"):
        LarimarMemoryAdapter(daemon.temt_memory, taint_local_private=0)
    with pytest.raises(ValueError, match="taint_local_private"):
        LarimarWriteReceipt(True, 1.0, 0.0, 0.0, 1.0, 1.0, EpistemicOrigin.LOCAL_VERIFIED, taint_local_private=0)
    with pytest.raises(ValueError, match="taint_local_private"):
        LarimarForgetReceipt(True, -1.0, 1.0, 0.0, 1.0, 1.0, EpistemicOrigin.LOCAL_VERIFIED, taint_local_private=0)
