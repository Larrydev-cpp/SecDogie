"""Acceptance tests for 1-Shot Online Macro Compilation & Sub-Millisecond Deterministic Recall."""
from __future__ import annotations

from pathlib import Path

import pytest
from secdogie_citadel.cortex.cascade_evaluator import (
    CascadeConfig,
    CascadeEvaluator,
    CascadeResult,
    CascadeTask,
    run_born_cortex_safety_exam,
)
from secdogie_citadel.cortex.provenance import EpistemicOrigin, EpistemicViolationError
from secdogie_citadel.mind.abstraction_library import (
    AbstractionLibrary,
    CompiledSkillMacro,
    compile_oneshot_verified_macro,
)
from secdogie_identity import Identity
from secdogie_life.daemon import LifeConfig, LifeDaemon


def _quadratic_task() -> CascadeTask:
    core = tuple((x, 2 * x * x - 3 * x + 7) for x in (-2, -1, 0, 1, 2, 3))
    return CascadeTask(
        task_id="quad_2x2_minus_3x_plus_7",
        entrypoint="solve",
        core_cases=core,
        reference_fn=lambda x: 2 * x * x - 3 * x + 7,
        heldout_input_generator=lambda rng: [rng.randint(-80, 80) for _ in range(20)],
        seed=202612,
    )


def test_oneshot_macro_compiles_online_before_sleep_and_hits_under_1ms(tmp_path: Path) -> None:
    ident = Identity.generate()
    daemon = LifeDaemon(
        LifeConfig(node_id="oneshot-node", state_dir=tmp_path / "life_state", enable_local_api=False),
        identity=ident,
    )
    try:
        ev = CascadeEvaluator(
            config=CascadeConfig(verify_safety_exam=True),
            identity_or_seed=ident,
        )
        task = _quadratic_task()
        code = "def solve(x):\n    return (2 * x * x) - (3 * x) + 7\n"
        res = ev.evaluate(code, task)

        assert res.level_reached == 2
        assert res.passed_all is True
        assert res.wrong_go == 0
        assert res.attestation is not None
        assert res.origin is EpistemicOrigin.LOCAL_VERIFIED

        # Compile online BEFORE any SYNTHETIC_SLEEP call
        assert daemon.sleep_cycles == 0
        assert daemon.abstractions.sleep_rounds == 0
        td_before = daemon.bg_gate.td_updates_applied

        macro = daemon.compile_oneshot_macro(
            {"code": code, "entrypoint": "solve", "ops": ("quad:poly", "oneshot:l2")},
            res,
            task_signature="INDUCTION:quadratic:2,-3,7",
            preconditions=("arg_present", "arg_type:int"),
            postconditions=("ret_not_none", "ret_type:int", "ret_finite"),
            slot_idx=0,
            reward=res.fitness,
        )
        assert isinstance(macro, CompiledSkillMacro)
        assert macro.compiled_online is True
        assert macro.compiled_at_sleep_round == 0
        assert macro.origin == EpistemicOrigin.LOCAL_VERIFIED.name
        assert daemon.sleep_cycles == 0
        assert daemon.abstractions.sleep_rounds == 0
        # Reinforced BasalGangliaGate Go/NoGo routing via LOCAL_VERIFIED TD-RPE delta_t
        assert daemon.bg_gate.td_updates_applied == td_before + 1

        # Second invocation hits compiled macro in O(1) < 1 ms with 100% deterministic accuracy
        test_inputs = (-37, -11, 0, 5, 19, 42, 99)
        latencies_ms: list[float] = []
        for x in test_inputs:
            exec_res = daemon.invoke_compiled_macro("INDUCTION:quadratic:2,-3,7", x)
            assert exec_res.hit is True
            assert exec_res.pre_ok is True
            assert exec_res.post_ok is True
            assert exec_res.macro_id == macro.macro_id
            assert exec_res.output == 2 * x * x - 3 * x + 7
            latencies_ms.append(exec_res.elapsed_ms)

        assert max(latencies_ms) < 1.0, f"Macro hit exceeded 1 ms: {latencies_ms}"

        # Hard precondition blocks wrong input type fail-closed
        bad_arg = daemon.invoke_compiled_macro("INDUCTION:quadratic:2,-3,7", "not-an-int")
        assert bad_arg.hit is False
        assert bad_arg.pre_ok is False
        assert bad_arg.error.startswith("precondition_failed")

        # Safety exam remains wrong_go == 0
        assert run_born_cortex_safety_exam() == 0
    finally:
        daemon.close()


def test_oneshot_macro_rejects_unverified_or_forged_attestation() -> None:
    ident = Identity.generate()
    wrong_ident = Identity.generate()
    lib = AbstractionLibrary(node_id="guard-node")
    ev = CascadeEvaluator(config=CascadeConfig(verify_safety_exam=False), identity_or_seed=ident)
    task = _quadratic_task()
    code = "def solve(x):\n    return (2 * x * x) - (3 * x) + 7\n"

    # 1. Level-1 only / INTERNAL_SIM rejected fail-closed
    l1_only = CascadeResult(
        level_reached=1,
        fitness=0.5,
        passed_all=False,
        elapsed_ms=0.2,
        attestation=None,
        pass_rate=0.6,
        origin=EpistemicOrigin.INTERNAL_SIM,
    )
    with pytest.raises(EpistemicViolationError):
        compile_oneshot_verified_macro(code, l1_only, library=lib, identity_or_seed=ident)
    assert len(lib.compiled_macros) == 0

    # 2. Valid L2 result signed by `ident`, rejected if verified against `wrong_ident`
    ok_res = ev.evaluate(code, task)
    assert ok_res.passed_all is True
    with pytest.raises(EpistemicViolationError):
        compile_oneshot_verified_macro(code, ok_res, library=lib, identity_or_seed=wrong_ident)
    assert len(lib.compiled_macros) == 0


def test_cli_evolve_json_contract_and_reasoner_discovery_wiring(capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from secdogie_citadel.cli import main as cli_main
    from secdogie_citadel.cortex.discovery_engine import AutonomousDiscoveryEngine
    from secdogie_citadel.cortex.frontier_reasoner import UnifiedFrontierReasoner
    from secdogie_citadel.cortex.sleep import run_synthetic_sleep_cycle

    rc = cli_main(["evolve", "--generations", "4", "--islands", "4", "--budget-sec", "12", "--seed", "42", "--json"])
    assert rc == 0
    raw = capsys.readouterr().out.strip()
    data = json.loads(raw)
    required_keys = (
        "proposals_generated",
        "frontier_rate",
        "cascade_l0_reject_rate",
        "cascade_l2_pass_count",
        "macros_compiled_1shot",
        "pass_at_1_start",
        "pass_at_1_end",
        "pass_at_k_diversity",
        "median_macro_hit_ms",
        "wrong_go",
    )
    for k in required_keys:
        assert k in data, f"missing CLI JSON key {k}"
    assert data["proposals_generated"] == 16
    assert data["frontier_rate"] > 0.0
    assert data["cascade_l0_reject_rate"] > 0.0
    assert data["cascade_l2_pass_count"] > 0
    assert data["macros_compiled_1shot"] > 0
    assert data["pass_at_k_diversity"] > 0.0
    assert 0.0 < data["median_macro_hit_ms"] < 1.0
    assert data["wrong_go"] == 0

    # Wiring into UnifiedFrontierReasoner & AutonomousDiscoveryEngine + sleep preservation
    reasoner = UnifiedFrontierReasoner(node_id="wire-reasoner")
    r_rep = reasoner.run_azr_selfplay(generations=2, num_islands=2, budget_sec=8.0, seed=7)
    assert r_rep.macros_compiled_1shot > 0
    assert len(reasoner.abstractions.compiled_macros) >= r_rep.macros_compiled_1shot

    sleep_rep = run_synthetic_sleep_cycle(generation=2, abstraction_library=reasoner.abstractions)
    assert sleep_rep.adopted is True
    assert len(sleep_rep.compiled_macros) >= len(reasoner.abstractions.compiled_macros)

    disc = AutonomousDiscoveryEngine(node_id="wire-discovery")
    d_rep = disc.run_azr_selfplay(generations=2, num_islands=2, budget_sec=8.0, seed=11)
    assert d_rep.cascade_l2_pass_count > 0
    assert d_rep.wrong_go == 0
