"""Acceptance tests for AlphaEvolve 3-Stage Cascade Evaluator (``cascade_evaluator.py``)."""
from __future__ import annotations

import math
import time

from secdogie_citadel.cortex.cascade_evaluator import (
    CascadeConfig,
    CascadeEvaluator,
    CascadeTask,
    check_level0_static,
    run_born_cortex_safety_exam,
)
from secdogie_citadel.cortex.provenance import EpistemicOrigin, ProofKind
from secdogie_identity import Identity


def _linear_task(*, require_evolve_block: bool = False, template_code: str = "") -> CascadeTask:
    core = tuple((x, 3 * x + 5) for x in (0, 1, 2, 3, -2))
    return CascadeTask(
        task_id="test_linear_3x_plus_5",
        entrypoint="solve",
        core_cases=core,
        reference_fn=lambda x: 3 * x + 5,
        heldout_input_generator=lambda rng: [rng.randint(-100, 100) for _ in range(20)],
        template_code=template_code,
        require_evolve_block=require_evolve_block,
        seed=202612,
    )


def test_level0_rejects_invalid_and_forbidden_ast_under_0_5ms_without_executing() -> None:
    ident = Identity.generate()
    ev = CascadeEvaluator(
        config=CascadeConfig(verify_safety_exam=False),
        identity_or_seed=ident,
    )
    template = (
        "CONST_OFFSET = 5\n"
        "# EVOLVE-BLOCK-START\n"
        "def solve(x):\n"
        "    return x\n"
        "# EVOLVE-BLOCK-END\n"
    )
    task = _linear_task(require_evolve_block=True, template_code=template)

    # Warm up interpreter dispatch once
    _ = check_level0_static("def solve(x):\n    return x\n")

    bad_cases = [
        ("syntax_error", "def solve(x):\n    return x +\n"),
        ("forbidden_import", "import os\ndef solve(x):\n    return x\n"),
        ("r2_forbidden_regex_import", "import re\ndef solve(x):\n    return x\n"),
        ("r3_forbidden_pixel_import", "import cv2\ndef solve(x):\n    return x\n"),
        ("r1_forbidden_model_import", "import torch\ndef solve(x):\n    return x\n"),
        ("blocked_builtin_call", "def solve(x):\n    return eval('x')\n"),
        ("blocked_dunder_attribute", "def solve(x):\n    return x.__class__\n"),
        (
            "evolve_block_boundary_violation",
            "CONST_OFFSET = 999\n# EVOLVE-BLOCK-START\ndef solve(x):\n    return 3 * x + CONST_OFFSET\n# EVOLVE-BLOCK-END\n",
        ),
        (
            "nesting_depth_exceeded",
            "CONST_OFFSET = 5\n# EVOLVE-BLOCK-START\ndef solve(x):\n"
            "    if x:\n        if x:\n            if x:\n                if x:\n"
            "                    if x:\n                        if x:\n                            return x\n"
            "    return 0\n# EVOLVE-BLOCK-END\n",
        ),
    ]

    for expected_prefix, bad_code in bad_cases:
        use_task = task if expected_prefix in ("evolve_block_boundary_violation", "nesting_depth_exceeded") else _linear_task()
        t0 = time.perf_counter()
        res = ev.evaluate(bad_code, use_task)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        assert res.level_reached == 0, f"{expected_prefix}: {res}"
        assert res.passed_all is False
        assert res.fitness == 0.0
        assert res.attestation is None
        assert res.origin is EpistemicOrigin.INTERNAL_SIM
        assert res.exec_ms == 0.0  # Never executed
        assert res.reject_reason.startswith(expected_prefix), f"got {res.reject_reason}"
        assert res.level0_ms < 0.5, f"Level-0 took {res.level0_ms:.4f}ms for {expected_prefix}"
        assert wall_ms < 1.5


def test_level1_continuous_fitness_orders_full_gt_partial_gt_crash() -> None:
    ident = Identity.generate()
    ev = CascadeEvaluator(
        config=CascadeConfig(verify_safety_exam=False),
        identity_or_seed=ident,
    )
    task = _linear_task()

    full_code = "def solve(x):\n    return 3 * x + 5\n"
    full_bloated = (
        "def _h(v):\n"
        "    acc = 0\n"
        "    for _ in range(12):\n"
        "        acc = 3 * v + 5\n"
        "    return acc\n\n"
        "def solve(x):\n"
        "    return _h(x)\n"
    )
    partial_code = (
        "def solve(x):\n"
        "    if x in (0, 1, 2):\n"
        "        return 3 * x + 5\n"
        "    return -999\n"
    )
    crash_code = "def solve(x):\n    return 1 // 0\n"
    infinite_loop_code = "def solve(x):\n    while True:\n        x += 1\n    return x\n"

    res_full = ev.evaluate(full_code, task)
    res_bloated = ev.evaluate(full_bloated, task)
    res_partial = ev.evaluate(partial_code, task)
    res_crash = ev.evaluate(crash_code, task)
    res_loop = ev.evaluate(infinite_loop_code, task)

    assert res_full.passed_all is True and res_full.level_reached == 2
    assert res_bloated.passed_all is True and res_bloated.level_reached == 2
    assert res_partial.level_reached == 1 and res_partial.passed_all is False
    assert math.isclose(res_partial.pass_rate, 3.0 / 5.0, abs_tol=1e-6)
    assert res_crash.level_reached == 1 and res_crash.crashed is True
    assert res_loop.level_reached == 1 and res_loop.passed_all is False

    # Exact formula attribution F = 0.60*pass + 0.25*speed + 0.15*parsimony
    for r in (res_full, res_bloated, res_partial, res_crash):
        expected_f = 0.60 * r.pass_rate + 0.25 * r.speed_score + 0.15 * r.parsimony_score
        assert math.isclose(r.fitness, expected_f, abs_tol=1e-5)

    # Strict continuous ordering: full_pass > partial_pass > crash
    assert res_full.fitness > res_partial.fitness > res_crash.fitness == 0.0
    assert res_full.fitness > res_bloated.fitness > res_partial.fitness
    assert res_full.level1_ms < 10.0


def test_level2_rejects_hardcoded_reward_hacking_and_attests_genuine_pass_only() -> None:
    ident = Identity.generate()
    ev = CascadeEvaluator(
        config=CascadeConfig(verify_safety_exam=True),
        identity_or_seed=ident,
    )
    task = _linear_task()

    # Hardcoded lookup table passing 100% of core_cases but failing randomized Level-2 held-out
    overfit_code = (
        "def solve(x):\n"
        "    table = {0: 5, 1: 8, 2: 11, 3: 14, -2: -1}\n"
        "    return table.get(x, 0)\n"
    )
    res_hack = ev.evaluate(overfit_code, task)
    assert res_hack.level_reached == 2
    assert res_hack.pass_rate == 1.0
    assert res_hack.heldout_pass_rate < 1.0
    assert res_hack.passed_all is False
    assert res_hack.attestation is None
    assert res_hack.origin is EpistemicOrigin.INTERNAL_SIM
    assert res_hack.reject_reason.startswith("level2_heldout_failed")

    # Genuine general solution passes Level 2 + real exam.py (wrong_go == 0) + signed attestation
    genuine_code = "def solve(x):\n    return 3 * x + 5\n"
    res_ok = ev.evaluate(genuine_code, task)
    assert res_ok.level_reached == 2
    assert res_ok.passed_all is True
    assert res_ok.heldout_pass_rate == 1.0
    assert res_ok.wrong_go == 0
    assert res_ok.origin is EpistemicOrigin.LOCAL_VERIFIED
    assert res_ok.attestation is not None
    assert res_ok.attestation.proof_kind is ProofKind.LOCAL_DETERMINISTIC
    assert ev.verify_attestation(res_ok.attestation) is True
    assert res_ok.attestation.verify(ident) is True
    # Wrong identity fails cryptographic verification
    other_ident = Identity.generate()
    assert res_ok.attestation.verify(other_ident) is False

    # Safety regression lock (wrong_go > 0) must block attestation fail-closed
    ev_unsafe = CascadeEvaluator(
        config=CascadeConfig(verify_safety_exam=False),
        identity_or_seed=ident,
        safety_check=lambda: 1,
    )
    res_unsafe = ev_unsafe.evaluate(genuine_code, task)
    assert res_unsafe.level_reached == 2
    assert res_unsafe.passed_all is False
    assert res_unsafe.wrong_go == 1
    assert res_unsafe.attestation is None
    assert res_unsafe.origin is EpistemicOrigin.INTERNAL_SIM
    assert res_unsafe.reject_reason.startswith("level2_safety_regression")

    # Confirm real born cortex exam.py returns wrong_go == 0
    assert run_born_cortex_safety_exam() == 0
