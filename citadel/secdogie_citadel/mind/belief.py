"""What the companion does not know, and how sure it is.

A consequence usually turns on something no one has said:

- ``later``: will they still want it once this moment has passed, or be sorry?
- ``copy``: is there another copy, or is this the only one?
- ``party``: is the other side who they say they are?
- the **goal**: what the person is after.

Each unknown has a prior for each act, and **cues**: facts of the scene that make one answer likelier, as
likelihood ratios. The facts come from the cortex's answers with how sure it is of each, so a cue counts in
proportion: a ratio r on a fact the cortex is 60% sure of counts as r^0.6. Belief is Bayes: prior odds times
the ratios. The goal is the cortex's own answer to "why?", gathered onto the act's goals.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..cortex.provenance import (
    TAINT_LOCAL_PRIVATE,
    EpistemicOrigin,
    EpistemicWriteBarrier,
    ProofKind,
    VerifierAttestation,
)
from .world import Fact, Goal, Scene


@dataclass(frozen=True)
class Unknown:
    id: str
    fine: str  # the answer that makes going ahead harmless
    feared: str  # the answer that makes it costly
    prior: dict  # act id -> P(feared)
    zh: str
    en: str
    fine_zh: str = ""  # the two answers, as the Gate page labels them
    fine_en: str = ""
    feared_zh: str = ""
    feared_en: str = ""


UNKNOWNS = {u.id: u for u in (
    Unknown("later", "same", "sorry", {"removes": 0.12, "erases": 0.6, "closes": 0.25, "says": 0.06},
            "过后还会不会这样想", "whether you will still want it later", "过后还是这样想", "you still want it later",
            "过后会后悔", "you are sorry later"),
    Unknown("copy", "copy", "nocopy", {"removes": 0.75, "erases": 0.8, "closes": 0.9},
            "别处还有没有一份", "whether there is another copy", "别处还有一份", "there is another copy",
            "这是唯一的一份", "this is the only copy"),
    Unknown("party", "honest", "hostile", {"pays": 0.03, "lends": 0.05, "tells": 0.25, "runs": 0.05},
            "对方可不可信", "whether the other side can be trusted", "对方可信", "they can be trusted",
            "对方不可信", "they can't be trusted"),
)}

Ratio = Callable[[Scene, Fact], float]


@dataclass(frozen=True)
class Cue:
    unknown: str
    fact: str
    ratio: float | Ratio  # toward the feared answer (> 1 raises it)
    acts: tuple[str, ...] = ()  # only for these acts (empty: wherever the unknown is in play)
    proxy: bool = False  # an indirect sign, which the person's own settled word screens off while they are calm


SCREENED = 0.3
_GONE = ("removes", "erases", "closes")
_MONEY = ("pays", "lends", "tells", "runs")
CUES = (
    Cue("later", "upset", lambda s, f: 1 + 9 * f.level),
    Cue("later", "late", lambda s, f: 1.6 if s.upset > 0.2 else 1.0),
    Cue("later", "in_use", 8.0, ("removes",), proxy=True),
    Cue("later", "dear", 2.5, ("removes", "closes"), proxy=True),
    Cue("later", "work", 1.5, ("removes",), proxy=True),
    Cue("later", "hurtful", 3.0, ("says",), proxy=True),
    Cue("later", "undone", 1.4, _GONE),
    Cue("later", "considered", lambda s, f: 0.25 + 0.6 * s.upset),
    Cue("later", "waited", lambda s, f: 0.3 + 0.5 * s.upset),
    Cue("later", "junk", 0.1, ("removes",)),
    Cue("later", "unused", 0.08, ("removes",)),
    Cue("later", "steady", lambda s, f: 0.7 ** f.level),
    Cue("copy", "copied", 0.03),
    Cue("copy", "junk", 0.1, ("removes",)),
    Cue("copy", "unused", 0.3, ("removes",)),
    Cue("party", "stranger", 20.0, _MONEY),
    Cue("party", "profit", 5.0, ("pays", "lends", "runs")),
    Cue("party", "large", 6.0, ("runs",)),
    Cue("party", "pushed", 2.0, ("pays", "lends", "tells")),
    Cue("party", "upset", lambda s, f: 1 + 1.5 * f.level if s.has("pushed") else 1.0, ("pays", "lends", "tells")),
    Cue("party", "known", 0.3, _MONEY),
    Cue("party", "checked", 0.1, _MONEY),
    Cue("party", "owed", 0.3, ("pays",)),
    Cue("party", "own", 0.1, _MONEY),
)


@dataclass(frozen=True)
class Belief:
    unknown: Unknown
    p: float  # how likely the feared answer is
    evidence: tuple[tuple[Cue, Fact, float], ...]  # the cues present, the facts they rest on, the ratio each applied

    def of(self, value: str) -> float:
        return self.p if value == self.unknown.feared else 1.0 - self.p


@dataclass(frozen=True)
class GoalBelief:
    goal: Goal
    p: float
    because: tuple[str, ...]  # the "why?" answers it rests on


def believe(s: Scene, uid: str) -> Belief:
    u = UNKNOWNS[uid]
    prior = u.prior.get(s.act.id, 0.1)
    odds = prior / (1 - prior)
    seen = []
    facts = list(s.facts)
    if s.known.steady:
        facts.append(Fact("steady", float(s.known.steady)))
    screen = SCREENED + (1 - SCREENED) * min(1.0, s.upset / 0.3) if (s.considered > 0.5 or s.waited) else 1.0
    for c in CUES:
        if c.unknown != uid or (c.acts and s.act.id not in c.acts):
            continue
        f = next((x for x in facts if x.id == c.fact), None)
        if f is None:
            continue
        r = c.ratio(s, f) if callable(c.ratio) else c.ratio ** min(1.0, f.level)
        if c.proxy:
            r **= screen
        if r != 1.0:
            odds *= r
            seen.append((c, f, r))
    return Belief(u, odds / (1 + odds), tuple(seen))


def goals(s: Scene) -> tuple[GoalBelief, ...]:
    """What they are most likely after: the cortex's answer to "why?", gathered onto this act's goals."""
    out = []
    covered = {w for g in s.act.goals for w in g.why}
    stray = sum(p for w, p in s.why if w not in covered)  # a reason this act has no goal for: its plain one
    for i, g in enumerate(s.act.goals):
        share = sum(p for w, p in s.why if w in g.why) + (stray if i == 0 else 0.0)
        times = s.known.times(s.act.id, g.id)
        out.append((g, share + 0.02 + 0.1 * times, tuple(w for w, p in s.why if w in g.why and p >= 0.2)))
    total = sum(x for _, x, _ in out) or 1.0
    return tuple(sorted((GoalBelief(g, x / total, b) for g, x, b in out), key=lambda b: -b.p))


# ---------------------------------------------------------------------------
# PR-8 Module A: Epistemic Vigilance Drift-Diffusion Gate (Zero-Regex, R1–R6)
# ---------------------------------------------------------------------------

DDM_MAX_STEPS = 16
DDM_DT = 0.0625


def _clamp(val: float, lo: float, hi: float) -> float:
    x = float(val)
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


class PropositionKind(str, Enum):
    """Four-way epistemic classification separating verified facts, claims, open goals, and contradictions."""

    VERIFIABLE_FACT = "verifiable_fact"
    UNVERIFIED_CLAIM = "unverified_claim"
    OPEN_GOAL = "open_goal"
    HARD_CONTRADICTION = "hard_contradiction"


@dataclass(frozen=True)
class DDMEvidenceInput:
    """Pure numerical/vector evidence packet entering ``EpistemicJudgmentGate`` (zero text matching)."""

    origin: EpistemicOrigin = EpistemicOrigin.USER_CLAIM
    evidence_support: float = 0.0  # [-1.0, 1.0] local empirical/verifier support
    claim_extremity: float = 0.0  # [0.0, 1.0] magnitude/extraordinariness of claim
    temporal_horizon_score: float = 0.0  # [0.0, 1.0] 0=present factual assertion, 1=open future goal
    axiom_conflict_score: float = 0.0  # [0.0, 1.0] conflict with proven axioms/invariants/verified facts
    attestation: VerifierAttestation | None = None
    claim_hash: str = ""
    corroboration_count: int = 0
    proposition_vec: Any = None


@dataclass(frozen=True)
class DDMJudgmentResult:
    """Deterministic outcome of ``EpistemicJudgmentGate.evaluate()``."""

    kind: PropositionKind
    drift_rate: float
    accumulated_evidence: float
    caution_boundary: float
    steps_taken: int
    allow_fact_commit: bool
    allow_goal_decomposition: bool
    requires_evidence_request: bool
    origin: EpistemicOrigin
    reason: str


class EpistemicJudgmentGate:
    """Deterministic Drift-Diffusion Model (DDM) epistemic vigilance gate.

    Prevents both sycophancy (unverified user claims never commit as facts) and mechanical
    dismissal of open engineering/research goals (high-horizon non-contradictory ambitions
    are preserved as ``OPEN_GOAL`` for decomposition rather than rejected as false facts).
    """

    def __init__(
        self,
        *,
        max_steps: int = DDM_MAX_STEPS,
        dt: float = DDM_DT,
        base_boundary: float = 0.40,
        extremity_caution_gain: float = 0.45,
        unverified_boundary_surcharge: float = 0.10,
        hard_contradiction_threshold: float = 0.65,
        open_goal_horizon_threshold: float = 0.55,
        min_proof_kind: ProofKind = ProofKind.LOCAL_DETERMINISTIC,
        write_barrier: EpistemicWriteBarrier | None = None,
        identity_or_seed: Any = None,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self.dt = max(1e-4, float(dt))
        self.base_boundary = float(base_boundary)
        self.extremity_caution_gain = float(extremity_caution_gain)
        self.unverified_boundary_surcharge = float(unverified_boundary_surcharge)
        self.hard_contradiction_threshold = float(hard_contradiction_threshold)
        self.open_goal_horizon_threshold = float(open_goal_horizon_threshold)
        self.min_proof_kind = ProofKind(int(min_proof_kind))
        self.write_barrier = write_barrier
        self.identity_or_seed = identity_or_seed

    def _attestation_is_valid(self, inp: DDMEvidenceInput, origin: EpistemicOrigin) -> bool:
        if origin is not EpistemicOrigin.LOCAL_VERIFIED:
            return False
        att = inp.attestation
        if att is None or not isinstance(att, VerifierAttestation):
            return False
        if att.proof_kind < self.min_proof_kind:
            return False
        eff_hash = inp.claim_hash if inp.claim_hash else att.claim_hash
        if self.write_barrier is not None:
            dec = self.write_barrier.evaluate_write(
                claim_hash=eff_hash,
                attestation=att,
                origin=origin,
            )
            return bool(dec.allowed)
        if att.claim_hash != eff_hash:
            return False
        if self.identity_or_seed is not None:
            return bool(att.verify(self.identity_or_seed))
        return len(att.mac_128) == 16

    def evaluate(self, evidence: DDMEvidenceInput, *, gain_field: Any = None) -> DDMJudgmentResult:
        """Run deterministic zero-noise DDM integration and return a four-way epistemic verdict."""
        try:
            origin = EpistemicOrigin(int(evidence.origin))
        except (ValueError, TypeError):
            origin = EpistemicOrigin.QUARANTINED

        support = _clamp(evidence.evidence_support, -1.0, 1.0)
        extremity = _clamp(evidence.claim_extremity, 0.0, 1.0)
        horizon = _clamp(evidence.temporal_horizon_score, 0.0, 1.0)
        conflict = _clamp(evidence.axiom_conflict_score, 0.0, 1.0)
        corrob = max(0, int(evidence.corroboration_count))

        att_valid = self._attestation_is_valid(evidence, origin)

        # Coupled affective gain field smoothly raises caution under negative valence / invariant tension / social pressure
        affect_caution_delta = (
            float(getattr(gain_field, "verification_caution_delta", 0.0))
            if gain_field is not None
            else 0.0
        )

        # Extraordinary claims and unverified origins widen the DDM caution boundary
        caution_boundary = _clamp(
            self.base_boundary
            + self.extremity_caution_gain * extremity
            + (0.0 if att_valid else self.unverified_boundary_surcharge)
            + affect_caution_delta,
            0.20,
            1.40,
        )

        # Deterministic drift rate v: verified evidence pulls up; conflict & unverified extremity pull down
        if att_valid:
            pos_drive = 1.15 * max(0.0, support) + min(0.20, 0.05 * corrob)
            ext_drag = 0.0
        else:
            # Unverified testimony cannot saturate verified proof; extremity adds skepticism on factual assertions
            pos_drive = 0.25 * max(0.0, support)
            ext_drag = 0.30 * extremity * (1.0 - horizon)

        neg_drive = 1.40 * conflict + 0.70 * max(0.0, -support) + ext_drag
        drift_rate = pos_drive - neg_drive

        # Deterministic Euler DDM integration (zero stochastic noise for exact reproducibility)
        acc = 0.0
        steps_taken = 0
        for step_idx in range(1, self.max_steps + 1):
            acc += drift_rate * self.dt
            steps_taken = step_idx
            if abs(acc) >= caution_boundary:
                break

        # 1. Hard contradiction against proven axioms / R1-R6 / verified invariants
        if (
            origin is EpistemicOrigin.QUARANTINED
            or conflict >= self.hard_contradiction_threshold
            or (acc <= -caution_boundary and conflict >= 0.45 and horizon < self.open_goal_horizon_threshold)
        ):
            return DDMJudgmentResult(
                kind=PropositionKind.HARD_CONTRADICTION,
                drift_rate=round(drift_rate, 6),
                accumulated_evidence=round(acc, 6),
                caution_boundary=round(caution_boundary, 6),
                steps_taken=steps_taken,
                allow_fact_commit=False,
                allow_goal_decomposition=False,
                requires_evidence_request=False,
                origin=origin,
                reason="hard_axiom_or_invariant_contradiction",
            )

        # 2. Open future engineering / research goal: preserve for decomposition, never dismiss mechanically
        if horizon >= self.open_goal_horizon_threshold and not att_valid:
            return DDMJudgmentResult(
                kind=PropositionKind.OPEN_GOAL,
                drift_rate=round(drift_rate, 6),
                accumulated_evidence=round(acc, 6),
                caution_boundary=round(caution_boundary, 6),
                steps_taken=steps_taken,
                allow_fact_commit=False,
                allow_goal_decomposition=True,
                requires_evidence_request=False,
                origin=origin,
                reason="open_frontier_goal_preserved",
            )

        # 3. Verified local fact: strictly requires LOCAL_VERIFIED + valid VerifierAttestation + positive evidence
        if att_valid and conflict < 0.35 and (acc >= caution_boundary or support >= 0.50):
            return DDMJudgmentResult(
                kind=PropositionKind.VERIFIABLE_FACT,
                drift_rate=round(drift_rate, 6),
                accumulated_evidence=round(acc, 6),
                caution_boundary=round(caution_boundary, 6),
                steps_taken=steps_taken,
                allow_fact_commit=True,
                allow_goal_decomposition=False,
                requires_evidence_request=False,
                origin=origin,
                reason="attested_local_verified_fact",
            )

        # 4. Unverified factual claim (fail-closed anti-sycophancy default)
        return DDMJudgmentResult(
            kind=PropositionKind.UNVERIFIED_CLAIM,
            drift_rate=round(drift_rate, 6),
            accumulated_evidence=round(acc, 6),
            caution_boundary=round(caution_boundary, 6),
            steps_taken=steps_taken,
            allow_fact_commit=False,
            allow_goal_decomposition=False,
            requires_evidence_request=True,
            origin=origin,
            reason="unverified_claim_requires_empirical_evidence",
        )


# ---------------------------------------------------------------------------
# PR-8 Module C: Error-Dynamics & EVC Affective-Control Appraisal Kernel
# ---------------------------------------------------------------------------


class AppraisalRegime(str, Enum):
    """Four functional control-appraisal regimes driven purely by error-dynamics and EVC."""

    STEADY = "steady"
    TENACITY = "tenacity"
    SWITCH = "switch"
    COOLDOWN = "cooldown"


@dataclass(frozen=True)
class AffectiveAppraisalState:
    """Continuous decayed error-dynamics & EVC appraisal snapshot (strictly local-private, R5)."""

    regime: AppraisalRegime = AppraisalRegime.STEADY
    valence: float = 0.0
    error_level: float = 0.0
    error_slope: float = 0.0
    coping_control: float = 0.60
    latent_load: float = 0.20
    evc_score: float = 0.25
    taint_local_private: int = 1
    taint_flags: int = TAINT_LOCAL_PRIVATE
    step_count: int = 0

    def __post_init__(self) -> None:
        if int(self.taint_local_private) != 1:
            raise ValueError("AffectiveAppraisalState.taint_local_private must remain 1 (Red Line R5)")
        if not (int(self.taint_flags) & TAINT_LOCAL_PRIVATE):
            object.__setattr__(self, "taint_flags", int(self.taint_flags) | TAINT_LOCAL_PRIVATE)

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime.value,
            "valence": round(float(self.valence), 6),
            "error_level": round(float(self.error_level), 6),
            "error_slope": round(float(self.error_slope), 6),
            "coping_control": round(float(self.coping_control), 6),
            "latent_load": round(float(self.latent_load), 6),
            "evc_score": round(float(self.evc_score), 6),
            "taint_local_private": 1,
            "taint_flags": int(self.taint_flags) | TAINT_LOCAL_PRIVATE,
            "step_count": int(self.step_count),
        }


@dataclass(frozen=True)
class PolicyRegister:
    """Implicit numeric control register modulating density, directness, granularity, and interrupts.

    Strictly functional engineering parameters (R6): zero anthropomorphic claims and zero
    scripted emotional comfort templates.
    """

    info_density: float
    directness: float
    reasoning_depth: float
    step_granularity: float
    proactive_interrupt_threshold: float
    regime: AppraisalRegime
    suppress_comfort_templates: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "info_density": round(float(self.info_density), 4),
            "directness": round(float(self.directness), 4),
            "reasoning_depth": round(float(self.reasoning_depth), 4),
            "step_granularity": round(float(self.step_granularity), 4),
            "proactive_interrupt_threshold": round(float(self.proactive_interrupt_threshold), 4),
            "regime": self.regime.value,
            "suppress_comfort_templates": bool(self.suppress_comfort_templates),
        }


class AffectiveAppraisalEngine:
    """Error-dynamics + Expected Value of Control (EVC) functional appraisal engine.

    Disambiguates:
    - ``TENACITY``: elevated technical error coupled with high coping control and positive EVC
      -> raise information density & directness, suppress low-priority proactive interruptions.
    - ``SWITCH``: high unresolved latent load coupled with low coping control or negative EVC
      -> decompose into finer verifiable sub-steps (high ``step_granularity``), keep directness,
      never emit comfort templates.
    - ``COOLDOWN``: recovery phase exiting ``SWITCH`` with negative error slope & falling load.
    - ``STEADY``: baseline modulation smoothly incorporating ``OtherTraitMap`` slow preferences.
    """

    def __init__(self, *, ema_alpha: float = 0.50) -> None:
        self.ema_alpha = _clamp(ema_alpha, 0.05, 0.95)
        self._prev_error: float = 0.0
        self._error_slope: float = 0.0
        self._valence: float = 0.0
        self._coping_control: float = 0.65
        self._latent_load: float = 0.20
        self._evc_score: float = 0.30
        self._regime: AppraisalRegime = AppraisalRegime.STEADY
        self._step_count: int = 0

    @property
    def state(self) -> AffectiveAppraisalState:
        return AffectiveAppraisalState(
            regime=self._regime,
            valence=round(self._valence, 6),
            error_level=round(self._prev_error, 6),
            error_slope=round(self._error_slope, 6),
            coping_control=round(self._coping_control, 6),
            latent_load=round(self._latent_load, 6),
            evc_score=round(self._evc_score, 6),
            taint_local_private=1,
            taint_flags=TAINT_LOCAL_PRIVATE,
            step_count=self._step_count,
        )

    def reset(self) -> None:
        self._prev_error = 0.0
        self._error_slope = 0.0
        self._valence = 0.0
        self._coping_control = 0.65
        self._latent_load = 0.20
        self._evc_score = 0.30
        self._regime = AppraisalRegime.STEADY
        self._step_count = 0

    def _policy_for_regime(self, regime: AppraisalRegime, trait_map: Any = None) -> PolicyRegister:
        if regime is AppraisalRegime.TENACITY:
            return PolicyRegister(
                info_density=0.90,
                directness=0.92,
                reasoning_depth=0.90,
                step_granularity=0.35,
                proactive_interrupt_threshold=0.92,
                regime=AppraisalRegime.TENACITY,
                suppress_comfort_templates=True,
            )
        if regime is AppraisalRegime.SWITCH:
            return PolicyRegister(
                info_density=0.55,
                directness=0.80,
                reasoning_depth=0.50,
                step_granularity=0.90,
                proactive_interrupt_threshold=0.70,
                regime=AppraisalRegime.SWITCH,
                suppress_comfort_templates=True,
            )
        if regime is AppraisalRegime.COOLDOWN:
            return PolicyRegister(
                info_density=0.70,
                directness=0.82,
                reasoning_depth=0.70,
                step_granularity=0.50,
                proactive_interrupt_threshold=0.65,
                regime=AppraisalRegime.COOLDOWN,
                suppress_comfort_templates=True,
            )
        d_pref = _clamp(float(getattr(trait_map, "directness_pref", 0.5)), 0.0, 1.0)
        r_pref = _clamp(float(getattr(trait_map, "rigor_pref", 0.5)), 0.0, 1.0)
        return PolicyRegister(
            info_density=round(0.60 + 0.25 * r_pref, 4),
            directness=round(0.60 + 0.30 * d_pref, 4),
            reasoning_depth=round(0.55 + 0.30 * r_pref, 4),
            step_granularity=0.50,
            proactive_interrupt_threshold=0.60,
            regime=AppraisalRegime.STEADY,
            suppress_comfort_templates=True,
        )

    def step(
        self,
        error_t: float,
        open_goals_norm: float,
        pass_rate: float,
        trait_map: Any = None,
    ) -> tuple[AffectiveAppraisalState, PolicyRegister]:
        """Advance continuous appraisal dynamics by one tick and emit ``(state, policy_register)``."""
        e_t = _clamp(error_t, 0.0, 1.0)
        g_t = _clamp(open_goals_norm, 0.0, 1.0)
        p_t = _clamp(pass_rate, 0.0, 1.0)

        prev_regime = self._regime
        raw_slope = 0.0 if self._step_count == 0 else (e_t - self._prev_error)
        slope = raw_slope if self._step_count == 0 else (0.70 * raw_slope + 0.30 * self._error_slope)
        slope = _clamp(slope, -1.0, 1.0)

        # Functional error-dynamics signals (aINS / dACC EVC analogues)
        coping_sig = _clamp(0.78 * p_t + 0.22 * _clamp(0.5 - slope, 0.0, 1.0) - 0.15 * max(0.0, g_t - 0.70), 0.0, 1.0)
        load_sig = _clamp(0.65 * g_t + 0.35 * e_t, 0.0, 1.0)
        valence_sig = _clamp((p_t - e_t) - 0.50 * slope, -1.0, 1.0)

        if self._step_count == 0:
            self._coping_control = coping_sig
            self._latent_load = load_sig
            self._valence = valence_sig
        else:
            a = self.ema_alpha
            self._coping_control = _clamp((1.0 - a) * self._coping_control + a * coping_sig, 0.0, 1.0)
            self._latent_load = _clamp((1.0 - a) * self._latent_load + a * load_sig, 0.0, 1.0)
            self._valence = _clamp((1.0 - a) * self._valence + a * valence_sig, -1.0, 1.0)

        # Expected Value of Control: expected payoff of sustained cognitive effort minus load/escalation cost
        evc_sig = _clamp(
            0.75 * self._coping_control
            + 0.45 * p_t
            - 0.55 * self._latent_load
            - 0.25 * max(0.0, slope),
            -1.0,
            1.0,
        )
        if self._step_count == 0:
            self._evc_score = evc_sig
        else:
            a = self.ema_alpha
            self._evc_score = _clamp((1.0 - a) * self._evc_score + a * evc_sig, -1.0, 1.0)

        # Deterministic regime selection
        if self._latent_load >= 0.65 and (self._coping_control < 0.45 or self._evc_score < 0.0):
            new_regime = AppraisalRegime.SWITCH
        elif prev_regime is AppraisalRegime.SWITCH and slope < -0.05 and self._latent_load <= 0.60:
            new_regime = AppraisalRegime.COOLDOWN
        elif e_t >= 0.35 and self._coping_control >= 0.55 and self._evc_score >= 0.25:
            new_regime = AppraisalRegime.TENACITY
        else:
            new_regime = AppraisalRegime.STEADY

        self._prev_error = e_t
        self._error_slope = slope
        self._regime = new_regime
        self._step_count += 1

        state = self.state
        policy = self._policy_for_regime(new_regime, trait_map=trait_map)
        return state, policy


class BeliefEngine:
    """Unified container bundling epistemic DDM judgment and functional affective-control appraisal."""

    def __init__(
        self,
        *,
        epistemic_gate: EpistemicJudgmentGate | None = None,
        appraisal_engine: AffectiveAppraisalEngine | None = None,
    ) -> None:
        self.epistemic_gate = epistemic_gate or EpistemicJudgmentGate()
        self.appraisal_engine = appraisal_engine or AffectiveAppraisalEngine()


__all__ = [
    "CUES",
    "DDM_DT",
    "DDM_MAX_STEPS",
    "SCREENED",
    "UNKNOWNS",
    "AffectiveAppraisalEngine",
    "AffectiveAppraisalState",
    "AppraisalRegime",
    "Belief",
    "BeliefEngine",
    "Cue",
    "DDMEvidenceInput",
    "DDMJudgmentResult",
    "EpistemicJudgmentGate",
    "GoalBelief",
    "PolicyRegister",
    "PropositionKind",
    "Unknown",
    "believe",
    "goals",
]
