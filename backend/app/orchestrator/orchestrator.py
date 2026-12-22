"""
app/orchestrator/orchestrator.py
─────────────────────────────────
DebateOrchestrator coordinating the multi-agent adversarial collaborative debate.

Workflow:
  1. Planner decomposes the query into structured subtasks and constraints.
  2. Executor A & B produce independent candidate answers using divergent strategies.
  3. Factual claims are collected, bounded, and cross-referenced with retrieved evidence.
  4. ClaimVerificationService verifies claims (distinguishing search failure from lack of proof).
  5. Critic evaluates both candidates, contradictions, and verified evidence.
  6. Bounded debate loop: if material issues remain and round budget permits, executors revise.
  7. Judge performs final synthesis and adjudication with strictly grounded evidence.
  8. A validated QueryResponse is returned with full transparent trace.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import re
import time
from typing import Any

from app.agents.critic import CriticAgent
from app.agents.executor_a import ExecutorAAgent
from app.agents.executor_b import ExecutorBAgent
from app.agents.judge import JudgeAgent
from app.agents.planner import PlannerAgent
from app.config import Settings, get_settings
from app.llm.base import (
    BaseLLMClient,
    LLMConfig,
    LLMError,
    LLMResponse,
    LLMValidationError,
    build_llm_client,
    sanitize_error_message,
)
from app.models.schemas import (
    AgentRole,
    AgentTelemetryEntry,
    AgentTraceEntry,
    ClaimStatus,
    ClaimVerificationReport,
    ClaimVerificationResult,
    CritiqueSeverity,
    DebateRound,
    DebateStatus,
    DebateStreamEvent,
    EvidenceItem,
    ExecutorOutput,
    QueryResponse,
    QueryTelemetry,
    RetrievalStatus,
    TaskPlan,
    VerificationReportStatus,
)
from app.orchestrator.similarity import compute_answer_similarity
from app.retrieval.claim_verifier import ClaimVerificationService
from app.retrieval.service import EvidenceRetrievalService
from app.retrieval.targeted_retrieval import retrieve_for_claims

logger = logging.getLogger(__name__)

# Resource bounding limits
MAX_CLAIMS_PER_ROUND = 5
MAX_EVIDENCE_ITEMS = 10
MAX_SEARCH_QUERY_LEN = 250
DEFAULT_MAX_LLM_CALLS = 20


@dataclass
class TokenReservation:
    """Atomic pre-call reservation against per-query call and token budgets."""

    provider: str
    est_prompt_tokens: int
    max_completion_tokens: int

    @property
    def est_total(self) -> int:
        return self.est_prompt_tokens + self.max_completion_tokens


class TokenBudgetManager:
    """
    Concurrency-safe pre-call call & token budget manager.

    Reserves estimated prompt tokens + requested max completion tokens under an
    asyncio.Lock before dispatching an LLM request, and reconciles reservations
    against actual provider usage upon completion.
    """

    def __init__(
        self,
        max_calls: int,
        max_tokens: int,
        provider_budgets: dict[str, int] | None = None,
    ) -> None:
        self._lock = asyncio.Lock()
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.provider_budgets = {k: v for k, v in (provider_budgets or {}).items() if v > 0}
        self.calls_used = 0
        self.used_tokens = 0
        self.reserved_tokens = 0
        self.provider_used: dict[str, int] = {}
        self.provider_reserved: dict[str, int] = {}
        self.unknown_usage_calls = 0

    @staticmethod
    def estimate_prompt_tokens(*texts: str) -> int:
        total_chars = sum(len(t) for t in texts if t)
        return max(1, total_chars // 4)

    async def reserve(
        self,
        provider: str,
        est_prompt_tokens: int,
        max_completion_tokens: int,
    ) -> TokenReservation | None:
        est_total = max(0, est_prompt_tokens) + max(0, max_completion_tokens)
        async with self._lock:
            if self.calls_used + 1 > self.max_calls:
                return None
            if self.used_tokens + self.reserved_tokens + est_total > self.max_tokens:
                return None
            p_limit = self.provider_budgets.get(provider, 0)
            if p_limit > 0:
                p_cur = self.provider_used.get(provider, 0) + self.provider_reserved.get(provider, 0)
                if p_cur + est_total > p_limit:
                    return None

            self.calls_used += 1
            self.reserved_tokens += est_total
            self.provider_reserved[provider] = self.provider_reserved.get(provider, 0) + est_total
            return TokenReservation(
                provider=provider,
                est_prompt_tokens=est_prompt_tokens,
                max_completion_tokens=max_completion_tokens,
            )

    async def reconcile(
        self,
        reservation: TokenReservation,
        llm_response: LLMResponse | None,
    ) -> None:
        async with self._lock:
            self.reserved_tokens = max(0, self.reserved_tokens - reservation.est_total)
            prev_p_res = self.provider_reserved.get(reservation.provider, 0)
            self.provider_reserved[reservation.provider] = max(0, prev_p_res - reservation.est_total)

            raw_prompt = getattr(llm_response, "prompt_tokens", 0) if llm_response is not None else 0
            raw_comp = getattr(llm_response, "completion_tokens", 0) if llm_response is not None else 0
            if llm_response is not None and (raw_prompt or raw_comp):
                actual = int(raw_prompt or 0) + int(raw_comp or 0)
                self.used_tokens += actual
                self.provider_used[reservation.provider] = (
                    self.provider_used.get(reservation.provider, 0) + actual
                )
            else:
                self.unknown_usage_calls += 1


class DebateOrchestrator:
    """
    Coordinates the multi-agent adversarial collaborative debate process.
    """

    def __init__(
        self,
        planner: PlannerAgent | None = None,
        executor_a: ExecutorAAgent | None = None,
        executor_b: ExecutorBAgent | None = None,
        critic: CriticAgent | None = None,
        judge: JudgeAgent | None = None,
        retrieval_service: EvidenceRetrievalService | None = None,
        claim_verifier: ClaimVerificationService | None = None,
        llm_client: BaseLLMClient | None = None,
        settings: Settings | None = None,
        max_llm_calls: int = DEFAULT_MAX_LLM_CALLS,
    ) -> None:
        self._settings = settings or get_settings()

        def _resolve_client(role: AgentRole) -> BaseLLMClient:
            if llm_client is not None:
                return llm_client
            provider = self._settings.get_agent_provider(role)
            model_id = self._settings.get_agent_model_id(role)
            is_json_role = role in (AgentRole.PLANNER, AgentRole.CRITIC, AgentRole.JUDGE)
            role_max_tokens = self._settings.llm_max_tokens
            if role == AgentRole.CRITIC:
                role_max_tokens = max(role_max_tokens, 2560)
            elif role == AgentRole.JUDGE:
                role_max_tokens = min(max(role_max_tokens, 1536), 2048)
            config = LLMConfig(
                model_id=model_id,
                temperature=self._settings.llm_temperature,
                max_tokens=role_max_tokens,
                timeout_seconds=self._settings.llm_timeout_seconds,
                max_retries=self._settings.llm_max_retries,
                json_mode=is_json_role,
            )
            return build_llm_client(provider, config)

        planner_client = _resolve_client(AgentRole.PLANNER)
        exec_a_client = _resolve_client(AgentRole.EXECUTOR_A)
        exec_b_client = _resolve_client(AgentRole.EXECUTOR_B)
        critic_client = _resolve_client(AgentRole.CRITIC)
        judge_client = _resolve_client(AgentRole.JUDGE)

        self._client = llm_client or planner_client

        # Initialize agents with shared or role-specific client
        self._planner = planner or PlannerAgent(client=planner_client)
        self._executor_a = executor_a or ExecutorAAgent(client=exec_a_client)
        self._executor_b = executor_b or ExecutorBAgent(client=exec_b_client)
        self._critic = critic or CriticAgent(client=critic_client)
        judge_cfg = JudgeAgent.default_config()
        if not llm_client:
            judge_cfg.max_tokens = min(max(judge_cfg.max_tokens, 1536), 2048)
        self._judge = judge or JudgeAgent(client=judge_client, config=judge_cfg)

        # Initialize retrieval & verification
        self._retrieval_service = retrieval_service or EvidenceRetrievalService()
        self._claim_verifier = claim_verifier or ClaimVerificationService(llm_client=critic_client)

        self._max_llm_calls = (
            max_llm_calls
            if max_llm_calls != DEFAULT_MAX_LLM_CALLS
            else self._settings.llm_max_calls_per_query
        )
        self._max_tokens_per_query = self._settings.llm_max_tokens_per_query
        self._llm_call_count = 0
        self._logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    @property
    def llm_call_count(self) -> int:
        """Current number of LLM invocations during orchestration."""
        return self._llm_call_count

    @property
    def planner(self) -> PlannerAgent:
        return self._planner

    @property
    def executor_a(self) -> ExecutorAAgent:
        return self._executor_a

    @property
    def executor_b(self) -> ExecutorBAgent:
        return self._executor_b

    @property
    def critic(self) -> CriticAgent:
        return self._critic

    @property
    def judge(self) -> JudgeAgent:
        return self._judge

    @staticmethod
    def _extract_telemetry_fields(
        llm_response: LLMResponse | None,
        fallback_client: Any = None,
    ) -> dict[str, Any]:
        """Extract provider, model_id, and token usage from an actual LLMResponse."""
        provider = (
            getattr(llm_response, "provider", None)
            or (fallback_client.provider_name() if fallback_client and hasattr(fallback_client, "provider_name") else None)
            or "unknown"
        )
        model_id = (
            getattr(llm_response, "model_id", None)
            or (getattr(fallback_client, "effective_model_id", None) if fallback_client else None)
            or "unknown"
        )
        raw_prompt = getattr(llm_response, "prompt_tokens", None) if llm_response is not None else None
        raw_completion = getattr(llm_response, "completion_tokens", None) if llm_response is not None else None

        if llm_response is None or (not raw_prompt and not raw_completion):
            return {
                "provider": str(provider),
                "model_id": str(model_id),
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
                "usage_status": "unavailable",
            }

        p_tok = int(raw_prompt or 0)
        c_tok = int(raw_completion or 0)
        return {
            "provider": str(provider),
            "model_id": str(model_id),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
            "usage_status": "available",
        }

    @staticmethod
    def _build_query_telemetry(
        steps: list[AgentTelemetryEntry],
        total_duration_ms: float,
        api_calls_made: int,
    ) -> QueryTelemetry:
        """Aggregate per-step telemetry into a QueryTelemetry summary."""
        available_steps = [s for s in steps if s.usage_status == "available"]
        unavailable_count = len(steps) - len(available_steps)

        if not available_steps:
            agg_prompt = None
            agg_completion = None
            agg_total = None
            usage_status = "unavailable"
        else:
            agg_prompt = sum(s.prompt_tokens or 0 for s in available_steps)
            agg_completion = sum(s.completion_tokens or 0 for s in available_steps)
            agg_total = sum(s.total_tokens or 0 for s in available_steps)
            usage_status = "partial" if unavailable_count > 0 else "available"

        providers_used = list(dict.fromkeys(s.provider for s in steps if s.provider and s.provider != "unknown"))
        models_used = list(dict.fromkeys(s.model_id for s in steps if s.model_id and s.model_id != "unknown"))

        return QueryTelemetry(
            total_duration_ms=round(total_duration_ms, 1),
            api_calls_made=api_calls_made,
            prompt_tokens=agg_prompt,
            completion_tokens=agg_completion,
            total_tokens=agg_total,
            usage_status=usage_status,
            unavailable_steps=unavailable_count,
            providers_used=providers_used,
            models_used=models_used,
            steps=steps,
        )

    def _increment_call_count(self) -> bool:
        """Increment LLM call counter. Returns False if budget exceeded."""
        self._llm_call_count += 1
        if self._llm_call_count > self._max_llm_calls:
            self._logger.warning(
                "LLM call budget exceeded: %d > %d", self._llm_call_count, self._max_llm_calls
            )
            return False
        return True

    def _determine_effective_max_rounds(self, requested_rounds: int | None) -> int:
        """
        Enforce user max_rounds strictly bounded by server configuration.
        Defaults to 2 rounds (bounded by server_max) when omitted.
        """
        server_max = self._settings.debate_max_rounds
        if requested_rounds is None:
            return max(1, min(2, server_max))
        return max(1, min(requested_rounds, server_max, 10))

    def _collect_claims(
        self, plan: TaskPlan, cand_a: ExecutorOutput, cand_b: ExecutorOutput
    ) -> list[str]:
        """Collect and bound factual claims requiring verification."""
        candidates = []
        for claim in cand_a.claims_to_verify:
            c = claim.strip()
            if c and c not in candidates:
                candidates.append(c)
        for claim in cand_b.claims_to_verify:
            c = claim.strip()
            if c and c not in candidates:
                candidates.append(c)

        if not candidates and plan.evidence_needed:
            for item in plan.evidence_needed:
                c = item.strip()
                if c and c not in candidates:
                    candidates.append(c)

        return candidates[:MAX_CLAIMS_PER_ROUND]

    def _format_critique_for_executor(
        self,
        executor_id: str,
        critic_output: Any,
        verifications: list[ClaimVerificationResult] | None = None,
    ) -> str:
        """Format targeted, actionable critique instructions for an executor."""
        relevant_issues = [
            i for i in critic_output.issues
            if i.target in {executor_id, "both"}
        ]
        lines = [f"Overall Critique: {critic_output.overall_critique}\n"]

        if relevant_issues:
            lines.append("TARGETED ISSUES TO RESOLVE IN YOUR REVISION:")
            for issue in relevant_issues:
                claim_id_prefix = f"[{issue.claim_id}] " if getattr(issue, "claim_id", None) else ""
                lines.append(
                    f"- [{issue.severity.value.upper()}] [{issue.issue_id}] {claim_id_prefix}Affected Claim: {issue.affected_claim}\n"
                    f"  Flaw: {issue.explanation}\n"
                    f"  Recommended Correction: {issue.recommended_correction}"
                )

        if critic_output.contradictions:
            lines.append("\nCONTRADICTIONS WITH OPPOSING CANDIDATE:")
            for c in critic_output.contradictions:
                lines.append(f"- {c}")

        if verifications:
            supported = [v for v in verifications if v.status == ClaimStatus.SUPPORTED]
            if supported:
                lines.append("\nPRESERVE SUPPORTED CLAIMS (Do NOT retract or weaken these corroborated facts):")
                for s in supported:
                    lines.append(f"- [{s.claim_id}] {s.claim_text}")

            contradicted = [v for v in verifications if v.status == ClaimStatus.CONTRADICTED]
            if contradicted:
                lines.append("\nRETRACT OR CORRECT CONTRADICTED CLAIMS:")
                for c in contradicted:
                    lines.append(f"- [{c.claim_id}] {c.claim_text} (Contradicted by evidence: {c.explanation})")

            inconclusive = [
                v for v in verifications
                if v.status in {ClaimStatus.INSUFFICIENT_EVIDENCE, ClaimStatus.NOT_CHECKED}
            ]
            if inconclusive:
                lines.append("\nEXPLICIT UNCERTAINTIES (Must be qualified, not asserted as absolute fact):")
                for inc in inconclusive:
                    lines.append(f"- [{inc.claim_id}] {inc.claim_text} ({inc.explanation})")

        return "\n".join(lines)

    @classmethod
    def _is_substantive_issue_text(cls, text: str) -> bool:
        """Filter out placeholder LLM strings like 'None', 'N/A', 'No contradictions observed'."""
        if not text or not isinstance(text, str):
            return False
        cleaned = text.strip().lower().rstrip(".").rstrip(",")
        trivial = {
            "", "none", "n/a", "na", "nil", "null", "none identified", "none observed",
            "no contradictions", "no contradictions found", "no contradictions identified",
            "no unsupported claims", "no unsupported claims found", "no unsupported claims identified",
            "no material issues", "no issues", "none noted", "no significant issues",
            "no major issues", "no material unresolved issues", "none detected", "not applicable",
        }
        return cleaned not in trivial

    def _has_material_issues(
        self,
        critic_output: Any,
        verifications: list[ClaimVerificationResult] | None = None,
    ) -> bool:
        """
        Check if the Critic or Claim Verification identified material unresolved issues.
        Material issues include:
        1. HIGH or MEDIUM severity issues targeting candidate answers.
        2. Substantive factual contradictions between candidates.
        3. Substantive unsupported claims lacking evidence or logical backing.
        4. Any claim directly CONTRADICTED by empirical evidence that remains unresolved.
        """
        if not critic_output:
            return True

        # Check for High or Medium severity critique issues
        high_med_issues = [
            i for i in getattr(critic_output, "issues", [])
            if getattr(i, "severity", None) in {CritiqueSeverity.HIGH, CritiqueSeverity.MEDIUM}
        ]
        if high_med_issues:
            return True

        # Check for substantive contradictions between candidates
        contradictions = [
            c for c in getattr(critic_output, "contradictions", [])
            if self._is_substantive_issue_text(c)
        ]
        if contradictions:
            return True

        # Check for substantive unsupported claims
        unsupported = [
            u for u in getattr(critic_output, "unsupported_claims", [])
            if self._is_substantive_issue_text(u)
        ]
        if unsupported:
            return True

        # Check for unresolved empirical contradictions from retrieval verification
        if verifications:
            flagged_claims = {
                getattr(i, "claim_id", None) for i in getattr(critic_output, "issues", [])
            }
            for v in verifications:
                if v.status == ClaimStatus.CONTRADICTED and v.claim_id in flagged_claims:
                    return True

        return False

    @classmethod
    def _enforce_grounding_in_answer(
        cls,
        text: str,
        verifications: list[ClaimVerificationResult] | None,
        unresolved_uncertainties: list[str] | None = None,
    ) -> tuple[str, list[str]]:
        """
        Preserve the Judge's original prose and formatting while recording
        consolidated, status-accurate caveats in `unresolved_uncertainties`.

        Never injects repeated [Unverified / Inconclusive: ...] tags or appends
        duplicate sections into the Judge's `final_answer` prose.
        Preserves the distinction between NOT_CHECKED, INSUFFICIENT_EVIDENCE, and CONTRADICTED.
        """
        uncertainties = list(unresolved_uncertainties or [])
        if not text or not verifications:
            return text, uncertainties

        # Strip any accidental inline machine warning tags if echoed by an upstream model
        cleaned_text = re.sub(
            r"\s*\[(?:Unverified\s*/\s*Inconclusive|Contradicted\s+by\s+evidence):[^\]]+\]",
            "",
            text,
            flags=re.IGNORECASE,
        )

        existing_uncertainties_lower = " ".join(uncertainties).lower()
        grouped_not_checked: dict[str, list[str]] = {}

        for v in verifications:
            if v.status == ClaimStatus.SUPPORTED:
                continue

            claim_text = v.claim_text.strip()
            if not claim_text:
                continue

            if v.status == ClaimStatus.NOT_CHECKED:
                grouped_not_checked.setdefault(v.explanation.strip().rstrip("."), []).append(v.claim_id)
                continue

            is_contradicted = (v.status == ClaimStatus.CONTRADICTED)
            status_label = "contradicted" if is_contradicted else "insufficient_evidence"
            status_desc = (
                "contradicted by retrieved evidence"
                if is_contradicted
                else "unverified / insufficient evidence"
            )
            has_quant = bool(re.search(r"\b\d+(?:[\.,]\d+)?", claim_text))
            prefix = (
                "Contradicted claim"
                if is_contradicted
                else ("Unverified quantitative claim" if has_quant else "Unverified claim")
            )

            if v.claim_id.lower() not in existing_uncertainties_lower:
                caveat = (
                    f"{prefix} [{v.claim_id}] ({status_label}): '{claim_text}' is {status_desc} "
                    f"({v.explanation.strip().rstrip('.')}). It must not be treated as a verified empirical finding."
                )
                uncertainties.append(caveat)
                existing_uncertainties_lower += " " + caveat.lower()

        for reason, claim_ids in grouped_not_checked.items():
            if not any(cid.lower() in existing_uncertainties_lower for cid in claim_ids):
                ids_str = ", ".join(claim_ids)
                caveat = (
                    f"[{ids_str}] (not_checked): External verification was not completed ({reason}). "
                    "These claims must not be treated as verified empirical findings."
                )
                uncertainties.append(caveat)
                existing_uncertainties_lower += " " + caveat.lower()

        return cleaned_text, uncertainties

    @classmethod
    def _format_unadjudicated_fallback(
        cls,
        candidate_answer: str,
        failure_reason: str,
        verification_report: ClaimVerificationReport | None = None,
    ) -> str:
        """
        Format an unadjudicated fallback answer with clear disclosure of unverified and inconclusive claims.
        Guarantees that raw candidate outputs are never presented as verified syntheses.
        """
        zero_sources = not verification_report or verification_report.evidence_count == 0
        all_unverified = bool(
            verification_report
            and verification_report.results
            and all(
                r.status in (ClaimStatus.INSUFFICIENT_EVIDENCE, ClaimStatus.NOT_CHECKED)
                for r in verification_report.results
            )
        )

        evidence_warning = ""
        if zero_sources or all_unverified:
            evidence_warning = (
                "\nEvidence Notice: ZERO external evidence sources were verified. "
                "All factual assertions, technical metrics, dates, and quantitative estimates in this fallback candidate "
                "originate solely from unverified candidate model generation and must NOT be treated as established empirical facts."
            )

        banner = (
            "[UNADJUDICATED FALLBACK CANDIDATE - NOT VERIFIED]\n"
            f"Notice: Adjudication was not completed ({failure_reason}). "
            "The following candidate answer has NOT been adjudicated, verified, or synthesized by the Judge."
            f"{evidence_warning}"
        )

        grounded_candidate = candidate_answer
        if verification_report and verification_report.results:
            grounded_candidate, _ = cls._enforce_grounding_in_answer(
                text=candidate_answer,
                verifications=verification_report.results,
                unresolved_uncertainties=[],
            )

        if zero_sources or all_unverified:
            candidate_header = "[CANDIDATE OUTPUT (UNCORROBORATED MODEL GENERATION)]:\n"
            grounded_candidate = f"{candidate_header}{grounded_candidate}"

        inconclusive_notes: list[str] = []
        if verification_report and verification_report.results:
            inconclusive = [
                r for r in verification_report.results
                if r.status in (ClaimStatus.INSUFFICIENT_EVIDENCE, ClaimStatus.NOT_CHECKED)
            ]
            if inconclusive:
                inconclusive_notes.append("\n\n[UNVERIFIED / INCONCLUSIVE CLAIMS DISCLOSURE]:")
                for r in inconclusive:
                    inconclusive_notes.append(f"- [{r.claim_id}] {r.claim_text} ({r.status.value}): {r.explanation}")

            contradicted = [
                r for r in verification_report.results
                if r.status == ClaimStatus.CONTRADICTED
            ]
            if contradicted:
                inconclusive_notes.append("\n\n[CONTRADICTED CLAIMS DISCLOSURE]:")
                for r in contradicted:
                    inconclusive_notes.append(f"- [{r.claim_id}] {r.claim_text} (CONTRADICTED): {r.explanation}")

        inconclusive_text = "\n".join(inconclusive_notes) if inconclusive_notes else ""
        return f"{banner}\n\n{grounded_candidate}{inconclusive_text}"

    @classmethod
    def _guard_unsupported_quantitative_claims(
        cls,
        judge_output: Any,
        verifications: list[ClaimVerificationResult] | None,
    ) -> None:
        """
        Deterministic guard ensuring unsupported or contradicted quantitative/numerical claims
        are not presented as verified facts in the Judge's synthesis.
        """
        if not verifications or not getattr(judge_output, "final_answer", None):
            return

        grounded_answer, updated_uncertainties = cls._enforce_grounding_in_answer(
            text=judge_output.final_answer,
            verifications=verifications,
            unresolved_uncertainties=judge_output.unresolved_uncertainties,
        )
        judge_output.final_answer = grounded_answer
        judge_output.unresolved_uncertainties = updated_uncertainties

    async def run_debate(
        self,
        query: str,
        max_rounds: int | None = None,
        event_callback: Callable[[DebateStreamEvent], Awaitable[None]] | None = None,
    ) -> QueryResponse:
        """
        Execute the full multi-agent debate workflow for the provided query.

        Parameters
        ----------
        query:
            The raw user query or topic.
        max_rounds:
            Optional request-level override for maximum debate rounds.

        Returns
        -------
        QueryResponse
            Validated structured response with debate rounds, trace, sources, and final verdict.
        """
        clean_query = query.strip()
        start_time = time.monotonic()
        self._llm_call_count = 0
        effective_max_rounds = self._determine_effective_max_rounds(max_rounds)

        trace: list[AgentTraceEntry] = []
        telemetry_steps: list[AgentTelemetryEntry] = []
        debate_rounds: list[DebateRound] = []
        surfaced_sources: dict[str, EvidenceItem] = {}  # Deduplicated by URL

        def _record_step(
            step_name: str,
            round_num: int,
            llm_resp: LLMResponse | None,
            duration_ms: float | None,
            fallback_client: Any = None,
        ) -> dict[str, Any]:
            fields = self._extract_telemetry_fields(llm_resp, fallback_client=fallback_client)
            telemetry_steps.append(
                AgentTelemetryEntry(
                    step=step_name,
                    round_number=round_num,
                    duration_ms=round(duration_ms, 1) if duration_ms is not None else None,
                    **fields,
                )
            )
            return fields

        budget = TokenBudgetManager(
            max_calls=self._max_llm_calls,
            max_tokens=self._max_tokens_per_query,
            provider_budgets={
                "groq": self._settings.groq_tpm_budget,
                "gemini": self._settings.gemini_tpm_budget,
            },
        )

        async def _reserve_budget(agent_obj: Any, *prompt_parts: str) -> TokenReservation | None:
            client_obj = getattr(agent_obj, "client", None) or getattr(agent_obj, "_client", None)
            prov = client_obj.provider_name() if client_obj and hasattr(client_obj, "provider_name") else "unknown"
            cfg_obj = getattr(agent_obj, "config", None) or getattr(agent_obj, "_config", None)
            max_comp = int(getattr(cfg_obj, "max_tokens", self._settings.llm_max_tokens) or self._settings.llm_max_tokens)
            sys_prompt = getattr(agent_obj, "system_prompt", "") or ""
            est_prompt = TokenBudgetManager.estimate_prompt_tokens(sys_prompt, *prompt_parts)
            res = await budget.reserve(prov, est_prompt, max_comp)
            self._llm_call_count = budget.calls_used
            if res is None:
                self._logger.warning(
                    "LLM budget exceeded before call | calls=%d/%d used=%d reserved=%d max_tokens=%d provider=%s",
                    budget.calls_used,
                    budget.max_calls,
                    budget.used_tokens,
                    budget.reserved_tokens,
                    budget.max_tokens,
                    prov,
                )
            return res

        async def _emit(
            event: str,
            status_val: str = "running",
            agent: str | None = None,
            round_number: int | None = None,
            duration_ms: float | None = None,
            summary: str | None = None,
            output: str | None = None,
            data: dict[str, Any] | None = None,
        ) -> None:
            if event_callback is None:
                return
            await event_callback(
                DebateStreamEvent(
                    event=event,
                    agent=agent,
                    round_number=round_number,
                    status=status_val,
                    duration_ms=round(duration_ms, 1) if duration_ms is not None else None,
                    summary=summary,
                    output=output,
                    data=data,
                )
            )

        self._logger.info(
            "Initiating debate | query=%r max_rounds=%d (effective=%d) provider=%s",
            clean_query,
            max_rounds or self._settings.debate_max_rounds,
            effective_max_rounds,
            self._client.provider_name(),
        )
        await _emit(
            "query_started",
            "running",
            summary="Initiating multi-agent adversarial debate",
            data={"query": clean_query, "max_rounds": effective_max_rounds},
        )

        # ──────────────────────────────────────────────────────────────────────────
        # Step 1: Planner
        # ──────────────────────────────────────────────────────────────────────────
        plan_res = await _reserve_budget(self._planner, clean_query)
        if plan_res is None:
            self._llm_call_count = self._max_llm_calls + 1
            err_ms = (time.monotonic() - start_time) * 1000
            err_resp = self._build_budget_error_response(
                clean_query,
                trace,
                reason=f"Debate terminated: pre-call LLM call or token budget ({self._max_tokens_per_query} tokens) exceeded.",
                telemetry=self._build_query_telemetry(telemetry_steps, err_ms, budget.calls_used),
            )
            await _emit(
                "query_error",
                "error",
                summary=err_resp.error_message,
                data={"error_message": err_resp.error_message, "response": err_resp.model_dump(mode="json")},
            )
            return err_resp

        await _emit("planner_started", "running", agent="planner", round_number=0, summary="Decomposing query into subtasks and constraints")
        planner_warning: str | None = None
        t_plan_start = time.monotonic()
        plan_resp: LLMResponse | None = None
        try:
            plan, plan_resp = await self._planner.plan(clean_query)
            await budget.reconcile(plan_res, plan_resp)
            t_plan_ms = (time.monotonic() - t_plan_start) * 1000
            plan_tel = _record_step("planner", 0, plan_resp, t_plan_ms, getattr(self._planner, "client", None))
            plan_out_text = (
                f"Core Question: {plan.core_question}\n"
                f"Subtasks: {', '.join(plan.subtasks)}\n"
                f"Constraints: {', '.join(plan.constraints) if plan.constraints else 'None'}"
            )
            trace.append(
                AgentTraceEntry(
                    agent=AgentRole.PLANNER,
                    round_number=0,
                    output=plan_out_text,
                    duration_ms=round(t_plan_ms, 1),
                    **plan_tel,
                )
            )
            await _emit(
                "planner_completed",
                "completed",
                agent="planner",
                round_number=0,
                duration_ms=t_plan_ms,
                summary=f"Decomposed into {len(plan.subtasks)} subtasks",
                output=plan_out_text,
                data={"subtasks": plan.subtasks, "constraints": plan.constraints},
            )
        except LLMValidationError as exc:
            await budget.reconcile(plan_res, plan_resp)
            t_plan_ms = (time.monotonic() - t_plan_start) * 1000
            plan_tel = _record_step("planner", 0, None, t_plan_ms, getattr(self._planner, "client", None))
            sanitized = sanitize_error_message(str(exc))
            self._logger.warning("Planner agent output validation failed: %s. Using fallback plan.", sanitized)
            planner_warning = (
                f"Degraded planning: Automated planning failed ({sanitized}); "
                "execution proceeded with a minimal fallback plan derived directly from the user query."
            )
            plan = TaskPlan(
                core_question=clean_query,
                subtasks=[f"Analyze and address: {clean_query}"],
                constraints=[],
                expected_format="structured_synthesis",
                evidence_needed=[clean_query],
            )
            trace.append(
                AgentTraceEntry(
                    agent=AgentRole.PLANNER,
                    round_number=0,
                    output=(
                        f"[WARNING: Automated planning failed ({sanitized}). Using minimal fallback plan derived directly from user query.]\n"
                        f"Core Question: {plan.core_question}\n"
                        f"Subtasks: {', '.join(plan.subtasks)}\n"
                        f"Constraints: None (fallback plan)"
                    ),
                    duration_ms=round(t_plan_ms, 1),
                    **plan_tel,
                )
            )
        except Exception as exc:
            await budget.reconcile(plan_res, None)
            t_plan_ms = (time.monotonic() - t_plan_start) * 1000
            plan_tel = _record_step("planner", 0, None, t_plan_ms, getattr(self._planner, "client", None))
            sanitized = sanitize_error_message(str(exc))
            self._logger.error("Planner agent failed: %s", sanitized, exc_info=True)
            trace.append(
                AgentTraceEntry(
                    agent=AgentRole.PLANNER,
                    round_number=0,
                    output=f"Planning failed: {sanitized}",
                    duration_ms=round(t_plan_ms, 1),
                    **plan_tel,
                )
            )
            err_resp = QueryResponse(
                query=clean_query,
                status=DebateStatus.ERROR,
                rounds_completed=0,
                final_answer=None,
                subtasks=[],
                debate_rounds=[],
                trace=trace,
                sources=[],
                error_message=f"Planner agent failure: {sanitized}",
                total_duration_ms=round(t_plan_ms, 1),
                telemetry=self._build_query_telemetry(telemetry_steps, t_plan_ms, self._llm_call_count),
            )
            await _emit("planner_completed", "failed", agent="planner", round_number=0, duration_ms=t_plan_ms, summary=f"Planner failed: {sanitized}")
            await _emit("query_error", "error", summary=err_resp.error_message, data={"error_message": err_resp.error_message, "response": err_resp.model_dump(mode="json")})
            return err_resp

        # ──────────────────────────────────────────────────────────────────────────
        # Step 2: Initial Candidates (Round 1) - Concurrent Execution
        # ──────────────────────────────────────────────────────────────────────────
        cand_a: ExecutorOutput | None = None
        cand_b: ExecutorOutput | None = None

        await _emit("executors_started", "running", round_number=1, summary="Running Executor A and Executor B concurrently")

        async def _run_initial_executor_a() -> tuple[ExecutorOutput | None, LLMResponse | None, float, Exception | None]:
            res_tok = await _reserve_budget(self._executor_a, clean_query, plan.core_question)
            if res_tok is None:
                self._llm_call_count = max(self._llm_call_count, self._max_llm_calls + 1)
                await _emit("executor_completed", "failed", agent="executor_a", round_number=1, duration_ms=0.0, summary="Executor A skipped: budget exceeded")
                return None, None, 0.0, RuntimeError("LLM call or token budget exceeded")
            t_start = time.monotonic()
            resp: LLMResponse | None = None
            try:
                out, resp = await self._executor_a.execute(clean_query, plan)
                await budget.reconcile(res_tok, resp)
                dur = (time.monotonic() - t_start) * 1000
                await _emit("executor_completed", "completed", agent="executor_a", round_number=1, duration_ms=dur, summary="Executor A candidate ready", output=out.answer)
                return out, resp, dur, None
            except Exception as exc:
                await budget.reconcile(res_tok, resp)
                dur = (time.monotonic() - t_start) * 1000
                await _emit("executor_completed", "failed", agent="executor_a", round_number=1, duration_ms=dur, summary=f"Executor A failed: {sanitize_error_message(str(exc))}")
                return None, None, dur, exc

        async def _run_initial_executor_b() -> tuple[ExecutorOutput | None, LLMResponse | None, float, Exception | None]:
            res_tok = await _reserve_budget(self._executor_b, clean_query, plan.core_question)
            if res_tok is None:
                self._llm_call_count = max(self._llm_call_count, self._max_llm_calls + 1)
                await _emit("executor_completed", "failed", agent="executor_b", round_number=1, duration_ms=0.0, summary="Executor B skipped: budget exceeded")
                return None, None, 0.0, RuntimeError("LLM call or token budget exceeded")
            t_start = time.monotonic()
            resp: LLMResponse | None = None
            try:
                out, resp = await self._executor_b.execute(clean_query, plan)
                await budget.reconcile(res_tok, resp)
                dur = (time.monotonic() - t_start) * 1000
                await _emit("executor_completed", "completed", agent="executor_b", round_number=1, duration_ms=dur, summary="Executor B candidate ready", output=out.answer)
                return out, resp, dur, None
            except Exception as exc:
                await budget.reconcile(res_tok, resp)
                dur = (time.monotonic() - t_start) * 1000
                await _emit("executor_completed", "failed", agent="executor_b", round_number=1, duration_ms=dur, summary=f"Executor B failed: {sanitize_error_message(str(exc))}")
                return None, None, dur, exc

        async def _run_pre_retrieval() -> tuple[
            RetrievalStatus,
            list[EvidenceItem],
            dict[str, list[EvidenceItem]],
            dict[str, RetrievalStatus],
            float,
        ]:
            t_pre = time.monotonic()
            pre_claims = [c.strip() for c in (plan.evidence_needed or [])[:3] if c and c.strip()]
            if not pre_claims or self._llm_call_count >= self._max_llm_calls:
                return RetrievalStatus.EMPTY, [], {}, {}, 0.0
            try:
                st, items, c_map, s_map = await retrieve_for_claims(
                    claims=pre_claims,
                    retrieval_service=self._retrieval_service,
                    max_results_per_claim=min(2, self._settings.search_max_results),
                    max_total_sources=MAX_EVIDENCE_ITEMS,
                    concurrency_limit=3,
                )
                return st, items, c_map, s_map, (time.monotonic() - t_pre) * 1000
            except Exception as exc:
                self._logger.debug("Pre-retrieval on plan.evidence_needed failed: %s", sanitize_error_message(str(exc)))
                return RetrievalStatus.ERROR, [], {}, {}, (time.monotonic() - t_pre) * 1000

        res_a, res_b, pre_res = await asyncio.gather(
            _run_initial_executor_a(),
            _run_initial_executor_b(),
            _run_pre_retrieval(),
            return_exceptions=True,
        )

        # Unpack Executor A result
        if isinstance(res_a, Exception):
            sanitized = sanitize_error_message(str(res_a))
            self._logger.error("Executor A failed on round 1: %s", sanitized, exc_info=True)
            tel_a = _record_step("executor_a", 1, None, 0.0, getattr(self._executor_a, "client", None))
            trace.append(
                AgentTraceEntry(
                    agent=AgentRole.EXECUTOR_A,
                    round_number=1,
                    output=f"Initial generation failed: {sanitized}",
                    duration_ms=0.0,
                    **tel_a,
                )
            )
        else:
            cand_a, resp_a, t_exec_a_ms, err_a = res_a
            tel_a = _record_step("executor_a", 1, resp_a, t_exec_a_ms, getattr(self._executor_a, "client", None))
            if err_a is not None:
                sanitized = sanitize_error_message(str(err_a))
                self._logger.error("Executor A failed on round 1: %s", sanitized, exc_info=True)
                trace.append(
                    AgentTraceEntry(
                        agent=AgentRole.EXECUTOR_A,
                        round_number=1,
                        output=f"Initial generation failed: {sanitized}",
                        duration_ms=round(t_exec_a_ms, 1),
                        **tel_a,
                    )
                )
            elif cand_a is not None:
                trace.append(
                    AgentTraceEntry(
                        agent=AgentRole.EXECUTOR_A,
                        round_number=1,
                        output=cand_a.answer,
                        duration_ms=round(t_exec_a_ms, 1),
                        **tel_a,
                    )
                )

        # Unpack Executor B result
        if isinstance(res_b, Exception):
            sanitized = sanitize_error_message(str(res_b))
            self._logger.error("Executor B failed on round 1: %s", sanitized, exc_info=True)
            tel_b = _record_step("executor_b", 1, None, 0.0, getattr(self._executor_b, "client", None))
            trace.append(
                AgentTraceEntry(
                    agent=AgentRole.EXECUTOR_B,
                    round_number=1,
                    output=f"Initial generation failed: {sanitized}",
                    duration_ms=0.0,
                    **tel_b,
                )
            )
        else:
            cand_b, resp_b, t_exec_b_ms, err_b = res_b
            tel_b = _record_step("executor_b", 1, resp_b, t_exec_b_ms, getattr(self._executor_b, "client", None))
            if err_b is not None:
                sanitized = sanitize_error_message(str(err_b))
                self._logger.error("Executor B failed on round 1: %s", sanitized, exc_info=True)
                trace.append(
                    AgentTraceEntry(
                        agent=AgentRole.EXECUTOR_B,
                        round_number=1,
                        output=f"Initial generation failed: {sanitized}",
                        duration_ms=round(t_exec_b_ms, 1),
                        **tel_b,
                    )
                )
            elif cand_b is not None:
                trace.append(
                    AgentTraceEntry(
                        agent=AgentRole.EXECUTOR_B,
                        round_number=1,
                        output=cand_b.answer,
                        duration_ms=round(t_exec_b_ms, 1),
                        **tel_b,
                    )
                )

        if cand_a is None and cand_b is None:
            if self._llm_call_count > self._max_llm_calls:
                err_resp = self._build_budget_error_response(clean_query, trace, subtasks=plan.subtasks)
                await _emit("query_error", "error", summary=err_resp.error_message, data={"error_message": err_resp.error_message, "response": err_resp.model_dump(mode="json")})
                return err_resp
            err_elapsed_ms = (time.monotonic() - start_time) * 1000
            err_resp = QueryResponse(
                query=clean_query,
                status=DebateStatus.ERROR,
                rounds_completed=0,
                final_answer=None,
                subtasks=plan.subtasks,
                debate_rounds=[],
                trace=trace,
                sources=[],
                error_message="Both Executor A and Executor B failed to generate initial candidates.",
                total_duration_ms=round(err_elapsed_ms, 1),
                telemetry=self._build_query_telemetry(telemetry_steps, err_elapsed_ms, self._llm_call_count),
            )
            await _emit("query_error", "error", summary=err_resp.error_message, data={"error_message": err_resp.error_message, "response": err_resp.model_dump(mode="json")})
            return err_resp

        # If one executor failed, instantiate a fallback based on the working executor
        if cand_a is None and cand_b is not None:
            cand_a = ExecutorOutput(
                executor_id="executor_a",
                approach_summary="[FAILED - Single Candidate Mode: Executor A initial generation failed]",
                answer=f"[Notice: Executor A generation failed; no independent candidate produced. Single candidate provided by Executor B.]\n\n{cand_b.answer}",
                key_assumptions=cand_b.key_assumptions,
                claims_to_verify=cand_b.claims_to_verify,
            )
        elif cand_b is None and cand_a is not None:
            cand_b = ExecutorOutput(
                executor_id="executor_b",
                approach_summary="[FAILED - Single Candidate Mode: Executor B initial generation failed]",
                answer=f"[Notice: Executor B generation failed; no independent candidate produced. Single candidate provided by Executor A.]\n\n{cand_a.answer}",
                key_assumptions=cand_a.key_assumptions,
                claims_to_verify=cand_a.claims_to_verify,
            )

        assert cand_a is not None and cand_b is not None

        # ──────────────────────────────────────────────────────────────────────────
        # Step 3: Evidence Retrieval and Claim Verification
        # ──────────────────────────────────────────────────────────────────────────
        claims_to_verify = self._collect_claims(plan, cand_a, cand_b)
        evidence_items: list[EvidenceItem] = []
        retrieval_status = RetrievalStatus.SUCCESS
        claim_evidence_map: dict[str, list[EvidenceItem]] = {}
        claim_status_map: dict[str, RetrievalStatus] = {}
        verifications: list[ClaimVerificationResult] = []
        verification_report: ClaimVerificationReport | None = None
        retrieval_duration_ms: float | None = None
        verify_duration_ms: float | None = None

        pre_items: list[EvidenceItem] = []
        pre_claim_map: dict[str, list[EvidenceItem]] = {}
        pre_status_map: dict[str, RetrievalStatus] = {}
        pre_retrieval_ms = 0.0
        if not isinstance(pre_res, Exception):
            _, pre_items, pre_claim_map, pre_status_map, pre_retrieval_ms = pre_res
            for item in pre_items:
                if len(surfaced_sources) < MAX_EVIDENCE_ITEMS and item.url not in surfaced_sources:
                    surfaced_sources[item.url] = item

        if claims_to_verify:
            await _emit("retrieval_started", "running", agent="retrieval", summary=f"Retrieving evidence for {len(claims_to_verify)} factual claims")
            t_retrieval_start = time.monotonic()
            remaining_claims = [c for c in claims_to_verify if c not in pre_claim_map]
            try:
                if remaining_claims:
                    retrieval_status, new_items, claim_evidence_map, claim_status_map = await retrieve_for_claims(
                        claims=remaining_claims,
                        retrieval_service=self._retrieval_service,
                        max_results_per_claim=min(2, self._settings.search_max_results),
                        max_total_sources=MAX_EVIDENCE_ITEMS,
                        concurrency_limit=5,
                    )
                    for item in new_items:
                        if len(surfaced_sources) < MAX_EVIDENCE_ITEMS and item.url not in surfaced_sources:
                            surfaced_sources[item.url] = item
                else:
                    claim_evidence_map = {}
                    claim_status_map = {}

                # Merge pre-retrieved claims safely if any overlapped
                for c in claims_to_verify:
                    if c in pre_claim_map and c not in claim_evidence_map:
                        claim_evidence_map[c] = pre_claim_map[c]
                        claim_status_map[c] = pre_status_map.get(c, RetrievalStatus.SUCCESS)

                evidence_items = list(surfaced_sources.values())[:MAX_EVIDENCE_ITEMS]
                if not remaining_claims and pre_status_map:
                    retrieval_status = (
                        RetrievalStatus.SUCCESS
                        if any(s == RetrievalStatus.SUCCESS for s in claim_status_map.values())
                        else RetrievalStatus.EMPTY
                    )
                retrieval_duration_ms = round(max(pre_retrieval_ms, (time.monotonic() - t_retrieval_start) * 1000), 1)
                await _emit(
                    "retrieval_completed",
                    "completed",
                    agent="retrieval",
                    duration_ms=retrieval_duration_ms,
                    summary=f"Retrieved {len(evidence_items)} sources ({retrieval_status.value})",
                    data={
                        "retrieval_status": retrieval_status.value,
                        "sources": [s.model_dump(mode="json") for s in evidence_items],
                    },
                )
            except Exception as exc:
                retrieval_duration_ms = round((time.monotonic() - t_retrieval_start) * 1000, 1)
                sanitized = sanitize_error_message(str(exc))
                self._logger.warning("Targeted retrieval call failed: %s", sanitized)
                retrieval_status = RetrievalStatus.ERROR
                claim_evidence_map = {}
                claim_status_map = {}
                await _emit(
                    "retrieval_completed",
                    "failed",
                    agent="retrieval",
                    duration_ms=retrieval_duration_ms,
                    summary=f"Retrieval failed: {sanitized}",
                    data={"retrieval_status": retrieval_status.value, "sources": []},
                )

            # Verify claims with ClaimVerificationService
            ver_res = await _reserve_budget(self._claim_verifier, *claims_to_verify)
            if ver_res is not None:
                await _emit("verification_started", "running", agent="claim_verifier", summary=f"Auditing {len(claims_to_verify)} claims against retrieved evidence")
                t_verify_start = time.monotonic()
                try:
                    verification_report = await self._claim_verifier.verify_claims(
                        claims=claims_to_verify,
                        evidence=evidence_items,
                        retrieval_status=retrieval_status,
                        claim_evidence_map=claim_evidence_map,
                        claim_status_map=claim_status_map,
                    )
                    verifier_llm_resp = getattr(self._claim_verifier, "last_llm_response", None)
                    await budget.reconcile(ver_res, verifier_llm_resp)
                    verify_duration_ms = round((time.monotonic() - t_verify_start) * 1000, 1)
                    verification_report.duration_ms = verify_duration_ms
                    verification_report.retrieval_duration_ms = retrieval_duration_ms
                    verifications = verification_report.results
                    if verifier_llm_resp is not None:
                        _record_step(
                            "claim_verifier",
                            0,
                            verifier_llm_resp,
                            verify_duration_ms,
                            getattr(self._claim_verifier, "_client", None),
                        )
                    await _emit(
                        "verification_completed",
                        "completed",
                        agent="claim_verifier",
                        duration_ms=verify_duration_ms,
                        summary=verification_report.summary,
                        data={"verification_report": verification_report.model_dump(mode="json")},
                    )
                except Exception as exc:
                    await budget.reconcile(ver_res, getattr(self._claim_verifier, "last_llm_response", None))
                    verify_duration_ms = round((time.monotonic() - t_verify_start) * 1000, 1)
                    sanitized = sanitize_error_message(str(exc))
                    self._logger.warning("Claim verification failed: %s", sanitized)
                    # Build a failed report so the frontend can display why verification failed
                    verification_report = ClaimVerificationReport(
                        report_status=VerificationReportStatus.FAILED,
                        results=[
                            ClaimVerificationResult(
                                claim_id=f"CLAIM-{i}",
                                claim_text=c,
                                status=ClaimStatus.NOT_CHECKED,
                                explanation="Verification service encountered an internal error.",
                                evidence=[],
                                limitations=f"Verification failed: {sanitized}",
                            )
                            for i, c in enumerate(claims_to_verify, 1)
                        ],
                        summary=f"Claim verification failed: {sanitized}",
                        evidence_count=len(evidence_items),
                        claims_checked=0,
                        claims_not_checked=len(claims_to_verify),
                        duration_ms=verify_duration_ms,
                        retrieval_duration_ms=retrieval_duration_ms,
                    )
                    await _emit(
                        "verification_completed",
                        "failed",
                        agent="claim_verifier",
                        duration_ms=verify_duration_ms,
                        summary=verification_report.summary,
                        data={"verification_report": verification_report.model_dump(mode="json")},
                    )
        else:
            self._logger.debug("No factual claims collected for retrieval.")
            # Still produce a NO_CLAIMS report so the frontend always has a report object
            verification_report = ClaimVerificationReport(
                report_status=VerificationReportStatus.NO_CLAIMS,
                results=[],
                summary="No factual claims were collected from the executor candidates for verification.",
                evidence_count=0,
                claims_checked=0,
                claims_not_checked=0,
                duration_ms=0.0,
                retrieval_duration_ms=0.0,
            )

        # ──────────────────────────────────────────────────────────────────────────
        # Step 4: Bounded Debate Loop (Rounds 1 .. effective_max_rounds)
        # ──────────────────────────────────────────────────────────────────────────
        current_round = 1
        converged = False
        critic_output: Any = None

        while current_round <= effective_max_rounds:
            round_start_time = time.monotonic()
            # 1. Critique
            crit_res = await _reserve_budget(self._critic, clean_query, cand_a.answer, cand_b.answer)
            if crit_res is None:
                break

            await _emit("critic_started", "running", agent="critic", round_number=current_round, summary=f"Auditing Round {current_round} candidates")
            t_crit_start = time.monotonic()
            critic_resp: LLMResponse | None = None
            try:
                critic_output, critic_resp = await self._critic.critique(
                    query=clean_query,
                    plan=plan,
                    executor_a=cand_a,
                    executor_b=cand_b,
                    verifications=verifications,
                )
                await budget.reconcile(crit_res, critic_resp)
                t_crit_ms = (time.monotonic() - t_crit_start) * 1000
                crit_tel = _record_step("critic", current_round, critic_resp, t_crit_ms, getattr(self._critic, "client", None))
                await _emit(
                    "critic_completed",
                    "completed",
                    agent="critic",
                    round_number=current_round,
                    duration_ms=t_crit_ms,
                    summary=f"Identified {len(critic_output.issues)} issues",
                    output=critic_output.overall_critique,
                )
            except Exception as exc:
                await budget.reconcile(crit_res, critic_resp)
                t_crit_ms = (time.monotonic() - t_crit_start) * 1000
                crit_tel = _record_step("critic", current_round, None, t_crit_ms, getattr(self._critic, "client", None))
                sanitized = sanitize_error_message(str(exc))
                self._logger.warning("Critic failed in round %d: %s", current_round, sanitized)
                await _emit("critic_completed", "failed", agent="critic", round_number=current_round, duration_ms=t_crit_ms, summary=f"Critic failed: {sanitized}")
                trace.append(
                    AgentTraceEntry(
                        agent=AgentRole.CRITIC,
                        round_number=current_round,
                        output=f"Critique generation failed: {sanitized}",
                        evidence=[],
                        unresolved_issues=[],
                        duration_ms=round(t_crit_ms, 1),
                        **crit_tel,
                    )
                )
                break

            # Record Critic trace
            unresolved = [i.explanation for i in critic_output.issues]
            trace.append(
                AgentTraceEntry(
                    agent=AgentRole.CRITIC,
                    round_number=current_round,
                    output=critic_output.overall_critique,
                    evidence=list(surfaced_sources.values()),
                    unresolved_issues=unresolved,
                    duration_ms=round(t_crit_ms, 1),
                    **crit_tel,
                )
            )

            # 2. Convergence Evaluation
            sim_score = compute_answer_similarity(cand_a.answer, cand_b.answer)
            has_issues = self._has_material_issues(critic_output, verifications)

            # Convergence rule (Priority 2):
            # A debate round can only converge early when NO material unresolved issues remain.
            # Semantic similarity alone is NEVER treated as proof of factual correctness.
            # When material issues (factual errors, unsupported claims, contradictions) are resolved,
            # another round is skipped immediately.
            if not has_issues:
                converged = True

            addressed_round_issues = list(set(
                getattr(cand_a, "addressed_issues", []) + getattr(cand_b, "addressed_issues", [])
            ))
            a_notes = getattr(cand_a, "revision_notes", None) or cand_a.approach_summary
            b_notes = getattr(cand_b, "revision_notes", None) or cand_b.approach_summary

            debate_rounds.append(
                DebateRound(
                    round_number=current_round,
                    executor_a_answer=cand_a.answer,
                    executor_b_answer=cand_b.answer,
                    critique=critic_output.overall_critique,
                    similarity_score=sim_score,
                    converged=converged,
                    issues=critic_output.issues if critic_output else [],
                    addressed_issues=addressed_round_issues,
                    executor_a_notes=a_notes,
                    executor_b_notes=b_notes,
                    duration_ms=round((time.monotonic() - round_start_time) * 1000, 1),
                )
            )
            await _emit(
                "round_completed",
                "completed",
                round_number=current_round,
                duration_ms=(time.monotonic() - round_start_time) * 1000,
                summary=f"Round {current_round} {'converged' if converged else 'completed'}",
                data={"debate_round": debate_rounds[-1].model_dump(mode="json"), "converged": converged},
            )

            # 3. Check Stopping Conditions
            if converged:
                self._logger.info(
                    "Debate reached early convergence in round %d (similarity=%.3f, has_issues=%s)",
                    current_round,
                    sim_score,
                    has_issues,
                )
                break

            if current_round >= effective_max_rounds:
                self._logger.info("Debate reached maximum rounds budget (%d)", effective_max_rounds)
                break

            # 4. Revisions for Next Round - Concurrent Execution
            next_round = current_round + 1
            prev_a_answer = cand_a.answer
            prev_b_answer = cand_b.answer

            critique_a = self._format_critique_for_executor("executor_a", critic_output, verifications)
            critique_b = self._format_critique_for_executor("executor_b", critic_output, verifications)
            evidence_list = list(surfaced_sources.values())

            await _emit("revision_started", "running", round_number=next_round, summary=f"Revising candidates for Round {next_round}")

            async def _run_rev_a() -> tuple[ExecutorOutput | None, LLMResponse | None, float, Exception | None]:
                res_tok = await _reserve_budget(self._executor_a, clean_query, cand_a.answer, critique_a)
                if res_tok is None:
                    await _emit("revision_completed", "failed", agent="executor_a", round_number=next_round, duration_ms=0.0, summary="Executor A revision skipped: budget exceeded")
                    return None, None, 0.0, RuntimeError("LLM call or token budget exceeded")
                t_start = time.monotonic()
                resp: LLMResponse | None = None
                try:
                    revised, resp = await self._executor_a.revise(
                        query=clean_query,
                        plan=plan,
                        prior_output=cand_a,
                        critique_findings=critique_a,
                        evidence=evidence_list,
                    )
                    await budget.reconcile(res_tok, resp)
                    dur = (time.monotonic() - t_start) * 1000
                    await _emit("revision_completed", "completed", agent="executor_a", round_number=next_round, duration_ms=dur, summary="Executor A revision ready", output=revised.answer)
                    return revised, resp, dur, None
                except Exception as exc:
                    await budget.reconcile(res_tok, resp)
                    dur = (time.monotonic() - t_start) * 1000
                    await _emit("revision_completed", "failed", agent="executor_a", round_number=next_round, duration_ms=dur, summary=f"Executor A revision failed: {sanitize_error_message(str(exc))}")
                    return None, None, dur, exc

            async def _run_rev_b() -> tuple[ExecutorOutput | None, LLMResponse | None, float, Exception | None]:
                res_tok = await _reserve_budget(self._executor_b, clean_query, cand_b.answer, critique_b)
                if res_tok is None:
                    await _emit("revision_completed", "failed", agent="executor_b", round_number=next_round, duration_ms=0.0, summary="Executor B revision skipped: budget exceeded")
                    return None, None, 0.0, RuntimeError("LLM call or token budget exceeded")
                t_start = time.monotonic()
                resp: LLMResponse | None = None
                try:
                    revised, resp = await self._executor_b.revise(
                        query=clean_query,
                        plan=plan,
                        prior_output=cand_b,
                        critique_findings=critique_b,
                        evidence=evidence_list,
                    )
                    await budget.reconcile(res_tok, resp)
                    dur = (time.monotonic() - t_start) * 1000
                    await _emit("revision_completed", "completed", agent="executor_b", round_number=next_round, duration_ms=dur, summary="Executor B revision ready", output=revised.answer)
                    return revised, resp, dur, None
                except Exception as exc:
                    await budget.reconcile(res_tok, resp)
                    dur = (time.monotonic() - t_start) * 1000
                    await _emit("revision_completed", "failed", agent="executor_b", round_number=next_round, duration_ms=dur, summary=f"Executor B revision failed: {sanitize_error_message(str(exc))}")
                    return None, None, dur, exc

            rev_res_a, rev_res_b = await asyncio.gather(
                _run_rev_a(),
                _run_rev_b(),
                return_exceptions=True,
            )

            # Unpack Executor A revision
            if isinstance(rev_res_a, Exception):
                sanitized = sanitize_error_message(str(rev_res_a))
                self._logger.warning("Executor A revision failed in round %d: %s", next_round, sanitized)
                tel_rev_a = _record_step("executor_a", next_round, None, 0.0, getattr(self._executor_a, "client", None))
                trace.append(
                    AgentTraceEntry(
                        agent=AgentRole.EXECUTOR_A,
                        round_number=next_round,
                        output=f"[Revision failed: {sanitized}. Preserving prior candidate.]",
                        duration_ms=0.0,
                        **tel_rev_a,
                    )
                )
            else:
                rev_a, resp_rev_a, t_rev_a_ms, err_a = rev_res_a
                tel_rev_a = _record_step("executor_a", next_round, resp_rev_a, t_rev_a_ms, getattr(self._executor_a, "client", None))
                if err_a is not None:
                    sanitized = sanitize_error_message(str(err_a))
                    self._logger.warning("Executor A revision failed in round %d: %s", next_round, sanitized)
                    trace.append(
                        AgentTraceEntry(
                            agent=AgentRole.EXECUTOR_A,
                            round_number=next_round,
                            output=f"[Revision failed: {sanitized}. Preserving prior candidate.]",
                            duration_ms=round(t_rev_a_ms, 1),
                            **tel_rev_a,
                        )
                    )
                elif rev_a is not None:
                    cand_a = rev_a
                    trace.append(
                        AgentTraceEntry(
                            agent=AgentRole.EXECUTOR_A,
                            round_number=next_round,
                            output=cand_a.answer,
                            duration_ms=round(t_rev_a_ms, 1),
                            **tel_rev_a,
                        )
                    )

            # Unpack Executor B revision
            if isinstance(rev_res_b, Exception):
                sanitized = sanitize_error_message(str(rev_res_b))
                self._logger.warning("Executor B revision failed in round %d: %s", next_round, sanitized)
                tel_rev_b = _record_step("executor_b", next_round, None, 0.0, getattr(self._executor_b, "client", None))
                trace.append(
                    AgentTraceEntry(
                        agent=AgentRole.EXECUTOR_B,
                        round_number=next_round,
                        output=f"[Revision failed: {sanitized}. Preserving prior candidate.]",
                        duration_ms=0.0,
                        **tel_rev_b,
                    )
                )
            else:
                rev_b, resp_rev_b, t_rev_b_ms, err_b = rev_res_b
                tel_rev_b = _record_step("executor_b", next_round, resp_rev_b, t_rev_b_ms, getattr(self._executor_b, "client", None))
                if err_b is not None:
                    sanitized = sanitize_error_message(str(err_b))
                    self._logger.warning("Executor B revision failed in round %d: %s", next_round, sanitized)
                    trace.append(
                        AgentTraceEntry(
                            agent=AgentRole.EXECUTOR_B,
                            round_number=next_round,
                            output=f"[Revision failed: {sanitized}. Preserving prior candidate.]",
                            duration_ms=round(t_rev_b_ms, 1),
                            **tel_rev_b,
                        )
                    )
                elif rev_b is not None:
                    cand_b = rev_b
                    trace.append(
                        AgentTraceEntry(
                            agent=AgentRole.EXECUTOR_B,
                            round_number=next_round,
                            output=cand_b.answer,
                            duration_ms=round(t_rev_b_ms, 1),
                            **tel_rev_b,
                        )
                    )

            # Update round duration to include both critique and revisions
            if debate_rounds:
                debate_rounds[-1].duration_ms = round((time.monotonic() - round_start_time) * 1000, 1)

            # Avoid repeated identical revisions
            if cand_a.answer == prev_a_answer and cand_b.answer == prev_b_answer:
                self._logger.info("Executor answers unchanged after revision; stopping debate loop.")
                current_round = next_round
                break

            current_round = next_round

        rounds_completed = len(debate_rounds)

        # ──────────────────────────────────────────────────────────────────────────
        # Step 5: Judge Adjudication & Synthesis
        # ──────────────────────────────────────────────────────────────────────────
        final_answer: str | None = None
        status = DebateStatus.COMPLETED
        verdict_summary: str | None = None
        unresolved_uncertainties: list[str] = []
        pipeline_error: str | None = None

        if critic_output is None:
            # Fallback if critic never succeeded
            failure_reason = "Critic evaluation failed before completing any rounds; Judge adjudication was skipped"
            final_answer = self._format_unadjudicated_fallback(cand_a.answer, failure_reason, verification_report)
            status = DebateStatus.ERROR
            verdict_summary = "Critique step failed; adjudication was skipped and unadjudicated fallback candidate used without Judge review."
            unresolved_uncertainties = [
                "Unverified candidate: Critic did not complete critique; verification-grounded adjudication was not performed."
            ]
            if verification_report and verification_report.results:
                for r in verification_report.results:
                    if r.status in (ClaimStatus.INSUFFICIENT_EVIDENCE, ClaimStatus.NOT_CHECKED):
                        unresolved_uncertainties.append(
                            f"Inconclusive claim [{r.claim_id}]: '{r.claim_text}' - {r.explanation}"
                        )
                    elif r.status == ClaimStatus.CONTRADICTED:
                        unresolved_uncertainties.append(
                            f"Contradicted claim [{r.claim_id}]: '{r.claim_text}' - {r.explanation}"
                        )
            pipeline_error = "Critic agent failed during debate; returned unadjudicated fallback candidate without critique."
        else:
            judge_res = await _reserve_budget(
                self._judge,
                clean_query,
                cand_a.answer,
                cand_b.answer,
                critic_output.overall_critique,
            )
            if judge_res is not None:
                await _emit("judge_started", "running", agent="judge", round_number=rounds_completed, summary="Adjudicating final synthesis")
                t_judge_start = time.monotonic()
                judge_resp: LLMResponse | None = None
                try:
                    judge_output, judge_resp = await self._judge.judge(
                        query=clean_query,
                        plan=plan,
                        executor_a=cand_a,
                        executor_b=cand_b,
                        critic=critic_output,
                        evidence=list(surfaced_sources.values()),
                        verifications=verifications,
                    )
                    await budget.reconcile(judge_res, judge_resp)
                    t_judge_ms = (time.monotonic() - t_judge_start) * 1000
                    judge_tel = _record_step("judge", rounds_completed, judge_resp, t_judge_ms, getattr(self._judge, "client", None))

                    # Grounding check: enforce that cited URLs only refer to known surfaced sources
                    valid_urls = set(surfaced_sources.keys())
                    sanitized_citations = []
                    for cit in judge_output.evidence_citations:
                        urls = re.findall(r"https?://[^\s)\]]+", cit)
                        if any(u not in valid_urls for u in urls):
                            continue
                        sanitized_citations.append(cit)

                    # Grounding check: enforce that unsupported quantitative claims are disclosed in uncertainties
                    self._guard_unsupported_quantitative_claims(judge_output, verifications)

                    final_answer = judge_output.final_answer
                    verdict_summary = judge_output.verdict_summary or judge_output.adjudication_rationale
                    unresolved_uncertainties = judge_output.unresolved_uncertainties

                    # C7: Do not label answer fully evidence-grounded merely because a warning was appended
                    if any(v.status != ClaimStatus.SUPPORTED for v in (verifications or [])):
                        if verdict_summary and any(phrase in verdict_summary.lower() for phrase in ["fully evidence-grounded", "fully grounded", "fully verified"]):
                            verdict_summary = re.sub(
                                r"\bfully\s+(?:evidence-)?(?:grounded|verified)\b",
                                "partially grounded (with unverified/inconclusive claims)",
                                verdict_summary,
                                flags=re.IGNORECASE,
                            )

                    # Ensure Judge cannot describe an inconclusive or not-checked claim as verified
                    inconclusive_claims = [
                        v for v in (verifications or [])
                        if v.status in (ClaimStatus.INSUFFICIENT_EVIDENCE, ClaimStatus.NOT_CHECKED)
                    ]
                    if inconclusive_claims and verdict_summary:
                        verdict_summary = re.sub(
                            r"\b(?:all\s+claims|touchdown\s+time|metrics?|figures?|claims?)\s+(?:are\s+|were\s+|has\s+been\s+|have\s+been\s+)?(?:verified|corroborated|confirmed)(?:\s+by\s+[^.,;\n]+)?\b",
                            "claims were partially corroborated, with key details remaining inconclusive/unverified",
                            verdict_summary,
                            flags=re.IGNORECASE,
                        )
                        # Sanitize any remaining verification claims in verdict_summary
                        if "verified" in verdict_summary.lower():
                            verdict_summary = re.sub(
                                r"\b(?:is\s+|was\s+|were\s+|has\s+been\s+|have\s+been\s+)?verified(?:\s+by\s+[^.,;\n]+)?\b",
                                "unverified / inconclusive in retrieved evidence",
                                verdict_summary,
                                flags=re.IGNORECASE,
                            )

                    trace.append(
                        AgentTraceEntry(
                            agent=AgentRole.JUDGE,
                            round_number=rounds_completed,
                            output=judge_output.final_answer,
                            duration_ms=round(t_judge_ms, 1),
                            **judge_tel,
                        )
                    )
                    await _emit(
                        "judge_completed",
                        "completed",
                        agent="judge",
                        round_number=rounds_completed,
                        duration_ms=t_judge_ms,
                        summary="Judge adjudication completed",
                        output=judge_output.final_answer,
                    )
                except Exception as exc:
                    await budget.reconcile(judge_res, judge_resp)
                    t_judge_ms = (time.monotonic() - t_judge_start) * 1000
                    judge_tel = _record_step("judge", rounds_completed, None, t_judge_ms, getattr(self._judge, "client", None))
                    sanitized = sanitize_error_message(str(exc))
                    self._logger.error("Judge adjudication failed: %s", sanitized, exc_info=True)
                    await _emit(
                        "judge_completed",
                        "failed",
                        agent="judge",
                        round_number=rounds_completed,
                        duration_ms=t_judge_ms,
                        summary=f"Judge failed: {sanitized}",
                    )
                    trace.append(
                        AgentTraceEntry(
                            agent=AgentRole.JUDGE,
                            round_number=rounds_completed,
                            output=f"Judge failed: {sanitized}. Returning unadjudicated fallback candidate.",
                            duration_ms=round(t_judge_ms, 1),
                            **judge_tel,
                        )
                    )
                    failure_reason = f"Judge adjudication failed: {sanitized}"
                    final_answer = self._format_unadjudicated_fallback(cand_a.answer, failure_reason, verification_report)
                    status = DebateStatus.ERROR
                    verdict_summary = f"[UNADJUDICATED FALLBACK] Judge adjudication failed ({sanitized}); fallback candidate returned without Judge approval."
                    unresolved_uncertainties = [
                        "Adjudication fallback: Final answer synthesized directly from prior executor candidate without full Judge review."
                    ]
                    if verification_report and verification_report.results:
                        for r in verification_report.results:
                            if r.status in (ClaimStatus.INSUFFICIENT_EVIDENCE, ClaimStatus.NOT_CHECKED):
                                unresolved_uncertainties.append(
                                    f"Inconclusive claim [{r.claim_id}]: '{r.claim_text}' - {r.explanation}"
                                )
                            elif r.status == ClaimStatus.CONTRADICTED:
                                unresolved_uncertainties.append(
                                    f"Contradicted claim [{r.claim_id}]: '{r.claim_text}' - {r.explanation}"
                                )
                    pipeline_error = f"Judge adjudication failed: {sanitized}"
            else:
                failure_reason = "Adjudication skipped due to LLM call budget limits"
                final_answer = self._format_unadjudicated_fallback(cand_a.answer, failure_reason, verification_report)
                status = DebateStatus.ERROR
                verdict_summary = "[UNADJUDICATED FALLBACK] Adjudication skipped due to LLM call budget limits; unadjudicated fallback candidate returned."
                unresolved_uncertainties = ["Debate ended early due to LLM call budget."]
                pipeline_error = "Adjudication skipped due to LLM call budget."

        elapsed = time.monotonic() - start_time
        total_duration_ms = round(elapsed * 1000, 1)
        telemetry = self._build_query_telemetry(telemetry_steps, total_duration_ms, self._llm_call_count)
        self._logger.info(
            "Debate concluded | rounds=%d status=%s elapsed=%.2fs llm_calls=%d tokens=%s (%s) sources=%d",
            rounds_completed,
            status.value,
            elapsed,
            self._llm_call_count,
            telemetry.total_tokens if telemetry.total_tokens is not None else "unavailable",
            telemetry.usage_status,
            len(surfaced_sources),
        )

        if planner_warning and planner_warning not in unresolved_uncertainties:
            unresolved_uncertainties.insert(0, planner_warning)

        final_response = QueryResponse(
            query=clean_query,
            status=status,
            rounds_completed=rounds_completed,
            final_answer=final_answer,
            subtasks=plan.subtasks,
            debate_rounds=debate_rounds,
            trace=trace,
            sources=list(surfaced_sources.values()),
            verification_report=verification_report,
            verdict_summary=verdict_summary,
            unresolved_uncertainties=unresolved_uncertainties,
            error_message=pipeline_error,
            total_duration_ms=total_duration_ms,
            telemetry=telemetry,
        )
        await _emit(
            "telemetry_updated",
            "completed",
            duration_ms=total_duration_ms,
            summary=f"{telemetry.api_calls_made} API calls, {telemetry.total_tokens if telemetry.total_tokens is not None else 'unavailable'} tokens",
            data={"telemetry": telemetry.model_dump(mode="json")},
        )
        if status == DebateStatus.ERROR:
            await _emit(
                "query_error",
                "error",
                duration_ms=total_duration_ms,
                summary=pipeline_error or "Debate completed with errors",
                data={"error_message": pipeline_error, "response": final_response.model_dump(mode="json")},
            )
        else:
            await _emit(
                "query_completed",
                "completed",
                duration_ms=total_duration_ms,
                summary="Multi-agent debate completed",
                data={"response": final_response.model_dump(mode="json")},
            )
        return final_response

    def _build_budget_error_response(
        self,
        query: str,
        trace: list[AgentTraceEntry],
        subtasks: list[str] | None = None,
        reason: str | None = None,
        telemetry: QueryTelemetry | None = None,
    ) -> QueryResponse:
        """Construct response when LLM call or token budget is exceeded prematurely."""
        return QueryResponse(
            query=query,
            status=DebateStatus.ERROR,
            rounds_completed=0,
            final_answer=None,
            subtasks=subtasks or [],
            debate_rounds=[],
            trace=trace,
            sources=[],
            error_message=reason or f"Debate terminated: maximum LLM call budget of {self._max_llm_calls} exceeded.",
            telemetry=telemetry,
        )
