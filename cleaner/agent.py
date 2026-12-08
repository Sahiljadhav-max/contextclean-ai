from typing import Any, Protocol

import pandas as pd

from cleaner.config import (
    DEEPSEEK_MOCK_MODE,
    MAX_INVESTIGATION_ROUNDS,
    MAX_TOOL_CALLS,
    MAX_LLM_REQUESTS,
    MAX_API_RETRIES,
)

from cleaner.llm_client import (
    DeepSeekClient,
    LLMClientError,
)

from cleaner.schemas import (
    AgentResponse,
    AgentRunResult,
    CleaningDecision,
    CleaningOperation,
    CleaningPlan,
    ContextInterpretation,
    DataQualityIssue,
    DatasetProfile,
    DecisionType,
    Evidence,
    IssueType,
    SemanticType,
    ToolRequest,
)

from cleaner.tools import (
    ToolExecutor,
    ToolExecutionError,
)


MAX_CONTEXT_LENGTH = 2000


class AgentClient(Protocol):

    def generate(
        self,
        payload: dict[str, Any],
    ) -> AgentResponse:
        ...


def flag_issue(
    issue_id: str,
    reason: str,
) -> CleaningDecision:

    return CleaningDecision(
        issue_id=issue_id,
        decision=DecisionType.FLAG_FOR_REVIEW,
        reason=reason,
    )


def fallback_plan(
    issues: list[DataQualityIssue],
    reason: str,
) -> CleaningPlan:

    return CleaningPlan(
        context=ContextInterpretation(
            likely_domain="Unknown",
            dataset_purpose="Unknown",
            uncertainties=[reason],
        ),
        decisions=[
            flag_issue(issue.issue_id, reason)
            for issue in issues
        ],
    )


def prepare_profile(
    profile: DatasetProfile,
) -> dict[str, Any]:

    # Remove raw samples and value distributions
    # from the initial external payload.

    result = profile.model_dump(mode="json")

    for column in result["columns"]:

        column.pop("sample_values", None)
        column.pop("top_values", None)

        if column["semantic_type"] == "identifier":

            column["numeric_statistics"] = None

    return result


def prepare_issues(
    issues: list[DataQualityIssue],
) -> list[dict[str, Any]]:

    result = []

    for issue in issues:

        item = issue.model_dump(mode="json")

        # Category values are investigated separately.
        item["details"].pop("variant_groups", None)

        result.append(item)

    return result


def prepare_evidence(
    evidence: list[Evidence],
    profile: DatasetProfile,
) -> list[dict[str, Any]]:

    protected_columns = {
        column.name
        for column in profile.columns
        if (
            column.semantic_type
            == SemanticType.IDENTIFIER
            or any(
                token in column.name.lower()
                for token in (
                    "email",
                    "password",
                    "secret",
                    "address",
                    "phone",
                    "name",
                    "token",
                    "ssn",
                    "aadhaar",
                    "passport",
                )
            )
        )
    }

    prepared = []

    for item in evidence:

        data = item.model_dump(mode="json")

        result = data["result"]

        arguments = data["arguments"]

        # Never transmit complete sampled records.

        result.pop("sample_records", None)

        result.pop(
            "exact_duplicate_samples",
            None,
        )

        for group in result.get("groups", []):

            group.pop("sample_records", None)

            group.pop("identifier", None)

        target_column = arguments.get("column")

        related_column = arguments.get(
            "related_column"
        )

        if target_column in protected_columns:

            result.pop("sample_values", None)
            result.pop("top_values", None)
            result.pop("value_counts", None)
            result.pop("numeric_statistics", None)
            result.pop("value", None)

            arguments.pop("value", None)

        if related_column in protected_columns:

            result.pop("groups", None)

        prepared.append(data)

    return prepared


def complete_plan(
    plan: CleaningPlan,
    issues: list[DataQualityIssue],
    evidence: list[Evidence],
) -> CleaningPlan:

    decisions = {
        decision.issue_id: decision
        for decision in plan.decisions
    }

    valid_evidence_ids = {
        item.evidence_id
        for item in evidence
    }

    completed = []

    for issue in issues:

        decision = decisions.get(issue.issue_id)

        if decision is None:

            completed.append(
                flag_issue(
                    issue.issue_id,
                    "The AI did not provide a decision.",
                )
            )

            continue

        unknown_evidence = (
            set(decision.evidence_ids)
            - valid_evidence_ids
        )

        if unknown_evidence:

            completed.append(
                flag_issue(
                    issue.issue_id,
                    "The decision references "
                    "unavailable evidence.",
                )
            )

            continue

        completed.append(decision)

    return CleaningPlan(
        context=plan.context,
        decisions=completed,
    )


class MockAgentClient:
    """Deterministic offline simulation."""

    def generate(
        self,
        payload: dict[str, Any],
    ) -> AgentResponse:

        issues = payload["issues"]

        evidence = payload["evidence"]

        profiles = {
            column["name"]: column
            for column in payload["profile"]["columns"]
        }

        investigated = {
            item["arguments"].get("column")
            for item in evidence
            if item["tool_name"] == "inspect_column"
        }

        requests = []

        if payload["investigation_allowed"]:

            for issue in issues:

                column = issue["column"]

                if (
                    issue["issue_type"]
                    == IssueType.WHITESPACE.value
                    and column is not None
                    and column not in investigated
                    and profiles[column]["semantic_type"]
                    != SemanticType.IDENTIFIER.value
                ):

                    requests.append(
                        ToolRequest(
                            tool_name="inspect_column",
                            arguments={
                                "column": column,
                            },
                        )
                    )

                    investigated.add(column)

            requests = requests[
                :payload["remaining_tool_calls"]
            ]

            if requests:

                return AgentResponse(
                    action="investigate",
                    tool_requests=requests,
                )

        decisions = []

        for issue in issues:

            column = issue["column"]

            matching_evidence = [
                item["evidence_id"]
                for item in evidence
                if (
                    item["tool_name"]
                    == "inspect_column"
                    and item["arguments"].get("column")
                    == column
                )
            ]

            if (
                issue["issue_type"]
                == IssueType.WHITESPACE.value
                and matching_evidence
                and profiles[column]["semantic_type"]
                != SemanticType.IDENTIFIER.value
            ):

                decisions.append(
                    CleaningDecision(
                        issue_id=issue["issue_id"],
                        decision=DecisionType.AUTO_FIX,
                        operation=(
                            CleaningOperation.TRIM_WHITESPACE
                        ),
                        parameters={
                            "column": column,
                        },
                        evidence_ids=matching_evidence,
                        reason=(
                            "Mock investigation identified "
                            "a whitespace correction candidate."
                        ),
                    )
                )

            else:

                decisions.append(
                    flag_issue(
                        issue["issue_id"],
                        "Mock mode preserves issues "
                        "without sufficient evidence.",
                    )
                )

        return AgentResponse(
            action="finalize",
            plan=CleaningPlan(
                context=ContextInterpretation(
                    likely_domain="Unknown",
                    dataset_purpose="Mock investigation",
                    observations=[
                        "Dataset profiling completed."
                    ],
                    uncertainties=[
                        "Mock mode does not perform "
                        "real AI context interpretation."
                    ],
                ),
                decisions=decisions,
            ),
        )


class CleaningAgent:

    def __init__(
        self,
        client: AgentClient | None = None,
        mock_mode: bool = DEEPSEEK_MOCK_MODE,
    ):

        self.mock_mode = mock_mode
        self.client = client

    def run(
        self,
        dataframe: pd.DataFrame,
        profile: DatasetProfile,
        issues: list[DataQualityIssue],
        user_context: str = "",
        allow_external_data: bool = False,
    ) -> AgentRunResult:

        executor = ToolExecutor(dataframe)

        warnings: list[str] = []

        rounds = 0
        requests = 0
        retries = 0

        mode = (
            "mock" if self.mock_mode else "live"
        )

        def finish(
            plan: CleaningPlan,
            status: str,
        ) -> AgentRunResult:

            return AgentRunResult(
                plan=complete_plan(
                    plan,
                    issues,
                    executor.evidence,
                ),
                evidence=executor.evidence,
                investigation_rounds=rounds,
                tool_calls=executor.call_count,
                llm_requests=requests,
                mode=mode,
                status=status,
                warnings=warnings,
            )

        def fail(reason: str) -> AgentRunResult:

            warnings.append(reason)

            return finish(
                fallback_plan(issues, reason),
                "fallback",
            )

        if not issues:

            return finish(
                CleaningPlan(
                    context=ContextInterpretation(
                        likely_domain="Unknown",
                        dataset_purpose="Unknown",
                        observations=[
                            "No supported potential "
                            "issues were detected."
                        ],
                    ),
                    decisions=[],
                ),
                "completed",
            )

        if (
            not self.mock_mode
            and not allow_external_data
        ):

            return fail(
                "External data transmission "
                "has not been authorized."
            )

        try:

            client = self.client

            if client is None:

                client = (
                    MockAgentClient()
                    if self.mock_mode
                    else DeepSeekClient()
                )

        except LLMClientError as exc:

            return fail(str(exc))

        tool_errors: list[str] = []

        while requests < MAX_LLM_REQUESTS:

            remaining_tools = (
                MAX_TOOL_CALLS
                - executor.call_count
            )

            investigation_allowed = (
                rounds < MAX_INVESTIGATION_ROUNDS
                and remaining_tools > 0
                and requests < MAX_LLM_REQUESTS - 1
            )

            payload = {
                "user_context": (
                    user_context[:MAX_CONTEXT_LENGTH]
                ),
                "profile": prepare_profile(profile),
                "issues": prepare_issues(issues),
                "evidence": prepare_evidence(
                    executor.evidence,
                    profile,
                ),
                "tool_errors": tool_errors[-5:],
                "investigation_allowed": (
                    investigation_allowed
                ),
                "remaining_investigation_rounds": (
                    MAX_INVESTIGATION_ROUNDS - rounds
                ),
                "remaining_tool_calls": (
                    remaining_tools
                ),
            }

            requests += 1

            try:

                response = client.generate(payload)

            except LLMClientError as exc:

                warnings.append(str(exc))

                if (
                    retries < MAX_API_RETRIES
                    and requests < MAX_LLM_REQUESTS
                ):

                    retries += 1

                    continue

                return fail(
                    "AI request failed. "
                    "Potential issues were preserved."
                )

            if response.action == "finalize":

                return finish(
                    response.plan,
                    "completed",
                )

            if not investigation_allowed:

                return fail(
                    "The AI requested additional tools "
                    "after its investigation budget expired."
                )

            rounds += 1

            for request in response.tool_requests:

                if (
                    executor.call_count
                    >= MAX_TOOL_CALLS
                ):

                    break

                try:

                    executor.execute(
                        request.tool_name,
                        request.arguments,
                    )

                except ToolExecutionError as exc:

                    # Avoid forwarding arbitrary exception
                    # contents or raw dataset values.

                    message = (
                        f"{request.tool_name}: "
                        "invalid or failed tool request."
                    )

                    tool_errors.append(message)

                    warnings.append(message)

        return fail(
            "Maximum AI request budget reached "
            "without a final cleaning plan."
        )