from unittest.mock import Mock

import pandas as pd
import pytest

from cleaner.agent import (
    CleaningAgent,
    MockAgentClient,
    prepare_profile,
    prepare_evidence,
)

from cleaner.loader import load_csv
from cleaner.profiler import profile_dataset
from cleaner.detector import detect_issues
from cleaner.tools import ToolExecutor
from cleaner.llm_client import LLMClientError

from cleaner.schemas import (
    AgentResponse,
    CleaningPlan,
    CleaningDecision,
    ContextInterpretation,
    DecisionType,
    ToolRequest,
)


@pytest.fixture
def dataset():

    content = (
        b"order_id,status,amount,refund_reason\n"
        b"001,Completed,100,\n"
        b"002,completed,120,\n"
        b"003,Refunded,-100,Damaged\n"
        b"004,Completed,110,\n"
        b"005,Completed,10000,\n"
        b"006, Completed ,105,\n"
        b"001,Completed,100,\n"
    )

    dataframe, _ = load_csv(
        content,
        "transactions.csv",
    )

    profile = profile_dataset(dataframe)

    issues = detect_issues(
        dataframe,
        profile,
    )

    return dataframe, profile, issues


def test_mock_agent_workflow(dataset):

    dataframe, profile, issues = dataset

    agent = CleaningAgent(mock_mode=True)

    result = agent.run(
        dataframe,
        profile,
        issues,
    )

    assert result.status == "completed"
    assert result.mode == "mock"
    assert result.investigation_rounds == 1
    assert result.tool_calls == 1
    assert result.llm_requests == 2
    assert len(result.evidence) == 1

    assert len(result.plan.decisions) == len(issues)

    assert any(
        decision.decision == DecisionType.AUTO_FIX
        for decision in result.plan.decisions
    )


def test_original_dataset_preserved(dataset):

    dataframe, profile, issues = dataset

    original = dataframe.copy(deep=True)

    CleaningAgent(mock_mode=True).run(
        dataframe,
        profile,
        issues,
    )

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )


def test_no_issues_requires_no_requests(dataset):

    dataframe, profile, _ = dataset

    client = Mock()

    result = CleaningAgent(
        client=client,
        mock_mode=True,
    ).run(
        dataframe,
        profile,
        [],
    )

    assert result.llm_requests == 0
    assert result.plan.decisions == []

    client.generate.assert_not_called()


def test_external_consent_required(dataset):

    dataframe, profile, issues = dataset

    client = Mock()

    result = CleaningAgent(
        client=client,
        mock_mode=False,
    ).run(
        dataframe,
        profile,
        issues,
        allow_external_data=False,
    )

    assert result.status == "fallback"
    assert result.llm_requests == 0

    client.generate.assert_not_called()


def test_api_failure_fallback(dataset):

    dataframe, profile, issues = dataset

    client = Mock()

    client.generate.side_effect = (
        LLMClientError("Simulated API failure")
    )

    result = CleaningAgent(
        client=client,
        mock_mode=False,
    ).run(
        dataframe,
        profile,
        issues,
        allow_external_data=True,
    )

    assert result.status == "fallback"
    assert result.llm_requests == 2

    assert all(
        decision.decision
        == DecisionType.FLAG_FOR_REVIEW
        for decision in result.plan.decisions
    )


def test_retry_recovers(dataset):

    dataframe, profile, issues = dataset

    mock_client = MockAgentClient()

    client = Mock()

    attempts = 0

    def generate(payload):

        nonlocal attempts

        attempts += 1

        if attempts == 1:

            raise LLMClientError(
                "Temporary failure"
            )

        return mock_client.generate(payload)

    client.generate.side_effect = generate

    result = CleaningAgent(
        client=client,
        mock_mode=True,
    ).run(
        dataframe,
        profile,
        issues,
    )

    assert result.status == "completed"
    assert result.llm_requests == 3


def test_investigation_limit(
    dataset,
    monkeypatch,
):

    dataframe, profile, issues = dataset

    monkeypatch.setattr(
        "cleaner.agent.MAX_INVESTIGATION_ROUNDS",
        1,
    )

    client = Mock()

    client.generate.return_value = AgentResponse(
        action="investigate",
        tool_requests=[
            ToolRequest(
                tool_name="inspect_column",
                arguments={
                    "column": "amount",
                },
            )
        ],
    )

    result = CleaningAgent(
        client=client,
        mock_mode=True,
    ).run(
        dataframe,
        profile,
        issues,
    )

    assert result.status == "fallback"
    assert result.investigation_rounds == 1
    assert result.tool_calls == 1


def test_request_limit(
    dataset,
    monkeypatch,
):

    dataframe, profile, issues = dataset

    monkeypatch.setattr(
        "cleaner.agent.MAX_LLM_REQUESTS",
        1,
    )

    client = Mock()

    client.generate.return_value = AgentResponse(
        action="investigate",
        tool_requests=[
            ToolRequest(
                tool_name="inspect_column",
                arguments={
                    "column": "amount",
                },
            )
        ],
    )

    result = CleaningAgent(
        client=client,
        mock_mode=True,
    ).run(
        dataframe,
        profile,
        issues,
    )

    assert result.llm_requests == 1
    assert result.tool_calls == 0
    assert result.status == "fallback"


def test_missing_decisions_are_flagged(dataset):

    dataframe, profile, issues = dataset

    client = Mock()

    client.generate.return_value = AgentResponse(
        action="finalize",
        plan=CleaningPlan(
            context=ContextInterpretation(
                likely_domain="Unknown",
                dataset_purpose="Test",
            ),
            decisions=[],
        ),
    )

    result = CleaningAgent(
        client=client,
        mock_mode=True,
    ).run(
        dataframe,
        profile,
        issues,
    )

    assert len(result.plan.decisions) == len(issues)

    assert all(
        decision.decision
        == DecisionType.FLAG_FOR_REVIEW
        for decision in result.plan.decisions
    )


def test_unknown_evidence_is_rejected(dataset):

    dataframe, profile, issues = dataset

    client = Mock()

    client.generate.return_value = AgentResponse(
        action="finalize",
        plan=CleaningPlan(
            context=ContextInterpretation(
                likely_domain="Unknown",
                dataset_purpose="Test",
            ),
            decisions=[
                CleaningDecision(
                    issue_id=issues[0].issue_id,
                    decision=DecisionType.PRESERVE,
                    evidence_ids=["EV_FAKE"],
                    reason="Unsupported evidence.",
                )
            ],
        ),
    )

    result = CleaningAgent(
        client=client,
        mock_mode=True,
    ).run(
        dataframe,
        profile,
        issues,
    )

    assert (
        result.plan.decisions[0].decision
        == DecisionType.FLAG_FOR_REVIEW
    )


def test_unknown_issue_is_ignored(dataset):

    dataframe, profile, issues = dataset

    client = Mock()

    client.generate.return_value = AgentResponse(
        action="finalize",
        plan=CleaningPlan(
            context=ContextInterpretation(
                likely_domain="Unknown",
                dataset_purpose="Test",
            ),
            decisions=[
                CleaningDecision(
                    issue_id="UNKNOWN_ISSUE",
                    decision=DecisionType.PRESERVE,
                    reason="Invalid issue.",
                )
            ],
        ),
    )

    result = CleaningAgent(
        client=client,
        mock_mode=True,
    ).run(
        dataframe,
        profile,
        issues,
    )

    assert all(
        decision.issue_id != "UNKNOWN_ISSUE"
        for decision in result.plan.decisions
    )


def test_initial_profile_filters_samples(dataset):

    _, profile, _ = dataset

    payload = prepare_profile(profile)

    for column in payload["columns"]:

        assert "sample_values" not in column
        assert "top_values" not in column


def test_evidence_filters_identifier_values(dataset):

    dataframe, profile, _ = dataset

    executor = ToolExecutor(dataframe)

    executor.execute(
        "get_value_counts",
        {"column": "order_id"},
    )

    executor.execute(
        "inspect_duplicate_groups",
        {"identifier_column": "order_id"},
    )

    prepared = prepare_evidence(
        executor.evidence,
        profile,
    )

    assert (
        "value_counts"
        not in prepared[0]["result"]
    )

    duplicate_result = prepared[1]["result"]

    assert (
        "exact_duplicate_samples"
        not in duplicate_result
    )

    for group in duplicate_result["groups"]:

        assert "identifier" not in group
        assert "sample_records" not in group


def test_failed_tool_request_is_handled(dataset):

    dataframe, profile, issues = dataset

    client = Mock()

    client.generate.side_effect = [
        AgentResponse(
            action="investigate",
            tool_requests=[
                ToolRequest(
                    tool_name="inspect_column",
                    arguments={
                        "column": "nonexistent",
                    },
                )
            ],
        ),
        AgentResponse(
            action="finalize",
            plan=CleaningPlan(
                context=ContextInterpretation(
                    likely_domain="Unknown",
                    dataset_purpose="Test",
                ),
                decisions=[],
            ),
        ),
    ]

    result = CleaningAgent(
        client=client,
        mock_mode=True,
    ).run(
        dataframe,
        profile,
        issues,
    )

    assert result.status == "completed"
    assert result.tool_calls == 1
    assert result.evidence == []
    assert len(result.warnings) >= 1