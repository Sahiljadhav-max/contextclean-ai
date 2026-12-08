import json

from unittest.mock import Mock

import pandas as pd
import pytest

from cleaner.agent import CleaningAgent

from cleaner.comparison import (
    compare_issues,
    compare_quality,
    percentage,
)

from cleaner.loader import DatasetLoadError

from cleaner.pipeline import (
    CleaningPipeline,
    build_agent_context,
)

from cleaner.schemas import (
    AgentResponse,
    BusinessRules,
    CleaningDecision,
    CleaningOperation,
    CleaningPlan,
    ContextInterpretation,
    DataQualityIssue,
    DecisionType,
    IssueType,
    ToolRequest,
)


@pytest.fixture
def csv_content():

    return (
        b"order_id,status,amount,refund_reason\n"
        b"001,Completed,100,\n"
        b"002,completed,120,\n"
        b"003,Refunded,-100,Damaged\n"
        b"004,Completed,110,\n"
        b"005,Completed,10000,\n"
        b"006, Completed ,105,\n"
        b"001,Completed,100,\n"
    )


@pytest.fixture
def mock_pipeline():

    return CleaningPipeline(
        agent=CleaningAgent(
            mock_mode=True
        )
    )


def test_complete_mock_pipeline(
    csv_content,
    mock_pipeline,
):

    result = mock_pipeline.run(
        csv_content,

        "transactions.csv",
    )

    assert result.agent_result.mode == "mock"

    assert result.agent_result.status == "completed"

    assert result.metadata.row_count == 7

    assert result.validation.approved_count == 1

    assert (
        result.execution.summary.modified_cells
        == 1
    )

    assert (
        result.cleaned_dataframe.at[5, "status"]
        == "Completed"
    )


def test_original_dataframe_preserved(
    csv_content,
    mock_pipeline,
):

    result = mock_pipeline.run(
        csv_content,

        "transactions.csv",
    )

    assert (
        result.original_dataframe.at[5, "status"]
        == " Completed "
    )

    assert (
        result.cleaned_dataframe.at[5, "status"]
        == "Completed"
    )

    assert (
        result.original_dataframe
        is not result.cleaned_dataframe
    )


def test_legitimate_values_preserved(
    csv_content,
    mock_pipeline,
):

    result = mock_pipeline.run(
        csv_content,

        "transactions.csv",
    )

    assert (
        result.cleaned_dataframe.at[2, "amount"]
        == "-100"
    )

    assert (
        result.cleaned_dataframe.at[4, "amount"]
        == "10000"
    )

    assert (
        result.cleaned_dataframe.at[0, "order_id"]
        == "001"
    )

    assert (
        result.cleaned_dataframe.at[0, "refund_reason"]
        == ""
    )


def test_before_after_comparison(
    csv_content,
    mock_pipeline,
):

    result = mock_pipeline.run(
        csv_content,

        "transactions.csv",
    )

    comparison = result.comparison

    assert comparison.before.row_count == 7

    assert comparison.after.row_count == 7

    assert comparison.before.missing_values == 6

    assert comparison.after.missing_values == 6

    assert comparison.before.duplicate_rows == 1

    assert comparison.after.duplicate_rows == 1

    assert (
        comparison.potential_issue_difference
        == -1
    )


def test_whitespace_issue_resolved(
    csv_content,
    mock_pipeline,
):

    result = mock_pipeline.run(
        csv_content,

        "transactions.csv",
    )

    whitespace = next(
        issue
        for issue
        in result.comparison.issue_comparisons
        if issue.issue_type == IssueType.WHITESPACE
    )

    assert whitespace.before_count == 1

    assert whitespace.after_count == 0

    assert whitespace.status == "resolved"


def test_remaining_issues_detected(
    csv_content,
    mock_pipeline,
):

    result = mock_pipeline.run(
        csv_content,

        "transactions.csv",
    )

    assert not any(
        issue.issue_type == IssueType.WHITESPACE
        for issue in result.remaining_issues
    )

    assert any(
        issue.issue_type == IssueType.NUMERICAL_ANOMALY
        for issue in result.remaining_issues
    )


def test_cleaned_csv_export(
    csv_content,
    mock_pipeline,
):

    result = mock_pipeline.run(
        csv_content,

        "transactions.csv",
    )

    exported = result.cleaned_csv()

    assert isinstance(exported, bytes)

    assert exported.startswith(
        b"order_id,status,amount,refund_reason"
    )

    assert b"001,Completed,100," in exported

    assert b"006,Completed,105," in exported


def test_audit_export(
    csv_content,
    mock_pipeline,
):

    result = mock_pipeline.run(
        csv_content,

        "transactions.csv",
    )

    audit = json.loads(
        result.audit_json()
    )

    assert audit["summary"]["modified_cells"] == 1

    assert (
        len(audit["entries"])
        == len(result.original_issues)
    )


def test_report_export(
    csv_content,
    mock_pipeline,
):

    result = mock_pipeline.run(
        csv_content,

        "transactions.csv",
    )

    report = json.loads(
        result.report_json()
    )

    assert report["agent"]["mode"] == "mock"

    assert report["validation"]["approved_count"] == 1

    assert report["execution"]["modified_cells"] == 1

    assert "comparison" in report

    assert "remaining_issues" in report


def test_invalid_csv_rejected(mock_pipeline):

    with pytest.raises(DatasetLoadError):

        mock_pipeline.run(
            b"a,b\n1,2,3\n",

            "invalid.csv",
        )


def test_clean_dataset_requires_no_model_calls(
    mock_pipeline,
):

    content = (
        b"order_id,status\n"
        b"001,Completed\n"
        b"002,Refunded\n"
        b"003,Cancelled\n"
    )

    result = mock_pipeline.run(
        content,

        "clean.csv",
    )

    assert result.original_issues == []

    assert result.agent_result.llm_requests == 0

    assert result.execution.summary.modified_cells == 0

    assert result.execution.summary.removed_rows == 0

    pd.testing.assert_frame_equal(
        result.original_dataframe,

        result.cleaned_dataframe,
    )


def test_external_consent_denied(csv_content):

    client = Mock()

    pipeline = CleaningPipeline(
        agent=CleaningAgent(
            client=client,

            mock_mode=False,
        )
    )

    result = pipeline.run(
        csv_content,

        "transactions.csv",

        allow_external_data=False,
    )

    assert result.agent_result.status == "fallback"

    assert result.agent_result.llm_requests == 0

    assert result.execution.summary.modified_cells == 0

    assert result.execution.summary.removed_rows == 0

    client.generate.assert_not_called()

    pd.testing.assert_frame_equal(
        result.original_dataframe,

        result.cleaned_dataframe,
    )


def test_business_rules_added_to_context():

    rules = BusinessRules(
        unique_identifiers=["order_id"],

        case_insensitive_columns=["status"],
    )

    context = build_agent_context(
        "Negative amounts represent refunds.",

        rules,
    )

    assert "order_id" in context

    assert "status" in context

    assert "Negative amounts represent refunds." in context


def test_zero_denominator_percentage():

    assert percentage(0, 0) == 0.0


@pytest.mark.parametrize(
    "before_count,after_count,expected",
    [
        (3, 0, "resolved"),
        (3, 1, "reduced"),
        (3, 3, "unchanged"),
        (3, 5, "increased"),
        (0, 3, "new"),
    ],
)
def test_issue_comparison_status(
    before_count,
    after_count,
    expected,
):

    def make_issue(count, issue_id):

        return DataQualityIssue(
            issue_id=issue_id,

            issue_type=IssueType.MISSING_VALUE,

            column="category",

            affected_count=count,

            description="Missing category values.",
        )

    before = (
        [make_issue(before_count, "ISSUE_001")]
        if before_count
        else []
    )

    after = (
        [make_issue(after_count, "ISSUE_099")]
        if after_count
        else []
    )

    comparison = compare_issues(
        before,

        after,
    )

    assert len(comparison) == 1

    assert comparison[0].status == expected


def test_anomaly_subtypes_remain_separate():

    before = [
        DataQualityIssue(
            issue_id="ISSUE_001",

            issue_type=IssueType.NUMERICAL_ANOMALY,

            column="amount",

            affected_count=2,

            description="Negative values.",

            details={
                "anomaly_type": "negative_value"
            },
        ),

        DataQualityIssue(
            issue_id="ISSUE_002",

            issue_type=IssueType.NUMERICAL_ANOMALY,

            column="amount",

            affected_count=1,

            description="Statistical outliers.",

            details={
                "anomaly_type": "iqr_outlier"
            },
        ),
    ]

    after = [
        before[0].model_copy(deep=True)
    ]

    comparison = compare_issues(
        before,

        after,
    )

    assert len(comparison) == 2

    statuses = {
        item.subtype: item.status
        for item in comparison
    }

    assert statuses["negative_value"] == "unchanged"

    assert statuses["iqr_outlier"] == "resolved"


def test_full_pipeline_with_scripted_agent(csv_content):

    client = Mock()

    def generate(payload):

        if not payload["evidence"]:

            return AgentResponse(
                action="investigate",

                tool_requests=[
                    ToolRequest(
                        tool_name="get_value_counts",

                        arguments={
                            "column": "status"
                        },
                    ),

                    ToolRequest(
                        tool_name="inspect_duplicate_groups",

                        arguments={
                            "identifier_column": "order_id"
                        },
                    ),
                ],
            )

        decisions = []

        for issue in payload["issues"]:

            issue_id = issue["issue_id"]

            issue_type = issue["issue_type"]

            if issue_type == IssueType.WHITESPACE.value:

                decision = CleaningDecision(
                    issue_id=issue_id,

                    decision=DecisionType.AUTO_FIX,

                    operation=(
                        CleaningOperation.TRIM_WHITESPACE
                    ),

                    parameters={
                        "column": "status"
                    },

                    evidence_ids=["EV_001"],

                    reason="Trim status labels.",
                )

            elif (
                issue_type
                == IssueType.INCONSISTENT_CATEGORY.value
            ):

                decision = CleaningDecision(
                    issue_id=issue_id,

                    decision=DecisionType.AUTO_FIX,

                    operation=(
                        CleaningOperation.NORMALIZE_CATEGORY
                    ),

                    parameters={
                        "column": "status",

                        "mapping": {
                            "completed": "Completed",

                            " Completed ": "Completed",
                        },
                    },

                    evidence_ids=["EV_001"],

                    reason="Normalize equivalent labels.",
                )

            elif (
                issue_type
                == IssueType.DUPLICATE_RECORD.value
            ):

                decision = CleaningDecision(
                    issue_id=issue_id,

                    decision=DecisionType.AUTO_FIX,

                    operation=(
                        CleaningOperation
                        .REMOVE_VERIFIED_DUPLICATES
                    ),

                    parameters={
                        "identifier_column": "order_id"
                    },

                    evidence_ids=["EV_002"],

                    reason="Remove verified duplicate.",
                )

            else:

                decision = CleaningDecision(
                    issue_id=issue_id,

                    decision=DecisionType.PRESERVE,

                    reason="Preserve existing values.",
                )

            decisions.append(decision)

        return AgentResponse(
            action="finalize",

            plan=CleaningPlan(
                context=ContextInterpretation(
                    likely_domain="E-commerce",

                    dataset_purpose="Transaction analysis",
                ),

                decisions=decisions,
            ),
        )

    client.generate.side_effect = generate

    pipeline = CleaningPipeline(
        agent=CleaningAgent(
            client=client,

            mock_mode=True,
        )
    )

    result = pipeline.run(
        csv_content,

        "transactions.csv",

        rules=BusinessRules(
            unique_identifiers=["order_id"],

            case_insensitive_columns=["status"],
        ),
    )

    assert result.agent_result.llm_requests == 2

    assert result.agent_result.tool_calls == 2

    assert result.validation.approved_count == 3

    assert result.execution.summary.applied_operations == 3

    assert result.execution.summary.modified_cells == 2

    assert result.execution.summary.removed_rows == 1

    assert len(result.cleaned_dataframe) == 6

    assert result.comparison.after.duplicate_rows == 0

    assert result.comparison.row_difference == -1

    assert result.cleaned_dataframe.at[2, "amount"] == "-100"

    assert result.cleaned_dataframe.at[4, "amount"] == "10000"