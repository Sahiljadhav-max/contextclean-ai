import json

import pandas as pd
import pytest

from cleaner.loader import load_csv
from cleaner.profiler import profile_dataset
from cleaner.detector import detect_issues
from cleaner.tools import ToolExecutor
from cleaner.validator import validate_plan

from cleaner.executor import (
    execute_cleaning,
    CleaningExecutionError,
)

from cleaner.schemas import (
    BusinessRules,
    CellChange,
    CleaningDecision,
    CleaningOperation,
    CleaningPlan,
    ContextInterpretation,
    DecisionType,
    IssueType,
    ValidatedDecision,
    ValidationResult,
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

    return dataframe


def make_validation(decisions):

    return ValidationResult(
        decisions=decisions,

        approved_count=sum(
            item.approved
            for item in decisions
        ),

        rejected_count=sum(
            item.original_decision
            == DecisionType.AUTO_FIX
            and not item.approved
            for item in decisions
        ),

        preserved_count=sum(
            item.final_decision
            == DecisionType.PRESERVE
            for item in decisions
        ),

        flagged_count=sum(
            item.final_decision
            == DecisionType.FLAG_FOR_REVIEW
            for item in decisions
        ),
    )


def approved_decision(
    issue_id,
    operation,
    changes=None,
    rows=None,
):

    return ValidatedDecision(
        issue_id=issue_id,

        original_decision=DecisionType.AUTO_FIX,

        final_decision=DecisionType.AUTO_FIX,

        operation=operation,

        approved=True,

        reason="Test validated operation.",

        evidence_ids=["EV_001"],

        cell_changes=changes or [],

        rows_to_remove=rows or [],
    )


def change(
    index,
    old_value,
    new_value,
    column="status",
):

    return CellChange(
        row_index=index,

        column=column,

        old_value=old_value,

        new_value=new_value,
    )


def test_whitespace_execution(dataset):

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.TRIM_WHITESPACE,

        changes=[
            change(
                5,
                " Completed ",
                "Completed",
            )
        ],
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    assert (
        result.dataframe.at[5, "status"]
        == "Completed"
    )

    assert result.summary.modified_cells == 1

    assert result.summary.applied_operations == 1


def test_original_dataset_unchanged(dataset):

    original = dataset.copy(deep=True)

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.TRIM_WHITESPACE,

        changes=[
            change(
                5,
                " Completed ",
                "Completed",
            )
        ],
    )

    execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    pd.testing.assert_frame_equal(
        dataset,
        original,
    )


def test_verified_duplicate_removal(dataset):

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.REMOVE_VERIFIED_DUPLICATES,

        rows=[6],
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    assert len(result.dataframe) == 6

    assert 6 not in result.dataframe.index

    assert result.summary.removed_rows == 1


def test_unique_record_cannot_be_deleted(dataset):

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.REMOVE_VERIFIED_DUPLICATES,

        rows=[2],
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    assert len(result.dataframe) == 7

    assert result.summary.removed_rows == 0

    assert result.summary.rejected_operations == 1


def test_all_duplicate_copies_cannot_be_deleted(
    dataset,
):

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.REMOVE_VERIFIED_DUPLICATES,

        rows=[0, 6],
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    assert len(result.dataframe) == 7

    assert result.summary.rejected_operations == 1


def test_stale_cell_value_rejected(dataset):

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.TRIM_WHITESPACE,

        changes=[
            change(
                5,
                "Incorrect original",
                "Completed",
            )
        ],
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    assert (
        result.dataframe.at[5, "status"]
        == " Completed "
    )

    assert result.summary.rejected_operations == 1


def test_operation_is_atomic(dataset):

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.NORMALIZE_CATEGORY,

        changes=[
            change(
                1,
                "completed",
                "Completed",
            ),

            change(
                5,
                "Wrong original",
                "Completed",
            ),
        ],
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    pd.testing.assert_frame_equal(
        result.dataframe,
        dataset,
    )

    assert result.summary.modified_cells == 0

    assert result.summary.rejected_operations == 1


def test_redundant_overlap_is_skipped(dataset):

    first = approved_decision(
        "ISSUE_001",

        CleaningOperation.TRIM_WHITESPACE,

        changes=[
            change(
                5,
                " Completed ",
                "Completed",
            )
        ],
    )

    second = approved_decision(
        "ISSUE_002",

        CleaningOperation.NORMALIZE_CATEGORY,

        changes=[
            change(
                5,
                " Completed ",
                "Completed",
            )
        ],
    )

    result = execute_cleaning(
        dataset,
        make_validation([first, second]),
    )

    assert result.summary.modified_cells == 1

    assert result.summary.applied_operations == 1

    assert result.summary.skipped_operations == 1


def test_compatible_overlapping_changes():

    dataframe = pd.DataFrame(
        {
            "status": [
                " completed ",
                "Completed",
            ]
        },
        dtype="string",
    )

    first = approved_decision(
        "ISSUE_001",

        CleaningOperation.TRIM_WHITESPACE,

        changes=[
            change(
                0,
                " completed ",
                "completed",
            )
        ],
    )

    second = approved_decision(
        "ISSUE_002",

        CleaningOperation.NORMALIZE_CATEGORY,

        changes=[
            change(
                0,
                " completed ",
                "Completed",
            )
        ],
    )

    result = execute_cleaning(
        dataframe,
        make_validation([second, first]),
    )

    assert (
        result.dataframe.at[0, "status"]
        == "Completed"
    )

    assert result.summary.modified_cells == 1

    assert result.summary.applied_operations == 2


def test_conflicting_overlap_rejected(dataset):

    first = approved_decision(
        "ISSUE_001",

        CleaningOperation.TRIM_WHITESPACE,

        changes=[
            change(
                5,
                " Completed ",
                "Completed",
            )
        ],
    )

    second = approved_decision(
        "ISSUE_002",

        CleaningOperation.NORMALIZE_CATEGORY,

        changes=[
            change(
                5,
                " Completed ",
                "Refunded",
            )
        ],
    )

    result = execute_cleaning(
        dataset,
        make_validation([first, second]),
    )

    assert (
        result.dataframe.at[5, "status"]
        == "Completed"
    )

    assert result.summary.rejected_operations == 1


def test_nonapproved_operation_not_executed(
    dataset,
):

    decision = ValidatedDecision(
        issue_id="ISSUE_001",

        original_decision=DecisionType.AUTO_FIX,

        final_decision=DecisionType.FLAG_FOR_REVIEW,

        approved=False,

        reason="Rejected by validator.",
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    pd.testing.assert_frame_equal(
        result.dataframe,
        dataset,
    )

    assert result.summary.rejected_operations == 1


def test_preserved_issue_recorded(dataset):

    decision = ValidatedDecision(
        issue_id="ISSUE_001",

        original_decision=DecisionType.PRESERVE,

        final_decision=DecisionType.PRESERVE,

        reason="Negative amount is a refund.",
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    assert result.summary.preserved_issues == 1

    assert result.audit.entries[0].status == "preserved"

    assert result.dataframe.at[2, "amount"] == "-100"


def test_flagged_issue_recorded(dataset):

    decision = ValidatedDecision(
        issue_id="ISSUE_001",

        original_decision=DecisionType.FLAG_FOR_REVIEW,

        final_decision=DecisionType.FLAG_FOR_REVIEW,

        reason="Outlier requires investigation.",
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    assert result.summary.flagged_issues == 1

    assert result.dataframe.at[4, "amount"] == "10000"


def test_audit_json_export(dataset):

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.TRIM_WHITESPACE,

        changes=[
            change(
                5,
                " Completed ",
                "Completed",
            )
        ],
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    exported = json.loads(
        result.audit.to_json(
            result.summary
        )
    )

    assert "created_at" in exported

    assert (
        exported["summary"]["modified_cells"]
        == 1
    )

    entry = exported["entries"][0]

    assert entry["status"] == "applied"

    assert (
        entry["cell_changes"][0]["old_value"]
        == " Completed "
    )

    assert (
        entry["cell_changes"][0]["new_value"]
        == "Completed"
    )


def test_audit_entries_are_protected(dataset):

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.TRIM_WHITESPACE,

        changes=[
            change(
                5,
                " Completed ",
                "Completed",
            )
        ],
    )

    result = execute_cleaning(
        dataset,
        make_validation([decision]),
    )

    entries = result.audit.entries

    entries[0].reason = "Modified externally"

    assert (
        result.audit.entries[0].reason
        != "Modified externally"
    )


def test_duplicate_issue_ids_rejected(dataset):

    decision = approved_decision(
        "ISSUE_001",

        CleaningOperation.TRIM_WHITESPACE,

        changes=[
            change(
                5,
                " Completed ",
                "Completed",
            )
        ],
    )

    with pytest.raises(CleaningExecutionError):

        execute_cleaning(
            dataset,

            make_validation([
                decision,
                decision,
            ]),
        )


def test_empty_validation_preserves_dataset(
    dataset,
):

    result = execute_cleaning(
        dataset,
        make_validation([]),
    )

    pd.testing.assert_frame_equal(
        result.dataframe,
        dataset,
    )

    assert result.summary.modified_cells == 0

    assert result.summary.removed_rows == 0


def test_validator_executor_integration(dataset):

    profile = profile_dataset(dataset)

    issues = detect_issues(
        dataset,
        profile,
    )

    tools = ToolExecutor(dataset)

    status_evidence = tools.execute(
        "get_value_counts",
        {"column": "status"},
    )

    duplicate_evidence = tools.execute(
        "inspect_duplicate_groups",
        {"identifier_column": "order_id"},
    )

    decisions = []

    for issue in issues:

        if issue.issue_type == IssueType.WHITESPACE:

            decisions.append(
                CleaningDecision(
                    issue_id=issue.issue_id,

                    decision=DecisionType.AUTO_FIX,

                    operation=(
                        CleaningOperation.TRIM_WHITESPACE
                    ),

                    parameters={
                        "column": "status",
                    },

                    evidence_ids=[
                        status_evidence.evidence_id,
                    ],

                    reason="Trim whitespace.",
                )
            )

        elif (
            issue.issue_type
            == IssueType.INCONSISTENT_CATEGORY
        ):

            decisions.append(
                CleaningDecision(
                    issue_id=issue.issue_id,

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

                    evidence_ids=[
                        status_evidence.evidence_id,
                    ],

                    reason="Normalize equivalent labels.",
                )
            )

        elif (
            issue.issue_type
            == IssueType.DUPLICATE_RECORD
        ):

            decisions.append(
                CleaningDecision(
                    issue_id=issue.issue_id,

                    decision=DecisionType.AUTO_FIX,

                    operation=(
                        CleaningOperation
                        .REMOVE_VERIFIED_DUPLICATES
                    ),

                    parameters={
                        "identifier_column": "order_id",
                    },

                    evidence_ids=[
                        duplicate_evidence.evidence_id,
                    ],

                    reason="Remove verified duplicate.",
                )
            )

        else:

            decisions.append(
                CleaningDecision(
                    issue_id=issue.issue_id,

                    decision=DecisionType.PRESERVE,

                    reason="Preserve ambiguous data.",
                )
            )

    plan = CleaningPlan(
        context=ContextInterpretation(
            likely_domain="E-commerce",

            dataset_purpose="Transaction analysis",
        ),

        decisions=decisions,
    )

    rules = BusinessRules(
        unique_identifiers=["order_id"],

        case_insensitive_columns=["status"],
    )

    validation = validate_plan(
        dataset,
        profile,
        issues,
        plan,
        tools.evidence,
        rules,
    )

    assert validation.approved_count == 3

    result = execute_cleaning(
        dataset,
        validation,
    )

    assert len(result.dataframe) == 6

    assert result.summary.removed_rows == 1

    assert result.summary.modified_cells == 2

    assert result.summary.applied_operations == 3

    assert result.summary.rejected_operations == 0

    assert (
        result.dataframe.at[1, "status"]
        == "Completed"
    )

    assert (
        result.dataframe.at[5, "status"]
        == "Completed"
    )

    assert result.dataframe.at[2, "amount"] == "-100"

    assert result.dataframe.at[4, "amount"] == "10000"

    assert result.dataframe.at[0, "order_id"] == "001"

    assert result.dataframe.at[0, "refund_reason"] == ""