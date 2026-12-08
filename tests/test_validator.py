import pandas as pd
import pytest

from cleaner.loader import load_csv
from cleaner.profiler import profile_dataset
from cleaner.detector import detect_issues
from cleaner.tools import ToolExecutor

from cleaner.validator import (
    validate_plan,
    parse_numeric_format,
    parse_unambiguous_date,
    verified_duplicate_rows,
    fill_deterministic_missing,
)

from cleaner.schemas import (
    BusinessRules,
    CleaningDecision,
    CleaningPlan,
    ContextInterpretation,
    DecisionType,
    CleaningOperation,
    IssueType,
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


def find_issue(
    issues,
    issue_type,
    column=None,
):

    return next(
        issue
        for issue in issues
        if (
            issue.issue_type == issue_type
            and issue.column == column
        )
    )


def make_plan(decision):

    return CleaningPlan(
        context=ContextInterpretation(
            likely_domain="E-commerce",
            dataset_purpose="Transaction analysis",
        ),
        decisions=[decision],
    )


def get_result(
    validation,
    issue_id,
):

    return next(
        item
        for item in validation.decisions
        if item.issue_id == issue_id
    )


def test_valid_whitespace_correction(dataset):

    dataframe, profile, issues = dataset

    issue = find_issue(
        issues,
        IssueType.WHITESPACE,
        "status",
    )

    tools = ToolExecutor(dataframe)

    evidence = tools.execute(
        "get_value_counts",
        {"column": "status"},
    )

    decision = CleaningDecision(
        issue_id=issue.issue_id,
        decision=DecisionType.AUTO_FIX,
        operation=CleaningOperation.TRIM_WHITESPACE,
        parameters={"column": "status"},
        evidence_ids=[evidence.evidence_id],
        reason="Trim category whitespace.",
    )

    validation = validate_plan(
        dataframe,
        profile,
        issues,
        make_plan(decision),
        tools.evidence,
    )

    result = get_result(
        validation,
        issue.issue_id,
    )

    assert result.approved is True

    assert len(result.cell_changes) == 1

    assert result.cell_changes[0].row_index == 5

    assert (
        result.cell_changes[0].new_value
        == "Completed"
    )


def test_unknown_evidence_rejected(dataset):

    dataframe, profile, issues = dataset

    issue = find_issue(
        issues,
        IssueType.WHITESPACE,
        "status",
    )

    decision = CleaningDecision(
        issue_id=issue.issue_id,
        decision=DecisionType.AUTO_FIX,
        operation=CleaningOperation.TRIM_WHITESPACE,
        parameters={"column": "status"},
        evidence_ids=["EV_FAKE"],
        reason="Test invalid evidence.",
    )

    validation = validate_plan(
        dataframe,
        profile,
        issues,
        make_plan(decision),
        [],
    )

    result = get_result(
        validation,
        issue.issue_id,
    )

    assert result.approved is False

    assert (
        result.final_decision
        == DecisionType.FLAG_FOR_REVIEW
    )


def test_irrelevant_evidence_rejected(dataset):

    dataframe, profile, issues = dataset

    issue = find_issue(
        issues,
        IssueType.WHITESPACE,
        "status",
    )

    tools = ToolExecutor(dataframe)

    evidence = tools.execute(
        "inspect_column",
        {"column": "amount"},
    )

    decision = CleaningDecision(
        issue_id=issue.issue_id,
        decision=DecisionType.AUTO_FIX,
        operation=CleaningOperation.TRIM_WHITESPACE,
        parameters={"column": "status"},
        evidence_ids=[evidence.evidence_id],
        reason="Test irrelevant evidence.",
    )

    validation = validate_plan(
        dataframe,
        profile,
        issues,
        make_plan(decision),
        tools.evidence,
    )

    assert validation.approved_count == 0

    assert validation.rejected_count == 1


def test_modified_evidence_rejected(dataset):

    dataframe, profile, issues = dataset

    issue = find_issue(
        issues,
        IssueType.WHITESPACE,
        "status",
    )

    tools = ToolExecutor(dataframe)

    evidence = tools.execute(
        "get_value_counts",
        {"column": "status"},
    )

    evidence.result["total_count"] = 999

    decision = CleaningDecision(
        issue_id=issue.issue_id,
        decision=DecisionType.AUTO_FIX,
        operation=CleaningOperation.TRIM_WHITESPACE,
        parameters={"column": "status"},
        evidence_ids=[evidence.evidence_id],
        reason="Test altered evidence.",
    )

    validation = validate_plan(
        dataframe,
        profile,
        issues,
        make_plan(decision),
        [evidence],
    )

    assert validation.rejected_count == 1


@pytest.mark.parametrize(
    "confirmed,expected",
    [
        (True, True),
        (False, False),
    ],
)
def test_category_requires_business_rule(
    dataset,
    confirmed,
    expected,
):

    dataframe, profile, issues = dataset

    issue = find_issue(
        issues,
        IssueType.INCONSISTENT_CATEGORY,
        "status",
    )

    tools = ToolExecutor(dataframe)

    evidence = tools.execute(
        "get_value_counts",
        {"column": "status"},
    )

    decision = CleaningDecision(
        issue_id=issue.issue_id,
        decision=DecisionType.AUTO_FIX,
        operation=CleaningOperation.NORMALIZE_CATEGORY,
        parameters={
            "column": "status",
            "mapping": {
                "completed": "Completed",
            },
        },
        evidence_ids=[evidence.evidence_id],
        reason="Normalize equivalent labels.",
    )

    rules = BusinessRules(
        case_insensitive_columns=(
            ["status"] if confirmed else []
        )
    )

    validation = validate_plan(
        dataframe,
        profile,
        issues,
        make_plan(decision),
        tools.evidence,
        rules,
    )

    result = get_result(
        validation,
        issue.issue_id,
    )

    assert result.approved is expected


def test_different_categories_cannot_merge(dataset):

    dataframe, profile, issues = dataset

    issue = find_issue(
        issues,
        IssueType.INCONSISTENT_CATEGORY,
        "status",
    )

    tools = ToolExecutor(dataframe)

    evidence = tools.execute(
        "get_value_counts",
        {"column": "status"},
    )

    decision = CleaningDecision(
        issue_id=issue.issue_id,
        decision=DecisionType.AUTO_FIX,
        operation=CleaningOperation.NORMALIZE_CATEGORY,
        parameters={
            "column": "status",
            "mapping": {
                "Refunded": "Completed",
            },
        },
        evidence_ids=[evidence.evidence_id],
        reason="Unsafe category mapping.",
    )

    validation = validate_plan(
        dataframe,
        profile,
        issues,
        make_plan(decision),
        tools.evidence,
        BusinessRules(
            case_insensitive_columns=["status"]
        ),
    )

    assert validation.rejected_count == 1


@pytest.mark.parametrize(
    "confirmed,expected",
    [
        (True, True),
        (False, False),
    ],
)
def test_duplicate_requires_confirmed_identity(
    dataset,
    confirmed,
    expected,
):

    dataframe, profile, issues = dataset

    issue = find_issue(
        issues,
        IssueType.DUPLICATE_RECORD,
    )

    tools = ToolExecutor(dataframe)

    evidence = tools.execute(
        "inspect_duplicate_groups",
        {"identifier_column": "order_id"},
    )

    decision = CleaningDecision(
        issue_id=issue.issue_id,
        decision=DecisionType.AUTO_FIX,
        operation=(
            CleaningOperation.REMOVE_VERIFIED_DUPLICATES
        ),
        parameters={
            "identifier_column": "order_id",
        },
        evidence_ids=[evidence.evidence_id],
        reason="Remove verified duplicate.",
    )

    rules = BusinessRules(
        unique_identifiers=(
            ["order_id"] if confirmed else []
        )
    )

    validation = validate_plan(
        dataframe,
        profile,
        issues,
        make_plan(decision),
        tools.evidence,
        rules,
    )

    result = get_result(
        validation,
        issue.issue_id,
    )

    assert result.approved is expected

    if expected:

        assert result.rows_to_remove == [6]

    else:

        assert result.rows_to_remove == []


def test_conflicting_duplicates_preserved():

    dataframe = pd.DataFrame(
        {
            "order_id": ["001", "001", "001"],
            "amount": ["100", "100", "200"],
        },
        dtype="string",
    )

    assert verified_duplicate_rows(
        dataframe,
        "order_id",
    ) == []


def test_missing_identifier_not_deleted():

    dataframe = pd.DataFrame(
        {
            "order_id": ["", ""],
            "amount": ["100", "100"],
        },
        dtype="string",
    )

    assert verified_duplicate_rows(
        dataframe,
        "order_id",
    ) == []


@pytest.mark.parametrize(
    "original,expected",
    [
        ("1,200.50", "1200.50"),
        ("1,200,000", "1200000"),
        ("-1,200.50", "-1200.50"),
        ("1,200", None),
        ("12,50", None),
        ("invalid", None),
    ],
)
def test_numeric_format(
    original,
    expected,
):

    assert parse_numeric_format(
        original
    ) == expected


@pytest.mark.parametrize(
    "original,expected",
    [
        ("2026/01/15", "2026-01-15"),
        ("15/01/2026", "2026-01-15"),
        ("01/15/2026", "2026-01-15"),
        ("03/04/2026", None),
        ("31/02/2026", None),
    ],
)
def test_date_format(
    original,
    expected,
):

    assert parse_unambiguous_date(
        original
    ) == expected


def test_deterministic_missing_fill():

    dataframe = pd.DataFrame(
        {
            "product_code": ["A", "A", "A"],
            "category": ["Books", "Books", ""],
        },
        dtype="string",
    )

    changes = fill_deterministic_missing(
        dataframe,
        "category",
        "product_code",
    )

    assert len(changes) == 1

    assert changes[0].row_index == 2

    assert changes[0].new_value == "Books"


def test_conflicting_relationship_not_filled():

    dataframe = pd.DataFrame(
        {
            "product_code": ["A", "A", "A"],
            "category": ["Books", "Electronics", ""],
        },
        dtype="string",
    )

    changes = fill_deterministic_missing(
        dataframe,
        "category",
        "product_code",
    )

    assert changes == []


def test_insufficient_relationship_evidence():

    dataframe = pd.DataFrame(
        {
            "product_code": ["A", "A"],
            "category": ["Books", ""],
        },
        dtype="string",
    )

    changes = fill_deterministic_missing(
        dataframe,
        "category",
        "product_code",
    )

    assert changes == []


def test_numerical_anomaly_cannot_auto_fix(dataset):

    dataframe, profile, issues = dataset

    issue = find_issue(
        issues,
        IssueType.NUMERICAL_ANOMALY,
        "amount",
    )

    tools = ToolExecutor(dataframe)

    evidence = tools.execute(
        "inspect_column",
        {"column": "amount"},
    )

    decision = CleaningDecision(
        issue_id=issue.issue_id,
        decision=DecisionType.AUTO_FIX,
        operation=(
            CleaningOperation.NORMALIZE_NUMERIC_FORMAT
        ),
        parameters={"column": "amount"},
        evidence_ids=[evidence.evidence_id],
        reason="Unsafe anomaly correction.",
    )

    validation = validate_plan(
        dataframe,
        profile,
        issues,
        make_plan(decision),
        tools.evidence,
    )

    assert validation.rejected_count == 1


def test_validator_does_not_modify_dataset(dataset):

    dataframe, profile, issues = dataset

    original = dataframe.copy(deep=True)

    issue = find_issue(
        issues,
        IssueType.WHITESPACE,
        "status",
    )

    tools = ToolExecutor(dataframe)

    evidence = tools.execute(
        "get_value_counts",
        {"column": "status"},
    )

    decision = CleaningDecision(
        issue_id=issue.issue_id,
        decision=DecisionType.AUTO_FIX,
        operation=CleaningOperation.TRIM_WHITESPACE,
        parameters={"column": "status"},
        evidence_ids=[evidence.evidence_id],
        reason="Trim whitespace.",
    )

    validate_plan(
        dataframe,
        profile,
        issues,
        make_plan(decision),
        tools.evidence,
    )

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )