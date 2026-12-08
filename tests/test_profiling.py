import pandas as pd

from cleaner.loader import load_csv
from cleaner.profiler import profile_dataset
from cleaner.detector import detect_issues

from cleaner.schemas import (
    SemanticType,
    IssueType,
)


def sample_dataset():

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


def test_dataset_profile():

    dataframe = sample_dataset()

    profile = profile_dataset(dataframe)

    assert profile.row_count == 7
    assert profile.column_count == 4
    assert profile.duplicate_row_count == 1
    assert profile.total_missing_values == 6


def test_semantic_type_inference():

    dataframe = sample_dataset()

    profile = profile_dataset(dataframe)

    columns = {
        column.name: column
        for column in profile.columns
    }

    assert (
        columns["order_id"].semantic_type
        == SemanticType.IDENTIFIER
    )

    assert (
        columns["amount"].semantic_type
        == SemanticType.NUMERIC
    )

    assert (
        columns["status"].semantic_type
        == SemanticType.CATEGORICAL
    )

    assert (
        columns["order_id"].numeric_statistics
        is None
    )


def test_numeric_statistics():

    dataframe = sample_dataset()

    profile = profile_dataset(dataframe)

    amount = next(
        column
        for column in profile.columns
        if column.name == "amount"
    )

    assert amount.numeric_statistics["min"] == -100
    assert amount.numeric_statistics["max"] == 10000
    assert amount.numeric_statistics["median"] == 105


def test_missing_values():

    dataframe = sample_dataset()

    profile = profile_dataset(dataframe)

    issues = detect_issues(dataframe, profile)

    assert any(
        issue.issue_type == IssueType.MISSING_VALUE
        and issue.column == "refund_reason"
        and issue.affected_count == 6
        for issue in issues
    )


def test_duplicate_detection():

    dataframe = sample_dataset()

    issues = detect_issues(
        dataframe,
        profile_dataset(dataframe),
    )

    assert any(
        issue.issue_type == IssueType.DUPLICATE_RECORD
        and issue.affected_count == 1
        for issue in issues
    )


def test_category_and_whitespace_detection():

    dataframe = sample_dataset()

    issues = detect_issues(
        dataframe,
        profile_dataset(dataframe),
    )

    assert any(
        issue.issue_type
        == IssueType.INCONSISTENT_CATEGORY
        and issue.column == "status"
        for issue in issues
    )

    assert any(
        issue.issue_type == IssueType.WHITESPACE
        and issue.column == "status"
        and issue.affected_count == 1
        for issue in issues
    )


def test_numerical_anomaly_detection():

    dataframe = sample_dataset()

    issues = detect_issues(
        dataframe,
        profile_dataset(dataframe),
    )

    assert any(
        issue.issue_type == IssueType.NUMERICAL_ANOMALY
        and issue.column == "amount"
        and issue.details.get("anomaly_type")
        == "negative_value"
        for issue in issues
    )

    assert any(
        issue.issue_type == IssueType.NUMERICAL_ANOMALY
        and issue.column == "amount"
        and issue.details.get("anomaly_type")
        == "iqr_outlier"
        for issue in issues
    )


def test_numeric_format_detection():

    dataframe = pd.DataFrame(
        {
            "amount": [
                "100",
                "200",
                "300",
                "400",
                "invalid",
            ]
        },
        dtype="string",
    )

    issues = detect_issues(
        dataframe,
        profile_dataset(dataframe),
    )

    assert any(
        issue.issue_type == IssueType.INCONSISTENT_FORMAT
        and issue.column == "amount"
        and issue.affected_count == 1
        for issue in issues
    )


def test_date_format_detection():

    dataframe = pd.DataFrame(
        {
            "order_date": [
                "2026-01-15",
                "2026-01-16",
                "2026-01-17",
                "2026/01/18",
                "invalid",
            ]
        },
        dtype="string",
    )

    profile = profile_dataset(dataframe)

    assert (
        profile.columns[0].semantic_type
        == SemanticType.DATE
    )

    issues = detect_issues(dataframe, profile)

    assert any(
        issue.details.get("format_issue")
        == "mixed_formats"
        for issue in issues
    )

    assert any(
        issue.details.get("format_issue")
        == "unparseable_date"
        for issue in issues
    )


def test_empty_column():

    dataframe = pd.DataFrame(
        {
            "unknown": ["", " ", ""]
        },
        dtype="string",
    )

    profile = profile_dataset(dataframe)

    assert profile.total_missing_values == 3

    assert (
        profile.columns[0].semantic_type
        == SemanticType.UNKNOWN
    )


def test_original_dataset_is_not_modified():

    dataframe = sample_dataset()

    original = dataframe.copy(deep=True)

    profile = profile_dataset(dataframe)

    detect_issues(dataframe, profile)

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )