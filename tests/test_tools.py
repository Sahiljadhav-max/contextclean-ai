import json

import pandas as pd
import pytest

from cleaner.loader import load_csv

from cleaner.tools import (
    ToolExecutor,
    ToolExecutionError,
    inspect_column,
    get_value_counts,
    inspect_missing_patterns,
    inspect_duplicate_groups,
    inspect_related_values,
    inspect_outliers,
)


@pytest.fixture
def dataframe():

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

    data, _ = load_csv(
        content,
        "transactions.csv",
    )

    return data


def test_inspect_column(dataframe):

    result = inspect_column(
        dataframe,
        "amount",
    )

    assert result["semantic_type"] == "numeric"

    assert (
        result["numeric_statistics"]["max"]
        == 10000
    )


def test_get_value_counts(dataframe):

    result = get_value_counts(
        dataframe,
        "status",
    )

    assert result["value_counts"]["Completed"] == 4
    assert result["value_counts"]["Refunded"] == 1
    assert result["unique_count"] == 4


def test_inspect_missing_patterns(dataframe):

    result = inspect_missing_patterns(
        dataframe,
        "refund_reason",
        "status",
    )

    groups = {
        group["related_value"]: group
        for group in result["groups"]
    }

    assert result["total_missing"] == 6

    assert (
        groups["Completed"]["missing_percentage"]
        == 100.0
    )

    assert (
        groups["Refunded"]["missing_percentage"]
        == 0.0
    )


def test_inspect_duplicate_groups(dataframe):

    result = inspect_duplicate_groups(
        dataframe,
        "order_id",
    )

    assert (
        result["exact_duplicate_excess_count"]
        == 1
    )

    assert (
        result["repeated_identifier_groups"]
        == 1
    )

    assert (
        result["conflicting_identifier_groups"]
        == 0
    )

    assert result["groups"][0]["identifier"] == "001"

    assert (
        result["groups"][0]["all_records_identical"]
        is True
    )


def test_conflicting_duplicate_identifiers():

    dataframe = pd.DataFrame(
        {
            "order_id": ["001", "001"],
            "amount": ["100", "200"],
        },
        dtype="string",
    )

    result = inspect_duplicate_groups(
        dataframe,
        "order_id",
    )

    assert (
        result["conflicting_identifier_groups"]
        == 1
    )

    assert (
        result["groups"][0]["all_records_identical"]
        is False
    )


def test_inspect_related_values(dataframe):

    result = inspect_related_values(
        dataframe,
        "amount",
        "status",
        "negative",
    )

    assert result["matched_count"] == 1

    refunded = next(
        group
        for group in result["groups"]
        if group["related_value"] == "Refunded"
    )

    assert refunded["matched_count"] == 1
    assert refunded["matched_percentage"] == 100.0


def test_inspect_outliers(dataframe):

    result = inspect_outliers(
        dataframe,
        "amount",
        "status",
    )

    assert result["status"] == "completed"
    assert result["outlier_count"] == 2

    values = [
        record["values"]["amount"]
        for record in result["sample_records"]
    ]

    assert "10000" in values
    assert "-100" in values


def test_tool_executor_evidence(dataframe):

    executor = ToolExecutor(dataframe)

    first = executor.execute(
        "inspect_column",
        {"column": "amount"},
    )

    second = executor.execute(
        "get_value_counts",
        {"column": "status"},
    )

    assert first.evidence_id == "EV_001"
    assert second.evidence_id == "EV_002"
    assert len(executor.evidence) == 2
    assert executor.call_count == 2


def test_unsupported_tool(dataframe):

    executor = ToolExecutor(dataframe)

    with pytest.raises(ToolExecutionError):

        executor.execute(
            "delete_rows",
            {},
        )


def test_invalid_column(dataframe):

    executor = ToolExecutor(dataframe)

    with pytest.raises(ToolExecutionError):

        executor.execute(
            "inspect_column",
            {"column": "nonexistent"},
        )


def test_invalid_arguments(dataframe):

    executor = ToolExecutor(dataframe)

    with pytest.raises(ToolExecutionError):

        executor.execute(
            "inspect_column",
            {},
        )


def test_unsupported_condition(dataframe):

    executor = ToolExecutor(dataframe)

    with pytest.raises(ToolExecutionError):

        executor.execute(
            "inspect_related_values",
            {
                "column": "amount",
                "related_column": "status",
                "condition": "execute_code",
            },
        )


def test_tool_call_limit(
    dataframe,
    monkeypatch,
):

    monkeypatch.setattr(
        "cleaner.tools.MAX_TOOL_CALLS",
        1,
    )

    executor = ToolExecutor(dataframe)

    executor.execute(
        "inspect_column",
        {"column": "amount"},
    )

    with pytest.raises(ToolExecutionError):

        executor.execute(
            "inspect_column",
            {"column": "status"},
        )


def test_evidence_is_json_serializable(dataframe):

    executor = ToolExecutor(dataframe)

    evidence = executor.execute(
        "inspect_outliers",
        {"column": "amount"},
    )

    serialized = json.dumps(
        evidence.model_dump(mode="json"),
        allow_nan=False,
    )

    assert "EV_001" in serialized


def test_tools_do_not_modify_dataset(dataframe):

    original = dataframe.copy(deep=True)

    executor = ToolExecutor(dataframe)

    requests = [
        (
            "inspect_column",
            {"column": "amount"},
        ),
        (
            "get_value_counts",
            {"column": "status"},
        ),
        (
            "inspect_missing_patterns",
            {
                "column": "refund_reason",
                "related_column": "status",
            },
        ),
        (
            "inspect_duplicate_groups",
            {"identifier_column": "order_id"},
        ),
        (
            "inspect_related_values",
            {
                "column": "amount",
                "related_column": "status",
                "condition": "negative",
            },
        ),
        (
            "inspect_outliers",
            {"column": "amount"},
        ),
    ]

    for tool_name, arguments in requests:

        executor.execute(
            tool_name,
            arguments,
        )

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )