import math
from typing import Any, Callable

import pandas as pd

from cleaner.config import MAX_TOOL_CALLS
from cleaner.profiler import (
    missing_mask,
    numeric_view,
    profile_column,
)
from cleaner.schemas import Evidence


MAX_RESULT_ITEMS = 10
MAX_SAMPLE_ROWS = 5


class ToolExecutionError(ValueError):
    """Raised when an analytical tool cannot be executed."""


def validate_column(
    dataframe: pd.DataFrame,
    column: str,
) -> None:

    if not isinstance(column, str):
        raise ToolExecutionError(
            "Column name must be a string."
        )

    if column not in dataframe.columns:
        raise ToolExecutionError(
            f"Column '{column}' does not exist."
        )


def sample_records(
    dataframe: pd.DataFrame,
) -> list[dict[str, Any]]:

    sample = dataframe.head(MAX_SAMPLE_ROWS)

    records = []

    for index, row in sample.iterrows():

        records.append(
            {
                "row_index": int(index),
                "values": {
                    str(column): (
                        None if pd.isna(value)
                        else str(value)
                    )
                    for column, value in row.items()
                },
            }
        )

    return records


# Tool 1: Inspect column characteristics

def inspect_column(
    dataframe: pd.DataFrame,
    column: str,
) -> dict[str, Any]:

    validate_column(dataframe, column)

    profile = profile_column(
        column,
        dataframe[column],
    )

    return profile.model_dump(mode="json")


# Tool 2: Investigate categorical distributions

def get_value_counts(
    dataframe: pd.DataFrame,
    column: str,
) -> dict[str, Any]:

    validate_column(dataframe, column)

    series = dataframe[column].astype("string")

    missing = missing_mask(series)

    values = series.loc[~missing]

    counts = values.value_counts()

    return {
        "column": column,
        "total_count": len(series),
        "missing_count": int(missing.sum()),
        "unique_count": int(values.nunique()),
        "value_counts": {
            str(value): int(count)
            for value, count in (
                counts.head(MAX_RESULT_ITEMS).items()
            )
        },
        "truncated": len(counts) > MAX_RESULT_ITEMS,
    }


# Tool 3: Investigate missing-value patterns

def inspect_missing_patterns(
    dataframe: pd.DataFrame,
    column: str,
    related_column: str,
) -> dict[str, Any]:

    validate_column(dataframe, column)
    validate_column(dataframe, related_column)

    if column == related_column:
        raise ToolExecutionError(
            "Related column must be different "
            "from the target column."
        )

    missing = missing_mask(dataframe[column])

    related = dataframe[related_column].astype("string")

    related = related.mask(
        missing_mask(related),
        pd.NA,
    )

    analysis = pd.DataFrame(
        {
            "related_value": related,
            "is_missing": missing,
        }
    )

    grouped = (
        analysis.groupby(
            "related_value",
            dropna=False,
        )["is_missing"]
        .agg(["size", "sum"])
        .sort_values("size", ascending=False)
    )

    groups = []

    for value, row in (
        grouped.head(MAX_RESULT_ITEMS).iterrows()
    ):

        total = int(row["size"])
        missing_count = int(row["sum"])

        groups.append(
            {
                "related_value": (
                    None if pd.isna(value)
                    else str(value)
                ),
                "total_count": total,
                "missing_count": missing_count,
                "missing_percentage": round(
                    missing_count / total * 100,
                    2,
                ),
            }
        )

    return {
        "column": column,
        "related_column": related_column,
        "total_missing": int(missing.sum()),
        "groups": groups,
        "truncated": len(grouped) > MAX_RESULT_ITEMS,
    }


# Tool 4: Investigate duplicate records

def inspect_duplicate_groups(
    dataframe: pd.DataFrame,
    identifier_column: str | None = None,
) -> dict[str, Any]:

    exact_duplicates = dataframe.duplicated(
        keep=False
    )

    result = {
        "exact_duplicate_excess_count": int(
            dataframe.duplicated().sum()
        ),
        "rows_in_exact_duplicate_groups": int(
            exact_duplicates.sum()
        ),
        "exact_duplicate_samples": sample_records(
            dataframe.loc[exact_duplicates]
        ),
    }

    if identifier_column is None:
        return result

    validate_column(
        dataframe,
        identifier_column,
    )

    identifiers = dataframe[
        identifier_column
    ].astype("string")

    valid_rows = dataframe.loc[
        ~missing_mask(identifiers)
    ]

    repeated = valid_rows[
        identifier_column
    ].duplicated(keep=False)

    repeated_rows = valid_rows.loc[repeated]

    groups = []

    total_groups = 0
    conflicting_groups = 0

    for identifier, group in repeated_rows.groupby(
        identifier_column,
        sort=False,
    ):

        total_groups += 1

        identical = len(
            group.drop_duplicates()
        ) == 1

        if not identical:
            conflicting_groups += 1

        if len(groups) < MAX_RESULT_ITEMS:

            groups.append(
                {
                    "identifier": str(identifier),
                    "record_count": len(group),
                    "all_records_identical": identical,
                    "sample_records": sample_records(
                        group
                    ),
                }
            )

    result.update(
        {
            "identifier_column": identifier_column,
            "missing_identifier_count": int(
                missing_mask(identifiers).sum()
            ),
            "repeated_identifier_groups": total_groups,
            "conflicting_identifier_groups": (
                conflicting_groups
            ),
            "groups": groups,
            "truncated": (
                total_groups > MAX_RESULT_ITEMS
            ),
        }
    )

    return result


# Tool 5: Investigate relationships between columns

def inspect_related_values(
    dataframe: pd.DataFrame,
    column: str,
    related_column: str,
    condition: str,
    value: str | None = None,
) -> dict[str, Any]:

    validate_column(dataframe, column)
    validate_column(dataframe, related_column)

    if column == related_column:
        raise ToolExecutionError(
            "Related column must be different "
            "from the target column."
        )

    series = dataframe[column].astype("string")

    if condition == "negative":

        mask = numeric_view(series).lt(0)

    elif condition == "zero":

        mask = numeric_view(series).eq(0)

    elif condition == "missing":

        mask = missing_mask(series)

    elif condition == "equals":

        if not isinstance(value, str):
            raise ToolExecutionError(
                "A string value is required "
                "for the equals condition."
            )

        mask = series.eq(value)

    else:

        raise ToolExecutionError(
            f"Unsupported condition: {condition}"
        )

    mask = mask.fillna(False)

    related = dataframe[
        related_column
    ].astype("string")

    related = related.mask(
        missing_mask(related),
        pd.NA,
    )

    analysis = pd.DataFrame(
        {
            "related_value": related,
            "matches_condition": mask,
        }
    )

    grouped = (
        analysis.groupby(
            "related_value",
            dropna=False,
        )["matches_condition"]
        .agg(["size", "sum"])
        .sort_values("sum", ascending=False)
    )

    groups = []

    for group_value, row in (
        grouped.head(MAX_RESULT_ITEMS).iterrows()
    ):

        total = int(row["size"])
        matched = int(row["sum"])

        groups.append(
            {
                "related_value": (
                    None if pd.isna(group_value)
                    else str(group_value)
                ),
                "total_count": total,
                "matched_count": matched,
                "matched_percentage": round(
                    matched / total * 100,
                    2,
                ),
            }
        )

    return {
        "column": column,
        "related_column": related_column,
        "condition": condition,
        "value": value,
        "matched_count": int(mask.sum()),
        "groups": groups,
        "truncated": len(grouped) > MAX_RESULT_ITEMS,
        "sample_records": sample_records(
            dataframe.loc[
                mask,
                [column, related_column],
            ]
        ),
    }


# Tool 6: Investigate numerical outliers

def inspect_outliers(
    dataframe: pd.DataFrame,
    column: str,
    related_column: str | None = None,
) -> dict[str, Any]:

    validate_column(dataframe, column)

    if related_column is not None:

        validate_column(
            dataframe,
            related_column,
        )

        if related_column == column:
            raise ToolExecutionError(
                "Related column must be different "
                "from the target column."
            )

    numeric = numeric_view(dataframe[column])

    valid = numeric.dropna()

    result = {
        "column": column,
        "method": "IQR",
        "valid_numeric_count": len(valid),
        "outlier_count": 0,
        "lower_bound": None,
        "upper_bound": None,
        "sample_records": [],
    }

    if len(valid) < 4:

        result["status"] = "insufficient_data"

        return result

    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))

    iqr = q3 - q1

    if not math.isfinite(iqr) or iqr <= 0:

        result["status"] = "unusable_iqr"

        return result

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    if not all(
        math.isfinite(bound)
        for bound in [lower, upper]
    ):

        result["status"] = "unusable_bounds"

        return result

    mask = (
        numeric.lt(lower)
        | numeric.gt(upper)
    ).fillna(False)

    selected_columns = [column]

    if related_column is not None:
        selected_columns.append(related_column)

    result.update(
        {
            "status": "completed",
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": int(mask.sum()),
            "sample_records": sample_records(
                dataframe.loc[
                    mask,
                    selected_columns,
                ]
            ),
        }
    )

    return result


# Registry of permitted analytical tools

TOOL_REGISTRY: dict[str, Callable] = {
    "inspect_column": inspect_column,
    "get_value_counts": get_value_counts,
    "inspect_missing_patterns": inspect_missing_patterns,
    "inspect_duplicate_groups": inspect_duplicate_groups,
    "inspect_related_values": inspect_related_values,
    "inspect_outliers": inspect_outliers,
}


class ToolExecutor:
    """Execute permitted tools and collect evidence."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
    ):

        self._dataframe = dataframe
        self._evidence: list[Evidence] = []
        self._call_count = 0

    @property
    def evidence(self) -> list[Evidence]:

        return [
            item.model_copy(deep=True)
            for item in self._evidence
        ]

    @property
    def call_count(self) -> int:

        return self._call_count

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> Evidence:

        if self._call_count >= MAX_TOOL_CALLS:

            raise ToolExecutionError(
                "Maximum analytical tool calls reached."
            )

        self._call_count += 1

        if tool_name not in TOOL_REGISTRY:

            raise ToolExecutionError(
                f"Unsupported tool: {tool_name}"
            )

        if not isinstance(arguments, dict):

            raise ToolExecutionError(
                "Tool arguments must be a dictionary."
            )

        tool = TOOL_REGISTRY[tool_name]

        try:

            result = tool(
                self._dataframe,
                **arguments,
            )

        except (TypeError, ValueError) as exc:

            raise ToolExecutionError(
                f"Tool execution failed: {exc}"
            ) from exc

        evidence = Evidence(
            evidence_id=(
                f"EV_{len(self._evidence) + 1:03d}"
            ),
            tool_name=tool_name,
            arguments=arguments,
            result=result,
        )

        self._evidence.append(
            evidence.model_copy(deep=True)
        )

        return evidence