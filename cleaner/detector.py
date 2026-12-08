from collections import defaultdict
from typing import Any

import pandas as pd

from cleaner.profiler import (
    missing_mask,
    numeric_view,
    date_view,
)

from cleaner.schemas import (
    DatasetProfile,
    DataQualityIssue,
    IssueType,
    SemanticType,
)


def detect_issues(
    dataframe: pd.DataFrame,
    profile: DatasetProfile,
) -> list[DataQualityIssue]:

    issues: list[DataQualityIssue] = []

    def add_issue(
        issue_type: IssueType,
        column: str | None,
        affected_count: int,
        description: str,
        details: dict[str, Any] | None = None,
    ) -> None:

        if affected_count <= 0:
            return

        issues.append(
            DataQualityIssue(
                issue_id=f"ISSUE_{len(issues) + 1:03d}",
                issue_type=issue_type,
                column=column,
                affected_count=affected_count,
                description=description,
                details=details or {},
            )
        )

    # Detect exact duplicate records.
    duplicate_count = int(
        dataframe.duplicated().sum()
    )

    add_issue(
        IssueType.DUPLICATE_RECORD,
        None,
        duplicate_count,
        "Repeated identical records detected. "
        "Record identity requires investigation.",
    )

    for column_profile in profile.columns:

        column = column_profile.name

        series = dataframe[column].astype("string")

        missing = missing_mask(series)

        values = series.loc[~missing]

        semantic_type = column_profile.semantic_type

        # 1. Missing values
        add_issue(
            IssueType.MISSING_VALUE,
            column,
            int(missing.sum()),
            "Empty or whitespace-only values detected. "
            "Their business meaning requires investigation.",
        )

        # 2. Leading or trailing whitespace
        whitespace = (
            values.ne(values.str.strip())
            .fillna(False)
        )

        add_issue(
            IssueType.WHITESPACE,
            column,
            int(whitespace.sum()),
            "Leading or trailing whitespace detected.",
        )

        # 3. Inconsistent categorical representations
        if semantic_type == SemanticType.CATEGORICAL:

            groups = defaultdict(list)

            counts = values.value_counts()

            for value in counts.index:

                original = str(value)

                normalized = (
                    original.strip().casefold()
                )

                groups[normalized].append(original)

            variants = [
                group
                for group in groups.values()
                if len(group) > 1
            ]

            if variants:

                affected_count = sum(
                    int(counts[value])
                    for group in variants
                    for value in group
                )

                add_issue(
                    IssueType.INCONSISTENT_CATEGORY,
                    column,
                    affected_count,
                    "Potentially equivalent categorical "
                    "labels detected.",
                    {
                        "variant_groups": variants[:10],
                        "group_count": len(variants),
                    },
                )

        # 4. Numerical format inconsistencies
        if semantic_type == SemanticType.NUMERIC:

            numeric = numeric_view(values)

            invalid_numeric = numeric.isna()

            add_issue(
                IssueType.INCONSISTENT_FORMAT,
                column,
                int(invalid_numeric.sum()),
                "Some values could not be interpreted "
                "as finite numbers.",
                {
                    "expected_type": "numeric",
                },
            )

            # 5. Negative numerical values
            negative = numeric.lt(0).fillna(False)

            add_issue(
                IssueType.NUMERICAL_ANOMALY,
                column,
                int(negative.sum()),
                "Negative values detected. "
                "They may be valid in this dataset.",
                {
                    "anomaly_type": "negative_value",
                },
            )

            # 6. Statistical outliers using IQR
            valid_numeric = numeric.dropna()

            if len(valid_numeric) >= 4:

                q1 = float(
                    valid_numeric.quantile(0.25)
                )

                q3 = float(
                    valid_numeric.quantile(0.75)
                )

                iqr = q3 - q1

                if iqr > 0:

                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr

                    outliers = (
                        valid_numeric.lt(lower)
                        | valid_numeric.gt(upper)
                    )

                    add_issue(
                        IssueType.NUMERICAL_ANOMALY,
                        column,
                        int(outliers.sum()),
                        "Potential statistical outliers "
                        "detected using the IQR method.",
                        {
                            "anomaly_type": "iqr_outlier",
                            "lower_bound": lower,
                            "upper_bound": upper,
                        },
                    )

        # 7. Date format inconsistencies
        if semantic_type == SemanticType.DATE:

            dates = date_view(values)

            invalid_dates = dates.isna()

            add_issue(
                IssueType.INCONSISTENT_FORMAT,
                column,
                int(invalid_dates.sum()),
                "Some values could not be interpreted "
                "as supported dates.",
                {
                    "expected_type": "date",
                    "format_issue": "unparseable_date",
                },
            )

            formats = {
                "year_first_hyphen": (
                    r"\d{4}-\d{1,2}-\d{1,2}"
                ),
                "year_first_slash": (
                    r"\d{4}/\d{1,2}/\d{1,2}"
                ),
                "year_last_hyphen": (
                    r"\d{1,2}-\d{1,2}-\d{4}"
                ),
                "year_last_slash": (
                    r"\d{1,2}/\d{1,2}/\d{4}"
                ),
            }

            format_counts = {}

            for format_name, pattern in formats.items():

                count = int(
                    values.str.fullmatch(
                        pattern,
                        na=False,
                    ).sum()
                )

                if count:
                    format_counts[format_name] = count

            if len(format_counts) > 1:

                add_issue(
                    IssueType.INCONSISTENT_FORMAT,
                    column,
                    sum(format_counts.values()),
                    "Multiple date representations "
                    "detected. Date interpretation "
                    "requires investigation.",
                    {
                        "expected_type": "date",
                        "format_issue": "mixed_formats",
                        "format_counts": format_counts,
                    },
                )

    return issues