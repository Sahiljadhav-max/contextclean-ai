from collections import Counter

from cleaner.schemas import (
    DataQualityIssue,
    DatasetProfile,
    IssueComparison,
    IssueType,
    QualityComparison,
    QualitySnapshot,
)


def percentage(
    numerator: int,
    denominator: int,
) -> float:

    if denominator == 0:

        return 0.0

    return round(
        numerator / denominator * 100,
        4,
    )


def create_snapshot(
    profile: DatasetProfile,
    issues: list[DataQualityIssue],
) -> QualitySnapshot:

    total_cells = (
        profile.row_count
        * profile.column_count
    )

    issue_counts = Counter(
        issue.issue_type.value
        for issue in issues
    )

    return QualitySnapshot(
        row_count=profile.row_count,

        column_count=profile.column_count,

        total_cells=total_cells,

        missing_values=profile.total_missing_values,

        missing_percentage=percentage(
            profile.total_missing_values,
            total_cells,
        ),

        duplicate_rows=profile.duplicate_row_count,

        duplicate_percentage=percentage(
            profile.duplicate_row_count,
            profile.row_count,
        ),

        potential_issues=len(issues),

        issues_by_type=dict(issue_counts),
    )


def issue_signature(
    issue: DataQualityIssue,
) -> tuple[str, str | None, str]:

    subtype = ""

    if issue.issue_type == IssueType.NUMERICAL_ANOMALY:

        subtype = str(
            issue.details.get(
                "anomaly_type",
                "",
            )
        )

    elif issue.issue_type == IssueType.INCONSISTENT_FORMAT:

        subtype = str(
            issue.details.get(
                "expected_type",
                "",
            )
        )

        format_issue = issue.details.get(
            "format_issue",
            "",
        )

        if format_issue:

            subtype += f":{format_issue}"

    return (
        issue.issue_type.value,
        issue.column,
        subtype,
    )


def aggregate_issues(
    issues: list[DataQualityIssue],
) -> dict:

    counts = {}

    for issue in issues:

        signature = issue_signature(issue)

        counts[signature] = (
            counts.get(signature, 0)
            + issue.affected_count
        )

    return counts


def compare_issues(
    before_issues: list[DataQualityIssue],
    after_issues: list[DataQualityIssue],
) -> list[IssueComparison]:

    before = aggregate_issues(
        before_issues
    )

    after = aggregate_issues(
        after_issues
    )

    signatures = set(before) | set(after)

    results = []

    for signature in sorted(
        signatures,
        key=lambda item: (
            item[0],
            item[1] or "",
            item[2],
        ),
    ):

        before_count = before.get(
            signature,
            0,
        )

        after_count = after.get(
            signature,
            0,
        )

        if before_count == 0:

            status = "new"

        elif after_count == 0:

            status = "resolved"

        elif after_count < before_count:

            status = "reduced"

        elif after_count > before_count:

            status = "increased"

        else:

            status = "unchanged"

        issue_type, column, subtype = signature

        results.append(
            IssueComparison(
                issue_type=IssueType(issue_type),

                column=column,

                subtype=subtype,

                before_count=before_count,

                after_count=after_count,

                status=status,
            )
        )

    return results


def compare_quality(
    before_profile: DatasetProfile,
    before_issues: list[DataQualityIssue],
    after_profile: DatasetProfile,
    after_issues: list[DataQualityIssue],
) -> QualityComparison:

    before = create_snapshot(
        before_profile,
        before_issues,
    )

    after = create_snapshot(
        after_profile,
        after_issues,
    )

    return QualityComparison(
        before=before,

        after=after,

        row_difference=(
            after.row_count
            - before.row_count
        ),

        missing_value_difference=(
            after.missing_values
            - before.missing_values
        ),

        duplicate_row_difference=(
            after.duplicate_rows
            - before.duplicate_rows
        ),

        potential_issue_difference=(
            after.potential_issues
            - before.potential_issues
        ),

        issue_comparisons=compare_issues(
            before_issues,
            after_issues,
        ),
    )