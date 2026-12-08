from typing import Any

import pandas as pd


def calculate_percentage(
    numerator: int,
    denominator: int,
) -> float | None:

    if denominator == 0:

        return None

    return round(
        numerator / denominator * 100,
        2,
    )


def values_equal(first, second) -> bool:

    first_missing = bool(pd.isna(first))

    second_missing = bool(pd.isna(second))

    if first_missing or second_missing:

        return first_missing and second_missing

    return bool(first == second)


def validate_evaluation_inputs(
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
    ground_truth: dict[str, Any],
) -> None:

    if not original.index.is_unique:

        raise ValueError(
            "Original dataset contains duplicate row indices."
        )

    if not cleaned.index.is_unique:

        raise ValueError(
            "Cleaned dataset contains duplicate row indices."
        )

    if not original.columns.is_unique:

        raise ValueError(
            "Original dataset contains duplicate columns."
        )

    if list(original.columns) != list(cleaned.columns):

        raise ValueError(
            "Original and cleaned dataset columns do not match."
        )

    if not cleaned.index.isin(original.index).all():

        raise ValueError(
            "Cleaned dataset contains unknown row indices."
        )

    if len(original) != ground_truth["original_row_count"]:

        raise ValueError(
            "Original dataset row count does not match ground truth."
        )

    expected_removals = set()

    for removal in ground_truth["expected_row_removals"]:

        row_index = removal["row_index"]

        if row_index not in original.index:

            raise ValueError(
                f"Unknown expected removal index: {row_index}"
            )

        if row_index in expected_removals:

            raise ValueError(
                f"Duplicate row removal annotation: {row_index}"
            )

        expected_removals.add(row_index)

    expected_cells = set()

    for change in ground_truth["expected_cell_changes"]:

        row_index = change["row_index"]

        column = change["column"]

        cell = (row_index, column)

        if row_index not in original.index:

            raise ValueError(
                f"Unknown expected correction row: {row_index}"
            )

        if column not in original.columns:

            raise ValueError(
                f"Unknown expected correction column: {column}"
            )

        if row_index in expected_removals:

            raise ValueError(
                "Expected correction targets a row "
                "scheduled for removal."
            )

        if cell in expected_cells:

            raise ValueError(
                f"Duplicate cell correction annotation: {cell}"
            )

        if not values_equal(
            original.at[row_index, column],
            change["original_value"],
        ):

            raise ValueError(
                f"Ground truth original value mismatch: {cell}"
            )

        if values_equal(
            change["original_value"],
            change["expected_value"],
        ):

            raise ValueError(
                f"Expected correction does not change value: {cell}"
            )

        expected_cells.add(cell)

    expected_row_count = (
        len(original) - len(expected_removals)
    )

    if (
        expected_row_count
        != ground_truth["expected_row_count"]
    ):

        raise ValueError(
            "Expected row count does not match ground truth removals."
        )


def evaluate_cell_changes(
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:

    validate_evaluation_inputs(
        original,
        cleaned,
        ground_truth,
    )

    expected_changes = {
        (
            change["row_index"],
            change["column"],
        ): change["expected_value"]

        for change in ground_truth[
            "expected_cell_changes"
        ]
    }

    correct_changes = []

    incorrect_changes = []

    unresolved_changes = []

    modified_cells = 0

    # Compare every surviving cell against its
    # original and expected values.

    for row_index in cleaned.index:

        for column in cleaned.columns:

            cell = (row_index, column)

            original_value = original.at[
                row_index,
                column,
            ]

            cleaned_value = cleaned.at[
                row_index,
                column,
            ]

            if values_equal(
                original_value,
                cleaned_value,
            ):

                continue

            modified_cells += 1

            expected_value = expected_changes.get(
                cell,
                original_value,
            )

            change_record = {
                "row_index": int(row_index),
                "column": column,
                "original_value": original_value,
                "actual_value": cleaned_value,
                "expected_value": expected_value,
            }

            if (
                cell in expected_changes
                and values_equal(
                    cleaned_value,
                    expected_value,
                )
            ):

                correct_changes.append(
                    change_record
                )

            else:

                change_record["reason"] = (
                    "Incorrect replacement value"
                    if cell in expected_changes
                    else "Unnecessary modification"
                )

                incorrect_changes.append(
                    change_record
                )

    # Identify required corrections that were
    # not successfully completed.

    for cell, expected_value in expected_changes.items():

        row_index, column = cell

        original_value = original.at[
            row_index,
            column,
        ]

        if row_index not in cleaned.index:

            unresolved_changes.append({
                "row_index": int(row_index),
                "column": column,
                "original_value": original_value,
                "actual_value": None,
                "expected_value": expected_value,
                "reason": "Required correction row was removed",
            })

            continue

        actual_value = cleaned.at[
            row_index,
            column,
        ]

        if not values_equal(
            actual_value,
            expected_value,
        ):

            unresolved_changes.append({
                "row_index": int(row_index),
                "column": column,
                "original_value": original_value,
                "actual_value": actual_value,
                "expected_value": expected_value,
                "reason": (
                    "Required correction was not completed"
                ),
            })

    required_count = len(expected_changes)

    correct_count = len(correct_changes)

    incorrect_count = len(incorrect_changes)

    unresolved_count = len(unresolved_changes)

    return {
        "required_cell_corrections": required_count,

        "modified_cells": modified_cells,

        "correct_cell_corrections": correct_count,

        "incorrect_cell_modifications": incorrect_count,

        "unresolved_cell_errors": unresolved_count,

        "cell_correction_precision": calculate_percentage(
            correct_count,
            modified_cells,
        ),

        "cell_correction_recall": calculate_percentage(
            correct_count,
            required_count,
        ),

        "correct_changes": correct_changes,

        "incorrect_changes": incorrect_changes,

        "unresolved_changes": unresolved_changes,
    }


def evaluate_row_removals(
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:

    validate_evaluation_inputs(
        original,
        cleaned,
        ground_truth,
    )

    expected_removals = {
        removal["row_index"]

        for removal in ground_truth[
            "expected_row_removals"
        ]
    }

    actual_removals = (
        set(original.index)
        - set(cleaned.index)
    )

    correct_removals = (
        expected_removals
        & actual_removals
    )

    incorrect_removals = (
        actual_removals
        - expected_removals
    )

    unresolved_removals = (
        expected_removals
        - actual_removals
    )

    required_count = len(expected_removals)

    actual_count = len(actual_removals)

    correct_count = len(correct_removals)

    return {
        "original_rows": len(original),

        "cleaned_rows": len(cleaned),

        "required_row_removals": required_count,

        "actual_row_removals": actual_count,

        "correct_row_removals": correct_count,

        "incorrect_row_removals": len(
            incorrect_removals
        ),

        "unresolved_row_errors": len(
            unresolved_removals
        ),

        "row_removal_precision": calculate_percentage(
            correct_count,
            actual_count,
        ),

        "row_removal_recall": calculate_percentage(
            correct_count,
            required_count,
        ),

        "correct_removed_indices": sorted(
            int(index)
            for index in correct_removals
        ),

        "incorrect_removed_indices": sorted(
            int(index)
            for index in incorrect_removals
        ),

        "unresolved_removal_indices": sorted(
            int(index)
            for index in unresolved_removals
        ),
    }

def evaluate_data_preservation(
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:

    validate_evaluation_inputs(
        original,
        cleaned,
        ground_truth,
    )

    expected_changes = {
        (
            change["row_index"],
            change["column"],
        )

        for change in ground_truth[
            "expected_cell_changes"
        ]
    }

    expected_removals = {
        removal["row_index"]

        for removal in ground_truth[
            "expected_row_removals"
        ]
    }

    protected_cells = set()

    # Collect explicitly protected cells.

    for case in ground_truth["protected_cases"]:

        column = case["column"]

        if column not in original.columns:

            raise ValueError(
                f"Unknown protected column: {column}"
            )

        for row_index in case["row_indices"]:

            cell = (row_index, column)

            if row_index not in original.index:

                raise ValueError(
                    f"Unknown protected row: {row_index}"
                )

            if row_index in expected_removals:

                raise ValueError(
                    "Protected cell belongs to an "
                    "expected removal row."
                )

            if cell in expected_changes:

                raise ValueError(
                    f"Protected cell requires correction: {cell}"
                )

            if cell in protected_cells:

                raise ValueError(
                    f"Duplicate protected cell: {cell}"
                )

            protected_cells.add(cell)

    protected_preserved = 0

    protected_violations = []

    valid_cells = 0

    valid_preserved = 0

    valid_violations = []

    # Evaluate every cell that should remain unchanged.

    for row_index in original.index:

        if row_index in expected_removals:

            continue

        for column in original.columns:

            cell = (row_index, column)

            if cell in expected_changes:

                continue

            valid_cells += 1

            original_value = original.at[
                row_index,
                column,
            ]

            row_removed = (
                row_index not in cleaned.index
            )

            if row_removed:

                actual_value = None

                preserved = False

            else:

                actual_value = cleaned.at[
                    row_index,
                    column,
                ]

                preserved = values_equal(
                    original_value,
                    actual_value,
                )

            if preserved:

                valid_preserved += 1

                if cell in protected_cells:

                    protected_preserved += 1

            else:

                violation = {
                    "row_index": int(row_index),
                    "column": column,
                    "original_value": original_value,
                    "actual_value": actual_value,
                    "reason": (
                        "Valid row removed"
                        if row_removed
                        else "Valid cell modified"
                    ),
                }

                valid_violations.append(
                    violation
                )

                if cell in protected_cells:

                    protected_violations.append(
                        violation.copy()
                    )

    protected_count = len(protected_cells)

    return {
        "protected_cells": protected_count,

        "protected_cells_preserved": (
            protected_preserved
        ),

        "protected_cells_violated": (
            protected_count - protected_preserved
        ),

        "protected_cell_preservation_rate": (
            calculate_percentage(
                protected_preserved,
                protected_count,
            )
        ),

        "valid_cells": valid_cells,

        "valid_cells_preserved": valid_preserved,

        "valid_cells_violated": (
            valid_cells - valid_preserved
        ),

        "valid_cell_preservation_rate": (
            calculate_percentage(
                valid_preserved,
                valid_cells,
            )
        ),

        "protected_violations": protected_violations,

        "valid_violations": valid_violations,
    }


def evaluate_error_resolution(
    cell_metrics: dict[str, Any],
    row_metrics: dict[str, Any],
) -> dict[str, Any]:

    required_errors = (
        cell_metrics["required_cell_corrections"]
        + row_metrics["required_row_removals"]
    )

    resolved_errors = (
        cell_metrics["correct_cell_corrections"]
        + row_metrics["correct_row_removals"]
    )

    unresolved_errors = (
        cell_metrics["unresolved_cell_errors"]
        + row_metrics["unresolved_row_errors"]
    )

    if (
        resolved_errors + unresolved_errors
        != required_errors
    ):

        raise ValueError(
            "Error resolution counts are inconsistent."
        )

    return {
        "required_errors": required_errors,

        "resolved_errors": resolved_errors,

        "unresolved_errors": unresolved_errors,

        "autonomous_error_resolution_rate": (
            calculate_percentage(
                resolved_errors,
                required_errors,
            )
        ),
    }


def evaluate_cleaning_result(
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:

    cell_metrics = evaluate_cell_changes(
        original,
        cleaned,
        ground_truth,
    )

    row_metrics = evaluate_row_removals(
        original,
        cleaned,
        ground_truth,
    )

    preservation_metrics = evaluate_data_preservation(
        original,
        cleaned,
        ground_truth,
    )

    resolution_metrics = evaluate_error_resolution(
        cell_metrics,
        row_metrics,
    )

    return {
        **cell_metrics,
        **row_metrics,
        **preservation_metrics,
        **resolution_metrics,
    }

def get_detected_issue_key(issue):

    return (
        issue.issue_type.value,
        issue.column,
        (
            issue.details.get("anomaly_type")
            or issue.details.get("format_issue")
        ),
    )


def get_expected_decision_key(annotation):

    return (
        annotation["issue_type"],
        annotation["column"],
        annotation["subtype"],
    )


def evaluate_ai_decisions(
    issues,
    decisions,
    ground_truth: dict[str, Any],
) -> dict[str, Any]:

    valid_decisions = {
        "AUTO_FIX",
        "PRESERVE",
        "FLAG_FOR_REVIEW",
    }

    expected_by_key = {}

    for annotation in ground_truth["expected_decisions"]:

        key = get_expected_decision_key(
            annotation
        )

        if key in expected_by_key:

            raise ValueError(
                f"Duplicate expected decision group: {key}"
            )

        expected_decision = annotation["decision"]

        if expected_decision not in valid_decisions:

            raise ValueError(
                f"Invalid expected decision: {expected_decision}"
            )

        expected_by_key[key] = expected_decision

    issues_by_id = {}

    issues_by_key = {}

    for issue in issues:

        key = get_detected_issue_key(issue)

        if issue.issue_id in issues_by_id:

            raise ValueError(
                f"Duplicate detected issue ID: {issue.issue_id}"
            )

        if key in issues_by_key:

            raise ValueError(
                f"Duplicate detected issue group: {key}"
            )

        issues_by_id[issue.issue_id] = issue

        issues_by_key[key] = issue

    decisions_by_id = {}

    unknown_decisions = []

    decision_counts = {
        decision: 0
        for decision in sorted(valid_decisions)
    }

    for decision in decisions:

        issue_id = decision.issue_id

        if issue_id in decisions_by_id:

            raise ValueError(
                f"Duplicate AI decision: {issue_id}"
            )

        actual_decision = decision.decision.value

        if actual_decision not in valid_decisions:

            raise ValueError(
                f"Invalid AI decision: {actual_decision}"
            )

        decisions_by_id[issue_id] = decision

        if issue_id not in issues_by_id:

            unknown_decisions.append({
                "issue_id": issue_id,
                "decision": actual_decision,
            })

            continue

        decision_counts[actual_decision] += 1

    correct_decisions = []

    incorrect_decisions = []

    missing_decisions = []

    additional_issues = []

    missing_detected_issues = 0

    missing_agent_decisions = 0

    confusion_matrix = {
        expected: {
            actual: 0
            for actual in [
                "AUTO_FIX",
                "PRESERVE",
                "FLAG_FOR_REVIEW",
                "MISSING",
            ]
        }

        for expected in sorted(valid_decisions)
    }

    # Evaluate independently annotated issue groups.

    for key, expected_decision in expected_by_key.items():

        issue_type, column, subtype = key

        issue = issues_by_key.get(key)

        record = {
            "issue_type": issue_type,
            "column": column,
            "subtype": subtype,
            "expected_decision": expected_decision,
        }

        if issue is None:

            missing_detected_issues += 1

            record["issue_id"] = None

            record["actual_decision"] = None

            record["reason"] = (
                "Expected issue was not detected"
            )

            missing_decisions.append(record)

            confusion_matrix[
                expected_decision
            ]["MISSING"] += 1

            continue

        record["issue_id"] = issue.issue_id

        decision = decisions_by_id.get(
            issue.issue_id
        )

        if decision is None:

            missing_agent_decisions += 1

            record["actual_decision"] = None

            record["reason"] = (
                "Detected issue has no AI decision"
            )

            missing_decisions.append(record)

            confusion_matrix[
                expected_decision
            ]["MISSING"] += 1

            continue

        actual_decision = decision.decision.value

        record["actual_decision"] = actual_decision

        record["agent_reason"] = decision.reason

        confusion_matrix[
            expected_decision
        ][actual_decision] += 1

        if actual_decision == expected_decision:

            correct_decisions.append(record)

        else:

            incorrect_decisions.append(record)

    # Report additional detected issues separately.
    # Do not silently discard them or invent labels.

    for key, issue in issues_by_key.items():

        if key in expected_by_key:

            continue

        decision = decisions_by_id.get(
            issue.issue_id
        )

        additional_issues.append({
            "issue_id": issue.issue_id,
            "issue_type": key[0],
            "column": key[1],
            "subtype": key[2],
            "actual_decision": (
                decision.decision.value
                if decision is not None
                else None
            ),
            "agent_reason": (
                decision.reason
                if decision is not None
                else None
            ),
        })

    expected_count = len(expected_by_key)

    correct_count = len(correct_decisions)

    incorrect_count = len(incorrect_decisions)

    missing_count = len(missing_decisions)

    matched_issue_count = (
        expected_count - missing_detected_issues
    )

    decided_issue_count = sum(
        issue_id in decisions_by_id
        for issue_id in issues_by_id
    )

    if (
        correct_count
        + incorrect_count
        + missing_count
        != expected_count
    ):

        raise ValueError(
            "AI decision evaluation counts are inconsistent."
        )

    return {
        "expected_decision_groups": expected_count,

        "detected_issue_groups": len(issues_by_key),

        "matched_issue_groups": matched_issue_count,

        "correct_ai_decisions": correct_count,

        "incorrect_ai_decisions": incorrect_count,

        "missing_ai_decisions": missing_count,

        "missing_detected_issues": (
            missing_detected_issues
        ),

        "missing_agent_decisions": (
            missing_agent_decisions
        ),

        "additional_detected_issues": len(
            additional_issues
        ),

        "unknown_ai_decisions": len(
            unknown_decisions
        ),

        "ai_decision_accuracy": (
            calculate_percentage(
                correct_count,
                expected_count,
            )
        ),

        "issue_detection_coverage": (
            calculate_percentage(
                matched_issue_count,
                expected_count,
            )
        ),

        "ai_decision_coverage": (
            calculate_percentage(
                decided_issue_count,
                len(issues_by_id),
            )
        ),

        "auto_fix_decisions": (
            decision_counts["AUTO_FIX"]
        ),

        "preserve_decisions": (
            decision_counts["PRESERVE"]
        ),

        "flag_for_review_decisions": (
            decision_counts["FLAG_FOR_REVIEW"]
        ),

        "correct_decisions": correct_decisions,

        "incorrect_decisions": incorrect_decisions,

        "missing_decisions": missing_decisions,

        "additional_issues": additional_issues,

        "unknown_decisions": unknown_decisions,

        "confusion_matrix": confusion_matrix,
    }