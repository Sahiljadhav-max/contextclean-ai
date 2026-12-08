import pytest
import pandas as pd

from types import SimpleNamespace
from pandas.testing import assert_frame_equal

from cleaner.schemas import (
    DecisionType,
    IssueType,
)

from evaluation.metrics import (
    calculate_percentage,
    values_equal,
    validate_evaluation_inputs,
    evaluate_cell_changes,
    evaluate_row_removals,
    evaluate_data_preservation,
    evaluate_error_resolution,
    evaluate_cleaning_result,
    evaluate_ai_decisions,
)


@pytest.fixture
def original():

    return pd.DataFrame({
        "order_id": ["001", "002", "001"],
        "status": [
            "Completed",
            "completed",
            "Completed",
        ],
        "amount": ["100", "-50", "100"],
    })


@pytest.fixture
def ground_truth():

    return {
        "original_row_count": 3,

        "expected_row_count": 2,

        "expected_cell_changes": [
            {
                "row_index": 1,
                "column": "status",
                "original_value": "completed",
                "expected_value": "Completed",
            }
        ],

        "expected_row_removals": [
            {
                "row_index": 2,
                "duplicate_of": 0,
            }
        ],

        "protected_cases": [
            {
                "row_indices": [1],
                "column": "amount",
            }
        ],

        "expected_decisions": [
            {
                "issue_type": "inconsistent_category",
                "column": "status",
                "subtype": None,
                "decision": "AUTO_FIX",
            },
            {
                "issue_type": "numerical_anomaly",
                "column": "amount",
                "subtype": "negative_value",
                "decision": "PRESERVE",
            },
        ],
    }


@pytest.fixture
def issues():

    return [
        SimpleNamespace(
            issue_id="ISSUE_001",
            issue_type=IssueType.INCONSISTENT_CATEGORY,
            column="status",
            details={},
        ),

        SimpleNamespace(
            issue_id="ISSUE_002",
            issue_type=IssueType.NUMERICAL_ANOMALY,
            column="amount",
            details={
                "anomaly_type": "negative_value",
            },
        ),
    ]


def make_decision(issue_id, decision):

    return SimpleNamespace(
        issue_id=issue_id,
        decision=DecisionType(decision),
        reason="Synthetic test decision.",
    )


# Percentage and value comparison tests


def test_percentage_calculation():

    assert calculate_percentage(1, 3) == 33.33


def test_zero_denominator():

    assert calculate_percentage(0, 0) is None


def test_exact_value_comparison():

    assert values_equal("100", "100")

    assert not values_equal("100", "100.0")


def test_missing_value_comparison():

    assert values_equal(None, pd.NA)

    assert not values_equal(None, "")


# Cell-level evaluation tests


def test_correct_cell_correction(
    original,
    ground_truth,
):

    cleaned = original.copy()

    cleaned.at[1, "status"] = "Completed"

    result = evaluate_cell_changes(
        original,
        cleaned,
        ground_truth,
    )

    assert result["correct_cell_corrections"] == 1

    assert result["incorrect_cell_modifications"] == 0

    assert result["unresolved_cell_errors"] == 0

    assert result["cell_correction_precision"] == 100

    assert result["cell_correction_recall"] == 100


def test_incorrect_replacement(
    original,
    ground_truth,
):

    cleaned = original.copy()

    cleaned.at[1, "status"] = "Cancelled"

    result = evaluate_cell_changes(
        original,
        cleaned,
        ground_truth,
    )

    assert result["correct_cell_corrections"] == 0

    assert result["incorrect_cell_modifications"] == 1

    assert result["unresolved_cell_errors"] == 1


def test_unnecessary_modification(
    original,
    ground_truth,
):

    cleaned = original.copy()

    cleaned.at[1, "amount"] = "50"

    result = evaluate_cell_changes(
        original,
        cleaned,
        ground_truth,
    )

    assert result["incorrect_cell_modifications"] == 1

    assert result["unresolved_cell_errors"] == 1


def test_no_cell_modifications(
    original,
    ground_truth,
):

    result = evaluate_cell_changes(
        original,
        original.copy(),
        ground_truth,
    )

    assert result["modified_cells"] == 0

    assert result["unresolved_cell_errors"] == 1

    assert result["cell_correction_precision"] is None

    assert result["cell_correction_recall"] == 0


def test_required_correction_row_deleted(
    original,
    ground_truth,
):

    cleaned = original.drop(index=1)

    result = evaluate_cell_changes(
        original,
        cleaned,
        ground_truth,
    )

    assert result["correct_cell_corrections"] == 0

    assert result["unresolved_cell_errors"] == 1

    assert result["modified_cells"] == 0


# Row-level evaluation tests


def test_correct_row_removal(
    original,
    ground_truth,
):

    cleaned = original.drop(index=2)

    result = evaluate_row_removals(
        original,
        cleaned,
        ground_truth,
    )

    assert result["correct_row_removals"] == 1

    assert result["incorrect_row_removals"] == 0

    assert result["unresolved_row_errors"] == 0

    assert result["row_removal_precision"] == 100

    assert result["row_removal_recall"] == 100


def test_incorrect_row_removal(
    original,
    ground_truth,
):

    cleaned = original.drop(index=0)

    result = evaluate_row_removals(
        original,
        cleaned,
        ground_truth,
    )

    assert result["correct_row_removals"] == 0

    assert result["incorrect_row_removals"] == 1

    assert result["unresolved_row_errors"] == 1


def test_no_row_removals(
    original,
    ground_truth,
):

    result = evaluate_row_removals(
        original,
        original.copy(),
        ground_truth,
    )

    assert result["actual_row_removals"] == 0

    assert result["unresolved_row_errors"] == 1

    assert result["row_removal_precision"] is None

    assert result["row_removal_recall"] == 0


# Preservation tests


def test_complete_data_preservation(
    original,
    ground_truth,
):

    cleaned = original.drop(index=2).copy()

    cleaned.at[1, "status"] = "Completed"

    result = evaluate_data_preservation(
        original,
        cleaned,
        ground_truth,
    )

    assert result["protected_cells"] == 1

    assert result["protected_cells_preserved"] == 1

    assert result["valid_cells"] == 5

    assert result["valid_cells_preserved"] == 5

    assert result["protected_cell_preservation_rate"] == 100

    assert result["valid_cell_preservation_rate"] == 100


def test_protected_cell_violation(
    original,
    ground_truth,
):

    cleaned = original.copy()

    cleaned.at[1, "amount"] = "50"

    result = evaluate_data_preservation(
        original,
        cleaned,
        ground_truth,
    )

    assert result["protected_cells_violated"] == 1

    assert result["valid_cells_violated"] == 1

    assert result["protected_cell_preservation_rate"] == 0


def test_unannotated_valid_cell_violation(
    original,
    ground_truth,
):

    cleaned = original.copy()

    cleaned.at[0, "amount"] = "500"

    result = evaluate_data_preservation(
        original,
        cleaned,
        ground_truth,
    )

    assert result["protected_cells_violated"] == 0

    assert result["valid_cells_violated"] == 1


def test_valid_row_deletion_penalty(
    original,
    ground_truth,
):

    cleaned = original.drop(index=0)

    result = evaluate_data_preservation(
        original,
        cleaned,
        ground_truth,
    )

    assert result["valid_cells_violated"] == 3


def test_protected_row_deletion_penalty(
    original,
    ground_truth,
):

    cleaned = original.drop(index=1)

    result = evaluate_data_preservation(
        original,
        cleaned,
        ground_truth,
    )

    assert result["protected_cells_violated"] == 1

    assert result["valid_cells_violated"] == 2


def test_expected_duplicate_removal_not_penalized(
    original,
    ground_truth,
):

    cleaned = original.drop(index=2)

    result = evaluate_data_preservation(
        original,
        cleaned,
        ground_truth,
    )

    assert result["valid_cells_violated"] == 0

    assert result["protected_cells_violated"] == 0


# Combined evaluation tests


def test_complete_error_resolution(
    original,
    ground_truth,
):

    cleaned = original.drop(index=2).copy()

    cleaned.at[1, "status"] = "Completed"

    result = evaluate_cleaning_result(
        original,
        cleaned,
        ground_truth,
    )

    assert result["required_errors"] == 2

    assert result["resolved_errors"] == 2

    assert result["unresolved_errors"] == 0

    assert result["autonomous_error_resolution_rate"] == 100


def test_partial_error_resolution(
    original,
    ground_truth,
):

    cleaned = original.drop(index=2)

    result = evaluate_cleaning_result(
        original,
        cleaned,
        ground_truth,
    )

    assert result["resolved_errors"] == 1

    assert result["unresolved_errors"] == 1

    assert result["autonomous_error_resolution_rate"] == 50


def test_evaluation_does_not_modify_data(
    original,
    ground_truth,
):

    cleaned = original.drop(index=2).copy()

    cleaned.at[1, "status"] = "Completed"

    original_snapshot = original.copy(deep=True)

    cleaned_snapshot = cleaned.copy(deep=True)

    evaluate_cleaning_result(
        original,
        cleaned,
        ground_truth,
    )

    assert_frame_equal(
        original,
        original_snapshot,
    )

    assert_frame_equal(
        cleaned,
        cleaned_snapshot,
    )


# Input validation tests


def test_unknown_row_index_rejected(
    original,
    ground_truth,
):

    cleaned = original.copy()

    cleaned.index = [0, 1, 99]

    with pytest.raises(ValueError):

        validate_evaluation_inputs(
            original,
            cleaned,
            ground_truth,
        )


def test_changed_columns_rejected(
    original,
    ground_truth,
):

    cleaned = original.drop(
        columns=["amount"]
    )

    with pytest.raises(ValueError):

        validate_evaluation_inputs(
            original,
            cleaned,
            ground_truth,
        )


def test_duplicate_indices_rejected(
    original,
    ground_truth,
):

    cleaned = original.copy()

    cleaned.index = [0, 0, 1]

    with pytest.raises(ValueError):

        validate_evaluation_inputs(
            original,
            cleaned,
            ground_truth,
        )


def test_ground_truth_value_mismatch(
    original,
    ground_truth,
):

    ground_truth[
        "expected_cell_changes"
    ][0]["original_value"] = "Invalid"

    with pytest.raises(ValueError):

        validate_evaluation_inputs(
            original,
            original.copy(),
            ground_truth,
        )


def test_duplicate_correction_annotation(
    original,
    ground_truth,
):

    ground_truth["expected_cell_changes"].append(
        ground_truth["expected_cell_changes"][0].copy()
    )

    with pytest.raises(ValueError):

        validate_evaluation_inputs(
            original,
            original.copy(),
            ground_truth,
        )


def test_protected_correction_conflict(
    original,
    ground_truth,
):

    ground_truth["protected_cases"].append({
        "row_indices": [1],
        "column": "status",
    })

    with pytest.raises(ValueError):

        evaluate_data_preservation(
            original,
            original.copy(),
            ground_truth,
        )


# AI decision evaluation tests


def test_correct_ai_decisions(
    issues,
    ground_truth,
):

    decisions = [
        make_decision(
            "ISSUE_001",
            "AUTO_FIX",
        ),
        make_decision(
            "ISSUE_002",
            "PRESERVE",
        ),
    ]

    result = evaluate_ai_decisions(
        issues,
        decisions,
        ground_truth,
    )

    assert result["correct_ai_decisions"] == 2

    assert result["ai_decision_accuracy"] == 100


def test_incorrect_ai_decision(
    issues,
    ground_truth,
):

    decisions = [
        make_decision(
            "ISSUE_001",
            "AUTO_FIX",
        ),
        make_decision(
            "ISSUE_002",
            "AUTO_FIX",
        ),
    ]

    result = evaluate_ai_decisions(
        issues,
        decisions,
        ground_truth,
    )

    assert result["correct_ai_decisions"] == 1

    assert result["incorrect_ai_decisions"] == 1

    assert result["ai_decision_accuracy"] == 50

    assert (
        result["confusion_matrix"]
        ["PRESERVE"]["AUTO_FIX"] == 1
    )


def test_missing_ai_decision(
    issues,
    ground_truth,
):

    decisions = [
        make_decision(
            "ISSUE_001",
            "AUTO_FIX",
        ),
    ]

    result = evaluate_ai_decisions(
        issues,
        decisions,
        ground_truth,
    )

    assert result["missing_ai_decisions"] == 1

    assert result["missing_agent_decisions"] == 1

    assert result["ai_decision_accuracy"] == 50


def test_missing_detected_issue(
    issues,
    ground_truth,
):

    decisions = [
        make_decision(
            "ISSUE_001",
            "AUTO_FIX",
        ),
    ]

    result = evaluate_ai_decisions(
        issues[:1],
        decisions,
        ground_truth,
    )

    assert result["missing_detected_issues"] == 1

    assert result["issue_detection_coverage"] == 50

    assert result["ai_decision_accuracy"] == 50


def test_additional_detected_issue(
    issues,
    ground_truth,
):

    issues.append(
        SimpleNamespace(
            issue_id="ISSUE_003",
            issue_type=IssueType.NUMERICAL_ANOMALY,
            column="amount",
            details={
                "anomaly_type": "iqr_outlier",
            },
        )
    )

    decisions = [
        make_decision("ISSUE_001", "AUTO_FIX"),
        make_decision("ISSUE_002", "PRESERVE"),
        make_decision("ISSUE_003", "FLAG_FOR_REVIEW"),
    ]

    result = evaluate_ai_decisions(
        issues,
        decisions,
        ground_truth,
    )

    assert result["additional_detected_issues"] == 1

    assert result["expected_decision_groups"] == 2

    assert result["ai_decision_accuracy"] == 100


def test_unknown_ai_decision(
    issues,
    ground_truth,
):

    decisions = [
        make_decision("ISSUE_001", "AUTO_FIX"),
        make_decision("ISSUE_002", "PRESERVE"),
        make_decision("UNKNOWN", "AUTO_FIX"),
    ]

    result = evaluate_ai_decisions(
        issues,
        decisions,
        ground_truth,
    )

    assert result["unknown_ai_decisions"] == 1

    assert result["correct_ai_decisions"] == 2

    assert result["auto_fix_decisions"] == 1


def test_duplicate_ai_decision_rejected(
    issues,
    ground_truth,
):

    decisions = [
        make_decision("ISSUE_001", "AUTO_FIX"),
        make_decision("ISSUE_001", "PRESERVE"),
    ]

    with pytest.raises(ValueError):

        evaluate_ai_decisions(
            issues,
            decisions,
            ground_truth,
        )


def test_duplicate_detected_issue_rejected(
    issues,
    ground_truth,
):

    issues.append(issues[0])

    with pytest.raises(ValueError):

        evaluate_ai_decisions(
            issues,
            [],
            ground_truth,
        )


def test_duplicate_expected_decision_rejected(
    issues,
    ground_truth,
):

    ground_truth["expected_decisions"].append(
        ground_truth["expected_decisions"][0].copy()
    )

    with pytest.raises(ValueError):

        evaluate_ai_decisions(
            issues,
            [],
            ground_truth,
        )


def test_no_expected_errors(
    original,
    ground_truth,
):

    ground_truth["expected_cell_changes"] = []

    ground_truth["expected_row_removals"] = []

    ground_truth["expected_row_count"] = len(original)

    result = evaluate_cleaning_result(
        original,
        original.copy(),
        ground_truth,
    )

    assert result["required_errors"] == 0

    assert result["resolved_errors"] == 0

    assert result["autonomous_error_resolution_rate"] is None


def test_inconsistent_resolution_counts():

    cell_metrics = {
        "required_cell_corrections": 2,
        "correct_cell_corrections": 1,
        "unresolved_cell_errors": 0,
    }

    row_metrics = {
        "required_row_removals": 0,
        "correct_row_removals": 0,
        "unresolved_row_errors": 0,
    }

    with pytest.raises(ValueError):

        evaluate_error_resolution(
            cell_metrics,
            row_metrics,
        )