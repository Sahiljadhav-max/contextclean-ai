import json

from cleaner.loader import load_csv

from evaluation.baseline import clean_baseline

from evaluation.metrics import (
    calculate_percentage,
    evaluate_cleaning_result,
)

from evaluation.benchmark_config import (
    BENCHMARK_CONFIGS,
    DIRTY_DIRECTORY,
    GROUND_TRUTH_DIRECTORY,
)


COUNT_FIELDS = [
    "original_rows",
    "cleaned_rows",
    "required_cell_corrections",
    "modified_cells",
    "correct_cell_corrections",
    "incorrect_cell_modifications",
    "unresolved_cell_errors",
    "required_row_removals",
    "actual_row_removals",
    "correct_row_removals",
    "incorrect_row_removals",
    "unresolved_row_errors",
    "protected_cells",
    "protected_cells_preserved",
    "protected_cells_violated",
    "valid_cells",
    "valid_cells_preserved",
    "valid_cells_violated",
    "required_errors",
    "resolved_errors",
    "unresolved_errors",
]


PERCENTAGE_FIELDS = {
    "cell_correction_precision": (
        "correct_cell_corrections",
        "modified_cells",
    ),

    "cell_correction_recall": (
        "correct_cell_corrections",
        "required_cell_corrections",
    ),

    "row_removal_precision": (
        "correct_row_removals",
        "actual_row_removals",
    ),

    "row_removal_recall": (
        "correct_row_removals",
        "required_row_removals",
    ),

    "protected_cell_preservation_rate": (
        "protected_cells_preserved",
        "protected_cells",
    ),

    "valid_cell_preservation_rate": (
        "valid_cells_preserved",
        "valid_cells",
    ),

    "autonomous_error_resolution_rate": (
        "resolved_errors",
        "required_errors",
    ),
}


def print_metrics(metrics):

    for key, value in metrics.items():

        if isinstance(value, list):

            continue

        label = key.replace("_", " ").title()

        if value is None:

            print(f"{label}: N/A")

        elif key in PERCENTAGE_FIELDS:

            print(f"{label}: {value:.2f}%")

        else:

            print(f"{label}: {value}")


def verify_metric_consistency(metrics):

    checks = [
        (
            "modified_cells",
            "correct_cell_corrections",
            "incorrect_cell_modifications",
        ),

        (
            "required_cell_corrections",
            "correct_cell_corrections",
            "unresolved_cell_errors",
        ),

        (
            "actual_row_removals",
            "correct_row_removals",
            "incorrect_row_removals",
        ),

        (
            "required_row_removals",
            "correct_row_removals",
            "unresolved_row_errors",
        ),

        (
            "protected_cells",
            "protected_cells_preserved",
            "protected_cells_violated",
        ),

        (
            "valid_cells",
            "valid_cells_preserved",
            "valid_cells_violated",
        ),

        (
            "required_errors",
            "resolved_errors",
            "unresolved_errors",
        ),
    ]

    for total, first, second in checks:

        assert (
            metrics[total]
            == metrics[first] + metrics[second]
        ), f"Inconsistent metric: {total}"

    assert (
        metrics["protected_cells"]
        <= metrics["valid_cells"]
    )

    assert (
        metrics["protected_cells_preserved"]
        <= metrics["valid_cells_preserved"]
    )

    assert (
        metrics["protected_cells_violated"]
        <= metrics["valid_cells_violated"]
    )


def main():

    totals = {
        field: 0
        for field in COUNT_FIELDS
    }

    print("BASELINE METRICS VERIFICATION")

    print("=" * 60)

    for name, configuration in BENCHMARK_CONFIGS.items():

        dataset_path = (
            DIRTY_DIRECTORY
            / configuration["filename"]
        )

        truth_path = (
            GROUND_TRUTH_DIRECTORY
            / f"{name}.json"
        )

        ground_truth = json.loads(
            truth_path.read_text(
                encoding="utf-8"
            )
        )

        original, _ = load_csv(
            dataset_path.read_bytes(),
            dataset_path.name,
        )

        original_snapshot = original.copy(
            deep=True
        )

        cleaned = clean_baseline(original)

        cleaned_snapshot = cleaned.copy(
            deep=True
        )

        metrics = evaluate_cleaning_result(
            original,
            cleaned,
            ground_truth,
        )

        assert original.equals(
            original_snapshot
        ), "Evaluation modified the original dataset."

        assert cleaned.equals(
            cleaned_snapshot
        ), "Evaluation modified the cleaned dataset."

        verify_metric_consistency(metrics)

        print(f"\nDATASET: {name}")

        print("-" * 60)

        print_metrics(metrics)

        print("\nMetric consistency: PASSED")

        for field in COUNT_FIELDS:

            totals[field] += metrics[field]

    for field, count_fields in PERCENTAGE_FIELDS.items():

        numerator, denominator = count_fields

        totals[field] = calculate_percentage(
            totals[numerator],
            totals[denominator],
        )

    verify_metric_consistency(totals)

    print("\nOVERALL BASELINE METRICS")

    print("=" * 60)

    print_metrics(totals)

    print("\nAll metric consistency checks passed.")

    print("Original and cleaned datasets unchanged.")

    print("No AI requests were made.")


if __name__ == "__main__":

    main()