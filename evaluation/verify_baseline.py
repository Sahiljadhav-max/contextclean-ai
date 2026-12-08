from cleaner.loader import load_csv

from evaluation.baseline import clean_baseline

from evaluation.benchmark_config import (
    BENCHMARK_CONFIGS,
    DIRTY_DIRECTORY,
)


def verify_baseline(name, configuration):

    path = (
        DIRTY_DIRECTORY
        / configuration["filename"]
    )

    original, _ = load_csv(
        path.read_bytes(),
        path.name,
    )

    original_snapshot = original.copy(deep=True)

    cleaned = clean_baseline(original)

    assert original.equals(
        original_snapshot
    ), "Original dataset was modified."

    assert list(cleaned.columns) == list(
        original.columns
    ), "Dataset columns were modified."

    assert cleaned.index.is_unique

    assert cleaned.index.isin(
        original.index
    ).all()

    removed_indices = original.index.difference(
        cleaned.index
    ).tolist()

    changes = []

    for row_index in cleaned.index:

        for column in cleaned.columns:

            old_value = original.at[
                row_index,
                column,
            ]

            new_value = cleaned.at[
                row_index,
                column,
            ]

            if old_value != new_value:

                changes.append({
                    "row_index": row_index,
                    "column": column,
                    "old_value": old_value,
                    "new_value": new_value,
                })

    print(f"\nDATASET: {name}")
    print("-" * 60)

    print(f"Original rows: {len(original)}")

    print(f"Cleaned rows: {len(cleaned)}")

    print(f"Removed rows: {len(removed_indices)}")

    print(f"Modified cells: {len(changes)}")

    print(f"Removed row indices: {removed_indices}")

    print("\nCell changes:")

    for change in changes:

        print(
            f"  Row {change['row_index']} | "
            f"{change['column']} | "
            f"{change['old_value']!r} -> "
            f"{change['new_value']!r}"
        )

    if not changes:

        print("  None")

    print("\nOriginal dataset unchanged: PASSED")

    print("Column preservation: PASSED")

    print("Original row index preservation: PASSED")

    return {
        "original_rows": len(original),
        "cleaned_rows": len(cleaned),
        "removed_rows": len(removed_indices),
        "modified_cells": len(changes),
    }


def main():

    totals = {
        "original_rows": 0,
        "cleaned_rows": 0,
        "removed_rows": 0,
        "modified_cells": 0,
    }

    print("CONVENTIONAL BASELINE VERIFICATION")
    print("=" * 60)

    for name, configuration in BENCHMARK_CONFIGS.items():

        result = verify_baseline(
            name,
            configuration,
        )

        for key in totals:

            totals[key] += result[key]

    print("\nBASELINE TOTALS")
    print("=" * 60)

    for key, value in totals.items():

        print(
            f"{key.replace('_', ' ').title()}: "
            f"{value}"
        )

    print("\nAll baseline executions completed.")

    print("No AI requests were made.")


if __name__ == "__main__":

    main()