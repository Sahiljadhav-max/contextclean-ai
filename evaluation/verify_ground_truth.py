import json
from pathlib import Path

from cleaner.loader import load_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DIRTY_DIRECTORY = PROJECT_ROOT / "datasets" / "dirty"

GROUND_TRUTH_DIRECTORY = (
    PROJECT_ROOT / "datasets" / "ground_truth"
)


def verify_ground_truth(path):

    truth = json.loads(
        path.read_text(encoding="utf-8")
    )

    dataset_path = (
        DIRTY_DIRECTORY / truth["dataset"]
    )

    dataframe, _ = load_csv(
        dataset_path.read_bytes(),
        dataset_path.name,
    )

    assert len(dataframe) == truth["original_row_count"]

    removed_indices = set()

    changed_cells = set()

    protected_cells = set()

    # Verify expected row removals.

    for removal in truth["expected_row_removals"]:

        row_index = removal["row_index"]

        duplicate_of = removal["duplicate_of"]

        assert row_index in dataframe.index

        assert duplicate_of in dataframe.index

        assert row_index != duplicate_of

        assert row_index not in removed_indices

        assert dataframe.loc[row_index].equals(
            dataframe.loc[duplicate_of]
        ), f"Invalid duplicate annotation: {row_index}"

        removed_indices.add(row_index)

    for removal in truth["expected_row_removals"]:

        assert (
            removal["duplicate_of"] not in removed_indices
        )

    # Verify expected cell corrections.

    for change in truth["expected_cell_changes"]:

        row_index = change["row_index"]

        column = change["column"]

        cell = (row_index, column)

        assert row_index in dataframe.index

        assert column in dataframe.columns

        assert row_index not in removed_indices

        assert cell not in changed_cells

        actual_value = dataframe.at[row_index, column]

        assert actual_value == change["original_value"], (
            f"Original value mismatch: "
            f"{row_index}, {column}, "
            f"expected {change['original_value']!r}, "
            f"found {actual_value!r}"
        )

        assert (
            change["original_value"]
            != change["expected_value"]
        )

        changed_cells.add(cell)

    # Verify protected cells.

    for case in truth["protected_cases"]:

        column = case["column"]

        assert column in dataframe.columns

        for row_index in case["row_indices"]:

            cell = (row_index, column)

            assert row_index in dataframe.index

            assert row_index not in removed_indices

            assert cell not in changed_cells

            assert cell not in protected_cells

            protected_cells.add(cell)

    # Verify expected dataset dimensions.

    expected_rows = (
        len(dataframe) - len(removed_indices)
    )

    assert expected_rows == truth["expected_row_count"]

    # Verify decision annotations.

    decision_keys = set()

    valid_decisions = {
        "AUTO_FIX",
        "PRESERVE",
        "FLAG_FOR_REVIEW",
    }

    for decision in truth["expected_decisions"]:

        key = (
            decision["issue_type"],
            decision["column"],
            decision["subtype"],
        )

        assert key not in decision_keys

        assert decision["decision"] in valid_decisions

        if decision["column"] is not None:

            assert decision["column"] in dataframe.columns

        decision_keys.add(key)

    return {
        "dataset": truth["dataset"],
        "original_rows": len(dataframe),
        "expected_rows": expected_rows,
        "cell_changes": len(changed_cells),
        "row_removals": len(removed_indices),
        "protected_cells": len(protected_cells),
        "expected_decisions": len(decision_keys),
    }


def main():

    files = sorted(
        GROUND_TRUTH_DIRECTORY.glob(
            "benchmark_*.json"
        )
    )

    assert len(files) == 3, (
        "Expected three benchmark ground truth files."
    )

    results = []

    print("GROUND TRUTH VERIFICATION")
    print("-" * 60)

    for path in files:

        result = verify_ground_truth(path)

        results.append(result)

        print(f"\n{result['dataset']}")

        print(
            f"Original rows: "
            f"{result['original_rows']}"
        )

        print(
            f"Expected rows: "
            f"{result['expected_rows']}"
        )

        print(
            f"Expected cell changes: "
            f"{result['cell_changes']}"
        )

        print(
            f"Expected row removals: "
            f"{result['row_removals']}"
        )

        print(
            f"Protected cells: "
            f"{result['protected_cells']}"
        )

        print(
            f"Expected decisions: "
            f"{result['expected_decisions']}"
        )

        print("Status: PASSED")

    print("\nBENCHMARK TOTALS")
    print("-" * 60)

    fields = [
        "original_rows",
        "expected_rows",
        "cell_changes",
        "row_removals",
        "protected_cells",
        "expected_decisions",
    ]

    for field in fields:

        total = sum(
            result[field]
            for result in results
        )

        print(
            f"{field.replace('_', ' ').title()}: "
            f"{total}"
        )

    print("\nAll ground truth files verified.")


if __name__ == "__main__":

    main()