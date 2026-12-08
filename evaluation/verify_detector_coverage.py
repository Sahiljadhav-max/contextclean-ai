import json

from cleaner.loader import load_csv
from cleaner.profiler import profile_dataset
from cleaner.detector import detect_issues

from evaluation.benchmark_config import (
    BENCHMARK_CONFIGS,
    DIRTY_DIRECTORY,
    GROUND_TRUTH_DIRECTORY,
)


def get_issue_key(issue):

    subtype = (
        issue.details.get("anomaly_type")
        or issue.details.get("format_issue")
    )

    return (
        issue.issue_type.value,
        issue.column,
        subtype,
    )


def get_expected_key(annotation):

    return (
        annotation["issue_type"],
        annotation["column"],
        annotation["subtype"],
    )


def format_key(key):

    issue_type, column, subtype = key

    return (
        f"{issue_type} | "
        f"{column or 'Entire dataset'} | "
        f"{subtype or '-'}"
    )


def verify_dataset(name, configuration):

    dataset_path = (
        DIRTY_DIRECTORY / configuration["filename"]
    )

    truth_path = (
        GROUND_TRUTH_DIRECTORY / f"{name}.json"
    )

    truth = json.loads(
        truth_path.read_text(encoding="utf-8")
    )

    dataframe, _ = load_csv(
        dataset_path.read_bytes(),
        dataset_path.name,
    )

    original_dataframe = dataframe.copy(deep=True)

    profile = profile_dataset(dataframe)

    issues = detect_issues(dataframe, profile)

    expected_keys = {
        get_expected_key(annotation)
        for annotation in truth["expected_decisions"]
    }

    detected_keys = {
        get_issue_key(issue)
        for issue in issues
    }

    matched = expected_keys & detected_keys

    missed = expected_keys - detected_keys

    additional = detected_keys - expected_keys

    coverage = (
        len(matched) / len(expected_keys) * 100
        if expected_keys
        else 100.0
    )

    assert dataframe.equals(original_dataframe), (
        "Profiling or detection modified the dataset."
    )

    print(f"\nDATASET: {configuration['filename']}")
    print("-" * 60)

    print("\nDetected issues:")

    for issue in issues:

        print(
            f"  {issue.issue_id} | "
            f"{format_key(get_issue_key(issue))} | "
            f"Affected: {issue.affected_count}"
        )

    print("\nMatched ground truth issues:")

    if matched:

        for key in sorted(matched, key=str):

            print(f"  MATCHED: {format_key(key)}")

    else:

        print("  None")

    print("\nMissed ground truth issues:")

    if missed:

        for key in sorted(missed, key=str):

            print(f"  MISSED: {format_key(key)}")

    else:

        print("  None")

    print("\nAdditional detected issues:")

    if additional:

        for key in sorted(additional, key=str):

            print(f"  ADDITIONAL: {format_key(key)}")

    else:

        print("  None")

    print(f"\nExpected issue groups: {len(expected_keys)}")

    print(f"Detected issue groups: {len(detected_keys)}")

    print(f"Matched issue groups: {len(matched)}")

    print(f"Missed issue groups: {len(missed)}")

    print(f"Additional issue groups: {len(additional)}")

    print(f"Detector coverage: {coverage:.2f}%")

    print("Original dataset unchanged: PASSED")

    return {
        "expected": len(expected_keys),
        "detected": len(detected_keys),
        "matched": len(matched),
        "missed": len(missed),
        "additional": len(additional),
    }


def main():

    totals = {
        "expected": 0,
        "detected": 0,
        "matched": 0,
        "missed": 0,
        "additional": 0,
    }

    print("BENCHMARK DETECTOR COVERAGE")
    print("=" * 60)

    for name, configuration in BENCHMARK_CONFIGS.items():

        result = verify_dataset(
            name,
            configuration,
        )

        for key in totals:

            totals[key] += result[key]

    coverage = (
        totals["matched"] / totals["expected"] * 100
        if totals["expected"]
        else 100.0
    )

    print("\nOVERALL DETECTOR COVERAGE")
    print("=" * 60)

    print(f"Expected issue groups: {totals['expected']}")

    print(f"Detected issue groups: {totals['detected']}")

    print(f"Matched issue groups: {totals['matched']}")

    print(f"Missed issue groups: {totals['missed']}")

    print(f"Additional issue groups: {totals['additional']}")

    print(f"Overall detector coverage: {coverage:.2f}%")

    print("\nNo AI requests were made.")


if __name__ == "__main__":

    main()