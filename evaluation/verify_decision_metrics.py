import json

from cleaner.loader import load_csv

from cleaner.profiler import profile_dataset

from cleaner.detector import detect_issues

from cleaner.schemas import (
    CleaningDecision,
    DecisionType,
    CleaningOperation,
)

from evaluation.metrics import (
    evaluate_ai_decisions,
    get_detected_issue_key,
    get_expected_decision_key,
)

from evaluation.benchmark_config import (
    BENCHMARK_CONFIGS,
    DIRTY_DIRECTORY,
    GROUND_TRUTH_DIRECTORY,
)


def build_test_decision(
    issue_id,
    decision_value,
):

    decision_type = DecisionType(
        decision_value
    )

    if decision_type == DecisionType.AUTO_FIX:

        return CleaningDecision(
            issue_id=issue_id,

            decision=decision_type,

            operation=(
                CleaningOperation.TRIM_WHITESPACE
            ),

            parameters={},

            evidence_ids=["EV_TEST"],

            reason=(
                "Synthetic evaluator test decision. "
                "Not intended for execution."
            ),
        )

    return CleaningDecision(
        issue_id=issue_id,

        decision=decision_type,

        reason=(
            "Synthetic evaluator test decision."
        ),
    )


def main():

    totals = {
        "expected_decision_groups": 0,
        "detected_issue_groups": 0,
        "correct_ai_decisions": 0,
        "incorrect_ai_decisions": 0,
        "missing_ai_decisions": 0,
        "additional_detected_issues": 0,
    }

    print("AI DECISION METRICS VERIFICATION")

    print("=" * 60)

    print(
        "Using synthetic test decisions only."
    )

    print(
        "This is not a measurement of live AI accuracy."
    )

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

        profile = profile_dataset(original)

        issues = detect_issues(
            original,
            profile,
        )

        expected_by_key = {
            get_expected_decision_key(
                annotation
            ): annotation["decision"]

            for annotation in ground_truth[
                "expected_decisions"
            ]
        }

        decisions = []

        for issue in issues:

            key = get_detected_issue_key(
                issue
            )

            expected_decision = expected_by_key.get(
                key,
                "FLAG_FOR_REVIEW",
            )

            decisions.append(
                build_test_decision(
                    issue.issue_id,
                    expected_decision,
                )
            )

        metrics = evaluate_ai_decisions(
            issues,
            decisions,
            ground_truth,
        )

        assert (
            metrics["ai_decision_accuracy"]
            == 100.0
        )

        assert (
            metrics["incorrect_ai_decisions"]
            == 0
        )

        assert (
            metrics["missing_ai_decisions"]
            == 0
        )

        assert (
            metrics["unknown_ai_decisions"]
            == 0
        )

        print(f"\nDATASET: {name}")

        print("-" * 60)

        for field in totals:

            value = metrics[field]

            totals[field] += value

            print(
                f"{field.replace('_', ' ').title()}: "
                f"{value}"
            )

        print(
            "Synthetic decision accuracy: "
            f"{metrics['ai_decision_accuracy']:.2f}%"
        )

        print("\nConfusion matrix:")

        for expected, counts in metrics[
            "confusion_matrix"
        ].items():

            print(
                f"  {expected}: {counts}"
            )

        print("\nDecision evaluator: PASSED")

        # Negative test:
        # Change one annotated decision intentionally.

        target_issue = next(
            issue
            for issue in issues

            if get_detected_issue_key(issue)
            in expected_by_key
        )

        target_id = target_issue.issue_id

        expected_value = expected_by_key[
            get_detected_issue_key(target_issue)
        ]

        wrong_value = (
            "PRESERVE"
            if expected_value != "PRESERVE"
            else "FLAG_FOR_REVIEW"
        )

        incorrect_test_decisions = [
            build_test_decision(
                decision.issue_id,
                wrong_value,
            )

            if decision.issue_id == target_id

            else decision

            for decision in decisions
        ]

        incorrect_metrics = evaluate_ai_decisions(
            issues,
            incorrect_test_decisions,
            ground_truth,
        )

        assert (
            incorrect_metrics[
                "incorrect_ai_decisions"
            ] == 1
        )

        assert (
            incorrect_metrics[
                "correct_ai_decisions"
            ]
            == metrics["expected_decision_groups"] - 1
        )

        print("Incorrect decision detection: PASSED")

        # Negative test:
        # Remove one annotated decision.

        incomplete_decisions = [
            decision

            for decision in decisions

            if decision.issue_id != target_id
        ]

        incomplete_metrics = evaluate_ai_decisions(
            issues,
            incomplete_decisions,
            ground_truth,
        )

        assert (
            incomplete_metrics[
                "missing_ai_decisions"
            ] == 1
        )

        assert (
            incomplete_metrics[
                "missing_agent_decisions"
            ] == 1
        )

        print("Missing decision detection: PASSED")

    print("\nOVERALL VERIFICATION")

    print("=" * 60)

    for field, value in totals.items():

        print(
            f"{field.replace('_', ' ').title()}: "
            f"{value}"
        )

    print(
        "\nAll decision evaluator checks passed."
    )

    print(
        "Synthetic test decisions only."
    )

    print(
        "Live AI decision accuracy remains unmeasured."
    )

    print(
        "No AI requests were made."
    )


if __name__ == "__main__":

    main()