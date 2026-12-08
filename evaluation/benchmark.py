import argparse
import json

from datetime import datetime, timezone
from time import perf_counter

import pandas as pd

from cleaner.agent import CleaningAgent
from cleaner.pipeline import CleaningPipeline
from cleaner.loader import load_csv

from cleaner.config import (
    DEEPSEEK_MOCK_MODE,
    MAX_LLM_REQUESTS,
)

from evaluation.baseline import clean_baseline

from evaluation.metrics import (
    calculate_percentage,
    evaluate_cleaning_result,
    evaluate_ai_decisions,
)

from evaluation.verify_metrics import (
    COUNT_FIELDS,
    PERCENTAGE_FIELDS,
    verify_metric_consistency,
)

from evaluation.benchmark_config import (
    PROJECT_ROOT,
    BENCHMARK_CONFIGS,
    DIRTY_DIRECTORY,
    GROUND_TRUTH_DIRECTORY,
)


RESULTS_DIRECTORY = (
    PROJECT_ROOT / "evaluation" / "results"
)


DECISION_COUNT_FIELDS = [
    "expected_decision_groups",
    "detected_issue_groups",
    "matched_issue_groups",
    "correct_ai_decisions",
    "incorrect_ai_decisions",
    "missing_ai_decisions",
    "missing_detected_issues",
    "missing_agent_decisions",
    "additional_detected_issues",
    "unknown_ai_decisions",
    "auto_fix_decisions",
    "preserve_decisions",
    "flag_for_review_decisions",
]


OPERATIONAL_COUNT_FIELDS = [
    "investigation_rounds",
    "tool_calls",
    "model_requests",
    "external_api_request_attempts",
    "evidence_count",
    "approved_operations",
    "validation_rejections",
    "validation_preserved_issues",
    "validation_flagged_issues",
    "applied_operations",
    "skipped_operations",
    "execution_rejected_entries",
    "execution_preserved_issues",
    "execution_flagged_issues",
]


def load_ground_truth(dataset_name):

    truth_path = (
        GROUND_TRUTH_DIRECTORY
        / f"{dataset_name}.json"
    )

    return json.loads(
        truth_path.read_text(
            encoding="utf-8"
        )
    )


def collect_operational_metrics(result):

    agent = result.agent_result

    validation = result.validation

    execution = result.execution.summary

    return {
        "mode": agent.mode,

        "status": agent.status,

        "investigation_rounds": (
            agent.investigation_rounds
        ),

        "tool_calls": agent.tool_calls,

        "model_requests": agent.llm_requests,

        "external_api_request_attempts": (
            agent.llm_requests
            if agent.mode == "live"
            else 0
        ),

        "evidence_count": len(agent.evidence),

        "approved_operations": (
            validation.approved_count
        ),

        "validation_rejections": (
            validation.rejected_count
        ),

        "validation_preserved_issues": (
            validation.preserved_count
        ),

        "validation_flagged_issues": (
            validation.flagged_count
        ),

        "applied_operations": (
            execution.applied_operations
        ),

        "skipped_operations": (
            execution.skipped_operations
        ),

        "execution_rejected_entries": (
            execution.rejected_operations
        ),

        "execution_preserved_issues": (
            execution.preserved_issues
        ),

        "execution_flagged_issues": (
            execution.flagged_issues
        ),

        "warnings": list(agent.warnings),
    }


def run_dataset_benchmark(
    dataset_name,
    configuration,
    mode,
):

    dataset_path = (
        DIRTY_DIRECTORY
        / configuration["filename"]
    )

    file_content = dataset_path.read_bytes()

    original, _ = load_csv(
        file_content,
        dataset_path.name,
    )

    original_snapshot = original.copy(
        deep=True
    )

    # Run the conventional baseline.

    baseline_start = perf_counter()

    baseline_cleaned = clean_baseline(
        original
    )

    baseline_elapsed = (
        perf_counter() - baseline_start
    )

    if not original.equals(
        original_snapshot
    ):

        raise RuntimeError(
            "Baseline modified the original dataset."
        )

    # Run ContextClean independently.

    agent = CleaningAgent(
        mock_mode=(mode == "mock")
    )

    pipeline = CleaningPipeline(
        agent=agent
    )

    contextclean_start = perf_counter()

    result = pipeline.run(
        file_content=file_content,

        filename=dataset_path.name,

        user_context=(
            configuration["user_context"]
        ),

        rules=configuration["rules"],

        allow_external_data=(
            mode == "live"
        ),
    )

    contextclean_elapsed = (
        perf_counter() - contextclean_start
    )

    if result.agent_result.mode != mode:

        raise RuntimeError(
            "Unexpected agent execution mode."
        )

    if not result.original_dataframe.equals(
        original_snapshot
    ):

        raise RuntimeError(
            "ContextClean original dataset differs "
            "from the benchmark input."
        )

    # Ground truth is introduced only after
    # both cleaning systems have completed.

    ground_truth = load_ground_truth(
        dataset_name
    )

    baseline_metrics = evaluate_cleaning_result(
        original_snapshot,
        baseline_cleaned,
        ground_truth,
    )

    contextclean_metrics = evaluate_cleaning_result(
        original_snapshot,
        result.cleaned_dataframe,
        ground_truth,
    )

    decision_metrics = evaluate_ai_decisions(
        result.original_issues,
        result.agent_result.plan.decisions,
        ground_truth,
    )

    operational_metrics = (
        collect_operational_metrics(result)
    )

    verify_metric_consistency(
        baseline_metrics
    )

    verify_metric_consistency(
        contextclean_metrics
    )

    return {
        "dataset": dataset_name,

        "filename": dataset_path.name,

        "baseline": {
            "elapsed_seconds": round(
                baseline_elapsed,
                4,
            ),

            "cleaning_metrics": (
                baseline_metrics
            ),
        },

        "contextclean": {
            "elapsed_seconds": round(
                contextclean_elapsed,
                4,
            ),

            "cleaning_metrics": (
                contextclean_metrics
            ),

            "decision_metrics": (
                decision_metrics
            ),

            "operational_metrics": (
                operational_metrics
            ),

            "pipeline_report": (
                result.report_dict()
            ),

            "evidence": [
                item.model_dump(mode="json")

                for item in result.agent_result.evidence
            ],

            "audit": json.loads(
                result.audit_json()
            ),
        },
    }


def aggregate_cleaning_metrics(
    dataset_results,
    system_name,
):

    totals = {
        field: 0
        for field in COUNT_FIELDS
    }

    for dataset in dataset_results:

        metrics = dataset[
            system_name
        ]["cleaning_metrics"]

        for field in COUNT_FIELDS:

            totals[field] += metrics[field]

    for field, count_fields in (
        PERCENTAGE_FIELDS.items()
    ):

        numerator, denominator = count_fields

        totals[field] = calculate_percentage(
            totals[numerator],
            totals[denominator],
        )

    verify_metric_consistency(totals)

    return totals


def aggregate_decision_metrics(
    dataset_results,
):

    totals = {
        field: 0
        for field in DECISION_COUNT_FIELDS
    }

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

        for expected in [
            "AUTO_FIX",
            "PRESERVE",
            "FLAG_FOR_REVIEW",
        ]
    }

    for dataset in dataset_results:

        metrics = dataset[
            "contextclean"
        ]["decision_metrics"]

        for field in DECISION_COUNT_FIELDS:

            totals[field] += metrics[field]

        for expected, actual_counts in (
            metrics["confusion_matrix"].items()
        ):

            for actual, count in (
                actual_counts.items()
            ):

                confusion_matrix[
                    expected
                ][actual] += count

    totals["ai_decision_accuracy"] = (
        calculate_percentage(
            totals["correct_ai_decisions"],
            totals["expected_decision_groups"],
        )
    )

    totals["issue_detection_coverage"] = (
        calculate_percentage(
            totals["matched_issue_groups"],
            totals["expected_decision_groups"],
        )
    )

    decided_issues = (
        totals["auto_fix_decisions"]
        + totals["preserve_decisions"]
        + totals["flag_for_review_decisions"]
    )

    totals["ai_decision_coverage"] = (
        calculate_percentage(
            decided_issues,
            totals["detected_issue_groups"],
        )
    )

    totals["confusion_matrix"] = (
        confusion_matrix
    )

    return totals


def aggregate_operational_metrics(
    dataset_results,
):

    totals = {
        field: 0

        for field in OPERATIONAL_COUNT_FIELDS
    }

    totals["completed_runs"] = 0

    totals["fallback_runs"] = 0

    totals["warning_count"] = 0

    for dataset in dataset_results:

        metrics = dataset[
            "contextclean"
        ]["operational_metrics"]

        for field in OPERATIONAL_COUNT_FIELDS:

            totals[field] += metrics[field]

        if metrics["status"] == "completed":

            totals["completed_runs"] += 1

        elif metrics["status"] == "fallback":

            totals["fallback_runs"] += 1

        totals["warning_count"] += len(
            metrics["warnings"]
        )

    return totals


def build_summary(dataset_results):

    return {
        "baseline": {
            "cleaning_metrics": (
                aggregate_cleaning_metrics(
                    dataset_results,
                    "baseline",
                )
            ),

            "elapsed_seconds": round(
                sum(
                    dataset["baseline"][
                        "elapsed_seconds"
                    ]

                    for dataset in dataset_results
                ),
                4,
            ),
        },

        "contextclean": {
            "cleaning_metrics": (
                aggregate_cleaning_metrics(
                    dataset_results,
                    "contextclean",
                )
            ),

            "decision_metrics": (
                aggregate_decision_metrics(
                    dataset_results
                )
            ),

            "operational_metrics": (
                aggregate_operational_metrics(
                    dataset_results
                )
            ),

            "elapsed_seconds": round(
                sum(
                    dataset["contextclean"][
                        "elapsed_seconds"
                    ]

                    for dataset in dataset_results
                ),
                4,
            ),
        },
    }


def print_value(value):

    if value is None:

        return "N/A"

    if isinstance(value, float):

        return f"{value:.2f}"

    return str(value)


def print_comparison(summary):

    baseline = summary[
        "baseline"
    ]["cleaning_metrics"]

    contextclean = summary[
        "contextclean"
    ]["cleaning_metrics"]

    comparison_fields = [
        "correct_cell_corrections",
        "incorrect_cell_modifications",
        "unresolved_cell_errors",
        "correct_row_removals",
        "incorrect_row_removals",
        "protected_cells_violated",
        "valid_cells_violated",
        "cell_correction_precision",
        "cell_correction_recall",
        "row_removal_precision",
        "row_removal_recall",
        "protected_cell_preservation_rate",
        "valid_cell_preservation_rate",
        "autonomous_error_resolution_rate",
    ]

    print("\nOVERALL CLEANING COMPARISON")

    print("=" * 82)

    print(
        f"{'Metric':<46}"
        f"{'Baseline':>16}"
        f"{'ContextClean':>20}"
    )

    print("-" * 82)

    for field in comparison_fields:

        label = field.replace(
            "_", " "
        ).title()

        baseline_value = print_value(
            baseline[field]
        )

        contextclean_value = print_value(
            contextclean[field]
        )

        if field in PERCENTAGE_FIELDS:

            if baseline_value != "N/A":

                baseline_value += "%"

            if contextclean_value != "N/A":

                contextclean_value += "%"

        print(
            f"{label:<46}"
            f"{baseline_value:>16}"
            f"{contextclean_value:>20}"
        )

    print("\nCONTEXTCLEAN DECISION METRICS")

    print("=" * 60)

    decision_metrics = summary[
        "contextclean"
    ]["decision_metrics"]

    for key, value in decision_metrics.items():

        if isinstance(value, dict):

            continue

        label = key.replace(
            "_", " "
        ).title()

        formatted = print_value(value)

        if key.endswith(
            ("accuracy", "coverage")
        ) and value is not None:

            formatted += "%"

        print(f"{label}: {formatted}")

    print("\nCONTEXTCLEAN OPERATIONAL METRICS")

    print("=" * 60)

    operational_metrics = summary[
        "contextclean"
    ]["operational_metrics"]

    for key, value in operational_metrics.items():

        label = key.replace(
            "_", " "
        ).title()

        print(f"{label}: {value}")

    print("\nEXECUTION TIME")

    print("=" * 60)

    print(
        "Baseline: "
        f"{summary['baseline']['elapsed_seconds']:.4f}s"
    )

    print(
        "ContextClean: "
        f"{summary['contextclean']['elapsed_seconds']:.4f}s"
    )


def export_results(report):

    mode = report["mode"]

    run_id = report["run_id"]

    output_directory = (
        RESULTS_DIRECTORY
        / mode
        / run_id
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    json_path = (
        output_directory
        / "benchmark_report.json"
    )

    json_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),

        encoding="utf-8",
    )

    csv_rows = []

    for dataset in report["datasets"]:

        for system_name in [
            "baseline",
            "contextclean",
        ]:

            system = dataset[system_name]

            metrics = system[
                "cleaning_metrics"
            ]

            row = {
                "dataset": dataset["dataset"],

                "system": system_name,

                "benchmark_mode": mode,

                "elapsed_seconds": (
                    system["elapsed_seconds"]
                ),
            }

            row.update({
                key: value

                for key, value in metrics.items()

                if not isinstance(
                    value,
                    (list, dict),
                )
            })

            if system_name == "contextclean":

                row["agent_status"] = system[
                    "operational_metrics"
                ]["status"]

                row["agent_decision_accuracy"] = (
                    system["decision_metrics"][
                        "ai_decision_accuracy"
                    ]
                )

            csv_rows.append(row)

    for system_name in [
        "baseline",
        "contextclean",
    ]:

        system = report[
            "summary"
        ][system_name]

        row = {
            "dataset": "OVERALL",

            "system": system_name,

            "benchmark_mode": mode,

            "elapsed_seconds": (
                system["elapsed_seconds"]
            ),
        }

        row.update(
            system["cleaning_metrics"]
        )

        if system_name == "contextclean":

            row["agent_status"] = (
                "fallback_present"

                if system["operational_metrics"][
                    "fallback_runs"
                ] > 0

                else "completed"
            )

            row["agent_decision_accuracy"] = (
                system["decision_metrics"][
                    "ai_decision_accuracy"
                ]
            )

        csv_rows.append(row)

    csv_path = (
        output_directory
        / "benchmark_comparison.csv"
    )

    pd.DataFrame(csv_rows).to_csv(
        csv_path,
        index=False,
    )

    return output_directory


def run_benchmark(mode):

    if mode not in {"mock", "live"}:

        raise ValueError(
            "Unsupported benchmark mode."
        )

    if mode == "live" and DEEPSEEK_MOCK_MODE:

        raise RuntimeError(
            "Live benchmark requires "
            "DEEPSEEK_MOCK_MODE=false in .env."
        )

    started_at = datetime.now(
        timezone.utc
    )

    run_id = started_at.strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    print("CONTEXTCLEAN BENCHMARK")

    print("=" * 60)

    print(f"Mode: {mode.upper()}")

    print(
        f"Datasets: {len(BENCHMARK_CONFIGS)}"
    )

    if mode == "mock":

        print(
            "External API requests: disabled"
        )

    else:

        maximum_requests = (
            len(BENCHMARK_CONFIGS)
            * MAX_LLM_REQUESTS
        )

        print(
            "Maximum model request attempts: "
            f"{maximum_requests}"
        )

    dataset_results = []

    for name, configuration in (
        BENCHMARK_CONFIGS.items()
    ):

        print(f"\nDATASET: {name}")

        print("-" * 60)

        result = run_dataset_benchmark(
            name,
            configuration,
            mode,
        )

        dataset_results.append(result)

        operational = result[
            "contextclean"
        ]["operational_metrics"]

        print(
            f"Agent status: {operational['status']}"
        )

        print(
            "Model requests: "
            f"{operational['model_requests']}"
        )

        print(
            "Tool calls: "
            f"{operational['tool_calls']}"
        )

        print(
            "Applied operations: "
            f"{operational['applied_operations']}"
        )

        print("Metric consistency: PASSED")

        if operational["status"] == "fallback":

            print(
                "WARNING: Agent returned a fallback plan."
            )

            for warning in operational["warnings"]:

                print(f"  - {warning}")

    summary = build_summary(
        dataset_results
    )

    report = {
        "run_id": run_id,

        "mode": mode,

        "started_at": (
            started_at.isoformat()
        ),

        "completed_at": (
            datetime.now(
                timezone.utc
            ).isoformat()
        ),

        "dataset_count": len(
            dataset_results
        ),

        "datasets": dataset_results,

        "summary": summary,

        "methodology": {
            "synthetic_datasets": True,

            "ground_truth_used_during_cleaning": False,

            "baseline_receives_business_context": False,

            "contextclean_receives_business_context": True,

            "decision_accuracy_scope": (
                "Final normalized agent decisions, "
                "not raw model responses."
            ),

            "fallback_runs_included_in_metrics": True,

            "additional_unannotated_issues": (
                "Reported separately from decision accuracy."
            ),

            "model_request_count_scope": (
                "Client invocation attempts, "
                "not confirmed billable requests."
            ),

            "flagged_issues_scope": (
                "Potential human review, "
                "not actual human intervention."
            ),
        },
    }

    print_comparison(summary)

    output_directory = export_results(
        report
    )

    print("\nBENCHMARK EXPORT")

    print("=" * 60)

    print(
        f"Results directory: {output_directory}"
    )

    print("benchmark_report.json")

    print("benchmark_comparison.csv")

    if mode == "mock":

        print(
            "\nMock benchmark completed."
        )

        print(
            "Results do not represent live AI performance."
        )

        print(
            "No external API requests were made."
        )

    else:

        print(
            "\nLive benchmark execution completed."
        )

        if summary["contextclean"][
            "operational_metrics"
        ]["fallback_runs"] > 0:

            print(
                "WARNING: Results include fallback runs."
            )

    return report


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare conventional cleaning "
            "against ContextClean."
        )
    )

    parser.add_argument(
        "--mode",

        choices=["mock", "live"],

        default="mock",
    )

    parser.add_argument(
        "--confirm-live",

        action="store_true",

        help=(
            "Authorize external AI requests "
            "for synthetic benchmark datasets."
        ),
    )

    args = parser.parse_args()

    if (
        args.mode == "live"
        and not args.confirm_live
    ):

        parser.error(
            "Live mode requires --confirm-live."
        )

    run_benchmark(
        args.mode
    )


if __name__ == "__main__":

    main()