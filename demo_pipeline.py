from pathlib import Path

from cleaner.config import DEEPSEEK_MOCK_MODE

from cleaner.pipeline import CleaningPipeline

from cleaner.schemas import BusinessRules


def main():

    root = Path(__file__).resolve().parent

    dataset_path = (
        root
        / "datasets"
        / "dirty"
        / "transactions_demo.csv"
    )

    output_directory = (
        root
        / "outputs"
        / "demo"
    )

    output_directory.mkdir(
        parents=True,

        exist_ok=True,
    )

    pipeline = CleaningPipeline()

    result = pipeline.run(
        file_content=dataset_path.read_bytes(),

        filename=dataset_path.name,

        user_context=(
            "This is a synthetic e-commerce "
            "transaction dataset. Negative amounts "
            "represent refunds. Refund reasons are "
            "only applicable to refunded transactions."
        ),

        rules=BusinessRules(
            unique_identifiers=["order_id"],

            case_insensitive_columns=["status"],
        ),

        allow_external_data=not DEEPSEEK_MOCK_MODE,
    )

    print("\nPIPELINE EXECUTION")
    print("-" * 60)

    print(
        "Mode:",
        result.agent_result.mode,
    )

    print(
        "Agent status:",
        result.agent_result.status,
    )

    print(
        "Model requests:",
        result.agent_result.llm_requests,
    )

    print(
        "Approved operations:",
        result.validation.approved_count,
    )

    print(
        "Applied operations:",
        result.execution.summary.applied_operations,
    )

    print(
        "Modified cells:",
        result.execution.summary.modified_cells,
    )

    print(
        "Removed rows:",
        result.execution.summary.removed_rows,
    )

    print("\nBEFORE AND AFTER")
    print("-" * 60)

    before = result.comparison.before

    after = result.comparison.after

    metrics = [
        (
            "Rows",
            before.row_count,
            after.row_count,
        ),

        (
            "Columns",
            before.column_count,
            after.column_count,
        ),

        (
            "Missing values",
            before.missing_values,
            after.missing_values,
        ),

        (
            "Duplicate rows",
            before.duplicate_rows,
            after.duplicate_rows,
        ),

        (
            "Potential issues",
            before.potential_issues,
            after.potential_issues,
        ),
    ]

    print(
        f"{'Metric':<25}"
        f"{'Before':>12}"
        f"{'After':>12}"
    )

    for name, old, new in metrics:

        print(
            f"{name:<25}"
            f"{old:>12}"
            f"{new:>12}"
        )

    print("\nISSUE COMPARISON")
    print("-" * 60)

    for issue in result.comparison.issue_comparisons:

        print(
            f"{issue.issue_type.value} | "
            f"{issue.column} | "
            f"{issue.subtype or '-'} | "
            f"{issue.before_count} -> "
            f"{issue.after_count} | "
            f"{issue.status}"
        )

    print("\nAUDIT TRAIL")
    print("-" * 60)

    for entry in result.execution.audit.entries:

        print(
            f"{entry.issue_id} | "
            f"{entry.status} | "
            f"{entry.reason}"
        )

    cleaned_path = (
        output_directory
        / "cleaned_transactions.csv"
    )

    audit_path = (
        output_directory
        / "cleaning_audit.json"
    )

    report_path = (
        output_directory
        / "quality_report.json"
    )

    cleaned_path.write_bytes(
        result.cleaned_csv()
    )

    audit_path.write_text(
        result.audit_json(),

        encoding="utf-8",
    )

    report_path.write_text(
        result.report_json(),

        encoding="utf-8",
    )

    print("\nGENERATED OUTPUTS")
    print("-" * 60)

    print(cleaned_path)

    print(audit_path)

    print(report_path)

    if result.agent_result.warnings:

        print("\nWARNINGS")
        print("-" * 60)

        for warning in result.agent_result.warnings:

            print(warning)


if __name__ == "__main__":

    main()