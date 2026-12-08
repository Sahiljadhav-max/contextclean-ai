from pathlib import Path

from cleaner.config import DEEPSEEK_MOCK_MODE
from cleaner.loader import load_csv
from cleaner.profiler import profile_dataset
from cleaner.detector import detect_issues
from cleaner.agent import CleaningAgent


def main():

    dataset_path = (
        Path(__file__).resolve().parent
        / "datasets"
        / "dirty"
        / "transactions_demo.csv"
    )

    dataframe, metadata = load_csv(
        dataset_path.read_bytes(),
        dataset_path.name,
    )

    profile = profile_dataset(dataframe)

    issues = detect_issues(
        dataframe,
        profile,
    )

    print("\nDATASET INFORMATION")
    print("-" * 50)

    print("Rows:", metadata.row_count)
    print("Columns:", metadata.column_count)
    print("Potential issues:", len(issues))

    agent = CleaningAgent()

    result = agent.run(
        dataframe=dataframe,
        profile=profile,
        issues=issues,
        user_context=(
            "This is a synthetic e-commerce "
            "transaction dataset. Negative amounts "
            "represent refunds. Refund reasons are "
            "only applicable to refunded transactions. "
            "Order ID uniquely identifies an order. "
            "Status labels are case-insensitive."
        ),
        allow_external_data=not DEEPSEEK_MOCK_MODE,
    )

    print("\nAGENT EXECUTION")
    print("-" * 50)

    print("Mode:", result.mode)
    print("Status:", result.status)

    print(
        "Investigation rounds:",
        result.investigation_rounds,
    )

    print("Tool calls:", result.tool_calls)
    print("Model requests:", result.llm_requests)

    print("\nCOLLECTED EVIDENCE")
    print("-" * 50)

    for evidence in result.evidence:

        print(
            evidence.evidence_id,
            evidence.tool_name,
            evidence.arguments,
        )

    print("\nCLEANING DECISIONS")
    print("-" * 50)

    issue_lookup = {
        issue.issue_id: issue
        for issue in issues
    }

    for decision in result.plan.decisions:

        issue = issue_lookup[
            decision.issue_id
        ]

        print(
            f"\n{decision.issue_id} | "
            f"{issue.issue_type.value} | "
            f"{issue.column}"
        )

        print(
            "Decision:",
            decision.decision.value,
        )

        print(
            "Operation:",
            decision.operation,
        )

        print(
            "Evidence:",
            decision.evidence_ids,
        )

        print(
            "Reason:",
            decision.reason,
        )

    if result.warnings:

        print("\nWARNINGS")
        print("-" * 50)

        for warning in result.warnings:

            print(warning)

    print(
        "\nOriginal dataset remains unchanged."
    )


if __name__ == "__main__":

    main()