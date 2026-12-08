import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIRECTORY = (
    PROJECT_ROOT / "evaluation" / "results"
)

BASELINE_COLOR = "#94A3B8"
CONTEXTCLEAN_COLOR = "#0D9488"
SUCCESS_COLOR = "#16A34A"
REJECTION_COLOR = "#DC2626"
TEXT_COLOR = "#1E293B"
GRID_COLOR = "#E2E8F0"


def configure_style():

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "axes.titlecolor": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.dpi": 300,
    })


def find_latest_report():

    live_directory = RESULTS_DIRECTORY / "live"

    reports = sorted(
        live_directory.glob(
            "*/benchmark_report.json"
        )
    )

    if not reports:

        raise FileNotFoundError(
            "No live benchmark reports found."
        )

    return reports[-1]


def load_report(report_path):

    with report_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    if report.get("mode") != "live":

        raise ValueError(
            "Visualizations require a live benchmark report."
        )

    if not report.get("datasets"):

        raise ValueError(
            "Benchmark report contains no datasets."
        )

    return report


def save_chart(fig, output_directory, filename):

    output_path = output_directory / filename

    fig.savefig(
        output_path,
        bbox_inches="tight",
        facecolor="white",
        pad_inches=0.25,
    )

    plt.close(fig)

    print(f"Generated: {filename}")

    return output_path


def add_footer(fig, report):

    fig.text(
        0.5,
        0.015,
        (
            f"ContextClean | Live benchmark | "
            f"{report['dataset_count']} synthetic datasets | "
            f"Run: {report['run_id']}"
        ),
        ha="center",
        fontsize=8,
        color="#64748B",
    )


def grouped_percentage_chart(
    report,
    labels,
    baseline_values,
    contextclean_values,
    title,
    output_directory,
    filename,
):

    fig, ax = plt.subplots(
        figsize=(10, 5.5)
    )

    positions = np.arange(len(labels))

    bar_width = 0.34

    baseline_bars = ax.bar(
        positions - bar_width / 2,
        baseline_values,
        width=bar_width,
        color=BASELINE_COLOR,
        label="Conventional baseline",
    )

    contextclean_bars = ax.bar(
        positions + bar_width / 2,
        contextclean_values,
        width=bar_width,
        color=CONTEXTCLEAN_COLOR,
        label="ContextClean",
    )

    ax.bar_label(
        baseline_bars,
        labels=[
            f"{value:.2f}%"
            for value in baseline_values
        ],
        padding=4,
        fontsize=10,
    )

    ax.bar_label(
        contextclean_bars,
        labels=[
            f"{value:.2f}%"
            for value in contextclean_values
        ],
        padding=4,
        fontsize=10,
        fontweight="bold",
    )

    ax.set_title(title, pad=20)

    ax.set_ylabel("Percentage (%)")

    ax.set_xticks(positions)

    ax.set_xticklabels(labels)

    ax.set_ylim(0, 115)

    ax.set_yticks(
        [0, 20, 40, 60, 80, 100]
    )

    ax.grid(
        axis="y",
        color=GRID_COLOR,
        alpha=0.8,
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
    )

    add_footer(fig, report)

    fig.tight_layout(
        rect=(0, 0.08, 1, 1)
    )

    return save_chart(
        fig,
        output_directory,
        filename,
    )


def plot_cleaning_performance(
    report,
    output_directory,
):

    baseline = report["summary"][
        "baseline"
    ]["cleaning_metrics"]

    contextclean = report["summary"][
        "contextclean"
    ]["cleaning_metrics"]

    metrics = {
        "Cell correction\nprecision":
            "cell_correction_precision",

        "Cell correction\nrecall":
            "cell_correction_recall",

        "Autonomous error\nresolution":
            "autonomous_error_resolution_rate",
    }

    return grouped_percentage_chart(
        report=report,
        labels=list(metrics),
        baseline_values=[
            baseline[key]
            for key in metrics.values()
        ],
        contextclean_values=[
            contextclean[key]
            for key in metrics.values()
        ],
        title="Cleaning Performance Comparison",
        output_directory=output_directory,
        filename="01_cleaning_performance.png",
    )


def plot_incorrect_modifications(
    report,
    output_directory,
):

    baseline = report["summary"][
        "baseline"
    ]["cleaning_metrics"]

    contextclean = report["summary"][
        "contextclean"
    ]["cleaning_metrics"]

    values = [
        baseline["incorrect_cell_modifications"],
        contextclean["incorrect_cell_modifications"],
    ]

    fig, ax = plt.subplots(
        figsize=(8, 4.5)
    )

    bars = ax.barh(
        [
            "Conventional baseline",
            "ContextClean",
        ],
        values,
        color=[
            REJECTION_COLOR,
            CONTEXTCLEAN_COLOR,
        ],
        height=0.42,
    )

    ax.bar_label(
        bars,
        padding=8,
        fontsize=14,
        fontweight="bold",
    )

    ax.invert_yaxis()

    ax.set_title(
        "Incorrect Cell Modifications",
        pad=20,
    )

    ax.set_xlabel(
        "Number of incorrect modifications"
    )

    ax.set_xlim(
        0,
        max(max(values), 1) * 1.25,
    )

    ax.grid(
        axis="x",
        color=GRID_COLOR,
    )

    ax.set_axisbelow(True)

    add_footer(fig, report)

    fig.tight_layout(
        rect=(0, 0.06, 1, 1)
    )

    return save_chart(
        fig,
        output_directory,
        "02_incorrect_modifications.png",
    )


def plot_data_preservation(
    report,
    output_directory,
):

    baseline = report["summary"][
        "baseline"
    ]["cleaning_metrics"]

    contextclean = report["summary"][
        "contextclean"
    ]["cleaning_metrics"]

    metrics = {
        "Protected cell\npreservation":
            "protected_cell_preservation_rate",

        "Valid cell\npreservation":
            "valid_cell_preservation_rate",
    }

    return grouped_percentage_chart(
        report=report,
        labels=list(metrics),
        baseline_values=[
            baseline[key]
            for key in metrics.values()
        ],
        contextclean_values=[
            contextclean[key]
            for key in metrics.values()
        ],
        title="Business Data Preservation",
        output_directory=output_directory,
        filename="03_data_preservation.png",
    )


def plot_dataset_performance(
    report,
    output_directory,
):

    labels = []

    baseline_values = []

    contextclean_values = []

    for dataset in report["datasets"]:

        name = dataset["dataset"]

        label = (
            name.removeprefix("benchmark_")
            .replace("_", " ")
            .title()
        )

        labels.append(label)

        baseline_values.append(
            dataset["baseline"][
                "cleaning_metrics"
            ]["autonomous_error_resolution_rate"]
        )

        contextclean_values.append(
            dataset["contextclean"][
                "cleaning_metrics"
            ]["autonomous_error_resolution_rate"]
        )

    return grouped_percentage_chart(
        report=report,
        labels=labels,
        baseline_values=baseline_values,
        contextclean_values=contextclean_values,
        title="Error Resolution Across Business Domains",
        output_directory=output_directory,
        filename="04_dataset_performance.png",
    )


def plot_decision_confusion_matrix(
    report,
    output_directory,
):

    decision_metrics = report["summary"][
        "contextclean"
    ]["decision_metrics"]

    confusion = decision_metrics[
        "confusion_matrix"
    ]

    expected_labels = [
        "AUTO_FIX",
        "PRESERVE",
        "FLAG_FOR_REVIEW",
    ]

    predicted_labels = [
        "AUTO_FIX",
        "PRESERVE",
        "FLAG_FOR_REVIEW",
        "MISSING",
    ]

    matrix = np.array([
        [
            confusion[expected][predicted]
            for predicted in predicted_labels
        ]
        for expected in expected_labels
    ])

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    image = ax.imshow(
        matrix,
        cmap="Greens",
        vmin=0,
        vmax=max(int(matrix.max()), 1),
        aspect="auto",
    )

    threshold = matrix.max() / 2

    for row in range(matrix.shape[0]):

        for column in range(matrix.shape[1]):

            value = matrix[row, column]

            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color=(
                    "white"
                    if value > threshold
                    else TEXT_COLOR
                ),
            )

    ax.set_xticks(
        np.arange(len(predicted_labels))
    )

    ax.set_xticklabels([
        "AUTO_FIX",
        "PRESERVE",
        "FLAG_FOR\nREVIEW",
        "MISSING",
    ])

    ax.set_yticks(
        np.arange(len(expected_labels))
    )

    ax.set_yticklabels([
        "AUTO_FIX",
        "PRESERVE",
        "FLAG_FOR_REVIEW",
    ])

    ax.set_xlabel("Agent decision")

    ax.set_ylabel("Expected decision")

    accuracy = decision_metrics[
        "ai_decision_accuracy"
    ]

    ax.set_title(
        (
            "AI Decision Confusion Matrix\n"
            f"Annotated accuracy: {accuracy:.2f}%"
        ),
        pad=20,
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Issue groups",
    )

    add_footer(fig, report)

    fig.tight_layout(
        rect=(0, 0.06, 1, 1)
    )

    return save_chart(
        fig,
        output_directory,
        "05_decision_confusion_matrix.png",
    )


def plot_safety_validation(
    report,
    output_directory,
):

    contextclean = report["summary"][
        "contextclean"
    ]

    decisions = contextclean[
        "decision_metrics"
    ]

    operations = contextclean[
        "operational_metrics"
    ]

    labels = [
        "AI-proposed\nautomatic fixes",
        "Validator\napproved",
        "Validator\nrejected",
        "Successfully\napplied",
    ]

    values = [
        decisions["auto_fix_decisions"],
        operations["approved_operations"],
        operations["validation_rejections"],
        operations["applied_operations"],
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    bars = ax.bar(
        labels,
        values,
        color=[
            "#64748B",
            CONTEXTCLEAN_COLOR,
            REJECTION_COLOR,
            SUCCESS_COLOR,
        ],
        width=0.55,
    )

    ax.bar_label(
        bars,
        padding=6,
        fontsize=14,
        fontweight="bold",
    )

    ax.set_title(
        "Deterministic Safety Validation",
        pad=20,
    )

    ax.set_ylabel(
        "Number of operations"
    )

    ax.set_ylim(
        0,
        max(max(values), 1) * 1.25,
    )

    ax.yaxis.set_major_locator(
        plt.MaxNLocator(integer=True)
    )

    ax.grid(
        axis="y",
        color=GRID_COLOR,
    )

    ax.set_axisbelow(True)

    add_footer(fig, report)

    fig.tight_layout(
        rect=(0, 0.06, 1, 1)
    )

    return save_chart(
        fig,
        output_directory,
        "06_safety_validation.png",
    )


def generate_visualizations(report_path):

    report_path = Path(report_path).resolve()

    report = load_report(report_path)

    configure_style()

    output_directory = (
        report_path.parent / "charts"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("CONTEXTCLEAN BENCHMARK VISUALIZATIONS")
    print("=" * 60)

    print(f"Run ID: {report['run_id']}")
    print(f"Mode: {report['mode'].upper()}")
    print(f"Datasets: {report['dataset_count']}")

    print()

    chart_functions = [
        plot_cleaning_performance,
        plot_incorrect_modifications,
        plot_data_preservation,
        plot_dataset_performance,
        plot_decision_confusion_matrix,
        plot_safety_validation,
    ]

    generated_files = []

    for chart_function in chart_functions:

        output_path = chart_function(
            report,
            output_directory,
        )

        generated_files.append(
            output_path
        )

    for output_path in generated_files:

        if (
            not output_path.is_file()
            or output_path.stat().st_size == 0
        ):

            raise RuntimeError(
                f"Invalid chart output: {output_path}"
            )

    print()
    print("=" * 60)
    print("VISUALIZATION GENERATION COMPLETED")
    print("=" * 60)

    print(
        f"Charts generated: {len(generated_files)}"
    )

    print(
        f"Output directory: {output_directory}"
    )

    print("External API requests: 0")

    return generated_files


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate ContextClean live benchmark charts."
        )
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "Path to a specific live benchmark JSON report."
        ),
    )

    args = parser.parse_args()

    report_path = (
        args.report
        if args.report is not None
        else find_latest_report()
    )

    generate_visualizations(report_path)


if __name__ == "__main__":

    main()