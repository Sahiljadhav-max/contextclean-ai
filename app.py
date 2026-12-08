import json
from pydantic import ValidationError
from cleaner.pipeline import CleaningPipeline
import hashlib
import streamlit as st
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

from cleaner.config import (
    DEEPSEEK_MOCK_MODE,
    MAX_FILE_SIZE_MB,
    MAX_ROWS,
    MAX_COLUMNS,
)

from cleaner.loader import (
    DatasetLoadError,
    load_csv,
)

from cleaner.schemas import BusinessRules


st.set_page_config(
    page_title="ContextClean",
    page_icon="🧹",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def initialize_session_state():

    defaults = {
        "dataset_hash": None,
        "dataset_dataframe": None,
        "dataset_metadata": None,
        "dataset_error": None,
        "pipeline_result": None,
        "run_configuration": None,
        "configuration_hash": None,
        "business_rules_hash": None,
        "execution_error": None,
        "attempt_configuration_hash": None,
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


def clear_dataset_state():

    st.session_state.attempt_configuration_hash = None
    st.session_state.dataset_hash = None

    st.session_state.dataset_dataframe = None

    st.session_state.dataset_metadata = None

    st.session_state.dataset_error = None

    st.session_state.pipeline_result = None

    st.session_state.run_configuration = None

    st.session_state.configuration_hash = None

    st.session_state.business_rules_hash = None

    st.session_state.execution_error = None

    configuration_keys = {
        "user_context",
        "unique_identifiers",
        "case_insensitive_columns",
        "relationship_targets",
        "confirm_business_rules",
        "external_data_consent",
        "results_preview_type",
        "results_preview_limit",
        "audit_status_filter",
    }

    for key in list(st.session_state.keys()):

        if (
            key in configuration_keys
            or key.startswith("reference_")
        ):

            del st.session_state[key]

def generate_configuration_hash(configuration):

    serialized = json.dumps(
        configuration,

        sort_keys=True,

        ensure_ascii=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def invalidate_previous_execution():

    st.session_state.pipeline_result = None

    st.session_state.run_configuration = None

    st.session_state.configuration_hash = None

    st.session_state.execution_error = None


def format_issue_label(value):
    return str(value).replace("_", " ").title().replace("Iqr", "IQR")


def format_audit_timestamp(value):
    try:
        timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            return timestamp.strftime("%d %b %Y, %H:%M:%S") + " (timezone unspecified)"
        return timestamp.astimezone(timezone.utc).strftime("%d %b %Y, %H:%M:%S UTC")
    except (ValueError, TypeError):
        return str(value)


def render_header():

    title_column, mode_column = st.columns(
        [5, 1]
    )

    with title_column:

        st.title("ContextClean", anchor=False)

        st.caption(
            "Context-aware AI data cleaning assistant"
        )

    with mode_column:

        if DEEPSEEK_MOCK_MODE:

            st.caption("Execution mode")

            st.markdown("**Mock mode**")

        else:

            st.caption("Execution mode")

            st.markdown("**Live AI**")

    st.divider()


def process_uploaded_file(uploaded_file):

    if uploaded_file is None:

        if st.session_state.dataset_hash is not None:

            clear_dataset_state()

        return False

    file_content = uploaded_file.getvalue()

    dataset_hash = hashlib.sha256(
        file_content
        + uploaded_file.name.encode("utf-8")
    ).hexdigest()

    if (
        st.session_state.dataset_hash
        == dataset_hash
    ):

        return (
            st.session_state.dataset_dataframe
            is not None
        )

    clear_dataset_state()

    st.session_state.dataset_hash = dataset_hash

    try:

        dataframe, metadata = load_csv(
            file_content=file_content,
            filename=uploaded_file.name,
        )

    except DatasetLoadError as exc:

        st.session_state.dataset_error = str(exc)

        return False

    st.session_state.dataset_dataframe = dataframe

    st.session_state.dataset_metadata = metadata

    return True


def render_business_rules(columns):

    with st.expander(
        "Advanced business rules",
        expanded=False,
    ):

        st.caption(
            "Confirm only rules that are known "
            "to be true for this dataset."
        )

        unique_identifiers = st.multiselect(
            "Unique identifier columns",

            options=columns,

            help=(
                "Each selected column must "
                "individually identify a unique "
                "business record."
            ),

            key="unique_identifiers",
        )

        category_options = [
            column
            for column in columns
            if column not in unique_identifiers
        ]

        for widget_key in (
            "case_insensitive_columns",
            "relationship_targets",
        ):

            if widget_key in st.session_state:

                st.session_state[widget_key] = [
                    column
                    for column
                    in st.session_state[widget_key]
                    if column in category_options
                ]

        case_insensitive_columns = st.multiselect(
            "Case-insensitive categorical columns",

            options=category_options,

            help=(
                "Select columns where differences "
                "in letter case do not change "
                "business meaning."
            ),

            key="case_insensitive_columns",
        )

        st.markdown(
            "**Deterministic relationships**"
        )

        st.caption(
            "A reference column must determine "
            "the target value according to a "
            "confirmed business rule."
        )

        relationship_targets = st.multiselect(
            "Columns eligible for deterministic filling",

            options=category_options,

            key="relationship_targets",
        )

        for key in list(st.session_state.keys()):
            if key.startswith("reference_") and key not in {
                f"reference_{target}" for target in relationship_targets
            }:
                del st.session_state[key]

        relationships = {}

        for target in relationship_targets:

            reference_options = [
                column
                for column in columns
                if column != target
            ]

            reference_key = f"reference_{target}"

            if (
                reference_key in st.session_state
                and st.session_state[reference_key]
                not in reference_options
            ):

                st.session_state[reference_key] = None

            reference = st.selectbox(
                f"Reference column for {target}",

                options=reference_options,

                index=None,

                placeholder="Select reference column",

                key=reference_key,
            )

            if reference is not None:

                relationships[target] = reference

        current_rules = {
            "unique_identifiers": sorted(
                unique_identifiers
            ),

            "case_insensitive_columns": sorted(
                case_insensitive_columns
            ),

            "relationship_targets": sorted(
                relationship_targets
            ),

            "deterministic_relationships": (
                relationships
            ),
        }

        current_rules_hash = (
            generate_configuration_hash(
                current_rules
            )
        )

        if (
            st.session_state.business_rules_hash
            != current_rules_hash
        ):

            st.session_state.confirm_business_rules = False

            st.session_state.business_rules_hash = (
                current_rules_hash
            )

        has_rules = bool(
            unique_identifiers
            or case_insensitive_columns
            or relationship_targets
        )

        confirmed = False

        if has_rules:

            confirmed = st.checkbox(
                "I confirm that these business "
                "rules are correct for this dataset.",

                key="confirm_business_rules",
            )

    incomplete_relationships = (
        len(relationships)
        != len(relationship_targets)
    )

    configuration_valid = (
        (not has_rules or confirmed)
        and not incomplete_relationships
    )

    if not configuration_valid:

        return BusinessRules(), False

    try:

        rules = BusinessRules(
            unique_identifiers=sorted(unique_identifiers),

            case_insensitive_columns=sorted(case_insensitive_columns),

            deterministic_relationships=(
                relationships
            ),
        )

    except ValidationError:

        st.error(
            "The selected business rules "
            "contain an invalid configuration."
        )

        return BusinessRules(), False

    return rules, True

def execute_pipeline(
    uploaded_file,
    configuration,
    configuration_hash,
):

    invalidate_previous_execution()
    st.session_state.attempt_configuration_hash = configuration_hash

    try:

        with st.spinner(
            "Investigating data quality issues "
            "and applying verified corrections..."
        ):

            pipeline = CleaningPipeline()

            result = pipeline.run(
                file_content=uploaded_file.getvalue(),

                filename=uploaded_file.name,

                user_context=(
                    configuration["user_context"]
                ),

                rules=BusinessRules.model_validate(
                    configuration["rules"]
                ),

                allow_external_data=(
                    configuration["allow_external_data"]
                ),
            )

    except DatasetLoadError as exc:

        st.session_state.execution_error = str(exc)

        return

    except Exception:

        st.session_state.execution_error = (
            "Cleaning could not be completed. "
            "Check the application configuration "
            "and terminal logs."
        )

        import logging

        logging.exception(
            "Cleaning pipeline execution failed."
        )

        return

    st.session_state.pipeline_result = result

    st.session_state.run_configuration = (
        configuration
    )

    st.session_state.configuration_hash = (
        configuration_hash
    )


def render_upload_tab():

    st.subheader("Prepare your dataset")

    st.caption(
        "Upload a CSV file and provide optional "
        "business context before cleaning."
    )

    dataset_column, context_column = st.columns(
        [1, 1],

        gap="large",
    )

    with dataset_column:

        st.markdown("#### Dataset")

        uploaded_file = st.file_uploader(
            "Upload dataset",

            type=["csv"],

            accept_multiple_files=False,

            label_visibility="collapsed",

            key="dataset_uploader",
        )

        st.caption(
            f"Maximum {MAX_FILE_SIZE_MB} MB · "
            f"{MAX_ROWS:,} rows · "
            f"{MAX_COLUMNS} columns"
        )

        dataset_ready = process_uploaded_file(
            uploaded_file
        )

        if st.session_state.dataset_error:

            st.error(
                st.session_state.dataset_error
            )

        if dataset_ready:

            metadata = (
                st.session_state.dataset_metadata
            )

            st.success(
                f"{metadata.filename} uploaded."
            )

            rows, columns, size = st.columns(3)

            rows.metric(
                "Rows",
                f"{metadata.row_count:,}",
            )

            columns.metric(
                "Columns",
                metadata.column_count,
            )

            size.metric(
                "File size",
                f"{metadata.file_size_bytes / 1024:.2f} KB",
            )

        else:

            st.info(
                "Upload a valid CSV file "
                "to continue."
            )

    with context_column:

        st.markdown("#### Business context")

        if not dataset_ready:

            st.caption(
                "Configuration becomes available "
                "after uploading a valid dataset."
            )

            return

        user_context = st.text_area(
            "Dataset context (optional)",

            placeholder=(
                "Describe what your dataset represents "
                "and any important business rules..."
            ),

            height=120,

            max_chars=1500,

            key="user_context",
        )

        rules, rules_valid = render_business_rules(
            st.session_state.dataset_metadata.columns
        )

        if not rules_valid:

            st.warning(
                "Complete and confirm the "
                "selected business rules."
            )

        allow_external_data = False

        if not DEEPSEEK_MOCK_MODE:

            st.warning(
                "Live AI sends selected dataset "
                "information to DeepSeek. Use only "
                "synthetic, non-sensitive data. "
                "Filtering is not comprehensive "
                "anonymization."
            )

            allow_external_data = st.checkbox(
                "I authorize external AI processing "
                "of this synthetic dataset.",

                key="external_data_consent",
            )

        else:

            st.caption(
                "Mock mode · No external AI requests."
            )

        configuration_valid = (
            rules_valid
            and (
                DEEPSEEK_MOCK_MODE
                or allow_external_data
            )
        )

        configuration = {
            "dataset_hash": (
                st.session_state.dataset_hash
            ),

            "user_context": user_context,

            "rules": rules.model_dump(
                mode="json"
            ),

            "allow_external_data": (
                allow_external_data
            ),

            "mock_mode": DEEPSEEK_MOCK_MODE,
        }

        configuration_hash = (
            generate_configuration_hash(
                configuration
            )
        )

        if st.session_state.pipeline_result is not None:

            if (
                not configuration_valid
                or st.session_state.configuration_hash
                != configuration_hash
            ):

                invalidate_previous_execution()

        if (
            not configuration_valid
            or st.session_state.attempt_configuration_hash != configuration_hash
        ):
            st.session_state.execution_error = None

        existing_result = (
            st.session_state.pipeline_result
            is not None
        )

        if st.button(
            "Analyze and clean dataset",

            type="primary",

            use_container_width=True,

            disabled=(
                not configuration_valid
                or existing_result
            ),

            key="analyze_dataset",
        ):

            execute_pipeline(
                uploaded_file,

                configuration,

                configuration_hash,
            )
            st.rerun()

        if st.session_state.execution_error:

            st.error(
                st.session_state.execution_error
            )

        result = st.session_state.pipeline_result

        if result is not None:

            if result.agent_result.status == "fallback":

                st.warning(
                    "Investigation finished in "
                    "conservative fallback mode. "
                    "Unverified changes were not applied."
                )

            else:

                st.success(
                    "Investigation and cleaning completed. "
                    "Open the Investigation tab."
                )

            if st.button(
                "Clear results and enable a new run",

                key="reset_execution",
            ):

                invalidate_previous_execution()

                st.rerun()

    st.divider()

    st.markdown("#### Dataset preview")

    dataframe = st.session_state.dataset_dataframe

    st.dataframe(
        dataframe.head(10),

        use_container_width=True,

        hide_index=True,
    )

    st.caption(
        f"Showing {min(10, len(dataframe))} "
        f"of {len(dataframe):,} rows."
    )

    st.caption(
        "Your original dataset remains unchanged."
    )


def render_investigation_tab():

    st.subheader("AI investigation")

    result = st.session_state.pipeline_result

    if result is None:

        st.info(
            "Upload a dataset and select "
            "'Analyze and clean dataset' "
            "to begin an investigation."
        )

        return

    agent_result = result.agent_result

    context = agent_result.plan.context

    if agent_result.mode == "mock":

        st.info(
            "Mock investigation. Decisions are "
            "generated by the local test agent, "
            "not by DeepSeek."
        )

    if agent_result.status == "fallback":

        st.warning(
            "The agent used conservative fallback "
            "behavior. Unverified issues were preserved."
        )

    issue_column, evidence_column, request_column, round_column = (
        st.columns(4)
    )

    issue_column.metric(
        "Potential issues",

        len(result.original_issues),
    )

    evidence_column.metric(
        "Evidence records",

        len(agent_result.evidence),
    )

    request_column.metric(
        "Model requests",

        agent_result.llm_requests,
    )

    round_column.metric(
        "Investigation rounds",

        agent_result.investigation_rounds,
    )

    st.divider()

    st.markdown("#### Dataset interpretation")

    domain_column, purpose_column = st.columns(2)

    with domain_column:

        st.caption("Likely domain")

        st.write(context.likely_domain)

    with purpose_column:

        st.caption("Dataset purpose")

        st.write(context.dataset_purpose)

    with st.expander(
        "Context observations and uncertainties",
        expanded=False,
    ):

        sections = {
            "Observations": context.observations,

            "Assumptions": context.assumptions,

            "Uncertainties": context.uncertainties,
        }

        for heading, items in sections.items():

            st.markdown(f"**{heading}**")

            if items:

                for item in items:

                    st.write(f"• {item}")

            else:

                st.caption("None reported.")

    st.divider()

    st.markdown("#### Cleaning decisions")

    issues_by_id = {
        issue.issue_id: issue
        for issue in result.original_issues
    }

    decision_rows = []

    for decision in agent_result.plan.decisions:

        issue = issues_by_id.get(
            decision.issue_id
        )

        if issue is None:

            continue

        decision_rows.append({
            "Issue ID": issue.issue_id,

            "Issue": (
                format_issue_label(issue.issue_type.value)
            ),

            "Column": (
                issue.column
                or "Entire dataset"
            ),

            "Affected records": (
                issue.affected_count
            ),

            "AI decision": (
                decision.decision.value
            ),

            "Proposed operation": (
                decision.operation.value
                if decision.operation
                else "None"
            ),
        })

    if decision_rows:

        st.dataframe(
            decision_rows,

            use_container_width=True,

            hide_index=True,
        )

    else:

        st.success(
            "No supported potential issues "
            "were detected."
        )

    with st.expander(
        "Decision reasoning",
        expanded=False,
    ):

        for decision in agent_result.plan.decisions:

            issue = issues_by_id.get(
                decision.issue_id
            )

            if issue is None:

                continue

            st.markdown(
                f"**{decision.issue_id} — "
                f"{format_issue_label(issue.issue_type.value)}**"
            )

            st.caption(
                f"Column: "
                f"{issue.column or 'Entire dataset'}"
            )

            st.write(decision.reason)

            st.caption(
                "Evidence: "
                + (
                    ", ".join(
                        decision.evidence_ids
                    )
                    or "None"
                )
            )

            st.divider()

    st.divider()

    st.markdown("#### Deterministic safety validation")

    approved, rejected, preserved, flagged = (
        st.columns(4)
    )

    approved.metric(
        "Approved",

        result.validation.approved_count,
    )

    rejected.metric(
        "Rejected",

        result.validation.rejected_count,
    )

    preserved.metric(
        "Preserved",

        result.validation.preserved_count,
    )

    flagged.metric(
        "Flagged",

        result.validation.flagged_count,
    )

    st.caption(
        "AI recommendations are not automatically "
        "trusted. Python validation determines "
        "which proposed operations can execute."
    )

    with st.expander(
        "Validation and execution outcomes",
        expanded=False,
    ):

        outcome_rows = []

        for entry in result.execution.audit.entries:

            outcome_rows.append({
                "Issue ID": entry.issue_id,

                "Outcome": entry.status,

                "Reason": entry.reason,
            })

        if outcome_rows:

            st.dataframe(
                outcome_rows,

                use_container_width=True,

                hide_index=True,
            )

        else:

            st.caption(
                "No execution outcomes to report."
            )

    st.divider()

    st.markdown("#### Analytical evidence")

    st.caption(
        f"{agent_result.tool_calls} analytical "
        "tool calls performed."
    )

    if not agent_result.evidence:

        st.caption(
            "No analytical evidence was collected."
        )

    for evidence in agent_result.evidence:

        with st.expander(
            f"{evidence.evidence_id} — "
            f"{evidence.tool_name}",
            expanded=False,
        ):

            st.markdown("**Tool arguments**")

            st.json(evidence.arguments)

            st.markdown("**Collected evidence**")

            st.json(evidence.result)

    if agent_result.warnings:

        with st.expander(
            "Investigation warnings",
            expanded=False,
        ):

            for warning in agent_result.warnings:

                st.warning(warning)

def render_quality_comparison(result):

    st.markdown("#### Before-and-after comparison")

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

    comparison_rows = []

    for name, old, new in metrics:

        difference = new - old

        comparison_rows.append({
            "Metric": name,

            "Before": old,

            "After": new,

            "Change": (
                f"{difference:+,}"
                if difference != 0
                else "No change"
            ),
        })

    table_column, chart_column = st.columns(
        [1, 1],

        gap="large",
    )

    with table_column:

        st.dataframe(
            comparison_rows,

            use_container_width=True,

            hide_index=True,
        )

    with chart_column:

        chart_data = pd.DataFrame({
            "Metric": [
                "Missing values",
                "Duplicate rows",
                "Potential issues",
            ],

            "Before": [
                before.missing_values,
                before.duplicate_rows,
                before.potential_issues,
            ],

            "After": [
                after.missing_values,
                after.duplicate_rows,
                after.potential_issues,
            ],
        })

        st.bar_chart(
            chart_data,

            x="Metric",

            y=["Before", "After"],

            horizontal=True,

            stack=False,

            color=["#94A3B8", "#6366F1"],

            height=260,
        )

    st.caption(
        "A reduction in detected issues does not "
        "automatically establish business correctness. "
        "Legitimate anomalies and intentional missing "
        "values may remain in the cleaned dataset."
    )

    st.markdown("#### Issue resolution")

    issue_comparisons = (
        result.comparison.issue_comparisons
    )

    resolved_count = sum(
        issue.status == "resolved"
        for issue in issue_comparisons
    )

    reduced_count = sum(
        issue.status == "reduced"
        for issue in issue_comparisons
    )

    unchanged_count = sum(
        issue.status == "unchanged"
        for issue in issue_comparisons
    )

    increased_count = sum(
        issue.status in {"increased", "new"}
        for issue in issue_comparisons
    )

    resolved, reduced, unchanged, increased = (
        st.columns(4)
    )

    resolved.metric(
        "Resolved",
        resolved_count,
    )

    reduced.metric(
        "Reduced",
        reduced_count,
    )

    unchanged.metric(
        "Unchanged",
        unchanged_count,
    )

    increased.metric(
        "New or increased",
        increased_count,
    )

    issue_rows = []

    for issue in issue_comparisons:

        issue_name = (
            format_issue_label(issue.issue_type.value)
        )

        subtype = (
            format_issue_label(issue.subtype)
            if issue.subtype
            else "-"
        )

        issue_rows.append({
            "Issue": issue_name,

            "Column": (
                issue.column
                or "Entire dataset"
            ),

            "Subtype": subtype,

            "Before": issue.before_count,

            "After": issue.after_count,

            "Status": issue.status.title(),
        })

    if issue_rows:

        st.dataframe(
            issue_rows,

            use_container_width=True,

            hide_index=True,
        )

    else:

        st.success(
            "No supported potential issues "
            "were detected."
        )

    with st.expander(
        "Inspect remaining potential issues",

        expanded=False,
    ):

        if not result.remaining_issues:

            st.caption(
                "No remaining supported "
                "potential issues."
            )

        for issue in result.remaining_issues:

            st.markdown(
                f"**{format_issue_label(issue.issue_type.value)}**"
            )

            st.caption(
                f"Column: "
                f"{issue.column or 'Entire dataset'}"
            )

            st.write(issue.description)

            st.write(
                f"Affected count: "
                f"{issue.affected_count:,}"
            )

            st.divider()

def render_cleaned_dataset(result):

    st.markdown("#### Dataset preview")

    preview_type = st.radio(
        "Select dataset",

        options=[
            "Cleaned dataset",
            "Original dataset",
        ],

        horizontal=True,

        key="results_preview_type",
    )

    if preview_type == "Cleaned dataset":

        dataframe = result.cleaned_dataframe

    else:

        dataframe = result.original_dataframe

    rows_column, columns_column = st.columns(2)

    rows_column.metric(
        "Rows",
        f"{len(dataframe):,}",
    )

    columns_column.metric(
        "Columns",
        len(dataframe.columns),
    )

    preview_limit = st.selectbox(
        "Rows to display",

        options=[10, 25, 50, 100],

        index=0,

        key="results_preview_limit",
    )

    st.dataframe(
        dataframe.head(preview_limit),

        use_container_width=True,

        hide_index=True,
    )

    st.caption(
        f"Showing "
        f"{min(preview_limit, len(dataframe)):,} "
        f"of {len(dataframe):,} rows."
    )

    st.caption(
        "The original dataset is retained separately "
        "from the cleaned dataset."
    )

def render_results_tab():

    st.subheader("Cleaning results")

    result = st.session_state.pipeline_result

    if result is None:

        st.info(
            "Analyze and clean a dataset "
            "to view the results."
        )

        return

    summary = result.execution.summary

    if result.agent_result.mode == "mock":

        st.info(
            "These results were generated "
            "using the local mock agent."
        )

    if result.agent_result.status == "fallback":

        st.warning(
            "The investigation used conservative "
            "fallback behavior. Unverified issues "
            "were preserved."
        )

    st.markdown("#### Execution summary")

    applied, modified, removed, flagged = st.columns(4)

    applied.metric(
        "Applied operations",
        summary.applied_operations,
    )

    modified.metric(
        "Modified cells",
        summary.modified_cells,
    )

    removed.metric(
        "Removed rows",
        summary.removed_rows,
    )

    flagged.metric(
        "Issues requiring review",
        summary.flagged_issues,
    )

    if summary.applied_operations == 0:

        st.info(
            "No cleaning operations were applied. "
            "The original data was retained."
        )

    else:

        st.success(
            f"{summary.applied_operations} "
            "validated cleaning operation(s) "
            "successfully applied."
        )

    st.divider()

    render_quality_comparison(result)

    st.divider()

    render_cleaned_dataset(result)

    st.divider()

    render_downloads(result)


def render_audit_tab():

    st.subheader("Cleaning audit trail")

    result = st.session_state.pipeline_result

    if result is None:

        st.info(
            "Analyze and clean a dataset "
            "to view the audit trail."
        )

        return

    audit = result.execution.audit

    entries = audit.entries

    summary = result.execution.summary

    st.caption(
        f"Audit created at: {format_audit_timestamp(audit.created_at)}"
    )

    applied, rejected, preserved, flagged, skipped = (
        st.columns(5)
    )

    applied.metric(
        "Applied",
        summary.applied_operations,
    )

    rejected.metric(
        "Rejected",
        summary.rejected_operations,
    )

    preserved.metric(
        "Preserved",
        summary.preserved_issues,
    )

    flagged.metric(
        "Flagged",
        sum(
            entry.status == "flagged"
            for entry in entries
        ),
    )

    skipped.metric(
        "Skipped",
        summary.skipped_operations,
    )

    st.divider()

    if not entries:

        st.info(
            "No cleaning actions or issue "
            "decisions were recorded."
        )

        return

    issues_by_id = {
        issue.issue_id: issue
        for issue in result.original_issues
    }

    decisions_by_id = {
        decision.issue_id: decision
        for decision
        in result.agent_result.plan.decisions
    }

    status_options = [
        "All",
        "Applied",
        "Preserved",
        "Flagged",
        "Rejected",
        "Skipped",
    ]

    selected_status = st.selectbox(
        "Filter by execution outcome",

        options=status_options,

        key="audit_status_filter",
    )

    filtered_entries = [
        entry
        for entry in entries
        if (
            selected_status == "All"
            or entry.status
            == selected_status.lower()
        )
    ]

    st.caption(
        f"Showing {len(filtered_entries)} "
        f"of {len(entries)} audit entries."
    )

    if not filtered_entries:

        st.info(
            "No audit entries match "
            "the selected outcome."
        )

        return

    for entry in filtered_entries:

        issue = issues_by_id.get(
            entry.issue_id
        )

        decision = decisions_by_id.get(
            entry.issue_id
        )

        issue_name = (
            format_issue_label(issue.issue_type.value)
            if issue
            else "Cleaning decision"
        )

        if issue is not None:

            subtype = issue.details.get(
                "anomaly_type"
            )

            if subtype:

                issue_name = (
                    format_issue_label(subtype)
                )

        heading = (
            f"{entry.issue_id} — "
            f"{issue_name} — "
            f"{entry.status.title()}"
        )

        with st.expander(
            heading,

            expanded=(
                entry.status == "applied"
            ),
        ):

            if issue is not None:

                st.caption(
                    f"Column: "
                    f"{issue.column or 'Entire dataset'}"
                )

            if decision is not None:

                st.markdown("**AI recommendation**")

                st.write(
                    decision.decision.value
                )

                if decision.operation is not None:

                    st.write(
                        f"Proposed operation: "
                        f"{decision.operation.value}"
                    )

                st.write(decision.reason)

                st.caption(
                    "Evidence: "
                    + (
                        ", ".join(
                            decision.evidence_ids
                        )
                        or "None"
                    )
                )

            st.markdown("**Execution outcome**")

            if entry.status == "applied":

                st.success(entry.reason)

            elif entry.status == "rejected":

                st.error(entry.reason)

            elif entry.status in {
                "flagged",
                "skipped",
            }:

                st.warning(entry.reason)

            else:

                st.info(entry.reason)

            if entry.cell_changes:

                st.markdown(
                    "**Recorded cell changes**"
                )

                change_rows = []

                for change in entry.cell_changes:

                    change_data = (
                        change.model_dump(
                            mode="json"
                        )
                    )

                    formatted_change = {}

                    for field, value in (
                        change_data.items()
                    ):

                        label = (
                            field.replace("_", " ")
                            .title()
                        )

                        if field in {
                            "row_index",
                            "column",
                        }:

                            formatted_change[label] = (
                                value
                            )

                        else:

                            formatted_change[label] = (
                                repr(value)
                            )

                    change_rows.append(
                        formatted_change
                    )

                st.dataframe(
                    change_rows,

                    use_container_width=True,

                    hide_index=True,
                )

                st.caption(
                    "Quoted values expose leading "
                    "and trailing whitespace. "
                    "Row indices refer to the "
                    "original dataset."
                )

            if entry.rows_removed:

                st.markdown(
                    "**Recorded row removals**"
                )

                removed_indices = list(
                    entry.rows_removed
                )

                st.write(
                    f"Original row indices: "
                    f"{removed_indices}"
                )

                original_dataframe = (
                    result.original_dataframe
                )

                available_indices = [
                    index
                    for index in removed_indices
                    if index
                    in original_dataframe.index
                ]

                if available_indices:

                    removed_records = (
                        original_dataframe.loc[
                            available_indices
                        ]
                    )

                    st.dataframe(
                        removed_records,

                        use_container_width=True,
                    )

                st.caption(
                    "These records are displayed "
                    "from the original dataset."
                )

    st.divider()

    st.caption(
        "The audit trail distinguishes AI "
        "recommendations from actual execution "
        "outcomes. Flagged, rejected and skipped "
        "operations are not counted as applied "
        "corrections."
    )

    st.download_button(
        label="Download complete audit trail",

        data=result.audit_json(),

        file_name=(
            f"{Path(result.metadata.filename).stem}"
            "_audit.json"
        ),

        mime="application/json",

        use_container_width=True,

        on_click="ignore",

        key="download_complete_audit",
    )

def render_downloads(result):

    st.markdown("#### Export results")

    st.caption(
        "Download the cleaned dataset and "
        "supporting documentation."
    )

    filename_stem = Path(
        result.metadata.filename
    ).stem

    csv_column, audit_column, report_column = (
        st.columns(3)
    )

    with csv_column:

        st.download_button(
            label="Download cleaned CSV",

            data=result.cleaned_csv(),

            file_name=(
                f"{filename_stem}_cleaned.csv"
            ),

            mime="text/csv",

            type="primary",

            use_container_width=True,

            on_click="ignore",

            key="download_cleaned_csv",
        )

        st.caption(
            "Dataset containing validated changes."
        )

    with audit_column:

        st.download_button(
            label="Download audit JSON",

            data=result.audit_json(),

            file_name=(
                f"{filename_stem}_audit.json"
            ),

            mime="application/json",

            use_container_width=True,

            on_click="ignore",

            key="download_audit_json",
        )

        st.caption(
            "Detailed record of cleaning actions."
        )

    with report_column:

        st.download_button(
            label="Download quality report",

            data=result.report_json(),

            file_name=(
                f"{filename_stem}_quality_report.json"
            ),

            mime="application/json",

            use_container_width=True,

            on_click="ignore",

            key="download_quality_report",
        )

        st.caption(
            "Investigation and quality comparison."
        )

    st.caption(
        "Downloads may contain original dataset "
        "values. Handle exported files appropriately."
    )


def main():

    initialize_session_state()

    st.markdown(
        """<style>
        .block-container {
            padding-top: 4.5rem;
            padding-bottom: 2rem;
        }
        [data-testid="stVerticalBlock"] {
            gap: 0.65rem;
        }
        [data-testid="stMarkdownContainer"] hr {
            margin: 0.8rem 0;
        }
        </style>""",
        unsafe_allow_html=True,
    )
    render_header()

    upload_tab, investigation_tab, results_tab, audit_tab = (
        st.tabs([
            "Upload",
            "Investigation",
            "Results",
            "Audit trail",
        ])
    )

    with upload_tab:

        render_upload_tab()

    with investigation_tab:

        render_investigation_tab()

    with results_tab:

        render_results_tab()

    with audit_tab:

        render_audit_tab()


if __name__ == "__main__":

    main()