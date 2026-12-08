import re

from datetime import date
from decimal import Decimal, InvalidOperation

import pandas as pd

from cleaner.profiler import missing_mask

from cleaner.schemas import (
    BusinessRules,
    CellChange,
    CleaningDecision,
    CleaningOperation,
    CleaningPlan,
    DataQualityIssue,
    DatasetProfile,
    DecisionType,
    Evidence,
    IssueType,
    SemanticType,
    ValidatedDecision,
    ValidationResult,
)

from cleaner.tools import TOOL_REGISTRY


class SafetyValidationError(ValueError):
    """Raised when a cleaning operation is unsafe."""


OPERATION_ISSUE_TYPES = {
    CleaningOperation.TRIM_WHITESPACE:
        IssueType.WHITESPACE,

    CleaningOperation.NORMALIZE_CATEGORY:
        IssueType.INCONSISTENT_CATEGORY,

    CleaningOperation.NORMALIZE_NUMERIC_FORMAT:
        IssueType.INCONSISTENT_FORMAT,

    CleaningOperation.NORMALIZE_DATE_FORMAT:
        IssueType.INCONSISTENT_FORMAT,

    CleaningOperation.REMOVE_VERIFIED_DUPLICATES:
        IssueType.DUPLICATE_RECORD,

    CleaningOperation.FILL_DETERMINISTIC_MISSING:
        IssueType.MISSING_VALUE,
}


OPERATION_EVIDENCE_TOOLS = {
    CleaningOperation.TRIM_WHITESPACE: {
        "inspect_column",
        "get_value_counts",
    },

    CleaningOperation.NORMALIZE_CATEGORY: {
        "get_value_counts",
        "inspect_column",
    },

    CleaningOperation.NORMALIZE_NUMERIC_FORMAT: {
        "inspect_column",
        "get_value_counts",
    },

    CleaningOperation.NORMALIZE_DATE_FORMAT: {
        "inspect_column",
        "get_value_counts",
    },

    CleaningOperation.REMOVE_VERIFIED_DUPLICATES: {
        "inspect_duplicate_groups",
    },

    CleaningOperation.FILL_DETERMINISTIC_MISSING: {
        "inspect_missing_patterns",
        "inspect_related_values",
    },
}


def require(
    condition: bool,
    message: str,
) -> None:

    if not condition:

        raise SafetyValidationError(message)


def validate_parameters(
    parameters: dict,
    required_keys: set[str],
) -> None:

    require(
        set(parameters) == required_keys,
        "Invalid operation parameters.",
    )


def get_column(
    dataframe: pd.DataFrame,
    profile: DatasetProfile,
    column: str,
):

    require(
        isinstance(column, str)
        and column in dataframe.columns,
        "Invalid target column.",
    )

    column_profile = next(
        (
            item
            for item in profile.columns
            if item.name == column
        ),
        None,
    )

    require(
        column_profile is not None,
        "Target column is missing from profile.",
    )

    return column_profile


def verify_evidence(
    dataframe: pd.DataFrame,
    decision: CleaningDecision,
    evidence_lookup: dict[str, Evidence],
    target_column: str,
    related_column: str | None = None,
) -> None:

    require(
        bool(decision.evidence_ids),
        "Supporting evidence is required.",
    )

    allowed_tools = OPERATION_EVIDENCE_TOOLS[
        decision.operation
    ]

    relevant = False

    for evidence_id in decision.evidence_ids:

        evidence = evidence_lookup.get(
            evidence_id
        )

        require(
            evidence is not None,
            "Referenced evidence does not exist.",
        )

        if evidence.tool_name not in allowed_tools:

            continue

        arguments = evidence.arguments

        if (
            decision.operation
            == CleaningOperation.REMOVE_VERIFIED_DUPLICATES
        ):

            matches = (
                arguments.get("identifier_column")
                == target_column
            )

        else:

            matches = (
                arguments.get("column")
                == target_column
            )

        if related_column is not None:

            matches = (
                matches
                and arguments.get("related_column")
                == related_column
            )

        if not matches:

            continue

        tool = TOOL_REGISTRY.get(
            evidence.tool_name
        )

        require(
            tool is not None,
            "Evidence tool is unsupported.",
        )

        try:

            verified_result = tool(
                dataframe,
                **arguments,
            )

        except (TypeError, ValueError) as exc:

            raise SafetyValidationError(
                "Unable to reproduce evidence."
            ) from exc

        require(
            verified_result == evidence.result,
            "Evidence does not match the dataset.",
        )

        relevant = True

    require(
        relevant,
        "No relevant evidence supports the operation.",
    )


def create_change(
    index: int,
    column: str,
    old_value: str,
    new_value: str,
) -> CellChange:

    return CellChange(
        row_index=int(index),
        column=column,
        old_value=str(old_value),
        new_value=str(new_value),
    )


def trim_whitespace(
    dataframe: pd.DataFrame,
    column: str,
) -> list[CellChange]:

    changes = []

    for index, value in dataframe[column].items():

        if pd.isna(value):

            continue

        original = str(value)

        cleaned = original.strip()

        if cleaned and cleaned != original:

            changes.append(
                create_change(
                    index,
                    column,
                    original,
                    cleaned,
                )
            )

    return changes


def normalize_category(
    dataframe: pd.DataFrame,
    column: str,
    mapping: dict,
) -> list[CellChange]:

    require(
        isinstance(mapping, dict)
        and bool(mapping),
        "A non-empty category mapping is required.",
    )

    existing_values = set(
        dataframe[column].dropna().astype(str)
    )

    for source, target in mapping.items():

        require(
            isinstance(source, str)
            and isinstance(target, str),
            "Category mappings must contain strings.",
        )

        require(
            bool(source.strip())
            and bool(target.strip()),
            "Empty category labels are not allowed.",
        )

        require(
            source in existing_values,
            "Source category does not exist.",
        )

        require(
            target in existing_values,
            "Canonical category does not exist.",
        )

        require(
            target == target.strip(),
            "Canonical category contains whitespace.",
        )

        require(
            source.strip().casefold()
            == target.strip().casefold(),
            "Mapping changes category meaning.",
        )

        require(
            target not in mapping
            or mapping[target] == target,
            "Chained category mappings are not allowed.",
        )

    changes = []

    for index, value in dataframe[column].items():

        if pd.isna(value):

            continue

        original = str(value)

        cleaned = mapping.get(
            original,
            original,
        )

        if cleaned != original:

            changes.append(
                create_change(
                    index,
                    column,
                    original,
                    cleaned,
                )
            )

    return changes


def parse_numeric_format(
    value: str,
) -> str | None:

    text = value.strip()

    # Support only clearly grouped thousands
    # using commas and optional decimal points.

    pattern = (
        r"[+-]?\d{1,3}"
        r"(?:,\d{3})+"
        r"(?:\.\d+)?"
    )

    if not re.fullmatch(pattern, text):

        return None

    # A single comma with three following digits
    # could represent a decimal separator.

    if text.count(",") == 1 and "." not in text:

        return None

    cleaned = text.replace(",", "")

    try:

        number = Decimal(cleaned)

    except InvalidOperation:

        return None

    if not number.is_finite():

        return None

    return cleaned


def normalize_numeric_format(
    dataframe: pd.DataFrame,
    column: str,
) -> list[CellChange]:

    changes = []

    for index, value in dataframe[column].items():

        if pd.isna(value):

            continue

        original = str(value)

        cleaned = parse_numeric_format(
            original
        )

        if cleaned is not None:

            if cleaned != original:

                changes.append(
                    create_change(
                        index,
                        column,
                        original,
                        cleaned,
                    )
                )

    return changes


def parse_unambiguous_date(
    value: str,
) -> str | None:

    text = value.strip()

    year_first = re.fullmatch(
        r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})",
        text,
    )

    year_last = re.fullmatch(
        r"(\d{1,2})[-/](\d{1,2})[-/](\d{4})",
        text,
    )

    if year_first:

        year, month, day = map(
            int,
            year_first.groups(),
        )

    elif year_last:

        first, second, year = map(
            int,
            year_last.groups(),
        )

        if first > 12 and second <= 12:

            day, month = first, second

        elif second > 12 and first <= 12:

            month, day = first, second

        elif first == second:

            day = first
            month = second

        else:

            return None

    else:

        return None

    try:

        return date(
            year,
            month,
            day,
        ).isoformat()

    except ValueError:

        return None


def normalize_date_format(
    dataframe: pd.DataFrame,
    column: str,
) -> list[CellChange]:

    changes = []

    for index, value in dataframe[column].items():

        if pd.isna(value):

            continue

        original = str(value)

        cleaned = parse_unambiguous_date(
            original
        )

        if cleaned is not None:

            if cleaned != original:

                changes.append(
                    create_change(
                        index,
                        column,
                        original,
                        cleaned,
                    )
                )

    return changes


def verified_duplicate_rows(
    dataframe: pd.DataFrame,
    identifier_column: str,
) -> list[int]:

    valid_rows = dataframe.loc[
        ~missing_mask(
            dataframe[identifier_column]
        )
    ]

    repeated = valid_rows[
        identifier_column
    ].duplicated(keep=False)

    repeated_rows = valid_rows.loc[
        repeated
    ]

    rows_to_remove = []

    for _, group in repeated_rows.groupby(
        identifier_column,
        sort=False,
    ):

        # Conflicting records are never deleted.

        if len(group.drop_duplicates()) != 1:

            continue

        rows_to_remove.extend(
            int(index)
            for index in group.index[1:]
        )

    return rows_to_remove


def fill_deterministic_missing(
    dataframe: pd.DataFrame,
    column: str,
    reference_column: str,
) -> list[CellChange]:

    target_missing = missing_mask(
        dataframe[column]
    )

    reference_missing = missing_mask(
        dataframe[reference_column]
    )

    known = dataframe.loc[
        ~target_missing
        & ~reference_missing
    ]

    lookup = {}

    for reference, group in known.groupby(
        reference_column,
        sort=False,
    ):

        values = (
            group[column]
            .astype(str)
            .unique()
        )

        # Require repeated supporting observations.

        if len(group) >= 2 and len(values) == 1:

            lookup[str(reference)] = str(
                values[0]
            )

    candidates = dataframe.loc[
        target_missing
        & ~reference_missing
    ]

    changes = []

    for index, row in candidates.iterrows():

        reference = str(
            row[reference_column]
        )

        if reference not in lookup:

            continue

        old_value = row[column]

        if pd.isna(old_value):

            # CSV loader normally represents
            # missing values as empty strings.

            continue

        changes.append(
            create_change(
                index,
                column,
                old_value,
                lookup[reference],
            )
        )

    return changes


def validate_auto_fix(
    dataframe: pd.DataFrame,
    profile: DatasetProfile,
    issue: DataQualityIssue,
    decision: CleaningDecision,
    evidence_lookup: dict[str, Evidence],
    rules: BusinessRules,
) -> ValidatedDecision:

    operation = decision.operation

    parameters = decision.parameters

    require(
        operation in OPERATION_ISSUE_TYPES,
        "Unsupported cleaning operation.",
    )

    require(
        OPERATION_ISSUE_TYPES[operation]
        == issue.issue_type,
        "Operation does not match the detected issue.",
    )

    changes = []

    rows_to_remove = []

    if (
        operation
        == CleaningOperation.REMOVE_VERIFIED_DUPLICATES
    ):

        validate_parameters(
            parameters,
            {"identifier_column"},
        )

        identifier = parameters[
            "identifier_column"
        ]

        get_column(
            dataframe,
            profile,
            identifier,
        )

        require(
            identifier in rules.unique_identifiers,
            "Record identity has not been confirmed.",
        )

        verify_evidence(
            dataframe,
            decision,
            evidence_lookup,
            identifier,
        )

        rows_to_remove = verified_duplicate_rows(
            dataframe,
            identifier,
        )

    else:

        expected_keys = {"column"}

        if (
            operation
            == CleaningOperation.NORMALIZE_CATEGORY
        ):

            expected_keys.add("mapping")

        if (
            operation
            == CleaningOperation.FILL_DETERMINISTIC_MISSING
        ):

            expected_keys.add(
                "reference_column"
            )

        validate_parameters(
            parameters,
            expected_keys,
        )

        column = parameters["column"]

        column_profile = get_column(
            dataframe,
            profile,
            column,
        )

        require(
            column == issue.column,
            "Operation targets the wrong column.",
        )

        require(
            column_profile.semantic_type
            != SemanticType.IDENTIFIER
            and column not in rules.unique_identifiers,
            "Identifier modification is prohibited.",
        )

        reference_column = parameters.get(
            "reference_column"
        )

        verify_evidence(
            dataframe,
            decision,
            evidence_lookup,
            column,
            reference_column,
        )

        if (
            operation
            == CleaningOperation.TRIM_WHITESPACE
        ):

            require(
                column_profile.semantic_type
                == SemanticType.CATEGORICAL,
                "Automatic trimming is restricted "
                "to categorical columns.",
            )

            changes = trim_whitespace(
                dataframe,
                column,
            )

        elif (
            operation
            == CleaningOperation.NORMALIZE_CATEGORY
        ):

            require(
                column_profile.semantic_type
                == SemanticType.CATEGORICAL,
                "Target is not a categorical column.",
            )

            require(
                column in rules.case_insensitive_columns,
                "Category equivalence is not confirmed.",
            )

            changes = normalize_category(
                dataframe,
                column,
                parameters["mapping"],
            )

        elif (
            operation
            == CleaningOperation.NORMALIZE_NUMERIC_FORMAT
        ):

            require(
                column_profile.semantic_type
                == SemanticType.NUMERIC,
                "Target is not a numeric column.",
            )

            changes = normalize_numeric_format(
                dataframe,
                column,
            )

        elif (
            operation
            == CleaningOperation.NORMALIZE_DATE_FORMAT
        ):

            require(
                column_profile.semantic_type
                == SemanticType.DATE,
                "Target is not a date column.",
            )

            changes = normalize_date_format(
                dataframe,
                column,
            )

        elif (
            operation
            == CleaningOperation.FILL_DETERMINISTIC_MISSING
        ):

            get_column(
                dataframe,
                profile,
                reference_column,
            )

            require(
                reference_column != column,
                "Invalid deterministic relationship.",
            )

            require(
                rules.deterministic_relationships.get(
                    column
                ) == reference_column,
                "Deterministic relationship "
                "has not been confirmed.",
            )

            changes = fill_deterministic_missing(
                dataframe,
                column,
                reference_column,
            )

    require(
        bool(changes or rows_to_remove),
        "No safely correctable records were found.",
    )

    return ValidatedDecision(
        issue_id=issue.issue_id,
        original_decision=decision.decision,
        final_decision=DecisionType.AUTO_FIX,
        operation=operation,
        approved=True,
        reason="Operation passed deterministic validation.",
        evidence_ids=decision.evidence_ids,
        cell_changes=changes,
        rows_to_remove=rows_to_remove,
    )


def validate_plan(
    dataframe: pd.DataFrame,
    profile: DatasetProfile,
    issues: list[DataQualityIssue],
    plan: CleaningPlan,
    evidence: list[Evidence],
    rules: BusinessRules | None = None,
) -> ValidationResult:

    if rules is None:

        rules = BusinessRules()

    require(
        dataframe.index.is_unique,
        "Dataset row indexes must be unique.",
    )

    require(
        all(
            isinstance(index, int)
            for index in dataframe.index
        ),
        "Dataset requires integer row indexes.",
    )

    evidence_lookup = {
        item.evidence_id: item
        for item in evidence
    }

    require(
        len(evidence_lookup) == len(evidence),
        "Duplicate evidence IDs detected.",
    )

    decision_lookup = {
        item.issue_id: item
        for item in plan.decisions
    }

    results = []

    for issue in issues:

        decision = decision_lookup.get(
            issue.issue_id
        )

        if decision is None:

            results.append(
                ValidatedDecision(
                    issue_id=issue.issue_id,
                    original_decision=(
                        DecisionType.FLAG_FOR_REVIEW
                    ),
                    final_decision=(
                        DecisionType.FLAG_FOR_REVIEW
                    ),
                    reason="No cleaning decision supplied.",
                )
            )

            continue

        if decision.decision != DecisionType.AUTO_FIX:

            results.append(
                ValidatedDecision(
                    issue_id=issue.issue_id,
                    original_decision=decision.decision,
                    final_decision=decision.decision,
                    reason=decision.reason,
                    evidence_ids=decision.evidence_ids,
                )
            )

            continue

        try:

            validated = validate_auto_fix(
                dataframe,
                profile,
                issue,
                decision,
                evidence_lookup,
                rules,
            )

        except (
            SafetyValidationError,
            TypeError,
            KeyError,
        ) as exc:

            validated = ValidatedDecision(
                issue_id=issue.issue_id,
                original_decision=decision.decision,
                final_decision=(
                    DecisionType.FLAG_FOR_REVIEW
                ),
                approved=False,
                reason=str(exc),
                evidence_ids=decision.evidence_ids,
            )

        results.append(validated)

    approved_count = sum(
        item.approved
        for item in results
    )

    rejected_count = sum(
        item.original_decision == DecisionType.AUTO_FIX
        and not item.approved
        for item in results
    )

    preserved_count = sum(
        item.final_decision == DecisionType.PRESERVE
        for item in results
    )

    flagged_count = sum(
        item.final_decision == DecisionType.FLAG_FOR_REVIEW
        for item in results
    )

    return ValidationResult(
        decisions=results,
        approved_count=approved_count,
        rejected_count=rejected_count,
        preserved_count=preserved_count,
        flagged_count=flagged_count,
    )