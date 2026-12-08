from dataclasses import dataclass

import pandas as pd

from cleaner.audit import CleaningAudit

from cleaner.schemas import (
    AuditEntry,
    CellChange,
    CleaningOperation,
    DecisionType,
    ExecutionSummary,
    ValidatedDecision,
    ValidationResult,
)


class CleaningExecutionError(ValueError):
    """Raised when execution preconditions fail."""


@dataclass
class ExecutionResult:

    dataframe: pd.DataFrame

    audit: CleaningAudit

    summary: ExecutionSummary


OPERATION_PRIORITY = {
    CleaningOperation.REMOVE_VERIFIED_DUPLICATES: 0,

    CleaningOperation.TRIM_WHITESPACE: 1,

    CleaningOperation.NORMALIZE_CATEGORY: 2,

    CleaningOperation.NORMALIZE_NUMERIC_FORMAT: 3,

    CleaningOperation.NORMALIZE_DATE_FORMAT: 4,

    CleaningOperation.FILL_DETERMINISTIC_MISSING: 5,
}


def require(
    condition: bool,
    message: str,
) -> None:

    if not condition:

        raise CleaningExecutionError(message)


def make_audit_entry(
    decision: ValidatedDecision,
    status: str,
    reason: str,
    cell_changes: list[CellChange] | None = None,
    rows_removed: list[int] | None = None,
) -> AuditEntry:

    return AuditEntry(
        issue_id=decision.issue_id,

        operation=decision.operation,

        status=status,

        reason=reason,

        evidence_ids=decision.evidence_ids,

        cell_changes=cell_changes or [],

        rows_removed=rows_removed or [],
    )


def validate_execution_structure(
    decision: ValidatedDecision,
) -> None:

    require(
        decision.approved,
        "Operation has not been approved.",
    )

    require(
        decision.original_decision
        == DecisionType.AUTO_FIX,
        "Original decision is not AUTO_FIX.",
    )

    require(
        decision.final_decision
        == DecisionType.AUTO_FIX,
        "Final decision is not AUTO_FIX.",
    )

    require(
        decision.operation in OPERATION_PRIORITY,
        "Unsupported operation.",
    )

    require(
        bool(decision.evidence_ids),
        "Approved operation has no evidence.",
    )

    require(
        bool(
            decision.cell_changes
            or decision.rows_to_remove
        ),
        "Operation contains no changes.",
    )

    if (
        decision.operation
        == CleaningOperation.REMOVE_VERIFIED_DUPLICATES
    ):

        require(
            not decision.cell_changes,
            "Duplicate removal cannot modify cells.",
        )

    else:

        require(
            not decision.rows_to_remove,
            "Cell operations cannot delete rows.",
        )


def check_original_cell(
    original: pd.DataFrame,
    change: CellChange,
) -> None:

    require(
        change.row_index in original.index,
        "Original row does not exist.",
    )

    require(
        change.column in original.columns,
        "Original column does not exist.",
    )

    value = original.at[
        change.row_index,
        change.column,
    ]

    require(
        not pd.isna(value),
        "Original cell cannot be verified.",
    )

    require(
        str(value) == change.old_value,
        "Original cell value has changed.",
    )


def apply_cell_operation(
    original: pd.DataFrame,
    working: pd.DataFrame,
    decision: ValidatedDecision,
) -> tuple[pd.DataFrame, list[CellChange]]:

    # Stage the complete operation before modifying
    # the working dataset.

    staged = {}

    for change in decision.cell_changes:

        check_original_cell(
            original,
            change,
        )

        key = (
            change.row_index,
            change.column,
        )

        if key in staged:

            require(
                staged[key].new_value
                == change.new_value,
                "Conflicting changes within operation.",
            )

            continue

        staged[key] = change

    actual_changes = []

    for change in staged.values():

        # A verified duplicate may already
        # have been removed.

        if change.row_index not in working.index:

            continue

        current = working.at[
            change.row_index,
            change.column,
        ]

        require(
            not pd.isna(current),
            "Current cell cannot be verified.",
        )

        current = str(current)

        # An earlier operation may have
        # already produced the desired value.

        if current == change.new_value:

            continue

        if current != change.old_value:

            # Permit category normalization after
            # an earlier whitespace correction.

            compatible_trim = (
                decision.operation
                == CleaningOperation.NORMALIZE_CATEGORY

                and current
                == change.old_value.strip()

                and current.casefold()
                == change.new_value.casefold()
            )

            require(
                compatible_trim,
                "Conflicting overlapping changes.",
            )

        actual_changes.append(
            CellChange(
                row_index=change.row_index,

                column=change.column,

                old_value=current,

                new_value=change.new_value,
            )
        )

    # All preconditions passed.
    # Commit changes to a separate copy.

    candidate = working.copy(deep=True)

    for change in actual_changes:

        candidate.at[
            change.row_index,
            change.column,
        ] = change.new_value

    return candidate, actual_changes


def apply_row_removal(
    original: pd.DataFrame,
    working: pd.DataFrame,
    decision: ValidatedDecision,
) -> tuple[pd.DataFrame, list[int]]:

    requested_rows = list(
        dict.fromkeys(
            decision.rows_to_remove
        )
    )

    require(
        all(
            index in original.index
            for index in requested_rows
        ),
        "Requested row does not exist.",
    )

    rows_to_remove = [
        index
        for index in requested_rows
        if index in working.index
    ]

    candidate = working.drop(
        index=rows_to_remove
    ).copy(deep=True)

    # Independently verify that an identical
    # record survives for every removed row.

    surviving_rows = set(
        tuple(row)
        for row in candidate.itertuples(
            index=False,
            name=None,
        )
    )

    for index in rows_to_remove:

        original_row = tuple(
            original.loc[index].tolist()
        )

        require(
            original_row in surviving_rows,
            "Removal would delete the last "
            "identical record.",
        )

    return candidate, rows_to_remove


def execute_cleaning(
    dataframe: pd.DataFrame,
    validation: ValidationResult,
) -> ExecutionResult:

    require(
        dataframe.index.is_unique,
        "Dataset row indexes must be unique.",
    )

    require(
        dataframe.columns.is_unique,
        "Dataset columns must be unique.",
    )

    issue_ids = [
        item.issue_id
        for item in validation.decisions
    ]

    require(
        len(issue_ids) == len(set(issue_ids)),
        "Duplicate validated issue IDs.",
    )

    original = dataframe.copy(deep=True)

    working = dataframe.copy(deep=True)

    audit = CleaningAudit()

    approved_decisions = []

    for decision in validation.decisions:

        if decision.approved:

            approved_decisions.append(
                decision
            )

            continue

        if (
            decision.original_decision
            == DecisionType.AUTO_FIX
        ):

            status = "rejected"

        elif (
            decision.final_decision
            == DecisionType.PRESERVE
        ):

            status = "preserved"

        else:

            status = "flagged"

        audit.add(
            make_audit_entry(
                decision,
                status,
                decision.reason,
            )
        )

    approved_decisions.sort(
        key=lambda item: OPERATION_PRIORITY.get(
            item.operation,
            999,
        )
    )

    for decision in approved_decisions:

        try:

            validate_execution_structure(
                decision
            )

            if (
                decision.operation
                == CleaningOperation.REMOVE_VERIFIED_DUPLICATES
            ):

                candidate, removed = apply_row_removal(
                    original,
                    working,
                    decision,
                )

                changes = []

            else:

                candidate, changes = apply_cell_operation(
                    original,
                    working,
                    decision,
                )

                removed = []

            if not changes and not removed:

                audit.add(
                    make_audit_entry(
                        decision,
                        "skipped",
                        "No additional changes required.",
                    )
                )

                continue

            # Commit only after the complete
            # operation succeeds.

            working = candidate

            audit.add(
                make_audit_entry(
                    decision,
                    "applied",
                    "Validated changes applied.",
                    cell_changes=changes,
                    rows_removed=removed,
                )
            )

        except (
            CleaningExecutionError,
            TypeError,
            ValueError,
            KeyError,
        ) as exc:

            audit.add(
                make_audit_entry(
                    decision,
                    "rejected",
                    str(exc),
                )
            )

    summary = audit.summarize(
        original_rows=len(original),

        cleaned_rows=len(working),
    )

    return ExecutionResult(
        dataframe=working,

        audit=audit,

        summary=summary,
    )