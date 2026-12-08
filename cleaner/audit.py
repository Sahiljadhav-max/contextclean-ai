import json

from datetime import datetime, timezone

from cleaner.schemas import (
    AuditEntry,
    ExecutionSummary,
)


class CleaningAudit:

    def __init__(self):

        self._entries: list[AuditEntry] = []

        self.created_at = datetime.now(
            timezone.utc
        ).isoformat()

    @property
    def entries(self) -> list[AuditEntry]:

        return [
            entry.model_copy(deep=True)
            for entry in self._entries
        ]

    def add(
        self,
        entry: AuditEntry,
    ) -> None:

        self._entries.append(
            entry.model_copy(deep=True)
        )

    def summarize(
        self,
        original_rows: int,
        cleaned_rows: int,
    ) -> ExecutionSummary:

        modified_cells = set()

        removed_rows = set()

        for entry in self._entries:

            if entry.status != "applied":

                continue

            for change in entry.cell_changes:

                modified_cells.add(
                    (
                        change.row_index,
                        change.column,
                    )
                )

            removed_rows.update(
                entry.rows_removed
            )

        # Exclude cells belonging to deleted rows.

        modified_cells = {
            (index, column)
            for index, column in modified_cells
            if index not in removed_rows
        }

        return ExecutionSummary(
            original_rows=original_rows,

            cleaned_rows=cleaned_rows,

            modified_cells=len(
                modified_cells
            ),

            removed_rows=len(
                removed_rows
            ),

            applied_operations=sum(
                entry.status == "applied"
                for entry in self._entries
            ),

            skipped_operations=sum(
                entry.status == "skipped"
                for entry in self._entries
            ),

            rejected_operations=sum(
                entry.status == "rejected"
                for entry in self._entries
            ),

            preserved_issues=sum(
                entry.status == "preserved"
                for entry in self._entries
            ),

            flagged_issues=sum(
                entry.status in {
                    "flagged",
                    "rejected",
                    "skipped",
                }
                for entry in self._entries
            ),
        )

    def to_dict(
        self,
        summary: ExecutionSummary,
    ) -> dict:

        return {
            "created_at": self.created_at,

            "summary": summary.model_dump(
                mode="json"
            ),

            "entries": [
                entry.model_dump(mode="json")
                for entry in self._entries
            ],
        }

    def to_json(
        self,
        summary: ExecutionSummary,
    ) -> str:

        return json.dumps(
            self.to_dict(summary),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )