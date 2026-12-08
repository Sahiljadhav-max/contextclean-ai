#These models establish consistent terminology throughout the application.
from enum import Enum
from typing import Any
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from pydantic import model_validator


class IssueType(str, Enum):
    MISSING_VALUE = "missing_value"
    DUPLICATE_RECORD = "duplicate_record"
    INCONSISTENT_CATEGORY = "inconsistent_category"
    WHITESPACE = "whitespace"
    INCONSISTENT_FORMAT = "inconsistent_format"
    NUMERICAL_ANOMALY = "numerical_anomaly"


class DecisionType(str, Enum):
    AUTO_FIX = "AUTO_FIX"
    PRESERVE = "PRESERVE"
    FLAG_FOR_REVIEW = "FLAG_FOR_REVIEW"


class CleaningOperation(str, Enum):
    TRIM_WHITESPACE = "trim_whitespace"
    NORMALIZE_CATEGORY = "normalize_category"
    NORMALIZE_NUMERIC_FORMAT = "normalize_numeric_format"
    NORMALIZE_DATE_FORMAT = "normalize_date_format"
    REMOVE_VERIFIED_DUPLICATES = "remove_verified_duplicates"
    FILL_DETERMINISTIC_MISSING = "fill_deterministic_missing"


class DatasetMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    row_count: int = Field(ge=1)
    column_count: int = Field(ge=1)
    columns: list[str]
    file_size_bytes: int = Field(gt=0)
    encoding: str

class SemanticType(str, Enum):
    IDENTIFIER = "identifier"
    NUMERIC = "numeric"
    DATE = "date"
    CATEGORICAL = "categorical"
    TEXT = "text"
    UNKNOWN = "unknown"


class ColumnProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    semantic_type: SemanticType
    total_count: int
    missing_count: int
    missing_percentage: float
    unique_count: int
    numeric_ratio: float
    date_ratio: float
    sample_values: list[str]
    top_values: dict[str, int]
    numeric_statistics: dict[str, float] | None = None


class DatasetProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_count: int
    column_count: int
    duplicate_row_count: int
    total_missing_values: int
    columns: list[ColumnProfile]


class DataQualityIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_id: str
    issue_type: IssueType
    column: str | None = None
    affected_count: int = Field(ge=1)
    description: str
    details: dict[str, Any] = Field(default_factory=dict)


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]

class ContextInterpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    likely_domain: str

    dataset_purpose: str

    observations: list[str] = Field(
        default_factory=list
    )

    assumptions: list[str] = Field(
        default_factory=list
    )

    uncertainties: list[str] = Field(
        default_factory=list
    )


class ToolRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_name: Literal[
        "inspect_column",
        "get_value_counts",
        "inspect_missing_patterns",
        "inspect_duplicate_groups",
        "inspect_related_values",
        "inspect_outliers",
    ]

    arguments: dict[str, Any]


class CleaningDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_id: str

    decision: DecisionType

    operation: CleaningOperation | None = None

    parameters: dict[str, Any] = Field(
        default_factory=dict
    )

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_decision(self):

        if self.decision == DecisionType.AUTO_FIX:

            if self.operation is None:
                raise ValueError(
                    "AUTO_FIX requires a cleaning operation."
                )

            if not self.evidence_ids:
                raise ValueError(
                    "AUTO_FIX requires supporting evidence."
                )

        else:

            if self.operation is not None:
                raise ValueError(
                    "Non-execution decisions cannot "
                    "contain a cleaning operation."
                )

            if self.parameters:
                raise ValueError(
                    "Non-execution decisions cannot "
                    "contain operation parameters."
                )

        return self


class CleaningPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context: ContextInterpretation

    decisions: list[CleaningDecision]

    @model_validator(mode="after")
    def validate_unique_issues(self):

        issue_ids = [
            decision.issue_id
            for decision in self.decisions
        ]

        if len(issue_ids) != len(set(issue_ids)):

            raise ValueError(
                "A cleaning plan cannot contain "
                "multiple decisions for the same issue."
            )

        return self


class AgentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["investigate", "finalize"]

    tool_requests: list[ToolRequest] = Field(
        default_factory=list,
        max_length=10,
    )

    plan: CleaningPlan | None = None

    @model_validator(mode="after")
    def validate_action(self):

        if self.action == "investigate":

            if not self.tool_requests:

                raise ValueError(
                    "Investigation requires at least "
                    "one tool request."
                )

            if self.plan is not None:

                raise ValueError(
                    "Investigation cannot include "
                    "a final cleaning plan."
                )

        elif self.action == "finalize":

            if self.plan is None:

                raise ValueError(
                    "Finalization requires a cleaning plan."
                )

            if self.tool_requests:

                raise ValueError(
                    "Finalization cannot include "
                    "additional tool requests."
                )

        return self

class AgentRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan: CleaningPlan

    evidence: list[Evidence] = Field(
        default_factory=list
    )

    investigation_rounds: int = Field(ge=0)

    tool_calls: int = Field(ge=0)

    llm_requests: int = Field(ge=0)

    mode: Literal["mock", "live"]

    status: Literal["completed", "fallback"]

    warnings: list[str] = Field(
        default_factory=list
    )

class BusinessRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unique_identifiers: list[str] = Field(
        default_factory=list
    )

    case_insensitive_columns: list[str] = Field(
        default_factory=list
    )

    deterministic_relationships: dict[str, str] = Field(
        default_factory=dict
    )


class CellChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_index: int

    column: str

    old_value: str

    new_value: str


class ValidatedDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_id: str

    original_decision: DecisionType

    final_decision: DecisionType

    operation: CleaningOperation | None = None

    approved: bool = False

    reason: str

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    cell_changes: list[CellChange] = Field(
        default_factory=list
    )

    rows_to_remove: list[int] = Field(
        default_factory=list
    )


class ValidationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[ValidatedDecision]

    approved_count: int = Field(ge=0)

    rejected_count: int = Field(ge=0)

    preserved_count: int = Field(ge=0)

    flagged_count: int = Field(ge=0)

class AuditEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_id: str

    operation: CleaningOperation | None = None

    status: Literal[
        "applied",
        "skipped",
        "rejected",
        "preserved",
        "flagged",
    ]

    reason: str

    evidence_ids: list[str] = Field(
        default_factory=list
    )

    cell_changes: list[CellChange] = Field(
        default_factory=list
    )

    rows_removed: list[int] = Field(
        default_factory=list
    )


class ExecutionSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_rows: int = Field(ge=0)

    cleaned_rows: int = Field(ge=0)

    modified_cells: int = Field(ge=0)

    removed_rows: int = Field(ge=0)

    applied_operations: int = Field(ge=0)

    skipped_operations: int = Field(ge=0)

    rejected_operations: int = Field(ge=0)

    preserved_issues: int = Field(ge=0)

    flagged_issues: int = Field(ge=0)

class QualitySnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    row_count: int = Field(ge=0)

    column_count: int = Field(ge=0)

    total_cells: int = Field(ge=0)

    missing_values: int = Field(ge=0)

    missing_percentage: float = Field(ge=0, le=100)

    duplicate_rows: int = Field(ge=0)

    duplicate_percentage: float = Field(ge=0, le=100)

    potential_issues: int = Field(ge=0)

    issues_by_type: dict[str, int] = Field(
        default_factory=dict
    )


class IssueComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issue_type: IssueType

    column: str | None = None

    subtype: str = ""

    before_count: int = Field(ge=0)

    after_count: int = Field(ge=0)

    status: Literal[
        "resolved",
        "reduced",
        "unchanged",
        "increased",
        "new",
    ]


class QualityComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")

    before: QualitySnapshot

    after: QualitySnapshot

    row_difference: int

    missing_value_difference: int

    duplicate_row_difference: int

    potential_issue_difference: int

    issue_comparisons: list[IssueComparison] = Field(
        default_factory=list
    )