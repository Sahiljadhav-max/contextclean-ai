import json

from dataclasses import dataclass
from typing import Any

import pandas as pd

from cleaner.agent import CleaningAgent

from cleaner.comparison import compare_quality

from cleaner.detector import detect_issues

from cleaner.executor import (
    ExecutionResult,
    execute_cleaning,
)

from cleaner.loader import load_csv

from cleaner.profiler import profile_dataset

from cleaner.schemas import (
    AgentRunResult,
    BusinessRules,
    DataQualityIssue,
    DatasetMetadata,
    DatasetProfile,
    QualityComparison,
    ValidationResult,
)

from cleaner.validator import validate_plan


@dataclass
class PipelineResult:

    metadata: DatasetMetadata

    original_dataframe: pd.DataFrame

    original_profile: DatasetProfile

    original_issues: list[DataQualityIssue]

    agent_result: AgentRunResult

    validation: ValidationResult

    execution: ExecutionResult

    cleaned_profile: DatasetProfile

    remaining_issues: list[DataQualityIssue]

    comparison: QualityComparison

    @property
    def cleaned_dataframe(self) -> pd.DataFrame:

        return self.execution.dataframe

    def cleaned_csv(self) -> bytes:

        return self.cleaned_dataframe.to_csv(
            index=False
        ).encode("utf-8")

    def audit_json(self) -> str:

        return self.execution.audit.to_json(
            self.execution.summary
        )

    def report_dict(self) -> dict[str, Any]:

        return {
            "metadata": self.metadata.model_dump(
                mode="json"
            ),

            "agent": {
                "mode": self.agent_result.mode,

                "status": self.agent_result.status,

                "investigation_rounds": (
                    self.agent_result.investigation_rounds
                ),

                "tool_calls": (
                    self.agent_result.tool_calls
                ),

                "llm_requests": (
                    self.agent_result.llm_requests
                ),

                "warnings": (
                    self.agent_result.warnings
                ),
            },

            "context": (
                self.agent_result.plan.context.model_dump(
                    mode="json"
                )
            ),

            "cleaning_plan": [
                decision.model_dump(mode="json")
                for decision
                in self.agent_result.plan.decisions
            ],

            "validation": {
                "approved_count": (
                    self.validation.approved_count
                ),

                "rejected_count": (
                    self.validation.rejected_count
                ),

                "preserved_count": (
                    self.validation.preserved_count
                ),

                "flagged_count": (
                    self.validation.flagged_count
                ),
            },

            "execution": (
                self.execution.summary.model_dump(
                    mode="json"
                )
            ),

            "comparison": self.comparison.model_dump(
                mode="json"
            ),

            "remaining_issues": [
                issue.model_dump(mode="json")
                for issue in self.remaining_issues
            ],
        }

    def report_json(self) -> str:

        return json.dumps(
            self.report_dict(),

            indent=2,

            ensure_ascii=False,

            allow_nan=False,
        )


def build_agent_context(
    user_context: str,
    rules: BusinessRules,
) -> str:

    structured_rules = json.dumps(
        rules.model_dump(mode="json"),

        ensure_ascii=False,
    )

    return (
        "User-confirmed structured business rules:\n"
        + structured_rules
        + "\n\nAdditional user context:\n"
        + user_context.strip()
    )


class CleaningPipeline:

    def __init__(
        self,
        agent: CleaningAgent | None = None,
    ):

        self.agent = (
            agent
            if agent is not None
            else CleaningAgent()
        )

    def run(
        self,
        file_content: bytes,
        filename: str,
        user_context: str = "",
        rules: BusinessRules | None = None,
        allow_external_data: bool = False,
    ) -> PipelineResult:

        if rules is None:

            rules = BusinessRules()

        # Stage 1: Load and validate CSV.

        dataframe, metadata = load_csv(
            file_content,
            filename,
        )

        # Stage 2: Profile original dataset.

        original_profile = profile_dataset(
            dataframe
        )

        # Stage 3: Detect potential issues.

        original_issues = detect_issues(
            dataframe,
            original_profile,
        )

        # Stage 4: AI investigation and planning.

        context = build_agent_context(
            user_context,
            rules,
        )

        agent_result = self.agent.run(
            dataframe=dataframe,

            profile=original_profile,

            issues=original_issues,

            user_context=context,

            allow_external_data=allow_external_data,
        )

        # Stage 5: Deterministic validation.

        validation = validate_plan(
            dataframe=dataframe,

            profile=original_profile,

            issues=original_issues,

            plan=agent_result.plan,

            evidence=agent_result.evidence,

            rules=rules,
        )

        # Stage 6: Execute approved changes.

        execution = execute_cleaning(
            dataframe,

            validation,
        )

        # Stage 7: Profile cleaned dataset.

        cleaned_profile = profile_dataset(
            execution.dataframe
        )

        # Stage 8: Detect remaining issues.

        remaining_issues = detect_issues(
            execution.dataframe,

            cleaned_profile,
        )

        # Stage 9: Compare results.

        comparison = compare_quality(
            before_profile=original_profile,

            before_issues=original_issues,

            after_profile=cleaned_profile,

            after_issues=remaining_issues,
        )

        return PipelineResult(
            metadata=metadata,

            original_dataframe=dataframe,

            original_profile=original_profile,

            original_issues=original_issues,

            agent_result=agent_result,

            validation=validation,

            execution=execution,

            cleaned_profile=cleaned_profile,

            remaining_issues=remaining_issues,

            comparison=comparison,
        )