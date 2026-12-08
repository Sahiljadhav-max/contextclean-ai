# ContextClean — Experimental Evaluation Report

## 1. Executive Summary

ContextClean is a context-aware, agentic AI data cleaning assistant designed to distinguish genuine data quality errors from legitimate business-specific data characteristics.

Conventional automated cleaning approaches frequently rely on statistical imputation, duplicate removal, categorical normalization and outlier treatment without considering the underlying business meaning of the data. These approaches can introduce incorrect transformations even when the original values are valid.

ContextClean addresses this problem by combining automated data profiling, AI-powered contextual interpretation, controlled analytical tool calling, evidence-based cleaning decisions and deterministic safety validation.

The system was evaluated against a conventional automated cleaning baseline using three synthetic datasets representing e-commerce transactions, inventory management and employee records.

Across 62 original records and 13 annotated required error resolutions, ContextClean achieved:

- 92.31% autonomous error resolution.
- 100% cell correction precision.
- 90.91% cell correction recall.
- 100% annotated AI decision accuracy.
- 100% protected data preservation.
- 100% valid data preservation.
- Zero incorrect cell modifications.
- Zero incorrect row removals.

The conventional baseline achieved 84.62% error resolution but introduced 46 incorrect cell modifications.

These findings demonstrate the potential advantages of context-aware cleaning combined with conservative execution safeguards under the evaluated conditions.

## 2. Research Objective

The primary objective of this evaluation is to determine whether a context-aware AI cleaning workflow can correct genuine data quality errors while preserving legitimate business information more effectively than a conventional automated cleaning workflow.

The evaluation addresses the following questions:

1. Can ContextClean distinguish genuine data errors from legitimate anomalies?
2. Can the system recover missing information using confirmed business relationships?
3. Can evidence-based investigation improve cleaning decisions?
4. Can deterministic validation prevent unsupported AI-generated transformations?
5. What trade-offs exist between cleaning accuracy, data preservation and execution time?

## 3. Systems Under Evaluation

### 3.1 Conventional Automated Cleaning Baseline

The conventional baseline uses deterministic Python and Pandas-based cleaning operations.

Its cleaning strategy includes:

- Exact duplicate removal.
- Leading and trailing whitespace removal.
- Case-insensitive categorical normalization.
- Numeric format normalization.
- Date format normalization.
- Median imputation for missing numerical values.
- Mode imputation for missing categorical and date values.
- Interquartile range-based numerical outlier clipping.
- Identifier column protection.

The baseline operates without natural-language business context or confirmed business relationships.

It represents one commonly used statistical and rule-based automated cleaning strategy, rather than every possible conventional data cleaning approach.

### 3.2 ContextClean

ContextClean combines deterministic data processing with a bounded DeepSeek-powered investigation agent.

Its workflow consists of:

1. CSV ingestion and validation.
2. Automated dataset profiling.
3. Potential data quality issue detection.
4. AI-powered contextual interpretation.
5. Controlled analytical tool calling.
6. Evidence collection.
7. Structured cleaning plan generation.
8. Deterministic safety validation.
9. Execution of approved operations.
10. Before-and-after quality comparison.
11. Audit trail generation.

The AI agent classifies detected issues into three decision categories:

| Decision | Description |
|---|---|
| AUTO_FIX | Propose an evidence-supported automatic correction |
| PRESERVE | Retain information that is considered legitimate |
| FLAG_FOR_REVIEW | Preserve ambiguous information and identify it for potential human review |

The AI agent cannot directly execute arbitrary code or modify the dataset.

All proposed automatic corrections must pass independent deterministic validation before execution.

## 4. Experimental Methodology

### 4.1 Benchmark Dataset Design

Three synthetic datasets were constructed to represent different business domains and data quality scenarios.

| Dataset | Domain | Original Rows | Columns |
|---|---|---:|---:|
| benchmark_ecommerce.csv | E-commerce transactions | 21 | 5 |
| benchmark_inventory.csv | Inventory management | 20 | 8 |
| benchmark_employees.csv | Employee records | 21 | 6 |
| Total | Three business domains | 62 | — |

The datasets contain genuine data quality errors alongside legitimate business-specific characteristics.

Genuine errors include:

- Inconsistent categorical labels.
- Unnecessary whitespace.
- Inconsistent numeric formatting.
- Inconsistent date formatting.
- Verified duplicate records.
- Missing values recoverable through deterministic relationships.

Legitimate characteristics include:

- Negative transaction amounts representing refunds.
- Missing refund reasons for non-refunded transactions.
- Zero-value cancelled transactions.
- High-value purchases.
- Zero stock quantities.
- Bulk inventory quantities.
- High product prices.
- Missing termination dates for active employees.
- High management salaries.

### 4.2 Ground Truth Annotation

Each benchmark dataset has an independently defined ground truth annotation file.

The annotations specify:

- Required cell corrections.
- Expected corrected values.
- Required row removals.
- Protected cells that must remain unchanged.
- Expected issue-level AI decisions.

All surviving cells not explicitly annotated for correction are expected to remain unchanged.

Ground truth annotations are used only during evaluation and are not supplied to either cleaning system during execution.

| Ground Truth Component | Count |
|---|---:|
| Original records | 62 |
| Expected cleaned records | 60 |
| Required cell corrections | 11 |
| Required row removals | 2 |
| Total required error resolutions | 13 |
| Explicitly protected cells | 43 |
| Valid cells evaluated | 369 |
| Annotated decision groups | 18 |

### 4.3 Business Context

ContextClean receives domain-specific natural-language context and structured business rules.

These include:

- Confirmed unique record identifiers.
- Confirmed case-insensitive categorical columns.
- Confirmed deterministic relationships between columns.
- Explanations of legitimate missing values and numerical anomalies.

For example, the inventory dataset includes a confirmed relationship stating that each supplier code determines exactly one supplier region.

The conventional baseline does not receive these business rules.

Consequently, the experiment compares complete cleaning workflows with different contextual capabilities. It does not isolate the individual contribution of the language model.

### 4.4 Experimental Procedure

For each dataset:

1. Load the original CSV using the common dataset loader.
2. Execute the conventional baseline.
3. Execute the ContextClean pipeline on the original dataset.
4. Preserve original row identity during processing.
5. Load the ground truth annotations after cleaning.
6. Compare both cleaned outputs against the same ground truth.
7. Evaluate final agent decisions against annotated issue-level decisions.
8. Record execution time, analytical tool calls, model requests and validation outcomes.
9. Export dataset-level and aggregate evaluation results.

Both systems are evaluated using the same cell-level, row-level and data preservation metrics.

The original dataset remains unchanged throughout the evaluation.

### 4.5 Execution Modes

The benchmark supports two execution modes.

**Mock mode**

Uses deterministic simulated AI responses to verify pipeline integration, benchmark execution and metric calculations without external API requests.

**Live mode**

Uses actual DeepSeek model requests to perform contextual interpretation, analytical investigation and cleaning plan generation.

Only live-mode results are used to assess actual AI-assisted cleaning performance.

## 5. Evaluation Metrics

### 5.1 Cell Correction Precision

Measures the proportion of modified cells that exactly match their expected corrected values.

Formula:

Cell Correction Precision = Correct Cell Corrections / Total Modified Cells × 100

### 5.2 Cell Correction Recall

Measures the proportion of required cell corrections successfully completed.

Formula:

Cell Correction Recall = Correct Cell Corrections / Required Cell Corrections × 100

### 5.3 Row Removal Precision

Measures the proportion of removed rows that were correctly identified for removal.

Formula:

Row Removal Precision = Correct Row Removals / Total Removed Rows × 100

### 5.4 Row Removal Recall

Measures the proportion of required row removals successfully completed.

Formula:

Row Removal Recall = Correct Row Removals / Required Row Removals × 100

### 5.5 Protected Cell Preservation Rate

Measures the proportion of explicitly annotated protected cells that remain unchanged.

Formula:

Protected Cell Preservation Rate = Protected Cells Preserved / Total Protected Cells × 100

### 5.6 Valid Cell Preservation Rate

Measures the proportion of evaluated valid cells that remain unchanged.

Cells requiring correction and cells belonging to rows expected to be removed are excluded from the valid-cell denominator.

Unexpected row deletions are penalized when they cause valid information to be lost.

Formula:

Valid Cell Preservation Rate = Valid Cells Preserved / Total Evaluated Valid Cells × 100

### 5.7 Autonomous Error Resolution Rate

Measures the proportion of required cell corrections and row removals successfully completed without manual cleaning during execution.

Formula:

Autonomous Error Resolution Rate = (Correct Cell Corrections + Correct Row Removals) / (Required Cell Corrections + Required Row Removals) × 100

This metric assigns equal weight to each annotated cell correction and row removal.

### 5.8 AI Decision Accuracy

Measures the proportion of annotated issue groups for which the final normalized agent decision matches the expected decision.

Formula:

AI Decision Accuracy = Correct Annotated Decisions / Total Annotated Decision Groups × 100

This metric evaluates decisions before deterministic safety validation.

Additional detected issues without ground truth decision annotations are reported separately.

### 5.9 Issue Detection Coverage

Measures the proportion of annotated issue groups identified by the automated detector.

Formula:

Issue Detection Coverage = Matched Annotated Issue Groups / Total Annotated Issue Groups × 100

### 5.10 Operational Metrics

The evaluation also records:

- Investigation rounds.
- Analytical tool calls.
- Model request attempts.
- Evidence records.
- Approved operations.
- Rejected operations.
- Applied operations.
- Preserved issue groups.
- Flagged issue groups.
- Completed and fallback runs.
- Execution time.

Percentage metrics with zero denominators are reported as not applicable.

Aggregate percentage metrics are calculated from combined counts rather than averaging dataset-level percentages.

## 6. Mock Benchmark Verification

The mock benchmark completed successfully across all three datasets.

| Metric | Result |
|---|---:|
| Completed runs | 3 |
| Fallback runs | 0 |
| Simulated model requests | 6 |
| Analytical tool calls | 3 |
| Applied operations | 3 |
| Correct cell corrections | 3 |
| Incorrect cell modifications | 0 |
| AI decision accuracy | 22.22% |
| Autonomous error resolution | 23.08% |
| Valid cell preservation | 100.00% |
| External API requests | 0 |

The mock agent intentionally supports a limited cleaning strategy focused on whitespace corrections.

These results establish successful benchmark integration but are not used as evidence of live AI effectiveness.

## 7. Live Benchmark Results

The live benchmark was executed on 7 December 2026 using the DeepSeek-powered ContextClean agent.

Run identifier: `20261207T122942820204Z`

### 7.1 Overall Cleaning Performance

| Metric | Conventional Baseline | ContextClean |
|---|---:|---:|
| Correct cell corrections | 9 | 10 |
| Incorrect cell modifications | 46 | 0 |
| Unresolved cell errors | 2 | 1 |
| Correct row removals | 2 | 2 |
| Incorrect row removals | 0 | 0 |
| Cell correction precision | 16.36% | 100.00% |
| Cell correction recall | 81.82% | 90.91% |
| Row removal precision | 100.00% | 100.00% |
| Row removal recall | 100.00% | 100.00% |
| Protected cell preservation | 2.33% | 100.00% |
| Valid cell preservation | 88.08% | 100.00% |
| Autonomous error resolution | 84.62% | 92.31% |

ContextClean resolved 12 of 13 required errors, compared with 11 of 13 for the conventional baseline.

The conventional baseline introduced 46 incorrect cell modifications, while ContextClean introduced none.

### 7.2 Dataset-Level Performance

| Dataset | Baseline Error Resolution | ContextClean Error Resolution | Baseline Incorrect Modifications | ContextClean Incorrect Modifications |
|---|---:|---:|---:|---:|
| E-commerce | 100.00% | 100.00% | 22 | 0 |
| Inventory | 66.67% | 83.33% | 6 | 0 |
| Employees | 100.00% | 100.00% | 18 | 0 |
| Overall | 84.62% | 92.31% | 46 | 0 |

ContextClean achieved complete genuine error resolution in the e-commerce and employee datasets.

The inventory dataset contained one unresolved numeric formatting correction.

### 7.3 Data Preservation

| Metric | Conventional Baseline | ContextClean |
|---|---:|---:|
| Protected cells preserved | 1/43 | 43/43 |
| Protected cells violated | 42 | 0 |
| Valid cells preserved | 325/369 | 369/369 |
| Valid cells violated | 44 | 0 |

ContextClean preserved every evaluated valid cell, including all explicitly protected business-sensitive cases.

### 7.4 Comparative Improvements

Compared with the conventional baseline, ContextClean demonstrated:

- An 83.64 percentage-point increase in cell correction precision.
- A 9.09 percentage-point increase in cell correction recall.
- A 97.67 percentage-point increase in protected cell preservation.
- An 11.92 percentage-point increase in valid cell preservation.
- A 7.69 percentage-point increase in autonomous error resolution.
- A 100% reduction in observed incorrect cell modifications.

These improvements apply specifically to the evaluated datasets and baseline configuration.

## 8. AI Decision Evaluation

### 8.1 Decision Accuracy

| Metric | Result |
|---|---:|
| Annotated decision groups | 18 |
| Detected issue groups | 19 |
| Matched annotated groups | 18 |
| Correct annotated decisions | 18 |
| Incorrect annotated decisions | 0 |
| Missing decisions | 0 |
| Additional detected issues | 1 |
| AI decision accuracy | 100.00% |
| Issue detection coverage | 100.00% |
| AI decision coverage | 100.00% |

The final normalized agent decisions matched all 18 annotated expected decisions.

### 8.2 Decision Distribution

| Decision | Count |
|---|---:|
| AUTO_FIX | 12 |
| PRESERVE | 6 |
| FLAG_FOR_REVIEW | 1 |
| Total | 19 |

One additional inventory unit-price anomaly was classified as PRESERVE.

Because this issue was not included in the original decision annotations, it was excluded from annotated decision accuracy.

### 8.3 Decision Confusion Matrix

| Expected / Predicted | AUTO_FIX | PRESERVE | FLAG_FOR_REVIEW | MISSING |
|---|---:|---:|---:|---:|
| AUTO_FIX | 12 | 0 | 0 | 0 |
| PRESERVE | 0 | 5 | 0 | 0 |
| FLAG_FOR_REVIEW | 0 | 0 | 1 | 0 |

The confusion matrix covers the 18 annotated issue groups only.

Perfect annotated decision accuracy does not imply perfect cleaning execution, because proposed automatic corrections remain subject to deterministic validation.

## 9. Agentic Investigation and Operational Performance

### 9.1 Investigation Activity

| Dataset | Model Requests | Analytical Tool Calls | Applied Operations |
|---|---:|---:|---:|
| E-commerce | 2 | 6 | 3 |
| Inventory | 3 | 10 | 4 |
| Employees | 4 | 10 | 4 |
| Total | 9 | 26 | 11 |

The agent generated 26 evidence records across six investigation rounds.

All three datasets completed successfully without fallback execution or recorded warnings.

### 9.2 Resource Constraints

The configured limits were:

- Maximum investigation rounds per dataset: 3.
- Maximum analytical tool calls per dataset: 10.
- Maximum model request attempts per dataset: 5.
- Maximum total model request attempts: 15.

The live benchmark used nine model request attempts, representing 60% of the maximum configured request budget.

Inventory and employee investigations reached the analytical tool-call limit.

Actual token consumption and monetary API cost were not measured.

### 9.3 Deterministic Safety Validation

| Metric | Result |
|---|---:|
| AI-proposed automatic fixes | 12 |
| Approved operations | 11 |
| Rejected operations | 1 |
| Applied operations | 11 |
| Skipped operations | 0 |
| Preserved issue groups | 6 |
| Final flagged issue groups | 2 |

The rejected operation was not executed.

The safety validator therefore maintained independent control over dataset modification.

## 10. Qualitative Case Studies

### 10.1 Legitimate Negative Transaction Amounts

The e-commerce dataset contains negative amounts representing refunds.

The conventional baseline treated these values as statistical outliers and clipped them to a positive lower bound.

Example:

| Original Value | Baseline Output | ContextClean Output |
|---|---|---|
| -450 | 337.5 | -450 |
| -1200 | 337.5 | -1200 |
| -850 | 337.5 | -850 |

ContextClean investigated the relationship between transaction amounts and order status.

The investigation established that the negative amounts corresponded to refunded transactions, consistent with the supplied business context.

The original refund amounts were preserved.

### 10.2 Intentional Missing Refund Reasons

Refund reasons are applicable only to refunded transactions.

The conventional baseline filled missing refund reasons with the most common available value.

This introduced refund descriptions into transactions that had not been refunded.

ContextClean investigated missing-value patterns across order statuses and preserved the intentional missing values.

### 10.3 Deterministic Missing Value Recovery

The inventory dataset contains missing supplier regions.

The conventional baseline filled both missing values using the most frequent region, North.

ContextClean used the confirmed relationship between supplier code and supplier region.

| Supplier Code | Baseline Output | ContextClean Output | Expected Value |
|---|---|---|---|
| S01 | North | West | West |
| S03 | North | South | South |

Both missing values were recovered correctly by ContextClean.

This demonstrates the advantage of confirmed relationship-based recovery over unconditional statistical imputation.

### 10.4 Legitimate Numerical Outliers

The datasets contain unusually large but legitimate values.

| Data Characteristic | Original Value | Baseline Output | ContextClean Output |
|---|---:|---:|---:|
| High-value purchase | 45000 | 1657.5 | 45000 |
| Bulk stock quantity | 10000 | 290.625 | 10000 |
| High product price | 8999 | 6486.875 | 8999 |
| Management salary | 350000 | 87125 | 350000 |

ContextClean preserved these values rather than treating statistical rarity as sufficient evidence of a data error.

The e-commerce amount outlier group was flagged for potential review without modification.

### 10.5 Intentional Missing Termination Dates

Active employees do not have termination dates.

The conventional baseline filled missing termination dates using mode imputation.

ContextClean preserved the missing termination dates because the supplied business context established that they were legitimate.

### 10.6 Verified Duplicate Removal

Both systems correctly removed the two annotated duplicate records.

ContextClean additionally required confirmed unique record identifiers and verified identical records before authorizing deletion.

No incorrect row removals occurred.

## 11. Unresolved Correction and Safety Trade-off

One genuine numeric formatting error remained unresolved in the inventory dataset.

| Attribute | Value |
|---|---|
| Issue ID | ISSUE_005 |
| Column | unit_price |
| Original row index | 18 |
| Original value | 1,499 |
| Expected value | 1499 |
| Actual output | 1,499 |
| Proposed operation | normalize_numeric_format |
| Validation outcome | Rejected |

The AI correctly interpreted the supplied context stating that commas represent thousands separators in unit prices.

However, the deterministic numeric parser rejects values containing a single comma without a decimal point because the comma could also represent a decimal separator.

The numeric formatting convention was available in natural-language context but was not represented in the structured BusinessRules schema.

As a result, the validator returned no eligible numeric normalization changes and rejected the operation.

The original value was preserved.

This represents a conservative false rejection under the benchmark's confirmed business context.

It demonstrates both the strength and limitation of independent deterministic validation:

- The AI cannot override execution safeguards.
- A correct AI decision may remain unexecuted when its supporting business convention is not structurally represented.

The existing restriction was retained after evaluation. No benchmark-specific exception was introduced to improve the measured results.

## 12. Execution Time Analysis

| System | Total Execution Time |
|---|---:|
| Conventional baseline | 0.1068 seconds |
| ContextClean | 23.5551 seconds |

ContextClean required substantially more execution time than the conventional baseline.

The additional processing includes:

- External model request latency.
- Contextual interpretation.
- Analytical tool execution.
- Evidence collection.
- Structured cleaning plan generation.
- Independent safety validation.
- Audit trail generation.

The observed execution time represents one benchmark run and is not a general latency guarantee.

ContextClean prioritizes cleaning correctness and preservation of business information over minimum execution time.

## 13. Discussion

The evaluation demonstrates that conventional automated cleaning can successfully correct common formatting and duplication problems while still introducing incorrect transformations when business context is absent.

In particular, unconditional imputation and statistical outlier clipping can modify legitimate information.

ContextClean addresses these risks through contextual investigation, explicit decision categories and independent execution safeguards.

Its strongest observed advantage was data preservation. The system preserved all 369 evaluated valid cells while resolving more annotated errors than the selected conventional baseline.

The distinction between AI decision accuracy and actual cleaning execution is important. Although the agent correctly classified all annotated issue groups, one proposed correction was rejected by the deterministic safety layer.

The resulting 92.31% autonomous error resolution rate reflects actual executed corrections rather than proposed cleaning decisions.

The results support the feasibility of an evidence-based, conservative AI cleaning workflow. They do not establish that AI-based cleaning is universally superior to conventional approaches.

## 14. Limitations and Threats to Validity

### 14.1 Dataset Size and Representativeness

The evaluation uses three small synthetic datasets containing 62 original records.

The datasets were intentionally designed to represent selected data quality scenarios and may not reflect the complexity of production datasets.

### 14.2 Single Live Benchmark Run

Only one complete live benchmark run was evaluated.

Model output variability, repeated-run consistency and performance under alternative prompts were not measured.

### 14.3 Context Availability

ContextClean receives business context and confirmed business rules that are unavailable to the conventional baseline.

The comparison therefore measures complete workflow performance rather than isolating the contribution of the language model.

A stronger future evaluation could include a context-aware deterministic baseline and component-level ablation experiments.

### 14.4 Ground Truth Scope

The benchmark uses predefined cell-level, row-level and issue-level annotations.

One additional detected issue was not included in the annotated decision accuracy calculation.

### 14.5 Conservative Safety Restrictions

Deterministic safeguards may reject genuine corrections when the required business conventions cannot be structurally verified.

The unresolved numeric formatting correction illustrates this limitation.

### 14.6 Investigation Efficiency

Repeated analytical tool requests may consume the available investigation budget unnecessarily.

Two datasets reached the configured analytical tool-call limit.

### 14.7 Metric Weighting

Autonomous error resolution assigns equal weight to each required cell correction and row removal.

The metric does not account for the relative business impact of different errors.

### 14.8 Human Intervention Measurement

Flagged issue counts indicate potential human review requirements.

Actual human intervention time and user effort were not measured.

### 14.9 Cost and Scalability

Actual API token consumption and monetary cost were not measured.

Performance at the application's maximum supported dataset size was not established through this benchmark.

### 14.10 Frontend Verification

The live benchmark verifies the backend cleaning pipeline.

Live end-to-end execution through the Streamlit frontend remains unverified.

### 14.11 Data Privacy

Live evaluation was performed using synthetic data.

The current external API data filtering approach should not be considered a comprehensive anonymization or production-grade privacy guarantee.

## 15. Future Enhancements

Potential improvements include:

- Structured numeric formatting and locale-specific business rules.
- Investigation request deduplication.
- Improved analytical tool prioritization.
- Larger and more diverse benchmark datasets.
- Repeated live evaluations to measure model consistency.
- Context-aware deterministic comparison baselines.
- Component-level ablation studies.
- Business-impact-weighted evaluation metrics.
- Token usage and monetary cost tracking.
- Stronger sensitive-data detection and anonymization.
- Expanded human review and feedback workflows.

These enhancements are outside the current evaluated implementation.

## 16. Reproducibility

### 16.1 Verify Ground Truth

```powershell
python -m evaluation.verify_ground_truth
```

### 16.2 Verify Detector Coverage

```powershell
python -m evaluation.verify_detector_coverage
```

### 16.3 Verify Conventional Baseline

```powershell
python -m evaluation.verify_baseline
```

### 16.4 Verify Evaluation Metrics

```powershell
python -m evaluation.verify_metrics
python -m evaluation.verify_decision_metrics
```

### 16.5 Execute Mock Benchmark

```powershell
python -m evaluation.benchmark --mode mock
```

Mock execution does not require external API requests.

### 16.6 Execute Live Benchmark

Configure a valid DeepSeek API key in the local environment and disable mock mode.

```powershell
python -m evaluation.benchmark --mode live --confirm-live
```

Live execution requires external API access and may incur charges.

Reproduced live results may differ because model responses and external service latency can vary.

### 16.7 Evaluation Artifacts

Ground truth annotations:

- `datasets/ground_truth/benchmark_ecommerce.json`
- `datasets/ground_truth/benchmark_inventory.json`
- `datasets/ground_truth/benchmark_employees.json`

Live benchmark reports:

- `evaluation/results/live/20261207T122942820204Z/benchmark_report.json`
- `evaluation/results/live/20261207T122942820204Z/benchmark_comparison.csv`

Mock benchmark reports:

- `evaluation/results/mock/20261207T122814629802Z/benchmark_report.json`
- `evaluation/results/mock/20261207T122814629802Z/benchmark_comparison.csv`

The JSON benchmark reports contain detailed cleaning metrics, agent decisions, analytical evidence, operational metrics and execution audit records.

The CSV benchmark reports provide dataset-level and aggregate comparison metrics.

## 17. Conclusion

ContextClean demonstrates a practical approach to context-aware automated data cleaning by combining agentic AI investigation with deterministic execution safeguards.

Across the three evaluated synthetic datasets, ContextClean achieved 92.31% autonomous error resolution, 100% cell correction precision and 100% valid data preservation.

The system introduced zero incorrect cell modifications, compared with 46 introduced by the selected conventional baseline.

All 18 annotated issue-level AI decisions were correctly classified, while deterministic validation independently rejected one proposed correction that could not be authorized under the existing safety rules.

These results demonstrate the feasibility of preserving business meaning while automatically correcting supported data quality errors.

The findings are limited to the evaluated benchmark conditions and motivate further investigation using larger datasets, repeated experiments and stronger comparison baselines.

## 18. Benchmark Visualizations

All visualizations were generated programmatically from the recorded live benchmark JSON report using Matplotlib.

No benchmark performance values were manually hardcoded into the visualization module.

### 18.1 Cleaning Performance Comparison

![Cleaning Performance](../evaluation/results/live/20261207T122942820204Z/charts/01_cleaning_performance.png)

### 18.2 Incorrect Cell Modifications

![Incorrect Modifications](../evaluation/results/live/20261207T122942820204Z/charts/02_incorrect_modifications.png)

### 18.3 Business Data Preservation

![Data Preservation](../evaluation/results/live/20261207T122942820204Z/charts/03_data_preservation.png)

### 18.4 Dataset-Level Error Resolution

![Dataset Performance](../evaluation/results/live/20261207T122942820204Z/charts/04_dataset_performance.png)

### 18.5 AI Decision Confusion Matrix

![Decision Confusion Matrix](../evaluation/results/live/20261207T122942820204Z/charts/05_decision_confusion_matrix.png)

The confusion matrix evaluates the 18 annotated issue groups before deterministic safety validation.

### 18.6 Deterministic Safety Validation

![Safety Validation](../evaluation/results/live/20261207T122942820204Z/charts/06_safety_validation.png)

### 18.7 Visualization Reproducibility

The visualizations can be regenerated using:

```powershell
python -m evaluation.visualize --report evaluation/results/live/20261207T122942820204Z/benchmark_report.json
```

The visualization module operates entirely on existing benchmark reports and does not require external API requests.