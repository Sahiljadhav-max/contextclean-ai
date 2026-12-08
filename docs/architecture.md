# ContextClean — System Architecture

## 1. Purpose and scope

ContextClean is a context-aware CSV cleaning assistant combining bounded LLM investigation with deterministic validation and execution. Its central design principle is to separate recommendations from authorization and data modification. Statistical irregularities are treated as potential issues, not automatically as errors.

The system is a local Python application with a Streamlit interface and an optional external DeepSeek model. It does not require a database, separate backend server, multi-agent framework or model training.

## 2. High-level architecture

```mermaid
flowchart TD
    UI[Streamlit interface] --> P[Cleaning pipeline]
    P --> L[CSV loader]
    L --> PR[Profiler]
    PR --> D[Issue detector]
    D --> A[Investigation agent]
    UI --> R[Confirmed business rules and context]
    R --> A
    A --> M[Model client: mock or DeepSeek]
    M --> A
    A --> T[Read-only analytical tools]
    T --> E[Evidence records]
    E --> A
    A --> CP[Structured cleaning plan]
    CP --> V[Deterministic validator]
    R --> V
    E --> V
    L --> V
    V --> X[Safe executor]
    L --> X
    X --> C[Cleaned dataset]
    X --> AU[Audit trail]
    C --> Q[Reprofiling and quality comparison]
    Q --> UI
    AU --> UI
    C --> UI
```

The arrows represent logical data dependencies rather than separate network services. The pipeline coordinates these components within the Python application. Only live model communication requires an external API.

## 3. Module responsibilities

| Module | Responsibility |
|---|---|
| `app.py` | Upload, configuration, investigation, results and audit interface |
| `cleaner/config.py` | Environment configuration and resource limits |
| `cleaner/schemas.py` | Typed data contracts and structured validation |
| `cleaner/loader.py` | CSV parsing and input validation |
| `cleaner/profiler.py` | Semantic type inference and descriptive statistics |
| `cleaner/detector.py` | Potential data quality issue detection |
| `cleaner/tools.py` | Read-only analytical functions and evidence collection |
| `cleaner/prompts.py` | Model instructions, tool descriptions and response schema |
| `cleaner/llm_client.py` | DeepSeek communication and response parsing |
| `cleaner/agent.py` | Bounded investigation, decision completion and fallback |
| `cleaner/validator.py` | Evidence checks, business rules and operation authorization |
| `cleaner/executor.py` | Approved transformations and execution safeguards |
| `cleaner/audit.py` | Structured execution records and audit serialization |
| `cleaner/comparison.py` | Before-and-after quality comparison |
| `cleaner/pipeline.py` | End-to-end orchestration and result exports |

## 4. End-to-end data flow

1. The user uploads a CSV and optionally provides business context and confirmed rules.
2. The loader validates the input and constructs a DataFrame and dataset metadata. Values are initially retained as strings to avoid accidental conversion of identifiers, leading zeros and meaningful text.
3. The profiler computes missingness, uniqueness, inferred semantic types, sample distributions and numerical statistics.
4. The detector creates structured potential issue groups with identifiers, affected counts and details.
5. The investigation agent receives the profile, issues and context. It requests analytical evidence when necessary.
6. The agent returns a structured cleaning plan containing one decision per detected issue after application-level completion checks.
7. The validator independently checks proposed corrections and produces authorized cell changes or row-removal candidates.
8. The executor applies approved operations to a copy of the original data, checking preconditions and conflicts.
9. The pipeline profiles the cleaned dataset, detects remaining issues and compares quality indicators.
10. The interface presents results, decisions, evidence and audit entries, and exports cleaned CSV, audit JSON and quality report JSON.

### Pipeline contract

`CleaningPipeline.run(file_content, filename, user_context, rules, allow_external_data)` coordinates the workflow. Its `PipelineResult` includes original data, profile and issues; agent results; validation and execution results; cleaned profile; remaining issues; and quality comparison. The result exposes the cleaned DataFrame and serialization methods for the three exports.

## 5. Profiling and issue detection

The profiler uses column names, value patterns, uniqueness and parsing ratios to infer identifier, numeric, date, categorical, text or unknown types. Inference is heuristic and does not establish business semantics. Identifier-like columns receive special protection.

| Issue group | Detection approach |
|---|---|
| Missing value | Null or empty/whitespace-only values |
| Duplicate record | Exact repeated rows |
| Inconsistent category | Case and whitespace variants |
| Whitespace | Surrounding whitespace in nonempty values |
| Inconsistent format | Invalid numeric/date representations or mixed date patterns |
| Numerical anomaly | Negative values and IQR-based outliers |

An affected-record count describes the detector's findings, not the number of authorized corrections. A repeated identifier, negative amount or high value may be legitimate. IQR detection is not an authorization to clip or delete values.

## 6. Agentic investigation

The system uses a single bounded investigation agent. The model chooses analytical requests based on the available context and evidence; the application controls all execution.

```mermaid
flowchart TD
    S[Profile, issues, context and budgets] --> M[Model request]
    M --> J[Parse structured response]
    J --> A{Valid response?}
    A -->|No| B{Retry available?}
    B -->|Yes| M
    B -->|No| F[Conservative fallback]
    A -->|Yes| C{Requested action}
    C -->|Investigate| T[Execute permitted read-only tools]
    T --> E[Collect evidence and update budgets]
    E --> M
    C -->|Finalize| P[Complete and check cleaning plan]
    F --> V[Deterministic validation]
    P --> V
```

The diagram is simplified: budget checks also govern whether further requests or tool calls are allowed. Exhausted budgets or failures can lead to conservative fallback rather than unbounded investigation.

### 6.1 Model communication

`prompts.py` defines the system instructions, analytical tool contracts and JSON response schema. `llm_client.py` communicates with the DeepSeek-compatible endpoint using the OpenAI Python SDK. Structured JSON responses are parsed with Pydantic.

This is application-managed JSON tool calling, not native provider function calling. The model proposes a tool name and arguments; Python validates and dispatches the request through a fixed registry. The model does not execute Python code or directly edit the DataFrame.

### 6.2 Analytical tools

| Tool | Inputs | Evidence produced |
|---|---|---|
| `inspect_column` | Column | Semantic type, distribution and statistics |
| `get_value_counts` | Column | Raw value frequencies and missing counts |
| `inspect_missing_patterns` | Column, related column | Missingness grouped by related values |
| `inspect_duplicate_groups` | Optional identifier column | Exact duplicates, repeated identifiers and conflicting groups |
| `inspect_related_values` | Column, related column, condition, optional value | Relationships for negative, zero, missing or matching values |
| `inspect_outliers` | Column, optional related column | IQR bounds, outlier counts and relevant samples |

The tool executor enforces the registry, validates arguments, limits calls and assigns evidence identifiers such as `EV_001`. Successful evidence records contain the tool name, arguments and result. Failed calls consume the call budget. Evidence returned to the model is filtered and bounded; local evidence can contain more detail.

### 6.3 Structured decisions

| Decision | Meaning |
|---|---|
| `AUTO_FIX` | Propose an allowed correction with evidence references |
| `PRESERVE` | Retain a value or issue group with a legitimate explanation |
| `FLAG_FOR_REVIEW` | Retain uncertain information for human review |

The agent completes missing issue decisions conservatively and checks evidence references. A structured recommendation is not equivalent to an approved operation.

### 6.4 Resource limits

| Resource | Limit |
|---|---:|
| CSV size | 10 MB |
| Rows | 50,000 |
| Columns | 50 |
| Investigation rounds | 3 |
| Tool calls | 10 |
| Model request attempts | 5 |
| API retries | 1 |

Mock mode uses a simplified deterministic agent without external requests. It is useful for development but does not reproduce the live model's full reasoning capabilities. Live mode requires configuration and explicit external-data consent. A dataset with no detected issues can complete without model requests.

## 7. Structured data contracts

| Contract | Role |
|---|---|
| `DatasetMetadata` | Filename, dimensions, encoding and size |
| `ColumnProfile`, `DatasetProfile` | Structured profiling results |
| `DataQualityIssue` | Issue identifier, type, column, affected count and details |
| `Evidence` | Evidence identifier, tool name, arguments and result |
| `ContextInterpretation` | Likely domain, purpose, observations, assumptions and uncertainties |
| `ToolRequest` | Permitted tool name and arguments |
| `AgentResponse` | Investigation request or finalized plan |
| `CleaningDecision`, `CleaningPlan` | Issue-level recommendations and context |
| `BusinessRules` | Confirmed unique identifiers, case-insensitive columns and deterministic relationships |
| `CellChange`, `ValidatedDecision`, `ValidationResult` | Authorized changes and validation outcomes |
| `AuditEntry`, `ExecutionSummary` | Recorded transformations and execution counts |

Pydantic checks structural validity. Semantic correctness and permission to modify data are evaluated separately by deterministic application logic.

## 8. Deterministic safety validation

The validator is the authorization boundary between AI recommendations and actual data modification. It checks operation compatibility, parameters, evidence existence and relevance, independently reproduces analytical evidence where required, and verifies business rules and operation-specific preconditions.

| Allowed operation | Authorization principle |
|---|---|
| `trim_whitespace` | Non-identifier categorical columns with supported whitespace evidence |
| `normalize_category` | Confirmed case-insensitive column and supported equivalent labels |
| `normalize_numeric_format` | Unambiguous supported representation without magnitude changes |
| `normalize_date_format` | Supported unambiguous date conversion |
| `remove_verified_duplicates` | Confirmed unique business identifier and identical duplicate records |
| `fill_deterministic_missing` | Confirmed target/reference relationship with consistent supporting values |

The validator does not accept arbitrary transformations, generic statistical imputation or automatic outlier removal. Unsupported or ambiguous proposals are rejected or flagged. Evidence of correlation alone is not sufficient to authorize deterministic missing-value recovery.

### Example: duplicate removal

An exact duplicate can be detected without knowing the business domain. The agent investigates repeated identifiers. If the identifier is confirmed unique and the duplicate records are identical, the validator can authorize removal of the excess record. Conflicting records sharing an identifier must not be treated as verified duplicates merely because the identifier repeats.

## 9. Execution and audit

The executor operates on a copy of the original DataFrame and consumes validated decisions, not raw model recommendations. It checks expected old values, row-removal safeguards and conflicting changes. Operations are atomic at the operation level; this is not a database transaction guarantee. Redundant transformations can be skipped. Original row indices are retained internally for traceability.

The audit records issue identifiers, proposed operations, outcomes, reasons, evidence references, cell changes and removed rows. Outcomes distinguish applied, rejected, skipped, preserved and flagged decisions. Modified-cell counts represent unique changed cells rather than simply the number of operations.

```mermaid
flowchart LR
    A[Validated decision] --> B[Check preconditions and conflicts]
    B --> C{Safe to execute?}
    C -->|Yes| D[Apply operation to working copy]
    C -->|No| E[Reject or skip]
    D --> F[Record changes and outcome]
    E --> F
```

## 10. Frontend and exports

| Section | Responsibility |
|---|---|
| Upload | CSV preview, business context, rules and live consent |
| Investigation | Context interpretation, decisions, evidence and validation |
| Results | Execution summary, quality comparison and dataset inspection |
| Audit trail | Filterable execution records and detailed transformation history |

Streamlit session state retains configuration and results. Configuration changes invalidate stale results and repeated execution is guarded. Execution is synchronous; the interface is not a real-time agent activity feed. Native light and dark themes are supported.

Exports include cleaned CSV, audit JSON and quality report JSON. The cleaned CSV omits internal row indices. The quality comparison reports detector changes, not independently established business correctness.

## 11. Worked example: e-commerce

The synthetic e-commerce dataset contains 21 records, including an exact duplicate, whitespace and category inconsistencies, negative refund amounts, a high-value purchase and intentionally missing refund reasons.

With confirmed `order_id` uniqueness and case-insensitive `status`, the verified live frontend workflow applied three operations: removed one excess duplicate, corrected surrounding whitespace and normalized one category value. The resulting dataset contained 20 records and two modified cells. Negative refunds and intentional missing reasons were preserved; unusual amounts were flagged without modification.

The missing-value count decreased from 18 to 17 because the removed duplicate contained an empty refund reason, not because missing refund reasons were imputed. The detector's potential issue groups decreased from six to three. These observations describe the demonstrated workflow, not universal cleaning performance.

## 12. Evaluation architecture

```mermaid
flowchart TD
    D[Synthetic dirty datasets] --> B[Conventional baseline]
    D --> C[ContextClean pipeline]
    R[Business context and confirmed rules] --> C
    B --> M[Evaluation metrics]
    C --> M
    G[Predefined ground truth] --> M
    M --> O[JSON and CSV benchmark reports]
    O --> V[Benchmark visualizations]
```

Ground truth is used for scoring, not supplied to the investigation agent. The conventional baseline uses normalization, exact duplicate removal, median/mode imputation and IQR clipping. ContextClean receives context and confirmed rules that the baseline does not receive, so the experiment compares complete workflows rather than isolating the LLM's contribution.

| Evaluation component | Responsibility |
|---|---|
| `evaluation/benchmark_config.py` | Dataset-specific context and rules |
| `evaluation/baseline.py` | Conventional cleaning workflow |
| `evaluation/metrics.py` | Cell, row, preservation and decision metrics |
| `evaluation/benchmark.py` | Mock/live execution, aggregation and report exports |
| `evaluation/verify_*.py` | Ground truth, detector, baseline and metric verification |
| `evaluation/visualize.py` | Charts generated from recorded benchmark reports |

The recorded live benchmark across three small synthetic datasets achieved 92.31% autonomous error resolution (12 of 13 required corrections/removals), 100% cell correction precision, 90.91% cell correction recall and 100% valid-cell preservation. All 18 annotated agent decisions matched their expected labels; one additional detected issue was reported separately. One proposed numeric correction was rejected by deterministic validation. Decision accuracy therefore does not imply that all proposed corrections were executed.

See [the formal evaluation report](evaluation_report.md) for methodology, results and limitations. The final combined regression suite passed 225 tests; live frontend verification was performed separately.

## 13. Privacy and security boundaries

- API credentials are supplied through local environment configuration.
- Live model communication requires consent and sends selected profile and evidence information rather than unrestricted direct model access to the dataset.
- Filtering reduces exposure but does not guarantee anonymization; use synthetic or appropriately authorized non-sensitive data.
- Dataset content is treated as data rather than instructions in the model prompt. Prompt instructions alone are not a complete prompt-injection defense.
- The fixed tool registry and deterministic operation allowlist restrict model-controlled actions.
- Local audit records and exports may contain original values and should be handled appropriately.
- User-provided business context may be transmitted to the configured model endpoint. Do not include confidential information or credentials.
- Use only trusted HTTPS model endpoints because the configured endpoint receives API credentials and selected investigation data.
- CSV exports preserve original value representations and do not implement spreadsheet formula sanitization.

## 14. Architectural decisions and trade-offs

| Decision | Rationale | Trade-off |
|---|---|---|
| Single bounded agent | Simpler orchestration and predictable resource limits | Less flexible than unrestricted investigation |
| Application-managed JSON tools | Explicit dispatch and typed responses | Application must manage parsing, budgets and errors |
| Independent deterministic validator | Prevent direct execution of model recommendations | Legitimate ambiguous corrections may be rejected |
| String-preserving CSV ingestion | Protect original representations and identifiers | Requires explicit semantic parsing |
| Streamlit local application | Fast delivery and simple demonstration | Synchronous execution and session-local state |
| Mock and live modes | Offline testing and real model demonstration | Mock behaviour is not representative of full live reasoning |
| Synthetic benchmark with ground truth | Measurable, reproducible evaluation | Limited external validity |

## 15. Known limitations and future work

- CSV only; semantic inference and issue detection remain heuristic.
- Ambiguous numeric and date formats are conservatively preserved. In the recorded benchmark, `1,499` remained unresolved despite contextual information because the validator rejected the ambiguous comma representation.
- Structured numeric locale rules and improved date conventions are potential future enhancements.
- Repeated analytical requests can consume investigation budgets; request deduplication is a future improvement.
- Live model behaviour and latency can vary between executions.
- Production-scale performance, comprehensive anonymization and generalization remain unverified.
- Flagging an issue does not implement an interactive human correction workflow or measure human intervention time.

## 16. Related documentation

- [Project README](../README.md)
- [Formal evaluation report](evaluation_report.md)
- [Development and verification history](progress.md)

This document describes the implemented portfolio architecture and recorded verification milestones, not a production-readiness certification.
