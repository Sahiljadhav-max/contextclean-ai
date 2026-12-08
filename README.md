# ContextClean

### Context-Aware AI Data Cleaning Assistant

An agentic AI-powered data cleaning assistant that investigates data quality issues, interprets business context and executes evidence-based corrections through deterministic safety validation.

**Investigate before transforming. Preserve business meaning.**

`Python` · `DeepSeek` · `Agentic AI` · `Pandas` · `Pydantic` · `Streamlit`

## Performance Highlights

| Metric | Verified result |
|---|---:|
| Autonomous error resolution | **92.31%** |
| Cell correction precision | **100%** |
| Valid data preservation | **100%** |
| Annotated AI decision accuracy | **100% (18/18)** |
| Incorrect cell modifications | **0** |
| Automated tests passed | **225/225** |

Results from one controlled live benchmark across three synthetic datasets containing 62 records and 13 required error resolutions. These results do not establish general-purpose accuracy.

## The Problem

Conventional cleaning can damage valid information when business context is ignored. Negative transaction amounts may represent refunds, missing termination dates may indicate active employees, and unusually high salaries may reflect senior management compensation.

ContextClean investigates these observations before deciding whether to correct, preserve or flag them.

## Application Preview

### Dataset Upload

Upload a CSV, inspect its contents and provide business context and confirmed rules.

![Dataset upload](docs/screenshots/01_upload.png)

### AI Investigation

Review the inferred dataset context, analytical evidence and structured cleaning decisions.

![AI investigation](docs/screenshots/02_investigation.png)

### Cleaning Results

Inspect validated corrections and before-and-after quality comparisons.

![Cleaning results](docs/screenshots/03_results.png)

### Audit Trail

Trace AI recommendations, evidence references and actual execution outcomes.

![Audit trail](docs/screenshots/04_audit.png)

*Screenshots illustrate a separate live e-commerce demonstration; investigation counts may differ from the recorded benchmark.*

## How It Works

```mermaid
flowchart TD
    A[CSV Dataset] --> B[Validation, Profiling and Issue Detection]
    B --> C[AI Investigation Agent]
    U[Business Context and Rules] --> C
    C --> D[Read-Only Analytical Tools]
    D --> E[Structured Evidence]
    E --> C
    C --> F[Structured Cleaning Plan]
    F --> G[Deterministic Safety Validator]
    U --> G
    G --> H{Automatic Correction Approved?}
    H -->|Yes| I[Safe Cleaning Executor]
    H -->|No| J[Preserve or Flag]
    I --> K[Results and Audit Trail]
    J --> K
```

| Decision | Action |
|---|---|
| `AUTO_FIX` | Propose an evidence-backed correction |
| `PRESERVE` | Retain legitimate business information |
| `FLAG_FOR_REVIEW` | Preserve and flag ambiguous information |

AI recommendations are never executed directly. Automatic corrections must pass independent deterministic validation.

## Key Features

- Dataset profiling, semantic type inference and six categories of issue detection.
- Adaptive AI investigation using six read-only analytical tools.
- Structured cleaning plans with evidence references and optional confirmed business rules.
- Deterministic safety validation, conflict detection and controlled execution.
- Original dataset preservation, quality comparisons and operation-level audit trails.
- Downloadable cleaned CSV, audit JSON and quality report.
- Offline mock mode and live DeepSeek integration.

## Supported Cleaning Operations

| Operation | Purpose |
|---|---|
| Whitespace correction | Remove unnecessary surrounding whitespace |
| Category normalization | Standardize confirmed equivalent labels |
| Numeric normalization | Correct supported, unambiguous numeric formats |
| Date normalization | Standardize supported, unambiguous date formats |
| Verified duplicate removal | Remove identical records using confirmed identifiers |
| Deterministic missing-value recovery | Recover values using confirmed relationships |

ContextClean does not automatically remove statistical outliers or perform generic statistical imputation.

## Safety by Design

Pydantic validates structured AI responses. A deterministic validator checks evidence and operation-specific preconditions before the executor applies approved changes to a copy of the dataset. Unsupported or unsafe transformations are rejected or flagged. Live external AI investigation requires explicit consent.

Each run is bounded to three investigation rounds, ten analytical tool calls and five model request attempts. CSV inputs are limited to 10 MB, 50,000 rows and 50 columns.

## Experimental Evaluation

The benchmark compares ContextClean against a conventional cleaning baseline using synthetic e-commerce (21 records), inventory (20 records) and employee (21 records) datasets. The baseline uses imputation, duplicate removal, normalization and IQR-based outlier clipping. ContextClean receives business context and confirmed rules; the baseline does not. Ground truth annotations are withheld from the cleaning agent.

| Metric | Conventional baseline | ContextClean |
|---|---:|---:|
| Cell correction precision | 16.36% | **100.00%** |
| Cell correction recall | 81.82% | **90.91%** |
| Autonomous error resolution | 84.62% | **92.31%** |
| Protected cell preservation | 2.33% | **100.00%** |
| Valid cell preservation | 88.08% | **100.00%** |
| Incorrect cell modifications | 46 | **0** |
| Correct row removals | 2 | 2 |
| Unresolved required errors | 2 | **1** |

![Cleaning performance](evaluation/results/live/20261207T122942820204Z/charts/01_cleaning_performance.png)

![Incorrect modifications](evaluation/results/live/20261207T122942820204Z/charts/02_incorrect_modifications.png)

![Data preservation](evaluation/results/live/20261207T122942820204Z/charts/03_data_preservation.png)

ContextClean resolved 12 of 13 required errors and preserved all 43 explicitly protected cells. One legitimate numeric formatting correction remained unresolved because the validator conservatively rejected a potentially ambiguous representation.

[Read the complete evaluation report](docs/evaluation_report.md).

## Technology Stack

| Technology | Responsibility |
|---|---|
| Python | Core application |
| Pandas and NumPy | Data analysis and cleaning |
| DeepSeek | AI investigation and planning |
| OpenAI Python SDK | Model API communication |
| Pydantic | Structured data validation |
| Streamlit | Interactive frontend |
| Matplotlib | Benchmark visualizations |
| Pytest | Automated testing |

## Getting Started

Python 3.11 is recommended. Open a terminal in the project root after cloning or downloading the repository.

### 1. Create a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Configure the environment

Create a local `.env` file from `.env.example`.

```env
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_MOCK_MODE=true
```

Mock mode uses a simplified deterministic agent without external API requests. For live mode, configure a valid DeepSeek API key and set `DEEPSEEK_MOCK_MODE=false`. Never commit API credentials.

### 4. Launch the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 and explore the synthetic datasets in `datasets/dirty/`.

## Testing and Reproducibility

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v --tb=short
```

**Verified regression result: 225/225 tests passed.**

Offline benchmark:

```bash
python -m evaluation.benchmark --mode mock
```

Live benchmark (requires configured API key and mock mode disabled):

```bash
python -m evaluation.benchmark --mode live --confirm-live
```

Live benchmarking makes external API requests and may incur charges. Recorded reports, annotations and visualizations are retained for reproducibility.

## Project Structure

```text
ContextClean/
├── cleaner/          # Core application and AI agent
├── datasets/
│   ├── dirty/        # Synthetic datasets
│   └── ground_truth/ # Benchmark annotations
├── evaluation/       # Baseline, metrics and benchmark results
├── tests/            # Automated regression tests
├── docs/             # Documentation and screenshots
├── .streamlit/       # Frontend configuration
├── app.py            # Streamlit application
├── demo_agent.py
├── demo_pipeline.py
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

## Known Limitations

- CSV datasets only; evaluation is limited to three small synthetic datasets.
- AI investigation behaviour may vary between executions.
- Ambiguous numeric and date representations are conservatively preserved.
- Live AI execution introduces additional latency.
- The benchmark compares complete workflows rather than isolating the language model's contribution.
- External data filtering is not comprehensive anonymization. Use synthetic, non-sensitive data for live demonstrations.
- Production-scale reliability and generalization remain unverified.
- CSV exports preserve dataset values and do not sanitize spreadsheet formulas. Exercise caution when opening untrusted CSV files in spreadsheet software.
- Prompt injection resistance and sensitive-data filtering are limited; the application is intended for controlled portfolio demonstrations rather than confidential production workloads.

## Documentation

- [Installation and User Guide](docs/user_guide.md)
- [System Architecture and Workflow](docs/architecture.md)
- [Formal Evaluation Report](docs/evaluation_report.md)
- [Development and Verification History](docs/progress.md)

## Author

**Sahil Jadhav**

Developed independently as a Generative AI portfolio project demonstrating agentic investigation, data quality engineering, structured AI outputs, deterministic safety validation and experimental evaluation.
