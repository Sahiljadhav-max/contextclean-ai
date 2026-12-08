# ContextClean — Installation and User Guide

This guide explains how to install, configure and use ContextClean, a context-aware AI data cleaning assistant. For implementation details, see [System Architecture](architecture.md). For measured performance and limitations, see [Evaluation Report](evaluation_report.md).

## 1. Prerequisites

- Python 3.11 recommended (development and verification used Python 3.11.9 on Windows).
- Git, or a downloaded copy of the repository.
- A terminal and a modern web browser.
- Internet access for dependency installation and live AI execution.
- A DeepSeek API key for live mode only.

The commands below include Windows PowerShell and macOS/Linux alternatives. The latter have not been independently verified on those operating systems.

## 2. Installation

Open a terminal in the repository root, where `app.py` and `requirements.txt` are located.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install the application dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

For testing, additionally install:

```bash
python -m pip install -r requirements-dev.txt
```

## 3. Environment configuration

Copy the environment template to a local `.env` file. Do not overwrite an existing configuration containing your API key.

Windows PowerShell (for a new configuration):

```powershell
Copy-Item .env.example .env
```

macOS/Linux (for a new configuration):

```bash
cp .env.example .env
```

The expected configuration is:

```env
DEEPSEEK_API_KEY=
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_MOCK_MODE=true
```

| Variable | Purpose |
|---|---|
| `DEEPSEEK_API_KEY` | Private API credential; not required in mock mode |
| `DEEPSEEK_BASE_URL` | Model API endpoint |
| `DEEPSEEK_MODEL` | Configured model identifier |
| `DEEPSEEK_MOCK_MODE` | Select mock (`true`) or live (`false`) execution |

Never publish `.env` or include credentials in screenshots, logs or Git commits. Model availability depends on the provider. Restart the application after changing environment settings.

## 4. Execution modes

| | Mock mode | Live AI mode |
|---|---|---|
| API key | Not required | Required |
| External model requests | None | Yes |
| Investigation | Simplified deterministic mock | Adaptive model-driven investigation |
| Recommended use | Local testing and basic demonstration | Synthetic-data AI demonstration |

Mock mode is not a simulation of full live reasoning: it primarily demonstrates whitespace correction and conservative flagging. Do not expect the live benchmark results from mock mode.

For live execution, enter your own API key in `.env` and set `DEEPSEEK_MOCK_MODE=false`. External requests may incur charges. Use synthetic, non-sensitive data only. Filtering of selected profile and evidence information is not comprehensive anonymization.

## 5. Launch the application

From the repository root, with the virtual environment active:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, normally http://localhost:8501.

Check the execution mode displayed in the application header. To stop the server, press `Ctrl+C` in the terminal.

## 6. Prepare a dataset

ContextClean currently accepts CSV files only.

| Limit | Value |
|---|---:|
| File size | 10 MB |
| Rows | 50,000 |
| Columns | 50 |

Use a CSV with a header row, unique column names and consistent record widths. The loader preserves textual values, including leading zeros and empty strings, before analysis. UTF-8 (including BOM) and Windows-1252 are supported by the loader.

Included synthetic examples:

- `datasets/dirty/transactions_demo.csv`
- `datasets/dirty/benchmark_ecommerce.csv`
- `datasets/dirty/benchmark_inventory.csv`
- `datasets/dirty/benchmark_employees.csv`

## 7. Application workflow

### 7.1 Upload and configure

Open the **Upload** tab. Select a CSV file and inspect its dimensions and preview. Enter optional business context explaining what records represent and which unusual values are legitimate.

![Upload and context](screenshots/01_upload.png)

### 7.2 Confirm business rules

Expand **Advanced business rules** when appropriate.

| Rule | Meaning | Example |
|---|---|---|
| Unique identifiers | A column whose values identify business records | `order_id` |
| Case-insensitive columns | Labels where case differences do not change meaning | `status` |
| Deterministic relationships | A confirmed reference column determines the target value | `supplier_code` determines `supplier_region` |

Only confirm rules that are true for the dataset. A repeated identifier alone is not proof that a record should be deleted. A correlation is not a deterministic relationship. The target/reference relationship must be supported by actual records before a missing value can be recovered.

Confirm the configured rules using the interface. In live mode, explicitly authorize external AI processing of the synthetic dataset. Select **Analyze and clean dataset**. Wait for processing to finish; the current workflow is synchronous.

### 7.3 Inspect investigation

Open **Investigation** to review the interpreted domain, purpose, potential issues, evidence, model requests and investigation rounds.

![AI investigation](screenshots/02_investigation.png)

| Decision | Meaning |
|---|---|
| `AUTO_FIX` | AI proposes a correction; execution still requires safety validation |
| `PRESERVE` | Keep the data unchanged based on available context |
| `FLAG_FOR_REVIEW` | Keep ambiguous data unchanged and report it for review |

Inspect decision reasoning, deterministic safety validation and analytical evidence. An AI recommendation is not proof that a correction was applied. The validator independently checks supported operations, evidence and preconditions.

### 7.4 Review results

Open **Results** to inspect applied operations, modified cells, removed rows, remaining issues and the before-and-after comparison.

![Cleaning results](screenshots/03_results.png)

A lower issue count does not necessarily mean better business accuracy. Intentional missing values and legitimate anomalies may remain. A duplicate removal can also reduce missing-value counts without imputing any cells.

Use the dataset preview controls to inspect original and cleaned records. The original dataset is retained separately during cleaning.

### 7.5 Inspect the audit trail

Open **Audit trail**. Filter by execution outcome and expand individual entries to inspect reasoning, evidence references, recorded changes and row removals.

![Audit trail](screenshots/04_audit.png)

Applied operations changed the cleaned copy; rejected, preserved or flagged decisions do not authorize unsafe changes. Skipped operations may represent redundant work. Flagged issues are reported for review, not automatically resolved through an interactive correction workflow.

The screenshots illustrate a separate live demonstration; investigation counts can differ from the recorded benchmark.

## 8. Worked example — E-commerce

Upload `datasets/dirty/benchmark_ecommerce.csv` (21 rows, 5 columns).

Enter this business context:

> This is a synthetic e-commerce transaction dataset. Each order ID uniquely identifies an order. Status labels are case-insensitive. Negative amounts represent refunds. Refund reasons apply only to refunded transactions. Cancelled orders may have zero charges. High-value purchases are possible, but unusually large purchases require review without modification.

Configure `order_id` as a unique identifier and `status` as case-insensitive. Leave deterministic relationships empty. Confirm the rules and, in live mode, authorize external processing before starting.

The previously verified live frontend run produced:

| Outcome | Observed result |
|---|---:|
| Potential issue groups before cleaning | 6 |
| Applied operations | 3 |
| Modified cells | 2 |
| Removed duplicate rows | 1 |
| Preserved issue groups | 2 |
| Flagged issue groups | 1 |
| Rows after cleaning | 20 |
| Potential issue groups after cleaning | 3 |

The recorded corrections standardized `completed` and ` Completed ` to `Completed` and removed the identical excess duplicate at original zero-based row index 20. Negative refunds and intentional missing refund reasons were preserved; unusually large amounts were flagged rather than clipped. The missing-value count fell from 18 to 17 because a duplicate containing an empty refund reason was removed.

These are observed results, not guaranteed outputs for every live run. Mock mode is intentionally more limited.

## 9. Export results

Use the download controls in the application to save:

| Export | Contents |
|---|---|
| Cleaned CSV | Cleaned dataset without the internal DataFrame index |
| Audit JSON | Operation outcomes, evidence references and recorded changes |
| Quality report JSON | Structured plan, validation and execution summaries, quality comparison and remaining issues |

Keep the original CSV and audit report alongside the cleaned dataset for traceability. Exports may contain dataset values; treat them according to the sensitivity of the input. Download files before clearing results or ending the session.

## 10. Troubleshooting

| Problem | Suggested action |
|---|---|
| Python command not found | Check Python installation and PATH; use the appropriate Python executable for your platform. |
| PowerShell blocks activation | Use the virtual environment executable directly, for example `.venv\Scripts\python.exe -m streamlit run app.py`, rather than disabling security controls. |
| Module not found | Activate the correct environment and reinstall requirements. |
| CSV rejected | Check file size, headers, encoding, record widths and dataset limits. |
| Live mode unavailable or wrong mode displayed | Check `.env`, then restart Streamlit. |
| API authentication error | Verify your API key privately; never paste it into public logs. |
| API timeout or model error | Check network connectivity, provider availability and model configuration. Use mock mode for offline work. |
| Analyze button unavailable | Check upload validity, rule confirmation, live consent and whether results already exist. Use the clear-results control when appropriate. |
| Correction rejected | Inspect validator reasoning and evidence. Do not bypass the safety gate. |
| Missing values or anomalies remain | Review their business meaning and the recorded decisions; preservation may be intentional. |
| Port 8501 unavailable | Stop the conflicting local server or launch with `python -m streamlit run app.py --server.port 8502`. |

## 11. Automated testing

Install development dependencies as described above, set mock mode to `true`, and run from the project root:

```bash
python -m pytest tests/ -v --tb=short
```

The recorded final regression suite passed 225 tests. This is a historical verification result, not a guarantee for a modified installation.

## 12. Benchmark reproduction

Verify the predefined annotations and detector coverage:

```bash
python -m evaluation.verify_ground_truth
python -m evaluation.verify_detector_coverage
```

Run the offline benchmark with mock mode enabled:

```bash
python -m evaluation.benchmark --mode mock
```

For live benchmarking, configure a valid API key, disable mock mode and explicitly confirm external requests:

```bash
python -m evaluation.benchmark --mode live --confirm-live
```

Live runs may incur charges and vary in investigation decisions and resource usage. Ground truth annotations are withheld from the cleaning agent. Reports are saved under `evaluation/results/` in mode-specific run directories.

Regenerate charts from the recorded live benchmark without calling the model:

```bash
python -m evaluation.visualize --report evaluation/results/live/20261207T122942820204Z/benchmark_report.json
```

See the [Evaluation Report](evaluation_report.md) for methodology, metrics and limitations. The recorded benchmark uses three small synthetic datasets and compares complete workflows, not the isolated contribution of the language model.

## 13. Safe usage and limitations

- Use mock mode by default for local development.
- Use only synthetic, non-sensitive datasets for live demonstrations.
- Confirm business rules only when they are known to be correct.
- Inspect flagged and rejected issues instead of forcing a transformation.
- Preserve original datasets and review exported changes before downstream use.
- The application does not automatically delete outliers or perform generic statistical imputation.
- Ambiguous numeric and date representations may remain unchanged.
- Production-scale performance and generalization to unseen domains remain unverified.
- Session-local results are not a persistent data management system.
- Never include confidential information or credentials in the business context field.
- Use only trusted HTTPS model API endpoints.
- CSV exports are not sanitized against spreadsheet formula injection. Inspect untrusted CSV files using a text editor or safe import method before opening them in spreadsheet software.
- Benchmark reports, audit files and analytical evidence may contain original dataset values. Review them before sharing or publishing.

## 14. Further documentation

- [Project README](../README.md)
- [System Architecture and Workflow](architecture.md)
- [Formal Evaluation Report](evaluation_report.md)
- [Development and Verification History](progress.md)
