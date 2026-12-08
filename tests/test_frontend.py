from io import BytesIO
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import app


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SessionState(dict):

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value


class UploadedCSV(BytesIO):

    def __init__(self, content, name="test.csv"):
        super().__init__(content)
        self.name = name


@pytest.fixture
def state(monkeypatch):

    session = SessionState()

    monkeypatch.setattr(
        app.st,
        "session_state",
        session,
    )

    app.initialize_session_state()

    return session


# Application startup


def test_application_launch():

    frontend = AppTest.from_file(
        str(PROJECT_ROOT / "app.py"),
        default_timeout=15,
    ).run()

    assert len(frontend.exception) == 0


def test_application_tabs():

    frontend = AppTest.from_file(
        str(PROJECT_ROOT / "app.py"),
        default_timeout=15,
    ).run()

    labels = [tab.label for tab in frontend.tabs]

    assert labels == [
        "Upload",
        "Investigation",
        "Results",
        "Audit trail",
    ]


# Session state


def test_initial_session_state(state):

    assert state.dataset_hash is None
    assert state.dataset_dataframe is None
    assert state.pipeline_result is None
    assert state.configuration_hash is None
    assert state.execution_error is None


def test_initialization_preserves_existing_state(state):

    existing_result = object()

    state.pipeline_result = existing_result

    app.initialize_session_state()

    assert state.pipeline_result is existing_result


# Dataset handling


def test_valid_dataset_upload(state):

    uploaded = UploadedCSV(
        b"order_id,status\n001,Completed\n002,Refunded\n"
    )

    assert app.process_uploaded_file(uploaded) is True

    assert state.dataset_dataframe.shape == (2, 2)
    assert state.dataset_metadata.row_count == 2
    assert state.dataset_error is None


def test_uploaded_identifier_preserved(state):

    uploaded = UploadedCSV(
        b"order_id,status\n001,Completed\n"
    )

    app.process_uploaded_file(uploaded)

    assert state.dataset_dataframe.iloc[0]["order_id"] == "001"


def test_invalid_dataset_rejected(state):

    uploaded = UploadedCSV(b"")

    assert app.process_uploaded_file(uploaded) is False

    assert state.dataset_error is not None
    assert state.dataset_dataframe is None


def test_same_dataset_retains_results(state):

    uploaded = UploadedCSV(
        b"id,status\n001,Completed\n"
    )

    app.process_uploaded_file(uploaded)

    existing_result = object()
    state.pipeline_result = existing_result

    assert app.process_uploaded_file(uploaded) is True

    assert state.pipeline_result is existing_result


def test_dataset_switch_clears_previous_results(state):

    first = UploadedCSV(
        b"id,status\n001,Completed\n",
        "first.csv",
    )

    second = UploadedCSV(
        b"product,price\nLaptop,50000\n",
        "second.csv",
    )

    app.process_uploaded_file(first)

    state.pipeline_result = object()
    state.configuration_hash = "old-configuration"

    app.process_uploaded_file(second)

    assert state.pipeline_result is None
    assert state.configuration_hash is None

    assert list(state.dataset_dataframe.columns) == [
        "product",
        "price",
    ]


def test_changed_content_with_same_filename(state):

    first = UploadedCSV(
        b"id,status\n001,Completed\n",
        "dataset.csv",
    )

    second = UploadedCSV(
        b"id,status\n002,Refunded\n",
        "dataset.csv",
    )

    app.process_uploaded_file(first)

    previous_hash = state.dataset_hash
    state.pipeline_result = object()

    app.process_uploaded_file(second)

    assert state.dataset_hash != previous_hash
    assert state.pipeline_result is None


def test_dataset_removal_clears_state(state):

    uploaded = UploadedCSV(
        b"id,status\n001,Completed\n"
    )

    app.process_uploaded_file(uploaded)

    state.pipeline_result = object()

    assert app.process_uploaded_file(None) is False

    assert state.dataset_hash is None
    assert state.dataset_dataframe is None
    assert state.dataset_metadata is None
    assert state.pipeline_result is None


def test_invalid_replacement_clears_old_results(state):

    valid = UploadedCSV(
        b"id,status\n001,Completed\n"
    )

    invalid = UploadedCSV(
        b"",
        "invalid.csv",
    )

    app.process_uploaded_file(valid)

    state.pipeline_result = object()

    assert app.process_uploaded_file(invalid) is False

    assert state.pipeline_result is None
    assert state.dataset_dataframe is None
    assert state.dataset_error is not None


# Business rules and widget safeguards


def test_dataset_switch_clears_business_rules(state):

    state.unique_identifiers = ["order_id"]
    state.case_insensitive_columns = ["status"]
    state.relationship_targets = ["category"]
    state.confirm_business_rules = True
    state.business_rules_hash = "old-rules"
    state.reference_category = "product_id"

    app.clear_dataset_state()

    assert "unique_identifiers" not in state
    assert "case_insensitive_columns" not in state
    assert "relationship_targets" not in state
    assert "confirm_business_rules" not in state
    assert "reference_category" not in state

    assert state.business_rules_hash is None


def test_dataset_switch_clears_external_consent(state):

    state.external_data_consent = True

    app.clear_dataset_state()

    assert "external_data_consent" not in state


def test_dataset_switch_clears_user_context(state):

    state.user_context = "Previous dataset context"

    app.clear_dataset_state()

    assert "user_context" not in state


def test_dataset_switch_clears_preview_preferences(state):

    state.results_preview_type = "Original dataset"
    state.results_preview_limit = 50
    state.audit_status_filter = "Applied"

    app.clear_dataset_state()

    assert "results_preview_type" not in state
    assert "results_preview_limit" not in state
    assert "audit_status_filter" not in state


# Configuration hashing


def test_configuration_hash_is_deterministic():

    configuration = {
        "dataset_hash": "dataset-001",
        "user_context": "Transaction dataset",
    }

    first = app.generate_configuration_hash(configuration)
    second = app.generate_configuration_hash(configuration)

    assert first == second


def test_configuration_hash_ignores_dictionary_order():

    first = {
        "dataset_hash": "dataset-001",
        "user_context": "Transactions",
    }

    second = {
        "user_context": "Transactions",
        "dataset_hash": "dataset-001",
    }

    assert (
        app.generate_configuration_hash(first)
        == app.generate_configuration_hash(second)
    )


def test_configuration_hash_detects_context_change():

    first = {
        "user_context": "Negative amounts are refunds"
    }

    second = {
        "user_context": "Negative amounts are errors"
    }

    assert (
        app.generate_configuration_hash(first)
        != app.generate_configuration_hash(second)
    )


def test_configuration_hash_detects_rule_change():

    first = {
        "rules": {
            "unique_identifiers": ["order_id"]
        }
    }

    second = {
        "rules": {
            "unique_identifiers": []
        }
    }

    assert (
        app.generate_configuration_hash(first)
        != app.generate_configuration_hash(second)
    )


# Execution invalidation


def test_execution_invalidation_clears_results(state):

    state.pipeline_result = object()
    state.run_configuration = {"mock_mode": True}
    state.configuration_hash = "old-configuration"
    state.execution_error = "Previous error"

    app.invalidate_previous_execution()

    assert state.pipeline_result is None
    assert state.run_configuration is None
    assert state.configuration_hash is None
    assert state.execution_error is None


def test_execution_invalidation_preserves_dataset(state):

    uploaded = UploadedCSV(
        b"id,status\n001,Completed\n"
    )

    app.process_uploaded_file(uploaded)

    previous_hash = state.dataset_hash
    previous_dataframe = state.dataset_dataframe

    app.invalidate_previous_execution()

    assert state.dataset_hash == previous_hash
    assert state.dataset_dataframe is previous_dataframe


# Presentation formatting


def test_audit_timestamp_formatting():

    timestamp = "2026-12-06T06:27:47.207409+00:00"

    assert app.format_audit_timestamp(timestamp) == (
        "06 Dec 2026, 06:27:47 UTC"
    )


def test_audit_timestamp_timezone_conversion():

    timestamp = "2026-12-06T11:57:47+05:30"

    assert app.format_audit_timestamp(timestamp) == (
        "06 Dec 2026, 06:27:47 UTC"
    )


def test_invalid_timestamp_safe_fallback():

    assert app.format_audit_timestamp("unknown") == "unknown"


@pytest.mark.parametrize(
    "original,expected",
    [
        ("iqr_outlier", "IQR Outlier"),
        ("missing_value", "Missing Value"),
        ("duplicate_record", "Duplicate Record"),
        ("negative_value", "Negative Value"),
        ("inconsistent_category", "Inconsistent Category"),
    ],
)
def test_issue_label_formatting(original, expected):

    assert app.format_issue_label(original) == expected