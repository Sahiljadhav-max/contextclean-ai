import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cleaner.llm_client import (
    DeepSeekClient,
    LLMClientError,
    LLMResponseError,
    parse_agent_response,
)

from cleaner.prompts import build_messages
from cleaner.schemas import DecisionType


def investigation_response():

    return {
        "action": "investigate",
        "tool_requests": [
            {
                "tool_name": "inspect_column",
                "arguments": {
                    "column": "amount",
                },
            }
        ],
        "plan": None,
    }


def final_response():

    return {
        "action": "finalize",
        "tool_requests": [],
        "plan": {
            "context": {
                "likely_domain": "E-commerce",
                "dataset_purpose": "Transaction analysis",
                "observations": [
                    "Negative amounts are present."
                ],
                "assumptions": [
                    "Negative amounts may represent refunds."
                ],
                "uncertainties": [],
            },
            "decisions": [
                {
                    "issue_id": "ISSUE_001",
                    "decision": "FLAG_FOR_REVIEW",
                    "operation": None,
                    "parameters": {},
                    "evidence_ids": [],
                    "reason": "Insufficient evidence.",
                }
            ],
        },
    }


def test_valid_investigation_response():

    response = parse_agent_response(
        json.dumps(investigation_response())
    )

    assert response.action == "investigate"

    assert (
        response.tool_requests[0].tool_name
        == "inspect_column"
    )


def test_valid_final_response():

    response = parse_agent_response(
        json.dumps(final_response())
    )

    assert response.action == "finalize"

    assert (
        response.plan.decisions[0].decision
        == DecisionType.FLAG_FOR_REVIEW
    )


def test_invalid_json_rejected():

    with pytest.raises(LLMResponseError):

        parse_agent_response("Invalid JSON")


def test_unsupported_tool_rejected():

    response = investigation_response()

    response["tool_requests"][0]["tool_name"] = (
        "execute_python"
    )

    with pytest.raises(LLMResponseError):

        parse_agent_response(
            json.dumps(response)
        )


def test_investigation_without_tools_rejected():

    response = investigation_response()

    response["tool_requests"] = []

    with pytest.raises(LLMResponseError):

        parse_agent_response(
            json.dumps(response)
        )


def test_auto_fix_without_evidence_rejected():

    response = final_response()

    decision = response["plan"]["decisions"][0]

    decision["decision"] = "AUTO_FIX"

    decision["operation"] = "trim_whitespace"

    decision["parameters"] = {
        "column": "status",
    }

    with pytest.raises(LLMResponseError):

        parse_agent_response(
            json.dumps(response)
        )


def test_auto_fix_without_operation_rejected():

    response = final_response()

    decision = response["plan"]["decisions"][0]

    decision["decision"] = "AUTO_FIX"

    decision["evidence_ids"] = ["EV_001"]

    with pytest.raises(LLMResponseError):

        parse_agent_response(
            json.dumps(response)
        )


def test_preserve_with_operation_rejected():

    response = final_response()

    decision = response["plan"]["decisions"][0]

    decision["decision"] = "PRESERVE"

    decision["operation"] = "trim_whitespace"

    with pytest.raises(LLMResponseError):

        parse_agent_response(
            json.dumps(response)
        )


def test_duplicate_issue_decisions_rejected():

    response = final_response()

    decisions = response["plan"]["decisions"]

    decisions.append(
        decisions[0].copy()
    )

    with pytest.raises(LLMResponseError):

        parse_agent_response(
            json.dumps(response)
        )


def test_build_messages():

    payload = {
        "issues": [],
        "user_context": "Transaction dataset",
    }

    messages = build_messages(payload)

    assert len(messages) == 2

    assert messages[0]["role"] == "system"

    assert messages[1]["role"] == "user"

    assert (
        json.loads(messages[1]["content"])
        == payload
    )

    assert (
        "inspect_column"
        in messages[0]["content"]
    )


def test_real_client_blocked_in_mock_mode(
    monkeypatch,
):

    monkeypatch.setattr(
        "cleaner.llm_client.DEEPSEEK_MOCK_MODE",
        True,
    )

    with pytest.raises(LLMClientError):

        DeepSeekClient()


def test_missing_api_key_rejected(
    monkeypatch,
):

    monkeypatch.setattr(
        "cleaner.llm_client.DEEPSEEK_MOCK_MODE",
        False,
    )

    monkeypatch.setattr(
        "cleaner.llm_client.DEEPSEEK_API_KEY",
        "",
    )

    with pytest.raises(LLMClientError):

        DeepSeekClient()


@pytest.fixture
def mocked_client(monkeypatch):

    monkeypatch.setattr(
        "cleaner.llm_client.DEEPSEEK_MOCK_MODE",
        False,
    )

    monkeypatch.setattr(
        "cleaner.llm_client.DEEPSEEK_API_KEY",
        "test-key",
    )

    fake_openai = Mock()

    monkeypatch.setattr(
        "cleaner.llm_client.OpenAI",
        fake_openai,
    )

    client = DeepSeekClient()

    create = (
        fake_openai.return_value
        .chat.completions.create
    )

    return client, create


def test_mocked_api_communication(
    mocked_client,
):

    client, create = mocked_client

    create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(
                    content=json.dumps(
                        investigation_response()
                    )
                ),
            )
        ]
    )

    response = client.generate(
        {"issues": []}
    )

    assert response.action == "investigate"

    create.assert_called_once()

    assert (
        create.call_args.kwargs["response_format"]
        == {"type": "json_object"}
    )


def test_incomplete_api_response_rejected(
    mocked_client,
):

    client, create = mocked_client

    create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(
                    content="{}"
                ),
            )
        ]
    )

    with pytest.raises(LLMResponseError):

        client.generate(
            {"issues": []}
        )


def test_oversized_payload_rejected(
    mocked_client,
    monkeypatch,
):

    client, create = mocked_client

    monkeypatch.setattr(
        "cleaner.llm_client.MAX_REQUEST_BYTES",
        100,
    )

    with pytest.raises(LLMClientError):

        client.generate(
            {"context": "x" * 1000}
        )

    create.assert_not_called()