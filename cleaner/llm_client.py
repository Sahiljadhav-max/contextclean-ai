from typing import Any

from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from cleaner.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    DEEPSEEK_MOCK_MODE,
    API_TIMEOUT_SECONDS,
)

from cleaner.prompts import build_messages
from cleaner.schemas import AgentResponse


MAX_REQUEST_BYTES = 80_000
MAX_OUTPUT_TOKENS = 4096


class LLMClientError(RuntimeError):
    """Raised when AI communication fails."""


class LLMResponseError(LLMClientError):
    """Raised when an AI response is invalid."""


class DeepSeekClient:

    def __init__(self):

        if DEEPSEEK_MOCK_MODE:

            raise LLMClientError(
                "Real API access is disabled in mock mode."
            )

        if not DEEPSEEK_API_KEY.strip():

            raise LLMClientError(
                "DEEPSEEK_API_KEY is not configured."
            )

        self._client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            timeout=API_TIMEOUT_SECONDS,
            max_retries=0,
        )

    def generate(
        self,
        payload: dict[str, Any],
    ) -> AgentResponse:

        try:

            messages = build_messages(payload)

        except (TypeError, ValueError) as exc:

            raise LLMClientError(
                "Unable to serialize the AI request."
            ) from exc

        request_size = sum(
            len(message["content"].encode("utf-8"))
            for message in messages
        )

        if request_size > MAX_REQUEST_BYTES:

            raise LLMClientError(
                "AI request exceeds the permitted "
                "payload size."
            )

        try:

            response = (
                self._client.chat.completions.create(
                    model=DEEPSEEK_MODEL,
                    messages=messages,
                    response_format={
                        "type": "json_object"
                    },
                    temperature=0,
                    max_tokens=MAX_OUTPUT_TOKENS,
                )
            )

        except OpenAIError as exc:

            raise LLMClientError(
                f"DeepSeek API request failed: "
                f"{type(exc).__name__}"
            ) from exc

        if not response.choices:

            raise LLMResponseError(
                "DeepSeek returned no response choices."
            )

        choice = response.choices[0]

        if choice.finish_reason != "stop":

            raise LLMResponseError(
                "DeepSeek did not complete its response. "
                f"Reason: {choice.finish_reason}"
            )

        content = choice.message.content

        if not content or not content.strip():

            raise LLMResponseError(
                "DeepSeek returned an empty response."
            )

        return parse_agent_response(content)


def parse_agent_response(
    content: str,
) -> AgentResponse:

    try:

        return AgentResponse.model_validate_json(
            content
        )

    except ValidationError as exc:

        raise LLMResponseError(
            "AI response failed structured validation."
        ) from exc