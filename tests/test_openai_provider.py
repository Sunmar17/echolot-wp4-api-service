"""`LLM_PROVIDER=openai` for /enrich: configuration, what is sent to OpenAI, and how its replies
are read. The OpenAI client's HTTP transport is replaced, so nothing goes over the network.
"""

import json

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from reconciliation.enrichment import llm
from reconciliation.enrichment.models import LLMSuggestionList
from reconciliation.standalone_api import app

AUTH = {"X-API-Key": "test-service-key"}
ENRICH = {
    "wikidata_id": "Q937",
    "wikipedia_url": "https://en.wikipedia.org/wiki/Albert_Einstein",
}
SUGGESTION = {
    "property_id": "P569",
    "value": "1879-03-14",
    "status": "new",
    "evidence": "born 14 March 1879",
    "confidence": 0.9,
    "note": None,
}


@pytest.fixture(autouse=True)
def openai_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LLM_EFFORT", "ANTHROPIC_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("API_KEY", AUTH["X-API-Key"])
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "the-model")
    monkeypatch.setenv("LLM_OPENAI_API_KEY", "the-enrichment-key")
    # llm_based's endpoint and key, which enrichment must leave alone
    monkeypatch.setenv("OPENAI_BASE_URL", "http://latxa.example.org/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "the-latxa-key")


def reply(
    content: list[dict] | None = None, status: str = "completed", reason: str | None = None
) -> dict:
    text = json.dumps({"suggestions": [SUGGESTION]})
    content = content or [{"type": "output_text", "text": text, "annotations": []}]
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": "the-model",
        "status": status,
        "incomplete_details": {"reason": reason} if reason else None,
        "error": None,
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": content,
            }
        ],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 5,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 15,
        },
    }


def provider_answering(
    body: dict, status_code: int = 200, **overrides: str
) -> tuple[llm.OpenAIProvider, list[httpx.Request]]:
    """The configured provider, with `body` as OpenAI's answer, and the requests it makes."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(status_code, json=body)

    provider = llm.get_provider(**overrides)
    assert isinstance(provider, llm.OpenAIProvider)
    provider._client = provider._client.with_options(
        http_client=httpx.Client(transport=httpx.MockTransport(handler)), max_retries=0
    )
    return provider, sent


def complete(provider: llm.OpenAIProvider):
    return provider.complete_structured(system="rules", user="article", schema=LLMSuggestionList)


def test_a_reply_is_read_and_the_request_is_strict() -> None:
    provider, sent = provider_answering(reply())

    parsed, usage = complete(provider)

    assert parsed.suggestions[0].property_id == "P569"
    assert usage == {"input_tokens": 10, "output_tokens": 5}
    [request] = sent
    body = json.loads(request.content)
    assert (body["model"], body["instructions"], body["input"]) == ("the-model", "rules", "article")
    assert body["store"] is False and "reasoning" not in body
    schema = body["text"]["format"]["schema"]
    assert body["text"]["format"]["strict"] is True
    item = schema["$defs"]["LLMSuggestion"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"])


def test_it_goes_to_openai_with_its_own_key_not_llm_baseds() -> None:
    provider, sent = provider_answering(reply())

    complete(provider)

    assert str(sent[0].url) == "https://api.openai.com/v1/responses"
    assert sent[0].headers["authorization"] == "Bearer the-enrichment-key"


def test_a_callers_anthropic_key_never_reaches_openai() -> None:
    provider, sent = provider_answering(reply(), api_key="the-callers-anthropic-key")

    complete(provider)

    assert sent[0].headers["authorization"] == "Bearer the-enrichment-key"
    assert b"anthropic-key" not in sent[0].content


def test_effort_is_sent_only_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_EFFORT", "low")
    provider, sent = provider_answering(reply())

    complete(provider)

    assert json.loads(sent[0].content)["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize("missing", ["LLM_OPENAI_API_KEY", "LLM_MODEL"])
def test_enrich_says_what_the_server_is_missing(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    monkeypatch.delenv(missing)

    response = TestClient(app).post(
        "/enrich", json=ENRICH, headers={**AUTH, "X-Anthropic-Key": "the-callers-key"}
    )

    assert response.status_code == 503
    assert missing in response.json()["detail"]


@pytest.mark.parametrize(
    ("body", "error"),
    [
        (reply(status="incomplete", reason="max_output_tokens"), llm.LLMTruncated),
        (reply(status="incomplete", reason="content_filter"), llm.LLMRefused),
        (reply([{"type": "refusal", "refusal": "no"}]), llm.LLMRefused),
        (reply([{"type": "output_text", "text": "not JSON", "annotations": []}]), llm.LLMError),
    ],
)
def test_replies_without_a_usable_answer(body: dict, error: type[Exception]) -> None:
    provider, _sent = provider_answering(body)

    with pytest.raises(error):
        complete(provider)


def test_an_api_error_is_an_llm_error() -> None:
    provider, _sent = provider_answering({"error": {"message": "bad key"}}, status_code=401)

    with pytest.raises(llm.LLMError, match="OpenAI API error") as raised:
        complete(provider)
    assert isinstance(raised.value.__cause__, openai.AuthenticationError)
