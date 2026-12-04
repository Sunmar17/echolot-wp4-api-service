"""LLM provider abstraction.

Two implementations, Anthropic (default) and OpenAI, chosen with `LLM_PROVIDER`.
`get_provider` takes explicit overrides; its `api_key` is the caller's own Anthropic key
(X-Anthropic-Key).
"""

import os
from typing import Any, Protocol, TypeVar

import anthropic
import openai
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

load_dotenv()

T = TypeVar("T", bound=BaseModel)

DEFAULT_PROVIDER = "anthropic"
DEFAULT_MODEL = "claude-opus-5"
DEFAULT_EFFORT = "high"  # low | medium | high | xhigh | max
MAX_OUTPUT_TOKENS = 16000  # the SDK's ceiling for a non-streaming request
REQUEST_TIMEOUT_SECONDS = 300.0
REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Enrichment's own settings: the OPENAI_* ones belong to llm_based's endpoint, so the key has
# another name and the address is always given, never taken from OPENAI_BASE_URL.
OPENAI_KEY_ENV = "LLM_OPENAI_API_KEY"
OPENAI_API_URL = "https://api.openai.com/v1"

# JSON-schema keywords the structured-outputs API rejects. Pydantic emits some of them
# (e.g. `default`); constraints like `minimum` would appear if a Field() ever adds them.
UNSUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "default",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
    }
)


class LLMError(Exception):
    """The LLM call failed or produced unusable output."""


class LLMNotConfigured(LLMError):
    """No API key, or an unknown provider, is configured."""


class LLMKeyMissing(LLMNotConfigured):
    """The provider needs a key: the caller sent none and the server has none of its own."""


class LLMRefused(LLMError):
    """The model declined the request."""


class LLMTruncated(LLMError):
    """The output hit the token limit before completing."""


class LLMProvider(Protocol):
    name: str
    model: str

    def complete_structured(
        self, *, system: str, user: str, schema: type[T]
    ) -> tuple[T, dict[str, int]]:
        """Run one prompt and return (validated instance of `schema`, token usage)."""


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        effort: str = DEFAULT_EFFORT,
        refusal_fallback: bool = True,
    ):
        self.model = model
        self.effort = effort
        self.refusal_fallback = refusal_fallback
        self._client = anthropic.Anthropic(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS)

    def complete_structured(
        self, *, system: str, user: str, schema: type[T]
    ) -> tuple[T, dict[str, int]]:
        # `messages.create` + own validation rather than the SDK's `parse` helper: `parse`
        # validates the text before the caller can look at stop_reason, so a refusal or a
        # truncated reply surfaces as a JSON error instead of a clear message.
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {
                "format": {"type": "json_schema", "schema": strict_json_schema(schema)},
                "effort": self.effort,
            },
        }
        try:
            if self.refusal_fallback:
                # A safety-declined request is re-run server-side on Anthropic's
                # recommended fallback model instead of coming back as a refusal.
                response = self._client.beta.messages.create(
                    **params, betas=[REFUSAL_FALLBACK_BETA], fallbacks="default"
                )
            else:
                response = self._client.messages.create(**params)
        except anthropic.APIError as exc:
            raise LLMError(f"Anthropic API error: {exc}") from exc

        if response.stop_reason == "refusal":
            details = response.stop_details
            reason = (
                getattr(details, "explanation", None)
                or getattr(details, "category", None)
                or "no reason given"
            )
            raise LLMRefused(f"model declined the request ({reason})")
        if response.stop_reason == "max_tokens":
            raise LLMTruncated(f"output exceeded {MAX_OUTPUT_TOKENS} tokens")

        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            parsed = schema.model_validate_json(text)
        except ValidationError as exc:
            raise LLMError(f"model output did not match the expected schema: {exc}") from exc
        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        return parsed, usage


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, effort: str | None = None):
        self.model = model
        self.effort = effort  # only reasoning models accept it, so unset sends nothing
        self._client = openai.OpenAI(
            api_key=api_key, base_url=OPENAI_API_URL, timeout=REQUEST_TIMEOUT_SECONDS
        )

    def complete_structured(
        self, *, system: str, user: str, schema: type[T]
    ) -> tuple[T, dict[str, int]]:
        # `responses.create` + own validation, for the same reason as the Anthropic provider.
        params: dict[str, Any] = {
            "model": self.model,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "instructions": system,
            "input": user,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": schema.__name__,
                    "schema": _require_all(strict_json_schema(schema)),
                    "strict": True,
                }
            },
            "store": False,
        }
        if self.effort:
            params["reasoning"] = {"effort": self.effort}
        try:
            response = self._client.responses.create(**params)
        except openai.APIError as exc:
            raise LLMError(f"OpenAI API error: {exc}") from exc

        if response.status == "incomplete":
            reason = getattr(response.incomplete_details, "reason", None)
            if reason == "max_output_tokens":
                raise LLMTruncated(f"output exceeded {MAX_OUTPUT_TOKENS} tokens")
            if reason == "content_filter":
                raise LLMRefused("model declined the request (content filter)")
            raise LLMError(f"OpenAI returned an incomplete reply ({reason})")
        if response.status == "failed":
            message = getattr(response.error, "message", None) or "no reason given"
            raise LLMError(f"OpenAI API error: {message}")
        for item in response.output:
            if item.type == "message":
                for part in item.content:
                    if part.type == "refusal":
                        raise LLMRefused(f"model declined the request ({part.refusal})")

        try:
            parsed = schema.model_validate_json(response.output_text)
        except ValidationError as exc:
            raise LLMError(f"model output did not match the expected schema: {exc}") from exc
        usage = {}
        if response.usage is not None:
            usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            }
        return parsed, usage


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema in the form structured outputs accept.

    Every object is closed (`additionalProperties: false`) and unsupported keywords are
    dropped. Nested models stay as `$defs` + `$ref`, which the API supports.
    """
    return _strictify(model.model_json_schema())


def _strictify(schema: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in UNSUPPORTED_SCHEMA_KEYWORDS:
            continue
        if key in ("properties", "$defs"):
            out[key] = {name: _strictify(sub) for name, sub in value.items()}
        elif key == "items" and isinstance(value, dict):
            out[key] = _strictify(value)
        elif key in ("anyOf", "oneOf", "allOf"):
            out[key] = [_strictify(sub) for sub in value]
        else:
            out[key] = value
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out


def _require_all(node: Any) -> Any:
    """OpenAI's strict mode wants every property listed as required; optional ones stay
    nullable through their type."""
    if isinstance(node, list):
        return [_require_all(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {key: _require_all(value) for key, value in node.items()}
    if out.get("type") == "object" and "properties" in out:
        out["required"] = list(out["properties"])
    return out


def get_provider(
    *,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    effort: str | None = None,
) -> LLMProvider:
    """Build a provider from explicit arguments, falling back to the environment."""
    provider_name = (provider or os.getenv("LLM_PROVIDER") or DEFAULT_PROVIDER).lower()
    model = model or os.getenv("LLM_MODEL")
    effort = effort or os.getenv("LLM_EFFORT")

    if provider_name == "anthropic":
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            raise LLMKeyMissing("ANTHROPIC_API_KEY is not set")
        return AnthropicProvider(
            api_key=key,
            model=model or DEFAULT_MODEL,
            effort=effort or DEFAULT_EFFORT,
            refusal_fallback=_env_flag("LLM_REFUSAL_FALLBACK", default=True),
        )
    if provider_name == "openai":
        # the server's key only: `api_key` is an Anthropic key and must not reach OpenAI.
        # Not LLMKeyMissing, which asks the caller for that Anthropic key.
        key = os.getenv(OPENAI_KEY_ENV)
        if not key:
            raise LLMNotConfigured(f"{OPENAI_KEY_ENV} is not set")
        if not model:
            raise LLMNotConfigured("LLM_MODEL is not set: name the OpenAI model to use")
        return OpenAIProvider(api_key=key, model=model, effort=effort)
    raise LLMNotConfigured(f"unknown LLM provider {provider_name!r}")


def _env_flag(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")
