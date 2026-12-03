# damida - 2026-11-05 - edit: optional temperature for every request (same sampling for every model under test)
# damida - 2026-11-05 - edit: Ollama goes through its native /api/chat so num_ctx is applied (no silent prompt cut)
# damida - 2026-11-23 - edit: OpenRouter requests carry provider.require_parameters and reasoning off (OPENROUTER_REASONING / OPENROUTER_PROVIDER)
# damida - 2026-11-27 - edit: OPENROUTER_REASONING=minimal|low|medium|high sends a reasoning effort (models whose thinking cannot be switched off)
# damida - 2026-11-27 - edit: OpenRouter transient errors (429, 5xx, connection) retried in send_request, not counted as format attempts
# damida - 2026-11-27 - edit: GENQ_MAX_TOKENS caps the reply length (OpenRouter; a runaway reply then fails in minutes, not in an hour)
import json
import os
import logging
from typing import Type, TypeVar, Optional, Any, Dict
import httpx
from pydantic import BaseModel, ValidationError
from openai import OpenAI

from core.config import (
    DEFAULT_PROVIDER,
    DEFAULT_MODELS,
    GROQ_API_KEY,
    OPENROUTER_API_KEY,
    OPENAI_API_KEY,
    OLLAMA_BASE_URL,
    OLLAMA_NATIVE_URL,
    OLLAMA_NUM_CTX,
    OLLAMA_TIMEOUT,
    MAX_LLM_RETRIES,
    validate_api_keys,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Appended to every generator prompt (generate_json and the template request share it, so the
# prompt text is identical in every format mode).
JSON_ONLY_SUFFIX = "IMPORTANT: Output MUST be valid JSON. Return ONLY the JSON. Do NOT use markdown code blocks."

class LLMClient:
    # Process-wide totals. v1 builds a separate client inside each level generator, so a
    # per-instance counter alone could not report what a v1 run cost. Both pipelines read
    # the same number from here.
    TOTAL_USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                   "total_tokens": 0, "usage_missing": 0}

    @classmethod
    def reset_total_usage(cls):
        for k in cls.TOTAL_USAGE:
            cls.TOTAL_USAGE[k] = 0

    def __init__(self, provider: str = DEFAULT_PROVIDER, model: Optional[str] = None,
                 temperature: Optional[float] = None):
        self.provider = provider.lower()
        self.model = model or DEFAULT_MODELS.get(self.provider)
        self.api_key = validate_api_keys(self.provider)
        # None = the provider's default. A model comparison should fix it, so every model samples alike.
        self.temperature = temperature

        # Token accounting. Every path (generate_json, generate_structure) goes through
        # send_request, so accumulating here instruments BOTH pipelines at once. Until
        # this existed, every response's "usage" block was parsed and thrown away, and
        # no run -- v1 or v2 -- could say what it cost.
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "total_tokens": 0, "usage_missing": 0}

        if self.provider == "openai":
            self.client = OpenAI(api_key=self.api_key)
        elif self.provider == "groq":
            self.client = OpenAI(
                base_url="https://api.groq.com/openai/v1",
                api_key=self.api_key,
            )
        elif self.provider == "openrouter":
            self.client = OpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=self.api_key,
                default_headers={
                    "HTTP-Referer": "https://localhost",
                    "X-Title": "LLM Application",
                },
            )
        elif self.provider == "ollama":
            self.client = OpenAI(
                base_url=OLLAMA_BASE_URL,
                api_key="ollama",  # OpenAI SDK requires a non-empty key
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")
        
    def send_request(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """Send a raw request to the configured LLM provider."""
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            # Handle JSON output formatting for OpenAI-compatible APIs
            if kwargs.get("response_format") == "json":
                kwargs["response_format"] = {"type": "json_object"}
            if self.temperature is not None:
                kwargs.setdefault("temperature", self.temperature)

            if self.provider == "openrouter":
                # damida - 2026-11-23 - OpenRouter: route only to providers that honour every parameter (the json_schema response format),
                # and switch the model's thinking off (a reasoning trace costs tokens and the item must be plain JSON).
                # OPENROUTER_REASONING=0/1 turns thinking off/on (not sent when unset); OPENROUTER_PROVIDER pins one provider (comma list) for reproducibility.
                body = dict(kwargs.pop("extra_body", None) or {})
                prov = {"require_parameters": True}
                if os.environ.get("OPENROUTER_PROVIDER"):
                    prov.update(order=[p.strip() for p in os.environ["OPENROUTER_PROVIDER"].split(",")], allow_fallbacks=False)
                body.setdefault("provider", prov)
                if os.environ.get("OPENROUTER_REASONING") in ("0", "1"):   # sent only when set: models without thinking reject the parameter
                    body.setdefault("reasoning", {"enabled": os.environ["OPENROUTER_REASONING"] == "1"})
                elif os.environ.get("OPENROUTER_REASONING") in ("minimal", "low", "medium", "high"):
                    # damida - 2026-11-27 - for models whose thinking cannot be switched off (e.g. meta/muse-glimmer-30b): lowest effort
                    body.setdefault("reasoning", {"effort": os.environ["OPENROUTER_REASONING"], "exclude": True})
                kwargs["extra_body"] = body
                if os.environ.get("GENQ_MAX_TOKENS"):
                    # damida - 2026-11-27 - Granite 4.2 8B twice wrote ~117k tokens (~1 h) of a broken reply; valid replies of every model
                    # are <= 3.5k tokens, so a cap far above that only cuts replies that would fail anyway
                    kwargs.setdefault("max_tokens", int(os.environ["GENQ_MAX_TOKENS"]))
            if self.provider == "ollama":
                dumped = self._ollama_chat(messages, **kwargs)
            else:
                # damida - 2026-11-27 - OpenRouter: a transient transport error (429 upstream rate limit, 5xx, lost connection) is waited out
                # here, up to 8 times with growing pauses, so it never counts as a format attempt of the model (Round 5 runs)
                import time
                import openai
                for wait in range(9):
                    try:
                        response = self.client.chat.completions.create(model=self.model, messages=messages, **kwargs)
                        break
                    except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError) as exc:
                        if self.provider != "openrouter" or wait == 8:
                            raise
                        logger.warning(f"transient error, retry {wait + 1}/8 in {15 * (wait + 1)} s: {str(exc)[:120]}")
                        time.sleep(15 * (wait + 1))
                dumped = response.model_dump()
            self._record_usage(dumped)
            return dumped
        except Exception as e:
            logger.error(f"Error sending request to {self.provider}: {e}")
            raise

    def _ollama_chat(self, messages, response_format=None, temperature=None, max_tokens=None, **_) -> Dict[str, Any]:
        """
        Ollama's native /api/chat, returned in the OpenAI response shape the rest of the code reads.
        The OpenAI-compatible /v1 endpoint ignores num_ctx, so the server's default context applies
        there (4096 on the project server) and a longer prompt is cut from the front without an error.
        Here num_ctx is sent with every request (OLLAMA_NUM_CTX in .env).
        """
        options = {"num_ctx": OLLAMA_NUM_CTX}
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        body = {"model": self.model, "messages": messages, "stream": False, "options": options}
        if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
            body["format"] = response_format["json_schema"]["schema"]
        elif isinstance(response_format, dict) and response_format.get("type") == "json_object":
            body["format"] = "json"
        resp = httpx.post(f"{OLLAMA_NATIVE_URL}/api/chat", json=body, timeout=OLLAMA_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        prompt_tokens, completion_tokens = data.get("prompt_eval_count"), data.get("eval_count")
        usage = None
        if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                     "total_tokens": prompt_tokens + completion_tokens, "num_ctx": OLLAMA_NUM_CTX}
        return {"model": data.get("model"), "usage": usage,
                "choices": [{"index": 0, "finish_reason": data.get("done_reason"),
                             "message": {"role": "assistant", "content": (data.get("message") or {}).get("content", "")}}]}

    def _record_usage(self, dumped: Dict[str, Any]) -> None:
        """Add one response's token counts to the running total, if the server sent them."""
        self.usage["calls"] += 1
        LLMClient.TOTAL_USAGE["calls"] += 1
        u = (dumped or {}).get("usage") or {}
        if not u:
            self.usage["usage_missing"] += 1
            LLMClient.TOTAL_USAGE["usage_missing"] += 1
            return
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = u.get(key)
            if isinstance(value, int):
                self.usage[key] += value
                LLMClient.TOTAL_USAGE[key] += value

    def generate_structure(
        self,
        prompt: str,
        response_schema: Type[T],
        max_retries: int = MAX_LLM_RETRIES,
        system_prompt: Optional[str] = None,
        **kwargs: Any
    ) -> T:
        
        full_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANT: Output MUST be a valid JSON object matching this schema:\n"
            f"{json.dumps(response_schema.model_json_schema(), indent=2)}\n"
            f"Return ONLY the JSON object. Do NOT use markdown code blocks."
        )
        
        for _ in range(max_retries):
            try:
                raw_response = self.send_request(
                    prompt=full_prompt, 
                    system_prompt=system_prompt,
                    response_format="json",
                    **kwargs
                )
                
                # Extract text content
                content = raw_response["choices"][0]["message"]["content"].strip()
                
                # Sanitize markdown formatting if present
                if content.startswith("```"):
                    content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                    if content.startswith("json"):
                        content = content[4:].strip()
                    
                # Parse the JSON content
                parsed_content = json.loads(content)
                # Validate against the schema
                return response_schema(**parsed_content)
            except Exception as e:
                logger.error(f"Error generating structure with {self.provider}: {e}")
        raise RuntimeError("Failed to generate structured output after maximum retries.")

    def generate_json(
        self,
        prompt: str,
        max_retries: int = MAX_LLM_RETRIES,
        system_prompt: Optional[str] = None,
        return_raw: bool = False,
        **kwargs: Any
    ) -> Any:
        """
        Send the prompt to the LLM and return parsed JSON (no Pydantic validation).
        Useful for prompts that return free-form JSON arrays or non-ItemBatch structures.
        """
        full_prompt = f"{prompt}\n\n{JSON_ONLY_SUFFIX}"

        for _ in range(max_retries):
            try:
                raw_response = self.send_request(
                    prompt=full_prompt,
                    system_prompt=system_prompt,
                    response_format="json",
                    **kwargs
                )

                content = raw_response["choices"][0]["message"]["content"].strip()

                # Strip markdown fences if present
                if content.startswith("```"):
                    content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                    if content.startswith("json"):
                        content = content[4:].strip()

                parsed_content = json.loads(content)
                if return_raw:
                    return parsed_content, content
                return parsed_content
            except Exception as e:
                logger.error(f"Error generating raw JSON with {self.provider}: {e}")

        raise RuntimeError("Failed to generate JSON output after maximum retries.")

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        max_retries: int = MAX_LLM_RETRIES,
        system_prompt: Optional[str] = None,
        **kwargs: Any
    ) -> T:
        """Alias for generate_structure to support current generators."""
        return self.generate_structure(
            prompt=prompt,
            response_schema=response_schema,
            max_retries=max_retries,
            system_prompt=system_prompt,
            **kwargs
        )