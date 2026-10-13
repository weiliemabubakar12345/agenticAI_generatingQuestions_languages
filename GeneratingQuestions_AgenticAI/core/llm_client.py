import json
import logging
from typing import Type, TypeVar, Optional, Any, Dict
from pydantic import BaseModel, ValidationError
from openai import OpenAI

from core.config import (
    DEFAULT_PROVIDER,
    DEFAULT_MODELS,
    GROQ_API_KEY,
    OPENROUTER_API_KEY,
    OPENAI_API_KEY,
    OLLAMA_BASE_URL,
    MAX_LLM_RETRIES,
    validate_api_keys,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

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

    def __init__(self, provider: str = DEFAULT_PROVIDER, model: Optional[str] = None):
        self.provider = provider.lower()
        self.model = model or DEFAULT_MODELS.get(self.provider)
        self.api_key = validate_api_keys(self.provider)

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

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                **kwargs
            )
            dumped = response.model_dump()
            self._record_usage(dumped)
            return dumped
        except Exception as e:
            logger.error(f"Error sending request to {self.provider}: {e}")
            raise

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
        full_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANT: Output MUST be valid JSON. Return ONLY the JSON. Do NOT use markdown code blocks."
        )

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