# core/config.py
import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- Base Directory Paths ---
BASE_DIR: Path = Path(__file__).resolve().parent.parent
PROMPTS_DIR: Path = BASE_DIR / "loc" / "prompts"
OUTPUT_DIR: Path = BASE_DIR / "output"
AUDIO_OUTPUT_DIR: Path = OUTPUT_DIR / "audio"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- API Keys & Ollama Host Settings ---
GROQ_API_KEY: Optional[str] = os.environ.get("GROQ_TOKEN") or os.environ.get("GROQ_API_KEY")
OPENROUTER_API_KEY: Optional[str] = os.environ.get("OPENROUTER_API_KEY")
OPENAI_API_KEY: Optional[str] = os.environ.get("OPENAI_API_KEY")

# 🦙 Ollama local server URL (defaults to standard local port 11434)
OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
# damida - 2026-11-05 - added: native Ollama URL, context size and timeout used by LLMClient for ollama
OLLAMA_NATIVE_URL: str = OLLAMA_BASE_URL.rstrip("/").removesuffix("/v1")
# Context window per request. Prompt + reply must fit, or Ollama drops the start of the prompt.
OLLAMA_NUM_CTX: int = int(os.environ.get("OLLAMA_NUM_CTX", "16384"))
OLLAMA_TIMEOUT: float = float(os.environ.get("OLLAMA_TIMEOUT", "900"))


def validate_api_keys(provider: str = "openrouter") -> str:
    """Validate provider credentials. Local providers like Ollama return dummy values."""
    provider_lower = provider.lower()

    if provider_lower == "groq":
        if not GROQ_API_KEY:
            raise EnvironmentError("❌ GROQ_TOKEN or GROQ_API_KEY is missing.")
        return GROQ_API_KEY

    elif provider_lower == "openrouter":
        if not OPENROUTER_API_KEY:
            raise EnvironmentError("❌ OPENROUTER_API_KEY is missing.")
        return OPENROUTER_API_KEY

    elif provider_lower == "openai":
        if not OPENAI_API_KEY:
            raise EnvironmentError("❌ OPENAI_API_KEY is missing.")
        return OPENAI_API_KEY

    elif provider_lower == "ollama":
        # Ollama runs locally, so no API key is needed
        return "ollama-local"

    return ""


# --- Default Provider & Models ---
DEFAULT_PROVIDER: str = os.environ.get("DEFAULT_LLM_PROVIDER", "openrouter")

DEFAULT_MODELS = {
    "groq": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
    "openrouter": os.environ.get("OPENROUTER_MODEL", "qwen/qwen-2.5-72b-instruct"),
    "openai": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    "ollama": os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),  # Default local Ollama model
}

MAX_LLM_RETRIES: int = 3
DEFAULT_LANGUAGE: str = "zhs"