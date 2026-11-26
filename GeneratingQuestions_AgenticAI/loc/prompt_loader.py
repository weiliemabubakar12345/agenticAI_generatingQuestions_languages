# loc/prompt_loader.py
# damida - 2026-11-24 - edit: GENQ_PROMPTS_OVERRIDE (revised copies of some templates in another folder; loc/prompts unchanged)
# damida - 2026-11-05 - edit: path lookup moved to resolve_prompt_path (also used by template_contract)
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Root directory containing prompt template files
PROMPTS_DIR = Path(__file__).parent / "prompts"


def resolve_prompt_path(lang: str, filename: str) -> Path:
    """Template file used for a language, with the Chinese aliases and the English fallback."""
    lang_code = lang.lower()
    # GENQ_PROMPTS_OVERRIDE: a folder with revised copies of SOME templates (same layout as loc/prompts); a file found there wins.
    # The templates in loc/prompts stay untouched; every run that uses an override records it in its log line.
    override = os.environ.get("GENQ_PROMPTS_OVERRIDE")
    if override:
        o = Path(override)
        o = o if o.is_absolute() else Path(__file__).parent.parent / o
        if (o / lang_code / filename).exists():
            return o / lang_code / filename
    prompt_path = PROMPTS_DIR / lang_code / filename

    # Try Chinese aliases if zhs/zht/zh
    if not prompt_path.exists() and lang_code in ["zhs", "zht", "zh"]:
        for alias in ["zh", "zhs", "zht"]:
            alt_path = PROMPTS_DIR / alias / filename
            if alt_path.exists():
                prompt_path = alt_path
                break

    # Fallback to English base prompt if language-specific prompt doesn't exist
    if not prompt_path.exists():
        logger.warning(f"⚠️ Prompt file missing at '{prompt_path}'. Falling back to default English prompt.")
        prompt_path = PROMPTS_DIR / "en" / filename
    return prompt_path


def load_prompt_template(
    lang: str,
    level: int,
    filename: Optional[str] = None,
) -> str:
    """
    Load the appropriate prompt template based on language, level, topic, and section.
    
    Args:
        lang: Language code (e.g., 'en', 'zhs', 'zht').
        level: Target level (1-4).
        topic: Target topic or theme.
        section: Target skill section mode ('listening', 'reading', 'auto')."""
        
    prompt_path = resolve_prompt_path(lang, filename or f"level{level}.txt")

    if not prompt_path.exists():
        raise FileNotFoundError(f"❌ Prompt template file not found at '{prompt_path}'")

    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            template_content = f.read()
            logger.info(f"📄 Loaded prompt template: '{prompt_path.relative_to(PROMPTS_DIR.parent) if prompt_path.is_relative_to(PROMPTS_DIR.parent) else prompt_path}'")
            return template_content
    except FileNotFoundError:
        logger.error(f"Prompt template not found: {prompt_path}")
        return ""
    
def render_prompt(
    lang: str,
    level: int,
    variables: Dict[str, Any],
    filename: Optional[str] = None
) -> str:
    """
    Loads a prompt template and safely substitutes template variables.

    The prompt templates contain large JSON examples with literal braces ("{" and "}").
    To avoid Python str.format() interpreting those JSON braces as placeholders, this
    function escapes all braces except the explicit variable placeholders present in
    the `variables` dict (e.g. {topic}, {count}, {avoid_list}).

    Args:
        lang: Target language code.
        level: Proficiency level number.
        variables: Dictionary of variables to format into the template (e.g. topic, count).
        filename: Optional prompt filename override.

    Returns:
        str: Fully formatted prompt string ready for LLM execution.
    """
    import re

    template = load_prompt_template(lang=lang, level=level, filename=filename)

    # If no variables provided, return template unchanged
    if not variables:
        return template

    # Protect explicit placeholders by temporarily replacing them with tokens
    protected = template
    token_map = {}
    for name in variables.keys():
        placeholder = "{" + name + "}"
        token = f"__VAR_{name}__"
        if placeholder in protected:
            protected = protected.replace(placeholder, token)
            token_map[token] = placeholder

    # Escape all remaining braces so JSON examples don't act as format placeholders
    protected = protected.replace("{", "{{").replace("}", "}}")

    # Restore tokens back to format placeholders
    for token, placeholder in token_map.items():
        protected = protected.replace(token, placeholder)

    try:
        formatted_prompt = protected.format(**variables)
        return formatted_prompt
    except KeyError as missing_key:
        logger.error(f"❌ Missing variable in prompt template format: {missing_key}")
        raise
    except Exception as e:
        logger.error(f"❌ Failed to render prompt template: {e}")
        raise
