# agents/level_generators/__init__.py
# damida - 2026-11-05 - edit: factory passes the LLM client and the format mode to the generator
# damida - 2026-11-05 - edit: --retry-feedback passed through (optional, default off)
import logging
from typing import Union

from agents.level_generators.level1_generator import Level1Generator
from agents.level_generators.level2_generator import Level2Generator
from agents.level_generators.level3_generator import Level3Generator
from agents.level_generators.level4_generator import Level4Generator

logger = logging.getLogger(__name__)

GeneratorType = Union[Level1Generator, Level2Generator, Level3Generator, Level4Generator]


def get_level_generator(level: int, llm_client=None, format_mode: str = "schema",
                        retry_feedback: bool = False) -> GeneratorType:
    """Factory router function to get the specialist generator for a given level.

    Args:
        level: Target proficiency level integer (1, 2, 3, or 4).
        llm_client: LLMClient to generate with (default: a new client from .env).
        format_mode: "schema" | "prompt" | "legacy" (see template_request.py).
        retry_feedback: on a retry, tell the model which template rules its last reply broke.

    Returns:
        An instance of the level-specific generator specialist.
    """
    generators = {
        1: Level1Generator,
        2: Level2Generator,
        3: Level3Generator,
        4: Level4Generator,
    }

    if level not in generators:
        logger.error(f"❌ Invalid level requested: {level}. Valid levels are 1, 2, 3, 4.")
        raise ValueError(f"Unsupported level: {level}. Level must be 1, 2, 3, or 4.")

    generator_cls = generators[level]
    logger.info(f"🎯 Selected Level {level} Specialist: {generator_cls.__name__}")
    return generator_cls(llm_client=llm_client, format_mode=format_mode, retry_feedback=retry_feedback)


__all__ = [
    "get_level_generator",
    "Level1Generator",
    "Level2Generator",
    "Level3Generator",
    "Level4Generator",
]