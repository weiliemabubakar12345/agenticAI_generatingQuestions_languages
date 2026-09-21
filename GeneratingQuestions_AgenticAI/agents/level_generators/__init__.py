# agents/level_generators/__init__.py
import logging
from typing import Union

from agents.level_generators.level1_generator import Level1Generator
from agents.level_generators.level2_generator import Level2Generator
from agents.level_generators.level3_generator import Level3Generator
from agents.level_generators.level4_generator import Level4Generator

logger = logging.getLogger(__name__)

GeneratorType = Union[Level1Generator, Level2Generator, Level3Generator, Level4Generator]


def get_level_generator(level: int) -> GeneratorType:
    """Factory router function to get the specialist generator for a given level.

    Args:
        level: Target proficiency level integer (1, 2, 3, or 4).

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
    return generator_cls()


__all__ = [
    "get_level_generator",
    "Level1Generator",
    "Level2Generator",
    "Level3Generator",
    "Level4Generator",
]