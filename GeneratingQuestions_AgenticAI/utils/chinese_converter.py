import logging
from typing import Any, Dict, List, Optional, Union

try:
    import opencc #python -m pip install opencc
except ImportError:
    opencc = None

logger = logging.getLogger(__name__)
converter_zhs_to_zht = None
converter_zht_to_zhs = None

if opencc:
    try:
        converter_zhs_to_zht = opencc.OpenCC('s2t.json')  # Simplified to Traditional
        converter_zht_to_zhs = opencc.OpenCC('t2s.json')  # Traditional to Simplified
    except Exception as e:
        logger.error(f"Failed to initialize OpenCC converters: {e}")
        converter_zhs_to_zht = None
        converter_zht_to_zhs = None
else:
    logger.warning("Optional dependency opencc is not installed. Chinese conversion will be disabled.")

def convert_chinese(text: str, target: str = "zhs") -> str:
    """
    Convert Chinese text between Simplified and Traditional.

    Args:
        text: The input Chinese text to convert.
        target: Target script, either 'zhs' for Simplified or 'zht' for Traditional.
    """
    
    if not text:
        logger.warning("Input text is empty. Returning empty string.")
        return ""

    if target == "zhs":
        if converter_zht_to_zhs:
            return converter_zht_to_zhs.convert(text)
        else:
            logger.error("Simplified Chinese converter is not initialized.")
            return text
    elif target == "zht":
        if converter_zhs_to_zht:
            return converter_zhs_to_zht.convert(text)
        else:
            logger.error("Traditional Chinese converter is not initialized.")
            return text
    else:
        logger.warning(f"Invalid target '{target}'. Returning original text.")
        return text
    
def convert_item_dict(item: Dict[str, Any], target: str = "zhs") -> Dict[str, Any]:
    """
    Convert all Chinese text fields in a dictionary item to the specified script.

    Args:
        item: Dictionary containing text fields to convert.
        target: Target script, either 'zhs' for Simplified or 'zht' for Traditional.
    """
    
    if not isinstance(item, dict):
        logger.warning("Input item is not a dictionary. Returning original item.")
        return item

    def convert_value(value: Any) -> Any:
        if isinstance(value, str):
            return convert_chinese(value, target)
        if isinstance(value, dict):
            return {k: convert_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [convert_value(v) for v in value]
        return value

    return {key: convert_value(value) for key, value in item.items()}


