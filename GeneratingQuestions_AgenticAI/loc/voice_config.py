import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

# Map language codes to dual-gender Edge-TTS neural voice models
VOICE_MAP: Dict[str, Dict[str, Dict[str, Any]]] = {
    "en": {
        "female": {"voice": "en-US-AvaNeural", "rate": "+0%", "pitch": "+0Hz"},
        "male": {"voice": "en-US-AndrewNeural", "rate": "+0%", "pitch": "+0Hz"},
    },
    "ja": {
        "female": {"voice": "ja-JP-NanamiNeural", "rate": "+0%", "pitch": "+0Hz"},
        "male": {"voice": "ja-JP-KeitaNeural", "rate": "+0%", "pitch": "+0Hz"},
    },
    "zhs": {  # Simplified Mandarin (Mainland)
        "female": {"voice": "zh-CN-XiaoxiaoNeural", "rate": "+0%", "pitch": "+0Hz"},
        "male": {"voice": "zh-CN-YunjianNeural", "rate": "+0%", "pitch": "+0Hz"},
    },
    "zht": {  # Traditional Mandarin (Taiwan)
        "female": {"voice": "zh-TW-HsiaoChenNeural", "rate": "+0%", "pitch": "+0Hz"},
        "male": {"voice": "zh-TW-YunJheNeural", "rate": "+0%", "pitch": "+0Hz"},
    },
    "ko": {
        "female": {"voice": "ko-KR-SunHiNeural", "rate": "+0%", "pitch": "+0Hz"},
        "male": {"voice": "ko-KR-InJoonNeural", "rate": "+0%", "pitch": "+0Hz"},
    },
    "es": {
        "female": {"voice": "es-ES-ElviraNeural", "rate": "+0%", "pitch": "+0Hz"},
        "male": {"voice": "es-ES-AlvaroNeural", "rate": "+0%", "pitch": "+0Hz"},
    },
    "fr": {
        "female": {"voice": "fr-FR-DeniseNeural", "rate": "+0%", "pitch": "+0Hz"},
        "male": {"voice": "fr-FR-HenriNeural", "rate": "+0%", "pitch": "+0Hz"},
    },
    "de": {
        "female": {"voice": "de-DE-KatjaNeural", "rate": "+0%", "pitch": "+0Hz"},
        "male": {"voice": "de-DE-ConradNeural", "rate": "+0%", "pitch": "+0Hz"},
    },
}

CHINESE_VOICE_POOL: List[Dict[str, Any]] = [
    {"lang": "zhs", "gender": "female", "voice": "zh-CN-XiaoxiaoNeural"},
    {"lang": "zhs", "gender": "male", "voice": "zh-CN-YunjianNeural"},
    {"lang": "zht", "gender": "female", "voice": "zh-TW-HsiaoChenNeural"},
    {"lang": "zht", "gender": "male", "voice": "zh-TW-YunJheNeural"},
]

def get_voice_config(lang: str, gender: str = "female") -> Dict[str, Any]:
    """
    Retrieve the voice configuration for a given language and gender.
    Args:
        lang: Language code ('ja', 'zhs', 'zht', 'en', etc.)
        gender: Speaker gender ('female' or 'male', defaults to 'female')

    Returns:
        Dict containing 'voice', 'rate', and 'pitch'
    """
    
    lang_code = lang.lower()
    gender_key = gender.lower() if gender in ["female", "male"] else "female"
    
    if lang_code not in VOICE_MAP:
        logger.warning(f"Language '{lang}' is not supported.")
        lang_voices = VOICE_MAP.get("en")  # Default to English if not found
    else:
        lang_voices = VOICE_MAP[lang_code]  # Default to English if not found

    if gender_key not in lang_voices:
        logger.warning(f"Gender '{gender}' is not supported for language '{lang}'.")
        return lang_voices.get("female")  # Default to female

    return lang_voices[gender_key]

def get_random_chinese_voice(exclude_voice: Optional[str] = None, random_order: bool = True) -> Dict[str, Any]:
    """
    Randomly select a Chinese voice configuration (Simplified or Traditional) from the pool.
    
    Args:
        exclude_voice: Optional voice name to exclude from selection.
        random_order: If True, shuffle the pool before selection.  """
    
    import random
    available_voices = [v for v in CHINESE_VOICE_POOL if v["voice"] != exclude_voice]
    
    if not available_voices:
        logger.warning("No available Chinese voices after excluding the specified voice.")
        available_voices = CHINESE_VOICE_POOL  # Fallback to the full pool if exclusion leaves none
    
    if random_order:
        random.shuffle(available_voices)
    
    selected = available_voices[0] if available_voices else None

    return {
        "voice": selected["voice"],
        "gender": selected.get("gender", "female"),
        "lang": selected.get("lang", "zhs"),
        "rate": "+0%",
        "pitch": "+0Hz"
    }