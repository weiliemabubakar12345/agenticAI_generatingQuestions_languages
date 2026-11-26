# damida - 2026-11-11 - new: shared handling of the audio marker and of spoken sub-questions (listening items)
"""
Two fixes for listening items, used by level1-4 generators.

1. The audio marker. en/ja/ko templates write "BROWSER_TTS:", zhs/zht templates write "BROWSER TTS:" (with a
   space). The generators only removed "BROWSER_TTS:", so every Chinese listening item kept "BROWSER TTS:" in its
   text, and that text is what goes to TTS. strip_tts_marker removes both spellings.

2. The question of a listening item. zhs/zht templates make the sub-question SPOKEN: questionDetails[].description is
   null and the question goes to questionDetails[].picUrl as "BROWSER TTS: <question>" (or null). The generators did
   not read picUrl and fell back to the audio script, so the bank item showed the whole transcript, answer included,
   as its question. listening_question never falls back to the transcript.
"""

import re

_MARKER = re.compile(r"^\s*BROWSER[ _]TTS\s*:\s*", re.IGNORECASE)


def strip_tts_marker(value) -> str:
    """Audio script without the BROWSER_TTS: / BROWSER TTS: marker and without a trailing .mp3."""
    text = _MARKER.sub("", str(value or "")).strip()
    if text.lower().endswith(".mp3"):
        text = text[:-4].strip()
    return text


def spoken_question(qd) -> str:
    """The sub-question a template asks to be read aloud (questionDetails[].picUrl = "BROWSER TTS: ..."), or ""."""
    pic = qd.get("picUrl") if isinstance(qd, dict) else None
    if pic and _MARKER.match(str(pic)):
        return strip_tts_marker(pic)
    return ""


def listening_question(qd, item: dict) -> str:
    """Question of a listening bank item: written sub-question, else spoken sub-question, else the item's own
    question / instruction (e.g. "请选出正确答案"), else empty. Never the audio script."""
    q_desc = qd.get("description") if isinstance(qd, dict) and qd.get("description") else ""
    return q_desc or spoken_question(qd) or item.get("question") or item.get("description") or ""
