# core/tts_engine.py
import logging
from pathlib import Path
from typing import Union, Optional
import edge_tts

from loc.voice_config import get_voice_config, get_random_chinese_voice
from utils.audio_helper import verify_audio_file

logger = logging.getLogger(__name__)

class TTSEngine:
    async def generate_audio(
        self,
        text: str,
        output_path: Union[str, Path],
        lang: str,
        gender: Optional[str] = "female",
        voice_override: Optional[str] = None,
        previous_voice: Optional[str] = None,
    ) -> Optional[str]:
        """Synthesizes audio from input text and saves to MP3."""

        if not text or not text.strip():
            logger.warning("⚠️ TTS generation skipped: Input text is empty or whitespace.")
            return None

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        lang_code = lang.lower()

        if voice_override:
            voice_config = {"voice": voice_override, "gender": gender, "lang": lang_code}
            voice = voice_config.get("voice")
            rate, pitch = voice_config.get("rate", "0%"), voice_config.get("pitch", "0%")
            logger.info(f"Selected override voice: {voice} | Rate={rate} | Pitch={pitch}")
        elif lang_code in ["zhs", "zht"]:
            voice_config = get_random_chinese_voice(exclude_voice=previous_voice, random_order=True)
            voice = voice_config.get("voice")
            rate, pitch = voice_config.get("rate", "0%"), voice_config.get("pitch", "0%")
            logger.info(f"Selected random Chinese voice: {voice} | Rate={rate} | Pitch={pitch}")
        else:
            voice_config = get_voice_config(lang=lang_code, gender=gender)
            voice = voice_config.get("voice")
            rate, pitch = voice_config.get("rate", "0%"), voice_config.get("pitch", "0%")
            logger.info(f"Selected voice: {voice} | Rate={rate} | Pitch={pitch}")

        # 2. Synthesize Audio via Edge-TTS
        try:
            logger.info(f"🔊 Synthesizing audio via Edge-TTS [{voice}] -> '{path.name}'")
            communicate = edge_tts.Communicate(
                text=text,
                voice=voice,
                rate=rate,
                pitch=pitch
            )
            await communicate.save(str(path))

            # 3. Post-synthesis Verification
            if verify_audio_file(path):
                logger.info(f"✅ Audio generated successfully: {path}")
                # Return the path to the generated file for downstream use
                return str(path)
            else:
                logger.error(f"❌ Audio file failed size or integrity check: {path}")
                return None

        except Exception as e:
            logger.error(f"❌ Failed to generate TTS audio for '{path.name}': {e}", exc_info=True)
            return None

    async def generate_multi_voice_audio(
        self,
        segments: list,
        output_path: Union[str, Path],
        lang: str,
        gap_ms: int = 150,
    ) -> Optional[str]:
        """
        Generate a single audio file composed of multiple segments, each potentially using a different voice.

        Args:
            segments: List[dict] with keys: 'text' (str) and optional 'voice' (voice name string).
            output_path: Destination path for the combined MP3 file.
            lang: Language code (used to pick default voices when not specified per segment).
            gap_ms: Milliseconds of silence to insert between segments.

        Returns:
            The output file path as str on success, or None on failure.

        Implementation notes:
        - This method synthesizes each segment separately using edge-tts and then concatenates
          them using pydub (ffmpeg required on PATH). This is the most reliable cross-voice
          approach because some TTS backends do not support switching voices mid-request.
        """
        # Lazy import pydub to avoid adding hard runtime dependency unless used
        try:
            from pydub import AudioSegment
        except Exception:
            logger.error("pydub is required for multi-voice concatenation. Install with: pip install pydub and ensure ffmpeg is available on PATH.")
            return None

        import tempfile
        import shutil

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        tempdir = Path(tempfile.mkdtemp(prefix="tts_parts_"))
        part_paths = []

        try:
            # Synthesize each segment to a temporary file
            for idx, seg in enumerate(segments):
                seg_text = seg.get("text", "")
                if not seg_text or not seg_text.strip():
                    logger.warning(f"Skipping empty segment at index {idx}")
                    continue

                voice = seg.get("voice")
                gender = seg.get("gender", "female")

                # Choose voice if not provided
                if not voice:
                    lang_code = lang.lower()
                    if lang_code in ["zhs", "zht"]:
                        vc = get_random_chinese_voice(exclude_voice=None, random_order=True)
                        voice = vc.get("voice")
                        rate = vc.get("rate", "0%")
                        pitch = vc.get("pitch", "0%")
                    else:
                        vc = get_voice_config(lang=lang_code, gender=gender)
                        voice = vc.get("voice")
                        rate = vc.get("rate", "0%")
                        pitch = vc.get("pitch", "0%")
                else:
                    # Use defaults for rate/pitch when voice is explicitly provided
                    rate, pitch = "0%", "0%"

                part_file = tempdir / f"part_{idx}.mp3"
                logger.info(f"Synthesizing segment {idx} with voice={voice} -> {part_file.name}")
                try:
                    communicate = edge_tts.Communicate(
                        text=seg_text,
                        voice=voice,
                        rate=rate,
                        pitch=pitch,
                    )
                    await communicate.save(str(part_file))
                except Exception as e:
                    logger.error(f"Failed to synthesize segment {idx}: {e}")
                    continue

                if not part_file.exists():
                    logger.error(f"Expected part file missing after synthesis: {part_file}")
                    continue

                part_paths.append(part_file)

            if not part_paths:
                logger.error("No audio segments were successfully synthesized.")
                return None

            # Concatenate using pydub
            logger.info(f"Concatenating {len(part_paths)} segments into {out_path}")
            combined = AudioSegment.empty()
            for i, p in enumerate(part_paths):
                seg_audio = AudioSegment.from_file(p)
                combined += seg_audio
                if gap_ms and i < len(part_paths) - 1:
                    combined += AudioSegment.silent(duration=gap_ms)

            # Export final combined file
            combined.export(str(out_path), format="mp3", bitrate="192k")

            if verify_audio_file(out_path):
                logger.info(f"✅ Multi-voice audio generated: {out_path}")
                return str(out_path)
            else:
                logger.error(f"❌ Combined audio failed verification: {out_path}")
                return None

        finally:
            # Clean up temporary files
            try:
                shutil.rmtree(tempdir)
            except Exception:
                logger.debug(f"Could not delete temporary directory: {tempdir}")
