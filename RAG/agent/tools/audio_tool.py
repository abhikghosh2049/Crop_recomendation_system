# agent/tools/audio_tool.py
"""
Audio transcription using Whisper (faster-whisper preferred, whisper fallback).
Auto-detects language - supports Hindi, Bengali, English and many others.
"""
import os
import tempfile


def transcribe_audio(audio_bytes: bytes, file_format: str = "wav") -> dict:
    """
    Transcribe audio bytes to text.
    Returns: {text, language, confidence}
    """
    with tempfile.NamedTemporaryFile(suffix=f".{file_format}", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        try:
            from faster_whisper import WhisperModel
            model = WhisperModel("base", device="cpu", compute_type="int8")
            segments, info = model.transcribe(tmp_path, beam_size=5)
            text = " ".join(s.text.strip() for s in segments)
            return {"text": text.strip(), "language": info.language,
                    "confidence": round(info.language_probability, 3)}
        except ImportError:
            pass
        try:
            import whisper
            model = whisper.load_model("base")
            result = model.transcribe(tmp_path)
            return {"text": result["text"].strip(),
                    "language": result.get("language", "unknown"), "confidence": 1.0}
        except ImportError:
            pass
        return {
            "text": "[Audio transcription unavailable. Install with: pip install faster-whisper]",
            "language": "unknown", "confidence": 0.0,
        }
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
