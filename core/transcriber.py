"""Audio transcription via faster-whisper (local, CPU, no API key required)."""
import streamlit as st
from faster_whisper import WhisperModel


@st.cache_resource(show_spinner=False)
def _load_whisper(model_size: str) -> WhisperModel:
    """Load (and cache) a WhisperModel so it is not reloaded on every Streamlit run."""
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe_audio(
    audio_path: str,
    model_size: str = "base",
    language: str | None = None,
) -> tuple[str, str]:
    """
    Transcribe an audio file with faster-whisper.

    Returns:
        plain_text – full transcript as a plain string
        srt_text   – transcript in SRT subtitle format
    """
    model = _load_whisper(model_size)
    segments, _ = model.transcribe(
        audio_path,
        language=language if language != "auto" else None,
        beam_size=5,
        vad_filter=True,
    )
    segments = list(segments)

    plain_lines: list[str] = []
    srt_lines: list[str] = []

    for i, seg in enumerate(segments, start=1):
        plain_lines.append(seg.text.strip())

        def _fmt(t: float) -> str:
            h = int(t // 3600)
            m = int((t % 3600) // 60)
            s = int(t % 60)
            ms = int((t % 1) * 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

        srt_lines.append(str(i))
        srt_lines.append(f"{_fmt(seg.start)} --> {_fmt(seg.end)}")
        srt_lines.append(seg.text.strip())
        srt_lines.append("")

    return "\n".join(plain_lines), "\n".join(srt_lines)


def get_transcript_segments_with_timestamps(
    audio_path: str, model_size: str = "base"
) -> list[dict]:
    """
    Transcribe audio and return a list of dicts:
      {"start": float, "end": float, "text": str}
    """
    model = _load_whisper(model_size)
    segments, _ = model.transcribe(audio_path, beam_size=5, vad_filter=True)
    return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]


def get_spoken_text_for_slide(
    segments: list[dict], slide_start: float, slide_end: float
) -> str:
    """Collect all transcript text spoken between slide_start and slide_end seconds."""
    texts = [s["text"] for s in segments if s["end"] > slide_start and s["start"] < slide_end]
    return " ".join(texts).strip() or "(no speech detected for this slide)"
