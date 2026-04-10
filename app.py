import streamlit as st
import yt_dlp
import cv2
import numpy as np
import os
import tempfile
import zipfile
from pathlib import Path
from PIL import Image
import io
import static_ffmpeg
import shutil
from faster_whisper import WhisperModel

# ── FFmpeg setup ───────────────────────────────────────────────────────────────
# static_ffmpeg ships proper ffmpeg + ffprobe binaries; add_paths() puts them on PATH.
static_ffmpeg.add_paths()
_FFMPEG_DIR = str(Path(shutil.which("ffmpeg")).parent)


# ──────────────────────────────────────────
# Page config
# ──────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Extractor",
    page_icon="🎬",
    layout="centered",
)

st.title("🎬 YouTube Extractor")
st.markdown("Extract **audio** and **slides** from any YouTube video.")

# ──────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────

def sanitize_filename(name: str) -> str:
    """Remove characters that are unsafe in filenames."""
    keep = set(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.()")
    return "".join(c if c in keep else "_" for c in name)


def get_video_info(url: str) -> dict:
    """Fetch video title and duration without downloading."""
    ydl_opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return {"title": info.get("title", "video"), "duration": info.get("duration", 0)}


def download_audio(url: str, output_dir: str, fmt: str = "mp3") -> str:
    """Download and extract audio to output_dir. Returns path to the audio file."""
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(output_dir, "audio.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": fmt,
                "preferredquality": "192",
            }
        ],
        "ffmpeg_location": _FFMPEG_DIR,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    # Find the output file
    for f in os.listdir(output_dir):
        if f.startswith("audio") and f.endswith(f".{fmt}"):
            return os.path.join(output_dir, f)
    raise FileNotFoundError(f"Audio file (.{fmt}) not found after download.")


def download_video(url: str, output_dir: str) -> str:
    """Download the video (best quality ≤ 1080p, merged into mp4). Returns path."""
    out_path = os.path.join(output_dir, "video.mp4")
    ydl_opts = {
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": out_path,
        "merge_output_format": "mp4",
        "ffmpeg_location": _FFMPEG_DIR,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return out_path


def extract_slides(
    video_path: str,
    output_dir: str,
    threshold: int = 30,
    min_gap_seconds: float = 2.0,
    sample_fps: float = 1.0,
) -> list[str]:
    """
    Detect slide changes in a video and save one frame per slide.

    Args:
        video_path: path to the downloaded video file
        output_dir: directory to write slide images
        threshold: mean-pixel-difference threshold to call a scene change
        min_gap_seconds: minimum time between two consecutive slides
        sample_fps: how many frames per second to analyse (lower = faster)

    Returns:
        list of saved image file paths (sorted by time)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(video_fps / sample_fps))
    min_gap_frames = int(min_gap_seconds * video_fps)

    saved_paths: list[str] = []
    prev_gray: np.ndarray | None = None
    last_saved_frame = -min_gap_frames  # allow saving at frame 0
    frame_idx = 0

    progress = st.progress(0, text="Analysing video frames…")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                diff = np.mean(np.abs(gray.astype(int) - prev_gray.astype(int)))
                if diff >= threshold and (frame_idx - last_saved_frame) >= min_gap_frames:
                    slide_num = len(saved_paths) + 1
                    out_path = os.path.join(output_dir, f"slide_{slide_num:04d}.jpg")
                    cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    saved_paths.append(out_path)
                    last_saved_frame = frame_idx
            else:
                # Always save the very first frame
                out_path = os.path.join(output_dir, "slide_0001.jpg")
                cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved_paths.append(out_path)
                last_saved_frame = frame_idx

            prev_gray = gray

        frame_idx += 1
        if total_frames > 0 and frame_idx % (frame_step * 10) == 0:
            progress.progress(min(frame_idx / total_frames, 1.0), text="Analysing video frames…")

    cap.release()
    progress.empty()
    return sorted(saved_paths)


def create_zip(file_paths: list[str], zip_name: str = "slides.zip") -> bytes:
    """Pack a list of files into an in-memory ZIP and return the bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in file_paths:
            zf.write(fp, arcname=os.path.basename(fp))
    buf.seek(0)
    return buf.read()


@st.cache_resource(show_spinner=False)
def _load_whisper(model_size: str) -> WhisperModel:
    """Load (and cache) a WhisperModel so it is not reloaded on every run."""
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe_audio(audio_path: str, model_size: str = "base", language: str | None = None) -> tuple[str, str]:
    """
    Transcribe an audio file with faster-whisper.

    Returns:
        plain_text  – full transcript as a plain string
        srt_text    – transcript in SRT subtitle format
    """
    model = _load_whisper(model_size)
    segments, info = model.transcribe(
        audio_path,
        language=language if language != "auto" else None,
        beam_size=5,
        vad_filter=True,
    )
    segments = list(segments)  # materialise the generator

    plain_lines: list[str] = []
    srt_lines: list[str] = []

    for i, seg in enumerate(segments, start=1):
        plain_lines.append(seg.text.strip())

        # SRT block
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


# ──────────────────────────────────────────
# URL input & video info
# ──────────────────────────────────────────
url = st.text_input("🔗 YouTube URL", placeholder="https://www.youtube.com/watch?v=...")

video_title = ""
if url:
    with st.spinner("Fetching video info…"):
        try:
            info = get_video_info(url)
            video_title = info["title"]
            duration_min = info["duration"] // 60
            duration_sec = info["duration"] % 60
            st.success(
                f"**{video_title}** — {duration_min}m {duration_sec}s"
            )
        except Exception as e:
            st.error(f"Could not fetch video info: {e}")

st.divider()

# ──────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────
tab_audio, tab_video, tab_slides, tab_transcript = st.tabs(["🎵 Audio Extraction", "🎬 Video Download", "🖼️ Slide Extraction", "📝 Transcription"])

# ── Audio tab ──────────────────────────────
with tab_audio:
    st.subheader("Extract Audio")
    audio_fmt = st.selectbox("Output format", ["mp3", "wav", "aac", "m4a"], index=0)

    if st.button("⬇️ Download Audio", disabled=not url, key="btn_audio"):
        with tempfile.TemporaryDirectory() as tmp:
            with st.spinner(f"Downloading & extracting audio as {audio_fmt.upper()}…"):
                try:
                    audio_path = download_audio(url, tmp, fmt=audio_fmt)
                    with open(audio_path, "rb") as fh:
                        audio_bytes = fh.read()

                    safe_title = sanitize_filename(video_title) or "audio"
                    filename = f"{safe_title}.{audio_fmt}"

                    st.success("Audio extracted successfully!")
                    st.audio(audio_bytes, format=f"audio/{audio_fmt}")
                    st.download_button(
                        label=f"💾 Save {filename}",
                        data=audio_bytes,
                        file_name=filename,
                        mime=f"audio/{audio_fmt}",
                    )
                except Exception as e:
                    st.error(f"Audio extraction failed: {e}")

# ── Video Download tab ─────────────────────
with tab_video:
    st.subheader("Download Video")

    res_options = {
        "Best (up to 1080p)": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "720p": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
        "480p": "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best",
        "360p": "bestvideo[height<=360][ext=mp4]+bestaudio[ext=m4a]/best[height<=360][ext=mp4]/best",
    }
    resolution = st.selectbox("Resolution", list(res_options.keys()), index=0)

    if st.button("⬇️ Download Video", disabled=not url, key="btn_video"):
        with tempfile.TemporaryDirectory() as tmp:
            with st.spinner("Downloading video… this may take a while."):
                try:
                    out_path = os.path.join(tmp, "video.mp4")
                    ydl_opts = {
                        "format": res_options[resolution],
                        "outtmpl": out_path,
                        "merge_output_format": "mp4",
                        "ffmpeg_location": _FFMPEG_DIR,
                        "quiet": True,
                        "no_warnings": True,
                    }
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([url])

                    with open(out_path, "rb") as fh:
                        video_bytes = fh.read()

                    safe_title = sanitize_filename(video_title) or "video"
                    filename = f"{safe_title}.mp4"

                    st.success(f"Downloaded {len(video_bytes) / 1_048_576:.1f} MB")
                    st.video(video_bytes)
                    st.download_button(
                        label=f"💾 Save {filename}",
                        data=video_bytes,
                        file_name=filename,
                        mime="video/mp4",
                    )
                except Exception as e:
                    st.error(f"Video download failed: {e}")

# ── Slides tab ─────────────────────────────
with tab_slides:
    st.subheader("Extract Slides")

    col1, col2 = st.columns(2)
    with col1:
        threshold = st.slider(
            "Scene-change sensitivity",
            min_value=5,
            max_value=80,
            value=25,
            help="Lower = detect subtler changes (more slides). Higher = only major changes (fewer slides).",
        )
    with col2:
        min_gap = st.slider(
            "Min gap between slides (seconds)",
            min_value=1,
            max_value=30,
            value=3,
            help="Prevents duplicate slides for the same content.",
        )

    if st.button("🔍 Extract Slides", disabled=not url, key="btn_slides"):
        with tempfile.TemporaryDirectory() as tmp:
            slides_dir = os.path.join(tmp, "slides")
            os.makedirs(slides_dir)

            with st.spinner("Downloading video…"):
                try:
                    video_path = download_video(url, tmp)
                except Exception as e:
                    st.error(f"Video download failed: {e}")
                    st.stop()

            try:
                slide_paths = extract_slides(
                    video_path,
                    slides_dir,
                    threshold=threshold,
                    min_gap_seconds=float(min_gap),
                )
            except Exception as e:
                st.error(f"Slide extraction failed: {e}")
                st.stop()

            if not slide_paths:
                st.warning("No slide changes detected. Try lowering the sensitivity.")
            else:
                st.success(f"Found **{len(slide_paths)}** slides!")

                # Gallery preview
                cols_per_row = 3
                rows = [
                    slide_paths[i : i + cols_per_row]
                    for i in range(0, len(slide_paths), cols_per_row)
                ]
                for row in rows:
                    cols = st.columns(len(row))
                    for col, path in zip(cols, row):
                        with col:
                            img = Image.open(path)
                            st.image(img, caption=os.path.basename(path), use_container_width=True)

                # ZIP download
                zip_bytes = create_zip(slide_paths)
                safe_title = sanitize_filename(video_title) or "slides"
                st.download_button(
                    label="📦 Download All Slides (ZIP)",
                    data=zip_bytes,
                    file_name=f"{safe_title}_slides.zip",
                    mime="application/zip",
                )

# ── Transcription tab ──────────────────────────────────────────────────────────
with tab_transcript:
    st.subheader("Transcribe Video")
    st.caption(
        "Uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — runs **locally**, no API key required. "
        "First use downloads the selected model (~75 MB for *tiny*, ~290 MB for *base*)."
    )

    col_m, col_l = st.columns(2)
    with col_m:
        model_size = st.selectbox(
            "Whisper model",
            ["tiny", "base", "small", "medium"],
            index=1,
            help="Larger models are more accurate but slower. 'base' is a good default.",
        )
    with col_l:
        language = st.selectbox(
            "Language",
            ["auto", "en", "fr", "de", "es", "it", "pt", "nl", "ar", "zh", "ja", "ko", "ru"],
            index=0,
            help="Select the spoken language, or 'auto' to let Whisper detect it.",
        )

    output_fmt = st.radio("Output format", ["Plain text", "SRT subtitles", "Both"], horizontal=True)

    if st.button("🎙️ Transcribe", disabled=not url, key="btn_transcribe"):
        with tempfile.TemporaryDirectory() as tmp:
            with st.spinner("Downloading audio for transcription…"):
                try:
                    audio_path = download_audio(url, tmp, fmt="mp3")
                except Exception as e:
                    st.error(f"Audio download failed: {e}")
                    st.stop()

            with st.spinner(f"Transcribing with Whisper ({model_size})… this may take a while for long videos."):
                try:
                    plain_text, srt_text = transcribe_audio(
                        audio_path,
                        model_size=model_size,
                        language=language,
                    )
                except Exception as e:
                    st.error(f"Transcription failed: {e}")
                    st.stop()

            st.success("Transcription complete!")
            safe_title = sanitize_filename(video_title) or "transcript"

            if output_fmt in ("Plain text", "Both"):
                st.subheader("📄 Plain Text")
                st.text_area("Transcript", plain_text, height=300, label_visibility="collapsed")
                st.download_button(
                    label="💾 Download .txt",
                    data=plain_text.encode("utf-8"),
                    file_name=f"{safe_title}.txt",
                    mime="text/plain",
                )

            if output_fmt in ("SRT subtitles", "Both"):
                st.subheader("🎬 SRT Subtitles")
                st.text_area("SRT", srt_text, height=300, label_visibility="collapsed")
                st.download_button(
                    label="💾 Download .srt",
                    data=srt_text.encode("utf-8"),
                    file_name=f"{safe_title}.srt",
                    mime="text/plain",
                )
