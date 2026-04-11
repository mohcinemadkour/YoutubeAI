import streamlit as st
import yt_dlp
import cv2
import numpy as np
import os
import tempfile
import zipfile
import hashlib
import base64
from pathlib import Path
from PIL import Image
import io
import static_ffmpeg
import shutil
from faster_whisper import WhisperModel
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
try:
    import anthropic as _anthropic_mod
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _ANTHROPIC_AVAILABLE = False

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


# ── Session cache helpers ──────────────────────────────────────────────────────

def _get_cache_dir() -> str:
    """Return (or create) a persistent temp directory for this browser session."""
    if "_cache_dir" not in st.session_state:
        st.session_state["_cache_dir"] = tempfile.mkdtemp(prefix="yt_polish_")
    return st.session_state["_cache_dir"]


def _url_key(url: str) -> str:
    """Short stable identifier derived from the URL, safe for use in directory names."""
    return hashlib.md5(url.encode()).hexdigest()[:10]


def _get_or_download_video(url: str) -> tuple[str, bool]:
    """
    Return (video_path, was_cached).
    Downloads best<=1080p mp4 once per session and caches the file path.
    """
    key = f"vid_{url}"
    cached = st.session_state.get(key)
    if cached and os.path.exists(cached):
        return cached, True
    vid_dir = os.path.join(_get_cache_dir(), _url_key(url))
    os.makedirs(vid_dir, exist_ok=True)
    path = download_video(url, vid_dir)
    st.session_state[key] = path
    return path, False


def _get_or_download_audio(url: str, fmt: str) -> tuple[str, bool]:
    """
    Return (audio_path, was_cached).
    Downloads + converts audio once per (url, fmt) per session.
    """
    key = f"aud_{url}_{fmt}"
    cached = st.session_state.get(key)
    if cached and os.path.exists(cached):
        return cached, True
    aud_dir = os.path.join(_get_cache_dir(), f"{_url_key(url)}_audio")
    os.makedirs(aud_dir, exist_ok=True)
    path = download_audio(url, aud_dir, fmt=fmt)
    st.session_state[key] = path
    return path, False


# ── Claude vision helpers ──────────────────────────────────────────────────────

def _img_to_b64(image_path: str, max_px: int = 1024) -> str:
    """Resize image to max_px on longest side and return base64 JPEG string."""
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((max_px, max_px), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


def claude_classify_slide(client, image_path: str) -> str:
    """
    Ask Claude to classify a slide image.
    Returns one of: 'content_slide' | 'face_shot' | 'logo_screen' | 'transition'
    """
    b64 = _img_to_b64(image_path)
    msg = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=15,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                },
                {
                    "type": "text",
                    "text": (
                        "Classify this image as exactly one of these four categories:\n"
                        "- content_slide : a presentation slide with text, diagrams, code, or charts\n"
                        "- face_shot     : a camera view of a person speaking (webcam / presenter)\n"
                        "- logo_screen   : a logo, title card, intro/outro, or near-blank frame\n"
                        "- transition    : a blurry or mid-transition frame\n\n"
                        "Reply with ONLY the category name, nothing else."
                    ),
                },
            ],
        }],
    )
    result = msg.content[0].text.strip().lower()
    for label in ("content_slide", "face_shot", "logo_screen", "transition"):
        if label in result:
            return label
    return "content_slide"  # default: keep the slide


def claude_speaker_notes(client, image_path: str, spoken_text: str, slide_num: int) -> str:
    """
    Given a slide image and the spoken transcript during that slide,
    ask Claude to produce rich, illustrated speaker notes.
    """
    b64 = _img_to_b64(image_path)
    prompt = (
        f"You are preparing detailed speaker notes for slide {slide_num} of a presentation.\n\n"
        f"What the speaker said during this slide:\n\"\"\"\n{spoken_text}\n\"\"\"\n\n"
        "Looking at the slide image and the spoken words, write comprehensive speaker notes that:\n"
        "1. Summarise the key point(s) of this slide in one sentence\n"
        "2. Expand each bullet/concept visible on the slide with 1-2 sentences of explanation\n"
        "3. Capture any important examples, numbers, or anecdotes the speaker mentioned\n"
        "4. Add a 'Transition:' line suggesting how to move to the next slide\n\n"
        "Use plain text with clear section labels. Be detailed and illustrative."
    )
    msg = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=700,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                },
                {"type": "text", "text": prompt},
            ],
        }],
    )
    return msg.content[0].text.strip()


def get_transcript_segments_with_timestamps(audio_path: str, model_size: str = "base") -> list[dict]:
    """
    Transcribe audio and return a list of dicts:
      {"start": float, "end": float, "text": str}
    """
    model = _load_whisper(model_size)
    segments, _ = model.transcribe(audio_path, beam_size=5, vad_filter=True)
    return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segments]


def get_spoken_text_for_slide(segments: list[dict], slide_start: float, slide_end: float) -> str:
    """Collect all transcript text spoken between slide_start and slide_end seconds."""
    texts = [s["text"] for s in segments if s["end"] > slide_start and s["start"] < slide_end]
    return " ".join(texts).strip() or "(no speech detected for this slide)"


# ── Slide cleaning ─────────────────────────────────────────────────────────────

def _phash(img_bgr: np.ndarray, size: int = 16) -> np.ndarray:
    """Compute a perceptual hash (pHash) for fast near-duplicate detection."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    mean = resized.mean()
    return (resized >= mean).flatten()


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def _has_face(img_bgr: np.ndarray, face_cascade: cv2.CascadeClassifier) -> bool:
    """Return True if a face is detected in the image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    return len(faces) > 0


def _logo_score(img_bgr: np.ndarray) -> float:
    """
    Heuristic logo/watermark score based on corner focus.
    Logos typically live in a small bright/high-contrast corner patch.
    Returns a value in [0, 1]; higher = more likely to be a logo-heavy frame.
    """
    h, w = img_bgr.shape[:2]
    patch_h, patch_w = max(1, h // 8), max(1, w // 8)

    corners = [
        img_bgr[:patch_h, :patch_w],
        img_bgr[:patch_h, w - patch_w:],
        img_bgr[h - patch_h:, :patch_w],
        img_bgr[h - patch_h:, w - patch_w:],
    ]
    full_std = img_bgr.std()
    if full_std == 0:
        return 0.0
    corner_stds = [c.std() for c in corners]
    return float(max(corner_stds) / (full_std + 1e-6))


@st.cache_resource(show_spinner=False)
def _load_face_cascade() -> cv2.CascadeClassifier:
    """Load OpenCV's Haar cascade for frontal faces (bundled with OpenCV)."""
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    return cascade


def clean_slides(
    slide_paths: list[str],
    dup_threshold: int = 8,
    remove_faces: bool = True,
    remove_logos: bool = True,
    logo_threshold: float = 3.5,
) -> tuple[list[str], dict]:
    """
    Filter a list of slide images:
      1. Remove near-duplicates (pHash Hamming distance ≤ dup_threshold)
      2. Optionally remove slides that contain faces (camera / presenter shots)
      3. Optionally remove slides dominated by a watermark / logo

    Returns:
        kept        – sorted list of paths that passed all filters
        report      – dict with counts for each removal reason
    """
    face_cascade = _load_face_cascade() if remove_faces else None

    kept: list[str] = []
    hashes: list[np.ndarray] = []
    report = {"duplicates": 0, "faces": 0, "logos": 0, "kept": 0}

    for path in slide_paths:
        img = cv2.imread(path)
        if img is None:
            continue

        ph = _phash(img)

        # ── 1. Near-duplicate check ──────────────────────────────────────────
        is_dup = any(_hamming(ph, h) <= dup_threshold for h in hashes)
        if is_dup:
            report["duplicates"] += 1
            continue

        # ── 2. Face / camera check ───────────────────────────────────────────
        if remove_faces and face_cascade is not None:
            if _has_face(img, face_cascade):
                report["faces"] += 1
                continue

        # ── 3. Logo / watermark check ────────────────────────────────────────
        if remove_logos:
            if _logo_score(img) >= logo_threshold:
                report["logos"] += 1
                continue

        hashes.append(ph)
        kept.append(path)

    report["kept"] = len(kept)
    return sorted(kept), report


# ── PPTX generation ───────────────────────────────────────────────────────────

def extract_slides_with_timestamps(
    video_path: str,
    output_dir: str,
    threshold: int = 30,
    min_gap_seconds: float = 2.0,
    sample_fps: float = 1.0,
) -> list[dict]:
    """
    Like extract_slides() but returns list of dicts:
      {"path": str, "timestamp": float, "notes": str}
    timestamp is seconds into the video when the slide appeared.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(video_fps / sample_fps))
    min_gap_frames = int(min_gap_seconds * video_fps)

    results: list[dict] = []
    prev_gray = None
    last_saved_frame = -min_gap_frames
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
                    slide_num = len(results) + 1
                    out_path = os.path.join(output_dir, f"slide_{slide_num:04d}.jpg")
                    cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    results.append({"path": out_path, "timestamp": frame_idx / video_fps, "notes": ""})
                    last_saved_frame = frame_idx
            else:
                out_path = os.path.join(output_dir, "slide_0001.jpg")
                cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                results.append({"path": out_path, "timestamp": 0.0, "notes": ""})
                last_saved_frame = frame_idx

            prev_gray = gray

        frame_idx += 1
        if total_frames > 0 and frame_idx % (frame_step * 10) == 0:
            progress.progress(min(frame_idx / total_frames, 1.0), text="Analysing video frames…")

    cap.release()
    progress.empty()
    return sorted(results, key=lambda x: x["path"])


def create_pptx_with_notes(slide_items: list[dict]) -> bytes:
    """
    Build a clean 16:9 PPTX. Each slide gets a full-bleed image and speaker
    notes embedded in the PowerPoint notes pane.
    slide_items: list of {"path": str, "notes": str} in presentation order.
    """
    SLIDE_W = Inches(13.333)
    SLIDE_H = Inches(7.5)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank_layout = prs.slide_layouts[6]

    for i, item in enumerate(slide_items):
        img_pil = Image.open(item["path"]).convert("RGB")
        img_pil = img_pil.resize((1920, 1080), Image.LANCZOS)
        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=95)
        buf.seek(0)

        slide = prs.slides.add_slide(blank_layout)

        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = RGBColor(255, 255, 255)

        slide.shapes.add_picture(buf, left=0, top=0, width=SLIDE_W, height=SLIDE_H)

        # Slide number — small, bottom-right, grey
        txBox = slide.shapes.add_textbox(
            Inches(12.6), Inches(7.15), Inches(0.6), Inches(0.25)
        )
        tf = txBox.text_frame
        tf.text = str(i + 1)
        run = tf.paragraphs[0].runs[0]
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(160, 160, 160)

        # Speaker notes embedded in the notes pane
        notes_text = item.get("notes", "")
        if notes_text:
            slide.notes_slide.notes_text_frame.text = notes_text

    out = io.BytesIO()
    prs.save(out)
    out.seek(0)
    return out.read()


def create_pptx(slide_paths: list[str], title: str = "") -> bytes:
    """
    Build a clean 16:9 PowerPoint presentation.
    Each slide image fills the entire slide (full-bleed, no borders).
    """
    SLIDE_W = Inches(13.333)   # 16:9
    SLIDE_H = Inches(7.5)

    prs = Presentation()
    prs.slide_width  = SLIDE_W
    prs.slide_height = SLIDE_H

    blank_layout = prs.slide_layouts[6]  # completely blank layout

    for i, img_path in enumerate(slide_paths):
        # Crop / resize to exactly 16:9 so there are no letterbox bars
        img_pil = Image.open(img_path).convert("RGB")
        target_w, target_h = 1920, 1080
        img_pil = img_pil.resize((target_w, target_h), Image.LANCZOS)

        # Save resized image to a temp buffer
        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=95)
        buf.seek(0)

        slide = prs.slides.add_slide(blank_layout)

        # Pure-white background
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = RGBColor(255, 255, 255)

        # Full-bleed image
        slide.shapes.add_picture(buf, left=0, top=0,
                                 width=SLIDE_W, height=SLIDE_H)

        # Slide number — small, bottom-right, grey
        txBox = slide.shapes.add_textbox(
            left=Inches(12.6), top=Inches(7.15),
            width=Inches(0.6), height=Inches(0.25)
        )
        tf = txBox.text_frame
        tf.text = str(i + 1)
        run = tf.paragraphs[0].runs[0]
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(160, 160, 160)

    out = io.BytesIO()
    prs.save(out)
    out.seek(0)
    return out.read()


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
tab_audio, tab_video, tab_slides, tab_transcript, tab_pptx = st.tabs([
    "🎵 Audio Extraction",
    "🎬 Video Download",
    "🖼️ Slide Extraction",
    "📝 Transcription",
    "📊 Generate PPTX",
])

# ── Audio tab ──────────────────────────────
with tab_audio:
    st.subheader("Extract Audio")
    audio_fmt = st.selectbox("Output format", ["mp3", "wav", "aac", "m4a"], index=0)

    if st.button("⬇️ Download Audio", disabled=not url, key="btn_audio"):
        with st.spinner(f"Downloading & extracting audio as {audio_fmt.upper()}…"):
            try:
                audio_path, was_cached = _get_or_download_audio(url, audio_fmt)
                with open(audio_path, "rb") as fh:
                    audio_bytes = fh.read()

                safe_title = sanitize_filename(video_title) or "audio"
                filename = f"{safe_title}.{audio_fmt}"

                if was_cached:
                    st.info("✅ Using cached audio from this session")
                else:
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
        with st.spinner("Downloading video… this may take a while."):
            try:
                if resolution == "Best (up to 1080p)":
                    # Reuse the shared best-quality cache (same file slides/PPTX use)
                    video_path, was_cached = _get_or_download_video(url)
                else:
                    # Resolution-specific download, cached separately
                    cache_key = f"vid_{url}_{resolution}"
                    cached = st.session_state.get(cache_key)
                    was_cached = bool(cached and os.path.exists(cached))
                    if was_cached:
                        video_path = cached
                    else:
                        res_dir = os.path.join(
                            _get_cache_dir(), f"{_url_key(url)}_{resolution}"
                        )
                        os.makedirs(res_dir, exist_ok=True)
                        video_path = os.path.join(res_dir, "video.mp4")
                        ydl_opts = {
                            "format": res_options[resolution],
                            "outtmpl": video_path,
                            "merge_output_format": "mp4",
                            "ffmpeg_location": _FFMPEG_DIR,
                            "quiet": True,
                            "no_warnings": True,
                        }
                        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                            ydl.download([url])
                        st.session_state[cache_key] = video_path

                with open(video_path, "rb") as fh:
                    video_bytes = fh.read()

                safe_title = sanitize_filename(video_title) or "video"
                filename = f"{safe_title}.mp4"

                if was_cached:
                    st.info(f"✅ Using cached video ({len(video_bytes) / 1_048_576:.1f} MB)")
                else:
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
        # Step 1: Get video (cached or fresh download)
        try:
            with st.spinner("Preparing video…"):
                video_path, vid_cached = _get_or_download_video(url)
        except Exception as e:
            st.error(f"Video download failed: {e}")
            st.stop()

        if vid_cached:
            st.info("✅ Reusing cached video from this session")

        # Step 2: Extract slides (cached or fresh extraction)
        slides_key = f"slides_{url}_{threshold}_{min_gap}"
        cached_paths = st.session_state.get(slides_key)
        slides_from_cache = bool(
            cached_paths and all(os.path.exists(p) for p in cached_paths)
        )

        if slides_from_cache:
            slide_paths = cached_paths
            st.info("✅ Reusing cached slide extraction (same settings)")
        else:
            slides_dir = os.path.join(
                _get_cache_dir(),
                f"{_url_key(url)}_s{threshold}_{int(float(min_gap) * 10)}",
            )
            os.makedirs(slides_dir, exist_ok=True)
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
            st.session_state[slides_key] = slide_paths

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
        with st.spinner("Downloading audio for transcription…"):
            try:
                audio_path, aud_cached = _get_or_download_audio(url, "mp3")
            except Exception as e:
                st.error(f"Audio download failed: {e}")
                st.stop()

        if aud_cached:
            st.info("✅ Reusing cached audio from this session")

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

        # ── Claude.ai slides + article prompt ─────────────────────────────────
        st.divider()
        st.subheader("🤖 Generate Slides & Article with Claude.ai")
        st.caption(
            "Use this ready-made prompt with **claude.ai** (no API key needed). "
            "Attach the slides ZIP from the **🖼️ Slide Extraction** tab, then paste the prompt below."
        )

        # Build the prompt embedding the full transcript
        claude_prompt = f"""I'm attaching a ZIP file containing slide images extracted from a video presentation titled "{video_title}".

Please do the following steps in order:

---

**STEP 1 — Clean the slides**
- Remove duplicate or near-identical slides (slides showing the same content)
- Remove slides that show only a person/speaker (camera / webcam shots)
- Remove intro screens, outro screens, and logo-only frames
- Keep only clean content slides, in the original presentation order

---

**STEP 2 — Match transcript to slides**
Use the transcript below to:
- Determine the correct order of the slides
- Assign the spoken text that corresponds to each slide as its speaker notes
- Place the relevant portion of the transcript in the notes section of each slide

---

**STEP 3 — Generate a PowerPoint outline**
For each kept slide, provide:
- Slide number
- A short title (5 words max)
- Key bullet points visible on the slide
- Speaker notes: what the presenter was saying during this slide (from the transcript below)

---

**STEP 4 — Generate an article**
Using the cleaned slides and the full transcript, write a long-form article (Medium / blog style) that:
- Has a compelling title and introduction
- Uses the slide content as section headings and structure
- Includes relevant data, charts descriptions, tables, and examples from the transcript
- Embeds slide images as figures with captions (reference them as slide_XXXX.jpg)
- Has a conclusion section
- Is formatted in Markdown, ready for publication

---

**FULL TRANSCRIPT:**

{plain_text}"""

        st.text_area(
            "📋 Prompt to paste into claude.ai",
            value=claude_prompt,
            height=400,
            help="Copy this entire prompt, go to claude.ai, attach your slides ZIP, and paste.",
            label_visibility="visible",
        )

        col_copy1, col_copy2 = st.columns(2)
        with col_copy1:
            st.download_button(
                label="💾 Download prompt as .txt",
                data=claude_prompt.encode("utf-8"),
                file_name=f"{safe_title}_claude_prompt.txt",
                mime="text/plain",
                help="Save the prompt to a file so you can paste it into claude.ai",
            )
        with col_copy2:
            st.link_button("🌐 Open claude.ai", "https://claude.ai")

        st.info(
            "**How to use:**\n"
            "1. Go to the **🖼️ Slide Extraction** tab and download the slides ZIP\n"
            "2. Open [claude.ai](https://claude.ai) and start a new conversation\n"
            "3. Attach the slides ZIP file\n"
            "4. Copy the prompt above and paste it into the chat\n"
            "5. Claude will clean the slides, write speaker notes, and generate the article"
        )

# ── Generate PPTX tab ──────────────────────────────────────────────────────────
with tab_pptx:
    st.subheader("Generate Clean PowerPoint")
    st.caption(
        "Extracts slides, uses **Claude AI** to intelligently filter frames and write "
        "detailed speaker notes — or falls back to heuristic filtering without an API key."
    )

    # ── Claude AI settings ────────────────────────────────────────────────────
    with st.expander("🤖 Claude AI (recommended — smart filtering + speaker notes)", expanded=True):
        if not _ANTHROPIC_AVAILABLE:
            st.warning(
                "`anthropic` package not installed. Run: `pip install anthropic`",
                icon="⚠️",
            )
        claude_key = st.text_input(
            "Anthropic API key",
            type="password",
            placeholder="sk-ant-api03-…",
            help="Your key is used only in this browser session and is never stored.",
            key="pptx_claude_key",
        )
        use_claude = st.checkbox(
            "Enable Claude AI slide filtering + speaker notes",
            value=bool(claude_key) and _ANTHROPIC_AVAILABLE,
            disabled=not _ANTHROPIC_AVAILABLE,
            key="pptx_use_claude",
        )
        whisper_model_pptx = st.selectbox(
            "Whisper model for speaker notes",
            ["tiny", "base", "small", "medium"],
            index=1,
            key="pptx_whisper",
            help="Used to transcribe what the speaker said during each slide (requires Claude AI enabled).",
            disabled=not use_claude,
        )
        if use_claude:
            st.caption(
                "Claude will **classify** each slide (content / face shot / logo / transition) "
                "and **write detailed notes** describing what the speaker said — embedded in the "
                "PowerPoint Notes pane."
            )

    # ── Extraction settings ────────────────────────────────────────────────────
    with st.expander("⚙️ Extraction settings", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            pptx_threshold = st.slider(
                "Scene-change sensitivity",
                min_value=5, max_value=80, value=25, key="pptx_sens",
                help="Lower = more slides; higher = fewer slides.",
            )
        with col2:
            pptx_min_gap = st.slider(
                "Min gap between slides (s)",
                min_value=1, max_value=30, value=3, key="pptx_gap",
                help="Minimum seconds between two consecutive slides.",
            )

    # ── Heuristic cleaning (fallback when Claude is OFF) ──────────────────────
    with st.expander("🧹 Heuristic cleaning (used when Claude AI is OFF)", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            dup_thresh = st.slider(
                "Duplicate sensitivity",
                min_value=0, max_value=30, value=8, key="pptx_dup",
                help="Max pHash Hamming distance to call two slides duplicates. Lower = stricter.",
            )
        with col_b:
            remove_faces = st.checkbox(
                "Remove camera / people shots",
                value=True, key="pptx_faces",
                help="Discard slides where a face is detected (presenter, webcam overlay).",
            )
        with col_c:
            remove_logos = st.checkbox(
                "Remove logo / watermark frames",
                value=True, key="pptx_logos",
                help="Discard frames dominated by a corner watermark or logo.",
            )

    if st.button("🚀 Extract, Clean & Generate PPTX", disabled=not url, key="btn_pptx"):

        # ── 1. Get video ───────────────────────────────────────────────────────
        try:
            with st.spinner("Preparing video…"):
                video_path, vid_cached = _get_or_download_video(url)
        except Exception as e:
            st.error(f"Video download failed: {e}")
            st.stop()

        if vid_cached:
            st.info("✅ Reusing cached video from this session")

        # ── 2. Extract slides with timestamps ─────────────────────────────────
        slides_key = f"slides_ts_{url}_{pptx_threshold}_{pptx_min_gap}"
        cached_raw = st.session_state.get(slides_key)
        slides_from_cache = bool(
            cached_raw and all(os.path.exists(s["path"]) for s in cached_raw)
        )

        if slides_from_cache:
            raw_items = cached_raw
            st.info("✅ Reusing cached slide extraction (same settings)")
        else:
            slides_dir = os.path.join(
                _get_cache_dir(),
                f"{_url_key(url)}_s{pptx_threshold}_{int(float(pptx_min_gap) * 10)}",
            )
            os.makedirs(slides_dir, exist_ok=True)
            with st.spinner("Extracting slides…"):
                try:
                    raw_items = extract_slides_with_timestamps(
                        video_path, slides_dir,
                        threshold=pptx_threshold,
                        min_gap_seconds=float(pptx_min_gap),
                    )
                except Exception as e:
                    st.error(f"Slide extraction failed: {e}")
                    st.stop()
            st.session_state[slides_key] = raw_items

        if not raw_items:
            st.warning("No slides detected. Try lowering the scene-change sensitivity.")
            st.stop()

        st.info(f"Extracted **{len(raw_items)}** raw slides — filtering…")

        # ── 3a. Claude-based filtering ─────────────────────────────────────────
        if use_claude and claude_key and _ANTHROPIC_AVAILABLE:
            try:
                client = _anthropic_mod.Anthropic(api_key=claude_key)
            except Exception as e:
                st.error(f"Could not initialise Anthropic client: {e}")
                st.stop()

            kept_items: list[dict] = []
            removed_counts = {"face_shot": 0, "logo_screen": 0, "transition": 0, "duplicate": 0}
            hashes: list[np.ndarray] = []

            cls_progress = st.progress(0, text="Claude is classifying slides…")
            for idx, item in enumerate(raw_items):
                cls_progress.progress(
                    (idx + 1) / len(raw_items),
                    text=f"Classifying slide {idx + 1} / {len(raw_items)}…",
                )
                img = cv2.imread(item["path"])
                if img is None:
                    continue

                # Fast pHash dedup first — no API call needed
                ph = _phash(img)
                if any(_hamming(ph, h) <= dup_thresh for h in hashes):
                    removed_counts["duplicate"] += 1
                    continue
                hashes.append(ph)

                try:
                    label = claude_classify_slide(client, item["path"])
                except Exception:
                    label = "content_slide"  # on API error keep the slide

                if label == "content_slide":
                    kept_items.append(item)
                else:
                    removed_counts[label] += 1

            cls_progress.empty()

            col_r1, col_r2, col_r3, col_r4, col_r5 = st.columns(5)
            col_r1.metric("Raw slides", len(raw_items))
            col_r2.metric("Duplicates", removed_counts["duplicate"])
            col_r3.metric("Face shots", removed_counts["face_shot"])
            col_r4.metric("Logo screens", removed_counts["logo_screen"])
            col_r5.metric("Transitions", removed_counts["transition"])

        # ── 3b. Heuristic fallback ────────────────────────────────────────────
        else:
            raw_paths = [s["path"] for s in raw_items]
            clean_paths, report = clean_slides(
                raw_paths,
                dup_threshold=dup_thresh,
                remove_faces=remove_faces,
                remove_logos=remove_logos,
            )
            path_to_item = {s["path"]: s for s in raw_items}
            kept_items = [path_to_item[p] for p in clean_paths if p in path_to_item]

            col_r1, col_r2, col_r3, col_r4 = st.columns(4)
            col_r1.metric("Raw slides", len(raw_items))
            col_r2.metric("Duplicates removed", report["duplicates"])
            col_r3.metric("Face shots removed", report["faces"])
            col_r4.metric("Logo frames removed", report["logos"])

        if not kept_items:
            st.warning("All slides were filtered out. Try relaxing the cleaning settings.")
            st.stop()

        st.success(f"✅ **{len(kept_items)}** clean slides kept (in original presentation order)")

        # ── 4. Speaker notes via Claude ────────────────────────────────────────
        if use_claude and claude_key and _ANTHROPIC_AVAILABLE:
            with st.spinner("Transcribing audio for speaker notes…"):
                try:
                    audio_path, _ = _get_or_download_audio(url, "mp3")
                    transcript_segs = get_transcript_segments_with_timestamps(
                        audio_path, model_size=whisper_model_pptx
                    )
                except Exception as e:
                    st.warning(f"Transcription failed — slides will have no notes. ({e})")
                    transcript_segs = []

            # Determine video end time from last raw item timestamp
            video_end = raw_items[-1]["timestamp"] + 120.0

            notes_progress = st.progress(0, text="Claude is writing speaker notes…")
            for idx, item in enumerate(kept_items):
                notes_progress.progress(
                    (idx + 1) / len(kept_items),
                    text=f"Writing notes for slide {idx + 1} / {len(kept_items)}…",
                )
                slide_start = item["timestamp"]
                # Find this item's position in raw_items to get the next slide's timestamp
                raw_positions = [i for i, r in enumerate(raw_items) if r["path"] == item["path"]]
                next_pos = (raw_positions[0] + 1) if raw_positions else len(raw_items)
                slide_end = (
                    raw_items[next_pos]["timestamp"]
                    if next_pos < len(raw_items)
                    else video_end
                )
                spoken = get_spoken_text_for_slide(transcript_segs, slide_start, slide_end)
                try:
                    item["notes"] = claude_speaker_notes(client, item["path"], spoken, idx + 1)
                except Exception as e:
                    item["notes"] = f"(Note generation failed: {e})\n\nSpoken text:\n{spoken}"

            notes_progress.empty()
            st.success("📝 Speaker notes generated for all slides!")

        # ── 5. Gallery preview ─────────────────────────────────────────────────
        cols_per_row = 4
        rows = [kept_items[i: i + cols_per_row] for i in range(0, len(kept_items), cols_per_row)]
        for row in rows:
            cols = st.columns(len(row))
            for col, item in zip(cols, row):
                with col:
                    st.image(Image.open(item["path"]), use_container_width=True)
                    if item.get("notes"):
                        with st.expander("📝 Notes"):
                            st.write(item["notes"])

        # ── 6. Build and download PPTX ─────────────────────────────────────────
        with st.spinner("Building PowerPoint…"):
            pptx_bytes = create_pptx_with_notes(kept_items)

        safe_title = sanitize_filename(video_title) or "presentation"
        st.download_button(
            label="📥 Download Presentation (.pptx)",
            data=pptx_bytes,
            file_name=f"{safe_title}.pptx",
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )

