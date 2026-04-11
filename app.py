import os
import tempfile

import streamlit as st

from core.downloader import get_video_info
import ui.tab_audio as _tab_audio
import ui.tab_video as _tab_video
import ui.tab_slides as _tab_slides
import ui.tab_transcript as _tab_transcript
import ui.tab_pptx as _tab_pptx


# Page config
st.set_page_config(
    page_title="YouTube Extractor",
    page_icon="🎬",
    layout="centered",
)

st.title("🎬 YouTube Extractor")
st.markdown("Extract **audio** and **slides** from any YouTube video.")

# Sidebar — YouTube cookies
from core.config import _ENV_COOKIES_PATH

with st.sidebar:
    st.header("🍪 YouTube Cookies")

    # If cookies were set via environment variable, use them automatically
    if _ENV_COOKIES_PATH and os.path.exists(_ENV_COOKIES_PATH):
        st.session_state["cookies_path"] = _ENV_COOKIES_PATH
        st.success("Cookies loaded from server environment")
        st.caption("Set via `YOUTUBE_COOKIES` env var on Render.")
    else:
        st.caption(
            "YouTube may block requests without authentication. "
            "Upload a `cookies.txt` file exported from your browser to bypass bot detection."
        )
        cookies_file = st.file_uploader(
            "cookies.txt (Netscape format)",
            type=["txt"],
            help="Export with a browser extension such as 'Get cookies.txt LOCALLY' (Chrome/Firefox).",
        )
        if cookies_file is not None:
            if "cookies_path" not in st.session_state or not os.path.exists(
                st.session_state.get("cookies_path", "")
            ):
                tmp = tempfile.NamedTemporaryFile(
                    delete=False, suffix="_cookies.txt", prefix="yt_polish_"
                )
                tmp.write(cookies_file.getvalue())
                tmp.flush()
                tmp.close()
                st.session_state["cookies_path"] = tmp.name
            st.success(f"Cookies loaded ({cookies_file.size} bytes)")
        else:
            st.session_state.pop("cookies_path", None)
            st.info("No cookies uploaded — may fail on bot-protected videos.")

# URL input & video info
url = st.text_input("🔗 YouTube URL", placeholder="https://www.youtube.com/watch?v=...")

video_title = ""
if url:
    with st.spinner("Fetching video info..."):
        try:
            info = get_video_info(url, cookies_path=st.session_state.get("cookies_path"))
            video_title = info["title"]
            duration_min = info["duration"] // 60
            duration_sec = info["duration"] % 60
            st.success(f"**{video_title}** - {duration_min}m {duration_sec}s")
        except Exception as e:
            st.error(f"Could not fetch video info: {e}")

st.divider()

# Tabs
tab_audio, tab_video, tab_slides, tab_transcript, tab_pptx = st.tabs([
    "🎵 Audio Extraction",
    "🎬 Video Download",
    "🖼️ Slide Extraction",
    "📝 Transcription",
    "📊 Generate PPTX",
])

with tab_audio:
    _tab_audio.render(url, video_title)

with tab_video:
    _tab_video.render(url, video_title)

with tab_slides:
    _tab_slides.render(url, video_title)

with tab_transcript:
    _tab_transcript.render(url, video_title)

with tab_pptx:
    _tab_pptx.render(url, video_title)