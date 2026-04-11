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

# URL input & video info
url = st.text_input("🔗 YouTube URL", placeholder="https://www.youtube.com/watch?v=...")

video_title = ""
if url:
    with st.spinner("Fetching video info..."):
        try:
            info = get_video_info(url)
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