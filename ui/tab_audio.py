"""UI: Audio Extraction tab."""
import os

import streamlit as st

from core.cache import _get_or_download_audio
from core.downloader import sanitize_filename


def render(url: str, video_title: str) -> None:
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
