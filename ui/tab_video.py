"""UI: Video Download tab."""
import os

import streamlit as st
import yt_dlp

from core.cache import _get_cache_dir, _get_cookies_path, _get_or_download_video, _url_key
from core.config import _FFMPEG_DIR
from core.downloader import sanitize_filename, download_video_resolution

_RES_OPTIONS = {
    "Best (up to 1080p)": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
    "720p": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
    "480p": "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480][ext=mp4]/best",
    "360p": "bestvideo[height<=360][ext=mp4]+bestaudio[ext=m4a]/best[height<=360][ext=mp4]/best",
}


def render(url: str, video_title: str) -> None:
    st.subheader("Download Video")
    resolution = st.selectbox("Resolution", list(_RES_OPTIONS.keys()), index=0)

    if st.button("⬇️ Download Video", disabled=not url, key="btn_video"):
        with st.spinner("Downloading video… this may take a while."):
            try:
                if resolution == "Best (up to 1080p)":
                    video_path, was_cached = _get_or_download_video(url)
                else:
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
                        video_path = download_video_resolution(
                            url, res_dir, _RES_OPTIONS[resolution],
                            cookies_path=_get_cookies_path(),
                        )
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
