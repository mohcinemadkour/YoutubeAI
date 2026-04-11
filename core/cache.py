"""Session-level caching: avoid re-downloading the same video/audio per session."""
import hashlib
import os
import tempfile

import streamlit as st

from .downloader import download_audio, download_video


def _get_cache_dir() -> str:
    """Return (or create) a persistent temp directory for this browser session."""
    if "_cache_dir" not in st.session_state:
        st.session_state["_cache_dir"] = tempfile.mkdtemp(prefix="yt_polish_")
    return st.session_state["_cache_dir"]


def _get_cookies_path() -> str | None:
    """Return the path to the uploaded cookies.txt file, or None if not provided."""
    return st.session_state.get("cookies_path")


def _url_key(url: str) -> str:
    """Short stable identifier derived from the URL, safe for use in directory names."""
    return hashlib.md5(url.encode()).hexdigest()[:10]


def _get_or_download_video(url: str) -> tuple[str, bool]:
    """
    Return (video_path, was_cached).
    Downloads best ≤ 1080p mp4 once per session and caches the file path.
    """
    key = f"vid_{url}"
    cached = st.session_state.get(key)
    if cached and os.path.exists(cached):
        return cached, True
    vid_dir = os.path.join(_get_cache_dir(), _url_key(url))
    os.makedirs(vid_dir, exist_ok=True)
    path = download_video(url, vid_dir, cookies_path=_get_cookies_path())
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
    path = download_audio(url, aud_dir, fmt=fmt, cookies_path=_get_cookies_path())
    st.session_state[key] = path
    return path, False
