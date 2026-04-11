"""UI: Slide Extraction tab."""
import os

import streamlit as st
from PIL import Image

from core.cache import _get_cache_dir, _get_or_download_video, _url_key
from core.downloader import sanitize_filename
from core.slide_extractor import create_zip, extract_slides


def render(url: str, video_title: str) -> None:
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
        try:
            with st.spinner("Preparing video…"):
                video_path, vid_cached = _get_or_download_video(url)
        except Exception as e:
            st.error(f"Video download failed: {e}")
            st.stop()

        if vid_cached:
            st.info("✅ Reusing cached video from this session")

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

            cols_per_row = 3
            rows = [
                slide_paths[i: i + cols_per_row]
                for i in range(0, len(slide_paths), cols_per_row)
            ]
            for row in rows:
                cols = st.columns(len(row))
                for col, path in zip(cols, row):
                    with col:
                        st.image(
                            Image.open(path),
                            caption=os.path.basename(path),
                            use_container_width=True,
                        )

            zip_bytes = create_zip(slide_paths)
            safe_title = sanitize_filename(video_title) or "slides"
            st.download_button(
                label="📦 Download All Slides (ZIP)",
                data=zip_bytes,
                file_name=f"{safe_title}_slides.zip",
                mime="application/zip",
            )
