"""UI: Generate PPTX tab (Claude AI agent or heuristic fallback)."""
import os

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from core.cache import _get_cache_dir, _get_or_download_audio, _get_or_download_video, _url_key
from core.claude_agent import (
    _ANTHROPIC_AVAILABLE,
    _anthropic_mod,
    claude_classify_slide,
    claude_speaker_notes,
)
from core.downloader import sanitize_filename
from core.pptx_builder import create_pptx_with_notes
from core.slide_cleaner import _hamming, _phash, clean_slides
from core.slide_extractor import extract_slides_with_timestamps
from core.transcriber import get_spoken_text_for_slide, get_transcript_segments_with_timestamps


def render(url: str, video_title: str) -> None:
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

        # 1. Get video ─────────────────────────────────────────────────────────
        try:
            with st.spinner("Preparing video…"):
                video_path, vid_cached = _get_or_download_video(url)
        except Exception as e:
            st.error(f"Video download failed: {e}")
            st.stop()

        if vid_cached:
            st.info("✅ Reusing cached video from this session")

        # 2. Extract slides with timestamps ────────────────────────────────────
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

        # 3a. Claude-based filtering ───────────────────────────────────────────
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

                ph = _phash(img)
                if any(_hamming(ph, h) <= dup_thresh for h in hashes):
                    removed_counts["duplicate"] += 1
                    continue
                hashes.append(ph)

                try:
                    label = claude_classify_slide(client, item["path"])
                except Exception:
                    label = "content_slide"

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

        # 3b. Heuristic fallback ───────────────────────────────────────────────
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

        # 4. Speaker notes via Claude ──────────────────────────────────────────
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

            video_end = raw_items[-1]["timestamp"] + 120.0

            notes_progress = st.progress(0, text="Claude is writing speaker notes…")
            for idx, item in enumerate(kept_items):
                notes_progress.progress(
                    (idx + 1) / len(kept_items),
                    text=f"Writing notes for slide {idx + 1} / {len(kept_items)}…",
                )
                slide_start = item["timestamp"]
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

        # 5. Gallery preview ───────────────────────────────────────────────────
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

        # 6. Build and download PPTX ───────────────────────────────────────────
        with st.spinner("Building PowerPoint…"):
            pptx_bytes = create_pptx_with_notes(kept_items)

        safe_title = sanitize_filename(video_title) or "presentation"
        st.download_button(
            label="📥 Download Presentation (.pptx)",
            data=pptx_bytes,
            file_name=f"{safe_title}.pptx",
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        )
