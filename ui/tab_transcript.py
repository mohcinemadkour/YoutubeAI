"""UI: Transcription tab (Whisper + Claude.ai prompt generator)."""
import streamlit as st

from core.cache import _get_or_download_audio
from core.downloader import sanitize_filename
from core.transcriber import transcribe_audio


def render(url: str, video_title: str) -> None:
    st.subheader("Transcribe Video")
    st.caption(
        "Uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — runs **locally**, "
        "no API key required. First use downloads the selected model (~75 MB for *tiny*, "
        "~290 MB for *base*)."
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

        with st.spinner(
            f"Transcribing with Whisper ({model_size})… this may take a while for long videos."
        ):
            try:
                plain_text, srt_text = transcribe_audio(
                    audio_path, model_size=model_size, language=language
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
