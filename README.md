# YouTube Extractor

A Streamlit web application that extracts **audio**, **video**, **slides**, and **transcriptions** from any YouTube video — entirely locally, no API keys required.

---

## Features Summary

| Tab | What you get | Output formats |
|---|---|---|
| 🎵 Audio Extraction | Extract audio track from any YouTube video | MP3, WAV, AAC, M4A |
| 🎬 Video Download | Download full video at chosen resolution | MP4 (360p / 480p / 720p / 1080p) |
| 🖼️ Slide Extraction | Detect & save one frame per slide/scene change | JPEG images + ZIP |
| 📝 Transcription | Local speech-to-text with timestamps | Plain text (.txt) + SRT subtitles (.srt) |

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────┐
│                              Browser (UI)                                │
│                          Streamlit Frontend                              │
│                                                                          │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌───────────────┐  │
│  │ 🎵 Audio     │ │ 🎬 Video     │ │ 🖼️ Slides    │ │ 📝 Transcript │  │
│  │ Extraction   │ │ Download     │ │ Extraction   │ │               │  │
│  │              │ │              │ │              │ │               │  │
│  │ Format picker│ │ Resolution   │ │ Sensitivity  │ │ Model picker  │  │
│  │ Download btn │ │ picker       │ │ slider       │ │ Language pick │  │
│  │ Audio player │ │ Video player │ │ Min-gap      │ │ Output format │  │
│  │ Save button  │ │ Save button  │ │ Gallery view │ │ Text + SRT    │  │
│  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └───────┬───────┘  │
└─────────┼────────────────┼────────────────┼─────────────────┼──────────┘
          │                │                │                 │
          ▼                ▼                ▼                 ▼
   Audio Pipeline   Video Pipeline   Slide Pipeline   Transcription
                                                         Pipeline
```

---

## Pipeline Details

### 🎵 Audio Pipeline
```
yt-dlp (bestaudio) → FFmpeg post-processor → audio.(mp3|wav|aac|m4a)
                                                    │
                                             st.audio() preview
                                             st.download_button()
```

### 🎬 Video Pipeline
```
yt-dlp (bestvideo+bestaudio) → FFmpeg mux → video.mp4
                                                │
                                         st.video() preview
                                         st.download_button()
```

### 🖼️ Slide Pipeline
```
yt-dlp (bestvideo ≤1080p) → video.mp4
        │
  OpenCV VideoCapture
        │
  Sample at 1 fps → grayscale → mean-abs-diff between frames
        │
  diff ≥ threshold AND gap ≥ min_gap_seconds?
        │ YES
  Save frame as slide_NNNN.jpg
        │
  Gallery preview + in-memory ZIP → st.download_button()
```

### 📝 Transcription Pipeline
```
yt-dlp (bestaudio) → FFmpeg → audio.mp3
        │
  faster-whisper (WhisperModel, cached via @st.cache_resource)
        │
  VAD filter → segments with timestamps
        │
  ┌─────┴──────┐
  │            │
Plain text    SRT subtitles
(.txt)        (.srt)
  │            │
  └─────┬──────┘
  st.download_button()
```

---

## Component Breakdown

### `app.py` — Single-file application

| Function | Responsibility |
|---|---|
| `get_video_info(url)` | Fetches video title and duration via yt-dlp metadata probe (no download). |
| `sanitize_filename(name)` | Strips characters unsafe for filenames from the video title. |
| `download_audio(url, output_dir, fmt)` | Downloads best audio stream and converts to MP3/WAV/AAC/M4A at 192 kbps via FFmpeg. |
| `download_video(url, output_dir)` | Downloads best video+audio stream up to chosen resolution and muxes into `.mp4`. |
| `extract_slides(video_path, ...)` | Samples video at 1 fps, computes grayscale frame differences, saves a JPEG at each scene change. |
| `create_zip(file_paths)` | Packs slide JPEGs into an in-memory ZIP for bulk download. |
| `_load_whisper(model_size)` | Loads and `@st.cache_resource`-caches a `WhisperModel` so it is not reloaded per run. |
| `transcribe_audio(audio_path, ...)` | Runs faster-whisper with VAD filtering; returns plain text and SRT subtitle string. |

---

## Slide Detection Algorithm

The slide extractor uses **frame-difference scene detection**:

1. Video is sampled at **1 frame per second**.
2. Each frame is converted to **grayscale** to reduce colour noise.
3. The **mean absolute difference** (MAD) between consecutive frames is computed:

$$\text{MAD} = \frac{1}{W \times H} \sum_{x,y} |F_t(x,y) - F_{t-1}(x,y)|$$

4. A new slide is saved when: MAD >= threshold AND time since last slide >= min_gap_seconds
5. The first frame is always saved as `slide_0001.jpg`.

### Scene-change Sensitivity (threshold)

Controls how *different* two consecutive frames must look before a new slide is saved.

- **Lower value (5–10)** → detects even subtle changes (animations, cursor moves, small text updates) → **more slides**, risk of duplicates
- **Higher value (50–80)** → only triggers on dramatic visual changes (completely new slide) → **fewer slides**, may miss gradual transitions

### Min Gap Between Slides (seconds)

A cooldown timer — even if the sensitivity threshold is crossed, no new slide is saved until this many seconds have passed since the last one.

- **Lower value (1–2s)** → allows rapid back-to-back slide saves → useful for fast-paced videos
- **Higher value (10–30s)** → prevents duplicate frames during slow transitions or animations

### Recommended Settings by Content Type

| Content type | Sensitivity | Min gap |
|---|---|---|
| Clean slide deck (hard cuts) | 25–35 | 3–5s |
| Animated / video-heavy slides | 10–20 | 5–10s |
| Whiteboard / drawing content | 5–15 | 2–3s |
| Mixed video with few slides | 40–60 | 5–15s |

---

## Storage & File Handling

All processing happens in **temporary directories** that are automatically deleted after each operation. Files are only saved to your machine when you click a **Save** or **Download** button in the browser, which saves to your browser's default Downloads folder (e.g. `C:\Users\<you>\Downloads\`).

| Tab | Temp files created | Kept after session? |
|---|---|---|
| Audio | `audio.mp3` (or chosen format) | Only if you click Save |
| Video | `video.mp4` | Only if you click Save |
| Slides | `slide_0001.jpg ... slide_NNNN.jpg` | Only if you click Download ZIP |
| Transcription | `audio.mp3` | Only if you click Download .txt / .srt |

---

## Technology Stack

| Layer | Library | Role |
|---|---|---|
| UI / Server | [Streamlit](https://streamlit.io) | Web interface, widgets, file downloads |
| Video download | [yt-dlp](https://github.com/yt-dlp/yt-dlp) | YouTube stream fetching & format selection |
| Audio/Video encoding | FFmpeg via [static-ffmpeg](https://github.com/zackees/static-ffmpeg) | Codec conversion, muxing — bundled, no system install needed |
| Frame analysis | [OpenCV](https://opencv.org) | Video decoding, grayscale conversion, pixel diff |
| Transcription | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Local offline speech-to-text (Whisper models) |
| Image handling | [Pillow](https://pillow.readthedocs.io) | Opening JPEGs for gallery preview |
| Numerics | [NumPy](https://numpy.org) | Vectorised frame difference computation |
| Packaging | Python `zipfile` + `io.BytesIO` | In-memory ZIP creation for bulk slide download |

---

## Project Structure

```
YoutubePolish/
├── app.py              # Main Streamlit application (all logic)
├── requirements.txt    # Python dependencies
├── bin/                # Auto-created: ffmpeg.exe + ffprobe.exe (from static-ffmpeg)
├── venv/               # Virtual environment (not committed)
└── README.md           # This file
```

---

## Running Locally

```powershell
# 1. Activate the virtual environment
.\venv\Scripts\Activate.ps1

# 2. Start the app
streamlit run app.py
```

The app opens at **http://localhost:8501**.

> On first run, `static_ffmpeg` downloads FFmpeg/ffprobe binaries (~30 MB) and
> faster-whisper downloads the chosen Whisper model (~75 MB for `tiny`, ~290 MB for `base`).
> Both are cached locally and not re-downloaded on subsequent runs.
