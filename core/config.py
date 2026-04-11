"""Global configuration: FFmpeg path, Anthropic availability, and cookies."""
import os
import shutil
import tempfile
from pathlib import Path

import static_ffmpeg

static_ffmpeg.add_paths()
_FFMPEG_DIR = str(Path(shutil.which("ffmpeg")).parent)

try:
    import anthropic as _anthropic_mod  # noqa: F401 — re-exported
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _anthropic_mod = None  # type: ignore[assignment]
    _ANTHROPIC_AVAILABLE = False

# ---------------------------------------------------------------------------
# YouTube cookies — loaded once from the YOUTUBE_COOKIES environment variable.
# Set this on Render (Dashboard > Environment) to the raw text content of your
# cookies.txt file so the app works without a manual upload every session.
# ---------------------------------------------------------------------------
_ENV_COOKIES_PATH: str | None = None

_cookies_content = os.environ.get("YOUTUBE_COOKIES", "").strip()
if _cookies_content:
    _tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix="_cookies.txt", prefix="yt_polish_env_"
    )
    _tmp.write(_cookies_content.encode())
    _tmp.flush()
    _tmp.close()
    _ENV_COOKIES_PATH = _tmp.name
