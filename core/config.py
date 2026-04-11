"""Global configuration: FFmpeg path and Anthropic availability flag."""
import shutil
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
