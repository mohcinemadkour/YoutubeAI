"""Download helpers: video info, audio, and video via yt-dlp + FFmpeg."""
import os

import yt_dlp

from .config import _FFMPEG_DIR


def sanitize_filename(name: str) -> str:
    """Remove characters that are unsafe in filenames."""
    keep = set(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.()")
    return "".join(c if c in keep else "_" for c in name)


def get_video_info(url: str) -> dict:
    """Fetch video title and duration without downloading."""
    ydl_opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return {"title": info.get("title", "video"), "duration": info.get("duration", 0)}


def download_audio(url: str, output_dir: str, fmt: str = "mp3") -> str:
    """Download and extract audio to output_dir. Returns path to the audio file."""
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(output_dir, "audio.%(ext)s"),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": fmt,
                "preferredquality": "192",
            }
        ],
        "ffmpeg_location": _FFMPEG_DIR,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    for f in os.listdir(output_dir):
        if f.startswith("audio") and f.endswith(f".{fmt}"):
            return os.path.join(output_dir, f)
    raise FileNotFoundError(f"Audio file (.{fmt}) not found after download.")


def download_video(url: str, output_dir: str) -> str:
    """Download best quality ≤ 1080p mp4. Returns path."""
    out_path = os.path.join(output_dir, "video.mp4")
    ydl_opts = {
        "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": out_path,
        "merge_output_format": "mp4",
        "ffmpeg_location": _FFMPEG_DIR,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return out_path


def download_video_resolution(url: str, output_dir: str, format_str: str) -> str:
    """Download video at a specific resolution format string. Returns path."""
    out_path = os.path.join(output_dir, "video.mp4")
    ydl_opts = {
        "format": format_str,
        "outtmpl": out_path,
        "merge_output_format": "mp4",
        "ffmpeg_location": _FFMPEG_DIR,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return out_path
