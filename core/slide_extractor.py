"""Extract slide frames from a video using frame-difference scene detection."""
import io
import os
import zipfile

import cv2
import numpy as np
import streamlit as st


def extract_slides(
    video_path: str,
    output_dir: str,
    threshold: int = 30,
    min_gap_seconds: float = 2.0,
    sample_fps: float = 1.0,
) -> list[str]:
    """
    Detect slide changes in a video and save one frame per slide.

    Returns:
        Sorted list of saved image file paths.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(video_fps / sample_fps))
    min_gap_frames = int(min_gap_seconds * video_fps)

    saved_paths: list[str] = []
    prev_gray: np.ndarray | None = None
    last_saved_frame = -min_gap_frames
    frame_idx = 0

    progress = st.progress(0, text="Analysing video frames…")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                diff = np.mean(np.abs(gray.astype(int) - prev_gray.astype(int)))
                if diff >= threshold and (frame_idx - last_saved_frame) >= min_gap_frames:
                    slide_num = len(saved_paths) + 1
                    out_path = os.path.join(output_dir, f"slide_{slide_num:04d}.jpg")
                    cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    saved_paths.append(out_path)
                    last_saved_frame = frame_idx
            else:
                out_path = os.path.join(output_dir, "slide_0001.jpg")
                cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved_paths.append(out_path)
                last_saved_frame = frame_idx

            prev_gray = gray

        frame_idx += 1
        if total_frames > 0 and frame_idx % (frame_step * 10) == 0:
            progress.progress(min(frame_idx / total_frames, 1.0), text="Analysing video frames…")

    cap.release()
    progress.empty()
    return sorted(saved_paths)


def extract_slides_with_timestamps(
    video_path: str,
    output_dir: str,
    threshold: int = 30,
    min_gap_seconds: float = 2.0,
    sample_fps: float = 1.0,
) -> list[dict]:
    """
    Like extract_slides() but returns a list of dicts:
      {"path": str, "timestamp": float, "notes": str}
    timestamp is seconds into the video when the slide appeared.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_step = max(1, int(video_fps / sample_fps))
    min_gap_frames = int(min_gap_seconds * video_fps)

    results: list[dict] = []
    prev_gray = None
    last_saved_frame = -min_gap_frames
    frame_idx = 0

    progress = st.progress(0, text="Analysing video frames…")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                diff = np.mean(np.abs(gray.astype(int) - prev_gray.astype(int)))
                if diff >= threshold and (frame_idx - last_saved_frame) >= min_gap_frames:
                    slide_num = len(results) + 1
                    out_path = os.path.join(output_dir, f"slide_{slide_num:04d}.jpg")
                    cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    results.append({"path": out_path, "timestamp": frame_idx / video_fps, "notes": ""})
                    last_saved_frame = frame_idx
            else:
                out_path = os.path.join(output_dir, "slide_0001.jpg")
                cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                results.append({"path": out_path, "timestamp": 0.0, "notes": ""})
                last_saved_frame = frame_idx

            prev_gray = gray

        frame_idx += 1
        if total_frames > 0 and frame_idx % (frame_step * 10) == 0:
            progress.progress(min(frame_idx / total_frames, 1.0), text="Analysing video frames…")

    cap.release()
    progress.empty()
    return sorted(results, key=lambda x: x["path"])


def create_zip(file_paths: list[str], zip_name: str = "slides.zip") -> bytes:
    """Pack a list of files into an in-memory ZIP and return the bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in file_paths:
            zf.write(fp, arcname=os.path.basename(fp))
    buf.seek(0)
    return buf.read()
