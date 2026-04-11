"""Slide cleaning: dedup (pHash), face detection, logo/watermark heuristic."""
import cv2
import numpy as np
import streamlit as st


def _phash(img_bgr: np.ndarray, size: int = 16) -> np.ndarray:
    """Compute a perceptual hash (pHash) for fast near-duplicate detection."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    mean = resized.mean()
    return (resized >= mean).flatten()


def _hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def _has_face(img_bgr: np.ndarray, face_cascade: cv2.CascadeClassifier) -> bool:
    """Return True if a face is detected in the image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    return len(faces) > 0


def _logo_score(img_bgr: np.ndarray) -> float:
    """
    Heuristic logo/watermark score based on corner focus.
    Returns a value in [0, 1]; higher = more likely to be a logo-heavy frame.
    """
    h, w = img_bgr.shape[:2]
    patch_h, patch_w = max(1, h // 8), max(1, w // 8)

    corners = [
        img_bgr[:patch_h, :patch_w],
        img_bgr[:patch_h, w - patch_w:],
        img_bgr[h - patch_h:, :patch_w],
        img_bgr[h - patch_h:, w - patch_w:],
    ]
    full_std = img_bgr.std()
    if full_std == 0:
        return 0.0
    corner_stds = [c.std() for c in corners]
    return float(max(corner_stds) / (full_std + 1e-6))


@st.cache_resource(show_spinner=False)
def _load_face_cascade() -> cv2.CascadeClassifier:
    """Load OpenCV's Haar cascade for frontal faces (bundled with OpenCV)."""
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(path)


def clean_slides(
    slide_paths: list[str],
    dup_threshold: int = 8,
    remove_faces: bool = True,
    remove_logos: bool = True,
    logo_threshold: float = 3.5,
) -> tuple[list[str], dict]:
    """
    Filter a list of slide images:
      1. Remove near-duplicates (pHash Hamming distance ≤ dup_threshold)
      2. Optionally remove slides that contain faces
      3. Optionally remove slides dominated by a watermark / logo

    Returns:
        kept   – sorted list of paths that passed all filters
        report – dict with counts for each removal reason
    """
    face_cascade = _load_face_cascade() if remove_faces else None

    kept: list[str] = []
    hashes: list[np.ndarray] = []
    report = {"duplicates": 0, "faces": 0, "logos": 0, "kept": 0}

    for path in slide_paths:
        img = cv2.imread(path)
        if img is None:
            continue

        ph = _phash(img)

        if any(_hamming(ph, h) <= dup_threshold for h in hashes):
            report["duplicates"] += 1
            continue

        if remove_faces and face_cascade is not None:
            if _has_face(img, face_cascade):
                report["faces"] += 1
                continue

        if remove_logos:
            if _logo_score(img) >= logo_threshold:
                report["logos"] += 1
                continue

        hashes.append(ph)
        kept.append(path)

    report["kept"] = len(kept)
    return sorted(kept), report
