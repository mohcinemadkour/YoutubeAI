"""Claude vision helpers: slide classification and speaker-note generation."""
import base64
import io

from PIL import Image

from .config import _ANTHROPIC_AVAILABLE, _anthropic_mod  # noqa: F401 — re-exported

__all__ = [
    "_ANTHROPIC_AVAILABLE",
    "_anthropic_mod",
    "_img_to_b64",
    "claude_classify_slide",
    "claude_speaker_notes",
]


def _img_to_b64(image_path: str, max_px: int = 1024) -> str:
    """Resize image to max_px on longest side and return a base64 JPEG string."""
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((max_px, max_px), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


def claude_classify_slide(client, image_path: str) -> str:
    """
    Ask Claude to classify a slide image.
    Returns one of: 'content_slide' | 'face_shot' | 'logo_screen' | 'transition'
    """
    b64 = _img_to_b64(image_path)
    msg = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=15,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                },
                {
                    "type": "text",
                    "text": (
                        "Classify this image as exactly one of these four categories:\n"
                        "- content_slide : a presentation slide with text, diagrams, code, or charts\n"
                        "- face_shot     : a camera view of a person speaking (webcam / presenter)\n"
                        "- logo_screen   : a logo, title card, intro/outro, or near-blank frame\n"
                        "- transition    : a blurry or mid-transition frame\n\n"
                        "Reply with ONLY the category name, nothing else."
                    ),
                },
            ],
        }],
    )
    result = msg.content[0].text.strip().lower()
    for label in ("content_slide", "face_shot", "logo_screen", "transition"):
        if label in result:
            return label
    return "content_slide"


def claude_speaker_notes(
    client, image_path: str, spoken_text: str, slide_num: int
) -> str:
    """
    Given a slide image and the spoken transcript during that slide,
    ask Claude to produce rich, illustrated speaker notes.
    """
    b64 = _img_to_b64(image_path)
    prompt = (
        f"You are preparing detailed speaker notes for slide {slide_num} of a presentation.\n\n"
        f"What the speaker said during this slide:\n\"\"\"\n{spoken_text}\n\"\"\"\n\n"
        "Looking at the slide image and the spoken words, write comprehensive speaker notes that:\n"
        "1. Summarise the key point(s) of this slide in one sentence\n"
        "2. Expand each bullet/concept visible on the slide with 1-2 sentences of explanation\n"
        "3. Capture any important examples, numbers, or anecdotes the speaker mentioned\n"
        "4. Add a 'Transition:' line suggesting how to move to the next slide\n\n"
        "Use plain text with clear section labels. Be detailed and illustrative."
    )
    msg = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=700,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                },
                {"type": "text", "text": prompt},
            ],
        }],
    )
    return msg.content[0].text.strip()
