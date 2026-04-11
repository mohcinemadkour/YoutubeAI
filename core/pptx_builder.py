"""Build 16:9 PowerPoint files from slide images, with optional speaker notes."""
import io

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

_SLIDE_W = Inches(13.333)
_SLIDE_H = Inches(7.5)


def _base_presentation() -> tuple[Presentation, object]:
    """Create a blank 16:9 Presentation and return (prs, blank_layout)."""
    prs = Presentation()
    prs.slide_width = _SLIDE_W
    prs.slide_height = _SLIDE_H
    return prs, prs.slide_layouts[6]


def _add_full_bleed_slide(prs: Presentation, blank_layout, img_buf: io.BytesIO, slide_num: int):
    """Add one full-bleed slide with a small page number to prs."""
    slide = prs.slides.add_slide(blank_layout)

    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = RGBColor(255, 255, 255)

    slide.shapes.add_picture(img_buf, left=0, top=0, width=_SLIDE_W, height=_SLIDE_H)

    txBox = slide.shapes.add_textbox(Inches(12.6), Inches(7.15), Inches(0.6), Inches(0.25))
    tf = txBox.text_frame
    tf.text = str(slide_num)
    run = tf.paragraphs[0].runs[0]
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(160, 160, 160)

    return slide


def create_pptx_with_notes(slide_items: list[dict]) -> bytes:
    """
    Build a clean 16:9 PPTX with speaker notes in the notes pane.
    slide_items: list of {"path": str, "notes": str} in presentation order.
    """
    prs, blank_layout = _base_presentation()

    for i, item in enumerate(slide_items):
        img_pil = Image.open(item["path"]).convert("RGB")
        img_pil = img_pil.resize((1920, 1080), Image.LANCZOS)
        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=95)
        buf.seek(0)

        slide = _add_full_bleed_slide(prs, blank_layout, buf, i + 1)

        notes_text = item.get("notes", "")
        if notes_text:
            slide.notes_slide.notes_text_frame.text = notes_text

    out = io.BytesIO()
    prs.save(out)
    out.seek(0)
    return out.read()


def create_pptx(slide_paths: list[str], title: str = "") -> bytes:
    """Build a clean 16:9 PPTX without speaker notes (original simple version)."""
    prs, blank_layout = _base_presentation()

    for i, img_path in enumerate(slide_paths):
        img_pil = Image.open(img_path).convert("RGB")
        img_pil = img_pil.resize((1920, 1080), Image.LANCZOS)
        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=95)
        buf.seek(0)

        _add_full_bleed_slide(prs, blank_layout, buf, i + 1)

    out = io.BytesIO()
    prs.save(out)
    out.seek(0)
    return out.read()
