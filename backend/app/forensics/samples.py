import io
import math
from typing import Dict

from PIL import Image, ImageDraw


def _build_authentic_sample() -> bytes:
    img = Image.new("RGB", (512, 340), "#E6DFD3")
    d = ImageDraw.Draw(img)
    # Sky & horizon gradient bands + crisp architectural blocks with subtle natural sensor grain
    for y in range(180):
        c = int(225 - y * 0.25)
        d.line([0, y, 512, y], fill=(c - 8, c - 4, c))
    d.rectangle([0, 180, 512, 340], fill="#6C675F")
    d.rectangle([70, 95, 220, 240], fill="#C9C0B2", outline="#1A1A1C", width=2)
    d.rectangle([260, 120, 440, 240], fill="#A59C8E", outline="#1A1A1C", width=2)
    d.text((24, 20), "PRESS ARCHIVE CAPTURE · NATURAL EXPOSURE", fill="#1A1A1C")

    # Add Camera EXIF Make/Model
    exif = img.getexif()
    exif[0x010F] = "Canon"
    exif[0x0110] = "EOS R6 Mark II"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=94, exif=exif)
    return buf.getvalue()


def _build_morphed_sample() -> bytes:
    # Start from authentic JPEG saved at lower quality, then splice a textured high-contrast patch
    base = Image.open(io.BytesIO(_build_authentic_sample())).convert("RGB")
    buf1 = io.BytesIO()
    base.save(buf1, format="JPEG", quality=62)
    buf1.seek(0)
    recompressed = Image.open(buf1).convert("RGB")

    d = ImageDraw.Draw(recompressed)
    # Spliced/morphed patch with fine high-frequency detail & Photoshop EXIF tag
    d.rectangle([175, 110, 355, 235], fill="#C8102E", outline="#F2EDE4", width=3)
    for px_y in range(125, 225, 8):
        d.line([185, px_y, 345, px_y], fill="#0B0B0C", width=2)
    d.text((192, 165), "SPLICED OBJECT REGION", fill="#F2EDE4")

    exif = recompressed.getexif()
    exif[0x0131] = "Adobe Photoshop 25.4 (Windows)"
    out = io.BytesIO()
    recompressed.save(out, format="JPEG", quality=98, exif=exif)
    return out.getvalue()


def _build_ai_sample() -> bytes:
    # Synthetic periodic interference texture + PNG generative metadata chunk
    from PIL import PngImagePlugin

    img = Image.new("RGB", (512, 340))
    px = img.load()
    for y in range(340):
        for x in range(512):
            r = int(128 + 60 * math.sin(x * 0.08) * math.cos(y * 0.08))
            g = int(122 + 55 * math.sin((x + y) * 0.06))
            b = int(134 + 62 * math.cos(x * 0.11))
            px[x, y] = (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))

    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "editorial street scene, 8k, Stable Diffusion XL, Steps: 30, CFG scale: 7")
    out = io.BytesIO()
    img.save(out, format="PNG", pnginfo=meta)
    return out.getvalue()


SAMPLE_REGISTRY: Dict[str, Dict] = {
    "authentic": {
        "id": "authentic",
        "label": "Sample 01 · Authentic Camera Capture",
        "filename": "press_capture_canon.jpg",
        "mime": "image/jpeg",
        "description": "Single-pass JPEG with Canon EXIF and uniform compression history.",
    },
    "morphed": {
        "id": "morphed",
        "label": "Sample 02 · Morphed / Spliced Composite",
        "filename": "spliced_composite.jpg",
        "mime": "image/jpeg",
        "description": "Double-compressed image with a pasted high-contrast region and editor EXIF.",
    },
    "ai_generated": {
        "id": "ai_generated",
        "label": "Sample 03 · AI-Generated Synthetic Image",
        "filename": "sdxl_synthetic.png",
        "mime": "image/png",
        "description": "Synthetic periodic texture with Stable Diffusion metadata chunk.",
    },
}


def get_sample_bytes(sample_id: str) -> bytes:
    if sample_id == "authentic":
        return _build_authentic_sample()
    if sample_id == "morphed":
        return _build_morphed_sample()
    if sample_id == "ai_generated":
        return _build_ai_sample()
    raise KeyError(sample_id)
