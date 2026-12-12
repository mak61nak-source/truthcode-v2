import base64
from dataclasses import dataclass
import hashlib
import io
import math
from typing import Any, Dict, List

from PIL import ExifTags, Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None


EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "gimp",
    "lightroom",
    "picsart",
    "snapseed",
    "canva",
    "affinity",
    "pixelmator",
)

AI_METADATA_KEYWORDS = (
    "stable diffusion",
    "midjourney",
    "dall-e",
    "dalle",
    "comfyui",
    "automatic1111",
    "novelai",
    "firefly",
    "imagen",
    "flux",
    "parameters",
)


@dataclass
class ForensicSignals:
    width: int
    height: int
    img_format: str
    sha256: str
    ela_mean: float
    ela_max: float
    ela_spatial_disparity: float
    noise_disparity: float
    high_freq_ratio: float
    color_correlation: float
    metadata_flags: List[str]
    exif_summary: Dict[str, str]
    ela_image_b64: str
    localization_image_b64: str
    bounding_boxes: List[Dict[str, Any]]


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def _get_pixels(img: Image.Image) -> List[Any]:
    return list(getattr(img, "get_flattened_data", img.getdata)())


def _extract_metadata(img: Image.Image) -> tuple[Dict[str, str], List[str]]:
    summary: Dict[str, str] = {}
    flags: List[str] = []

    # Check PNG info chunks (Stable Diffusion / ComfyUI / Midjourney often embed prompt parameters)
    for k, v in (img.info or {}).items():
        ks = str(k)
        vs = str(v)
        if ks.lower() in ("parameters", "prompt", "workflow", "comment", "software", "description"):
            summary[ks] = vs[:180]
            low = f"{ks} {vs}".lower()
            if any(tok in low for tok in AI_METADATA_KEYWORDS):
                flags.append(f"Generative AI metadata chunk detected ({ks})")
            if any(tok in low for tok in EDITING_SOFTWARE_KEYWORDS):
                flags.append(f"Image editor tag detected ({ks}: {vs[:60]})")

    try:
        raw_exif = img.getexif()
        if raw_exif:
            for tag_id, val in raw_exif.items():
                name = str(ExifTags.TAGS.get(tag_id, tag_id))
                sval = str(val).strip()
                if sval and name in ("Make", "Model", "Software", "DateTime", "DateTimeOriginal", "Artist"):
                    summary[name] = sval[:120]
                    low = sval.lower()
                    if name == "Software":
                        if any(tok in low for tok in EDITING_SOFTWARE_KEYWORDS):
                            flags.append(f"Editing software signature in EXIF: {sval}")
                        if any(tok in low for tok in AI_METADATA_KEYWORDS):
                            flags.append(f"AI tool signature in EXIF: {sval}")
    except Exception:
        pass

    if "Make" not in summary and "Model" not in summary:
        flags.append("No camera Make/Model EXIF tags (stripped or non-camera origin)")

    return summary, flags


def extract_forensic_signals(image_bytes: bytes) -> ForensicSignals:
    sha256 = hashlib.sha256(image_bytes).hexdigest()
    with Image.open(io.BytesIO(image_bytes)) as opened:
        img_format = opened.format or "UNKNOWN"
        exif_summary, metadata_flags = _extract_metadata(opened)
        rgb = opened.convert("RGB")
        w, h = rgb.size

    # 1. Error Level Analysis (JPEG recompression at quality 90)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    with Image.open(buf) as recomp:
        recomp_rgb = recomp.convert("RGB")

    diff = ImageChops.difference(rgb, recomp_rgb)
    diff_gray = diff.convert("L")
    ela_vals = _get_pixels(diff_gray)
    ela_mean = sum(ela_vals) / max(1, len(ela_vals))
    ela_max = float(max(ela_vals)) if ela_vals else 0.0

    # Amplify ELA for clear forensic inspection
    extrema = diff.getextrema()
    max_ch = max([ex[1] for ex in extrema] + [1])
    scale = min(255.0 / max_ch, 16.0)
    ela_vis = ImageEnhance.Brightness(diff).enhance(scale)

    # 2. Spatial block anomaly scan (10x10 grid) for localized morph/splice detection
    grid = 10
    cw = max(1, w // grid)
    ch = max(1, h // grid)
    cell_means: List[float] = []
    cell_coords: List[tuple[int, int, int, int, float]] = []

    highpass = rgb.convert("L").filter(ImageFilter.FIND_EDGES)
    noise_cell_means: List[float] = []

    for gy in range(grid):
        for gx in range(grid):
            x0, y0 = gx * cw, gy * ch
            x1, y1 = min(w, x0 + cw), min(h, y0 + ch)
            c_vals = _get_pixels(diff_gray.crop((x0, y0, x1, y1)))
            cm = sum(c_vals) / max(1, len(c_vals))
            cell_means.append(cm)
            cell_coords.append((x0, y0, x1, y1, cm))

            n_vals = _get_pixels(highpass.crop((x0, y0, x1, y1)))
            noise_cell_means.append(sum(n_vals) / max(1, len(n_vals)))

    avg_cell = sum(cell_means) / max(1, len(cell_means))
    std_cell = math.sqrt(sum((v - avg_cell) ** 2 for v in cell_means) / max(1, len(cell_means)))
    ela_spatial_disparity = round(std_cell / max(1.0, avg_cell), 4)

    avg_noise = sum(noise_cell_means) / max(1, len(noise_cell_means))
    std_noise = math.sqrt(sum((v - avg_noise) ** 2 for v in noise_cell_means) / max(1, len(noise_cell_means)))
    noise_disparity = round(std_noise / max(1.0, avg_noise), 4)

    # Highlight localized cells where JPEG ELA residual spikes above uniform background
    ela_thresh = max(avg_cell + 1.25 * std_cell, avg_cell * 1.45 + 0.35)
    localized_img = rgb.copy()
    draw = ImageDraw.Draw(localized_img)
    boxes: List[Dict[str, Any]] = []
    if ela_spatial_disparity >= 0.55:
        for x0, y0, x1, y1, cm in cell_coords:
            if cm >= ela_thresh:
                boxes.append(
                    {
                        "x": x0,
                        "y": y0,
                        "width": x1 - x0,
                        "height": y1 - y0,
                        "ela_intensity": round(cm, 2),
                        "label": "COMPRESSION / SPLICE ANOMALY",
                    }
                )
                draw.rectangle([x0, y0, x1, y1], outline="#C8102E", width=3)

    # 3. High-frequency spectral ratio (FFT if numpy available, else Laplacian edge ratio)
    if np is not None:
        arr = np.asarray(rgb.resize((224, 224)).convert("L"), dtype=np.float32)
        fshift = np.fft.fftshift(np.fft.fft2(arr))
        mag = np.log1p(np.abs(fshift))
        cy, cx = 112, 112
        yy, xx = np.ogrid[:224, :224]
        radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        high_mask = radius > 56
        total_energy = float(np.sum(mag)) or 1.0
        high_freq_ratio = round(float(np.sum(mag[high_mask])) / total_energy, 4)
    else:
        hp_vals = _get_pixels(rgb.resize((224, 224)).convert("L").filter(ImageFilter.FIND_EDGES))
        high_freq_ratio = round(min(1.0, (sum(hp_vals) / max(1, len(hp_vals))) / 64.0), 4)

    # 4. RGB channel correlation (synthetic images often show unusually high/uniform channel smoothness)
    small = rgb.resize((128, 128))
    px = _get_pixels(small)
    r_vals = [p[0] for p in px]
    g_vals = [p[1] for p in px]
    mr = sum(r_vals) / len(r_vals)
    mg = sum(g_vals) / len(g_vals)
    num = sum((a - mr) * (b - mg) for a, b in zip(r_vals, g_vals))
    den = math.sqrt(sum((a - mr) ** 2 for a in r_vals) * sum((b - mg) ** 2 for b in g_vals)) or 1.0
    color_correlation = round(abs(num / den), 4)

    return ForensicSignals(
        width=w,
        height=h,
        img_format=img_format,
        sha256=sha256,
        ela_mean=round(ela_mean, 3),
        ela_max=round(ela_max, 2),
        ela_spatial_disparity=ela_spatial_disparity,
        noise_disparity=noise_disparity,
        high_freq_ratio=high_freq_ratio,
        color_correlation=color_correlation,
        metadata_flags=metadata_flags,
        exif_summary=exif_summary,
        ela_image_b64=_img_to_b64(ela_vis),
        localization_image_b64=_img_to_b64(localized_img),
        bounding_boxes=boxes[:16],
    )
