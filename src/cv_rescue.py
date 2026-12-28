"""Stage 1: Fast, adaptive CV pre-read rescue for scanned/degraded Indian court orders.

Key principle: NEVER degrade an already crisp scan. Measure image quality first
(sharpness, skew angle, contrast, colored stamp ink ratio) and apply only the
enhancements that the page actually needs.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class ImageQualityReport:
    width: int
    height: int
    blur_score: float          # Laplacian variance (lower = blurrier)
    skew_angle_deg: float      # Estimated page rotation angle
    contrast_std: float        # Grayscale pixel std dev (lower = washed out/faded)
    stamp_ink_ratio: float     # Fraction of strong red/blue stamp pixels
    is_blurry: bool
    is_skewed: bool
    is_low_contrast: bool
    has_heavy_stamp: bool

    def needs_rescue(self) -> bool:
        return self.is_skewed or self.is_low_contrast or self.has_heavy_stamp

    def to_dict(self) -> Dict:
        return asdict(self)


def pil_to_bgr(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate dominant text-line skew in degrees using minAreaRect on dark ink."""
    inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    # Connect characters horizontally into text lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(inv, kernel, iterations=1)
    coords = np.column_stack(np.where(dilated > 0))
    if len(coords) < 500:
        return 0.0
    # Subsample if huge to keep CPU latency tiny
    if len(coords) > 25000:
        idx = np.linspace(0, len(coords) - 1, 25000, dtype=int)
        coords = coords[idx]
    rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
    angle = rect[-1]
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    # Guard against wild mis-estimates on sparse pages
    return float(angle) if abs(angle) <= 20.0 else 0.0


def rotate_image(bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = bgr.shape[:2]
    center = (w // 2, h // 2)
    mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def estimate_stamp_ratio(bgr: np.ndarray, sat_min: int = 70) -> float:
    """Fraction of pixels matching typical Indian court blue/red/purple rubber stamps."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hue = hsv[:, :, 0]
    colored = (sat >= sat_min) & (val >= 40) & (val <= 245)
    red = colored & ((hue <= 12) | (hue >= 165))
    blue_purple = colored & (hue >= 90) & (hue <= 155)
    stamp_mask = red | blue_purple
    return float(np.mean(stamp_mask))


def estimate_colored_ink_share(bgr: np.ndarray, sat_min: int = 65) -> float:
    """Share of paper-relative ink that is red/blue/purple rather than dark neutral text.

    A rubber stamp overlapping black printed text has low-to-moderate share (~0.05-0.48),
    whereas single-color red/blue-printed tickets/forms (e.g., TNSTC) are ~0.75-1.00.
    Uses local median background (>135) so dark outer scan borders never skew the ratio.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(gray, 31)
    on_paper = bg > 135
    if int(np.sum(on_paper)) < 100:
        return 1.0
    is_red = ((hue <= 14) | (hue >= 162)) & (sat >= sat_min) & (val > 40)
    is_blue = (hue >= 90) & (hue <= 155) & (sat >= sat_min) & (val > 40)
    colored_ink = (is_red | is_blue) & on_paper
    dark_neutral_ink = (sat < 55) & ((bg.astype(np.int16) - gray.astype(np.int16)) > 45) & on_paper
    total_ink = int(np.sum(colored_ink)) + int(np.sum(dark_neutral_ink))
    if total_ink == 0:
        return 0.0
    return float(np.sum(colored_ink)) / float(total_ink)


def assess_quality(
    img: Image.Image,
    blur_threshold: float = 120.0,
    skew_threshold: float = 1.2,
    contrast_threshold: float = 15.0,
    stamp_sat_min: int = 70,
    stamp_ratio_trigger: float = 0.008,
    stamp_ratio_max: float = 0.18,
    stamp_ink_share_max: float = 0.60,
) -> ImageQualityReport:
    bgr = pil_to_bgr(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    skew_angle = estimate_skew_angle(gray)
    contrast_std = float(np.std(gray))
    stamp_ratio = estimate_stamp_ratio(bgr, sat_min=stamp_sat_min)
    is_probable_stamp = stamp_ratio_trigger <= stamp_ratio <= stamp_ratio_max
    if is_probable_stamp:
        # Guard: never classify full-page colored-print tickets/stationery as a rubber stamp
        colored_share = estimate_colored_ink_share(bgr, sat_min=max(stamp_sat_min - 5, 45))
        is_probable_stamp = colored_share <= stamp_ink_share_max
    return ImageQualityReport(
        width=bgr.shape[1],
        height=bgr.shape[0],
        blur_score=round(blur_score, 2),
        skew_angle_deg=round(skew_angle, 2),
        contrast_std=round(contrast_std, 2),
        stamp_ink_ratio=round(stamp_ratio, 5),
        is_blurry=blur_score < blur_threshold,
        is_skewed=abs(skew_angle) >= skew_threshold,
        is_low_contrast=contrast_std < contrast_threshold,
        has_heavy_stamp=is_probable_stamp,
    )


def suppress_colored_stamps(bgr: np.ndarray, sat_min: int = 65) -> np.ndarray:
    """Suppress blue/red/purple rubber stamp ink so black printed/typed text pops cleanly."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    is_red = ((hue <= 14) | (hue >= 162)) & (sat >= sat_min)
    is_blue = (hue >= 90) & (hue <= 155) & (sat >= sat_min)
    stamp_mask = is_red | is_blue

    # Use grayscale luminance boosted on stamp pixels (pushing colored ink toward paper white)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Also keep very dark pixels (overlap where black ink sits under stamp)
    pure_stamp = stamp_mask & (val > 85)
    out = gray.copy()
    out[pure_stamp] = 248
    out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(out)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def normalize_illumination(bgr: np.ndarray) -> np.ndarray:
    """Remove uneven photocopy shadows / yellowed archival paper tint."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Large morphological closing approximates background illumination
    bg = cv2.medianBlur(gray, 31)
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=245)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(norm)
    return cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)


def estimate_paper_brightness(bgr: np.ndarray) -> float:
    """Median brightness of the document paper interior (ignores dark outer camera borders)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    paper_mask = gray > 90
    if float(np.mean(paper_mask)) < 0.20:
        return 255.0
    bg = cv2.medianBlur(gray, 31)
    vals = bg[paper_mask]
    return float(np.median(vals)) if len(vals) else 255.0


def enhance_color_clahe(bgr: np.ndarray, clip_limit: float = 1.8) -> np.ndarray:
    """Color-preserving local contrast enhancement (LAB L-channel CLAHE + soft highlight stretch).

    Unlike grayscale Ben Graham subtraction (which destroys ink color and turns white paper flat gray),
    this brightens dim paper & sharpens faint red/blue/black ink while preserving original ink hues.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    # Gently stretch dim paper background toward crisp white without clipping dark outer borders
    paper_vals = l_ch[l_ch > 90]
    if len(paper_vals) > 500:
        p_hi = float(np.percentile(paper_vals, 95))
        if 120.0 < p_hi < 238.0:
            scale = min(246.0 / p_hi, 1.45)
            l_ch = np.clip(l_ch.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge([l_enh, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def unsharp_light(bgr: np.ndarray) -> np.ndarray:
    """Mild sharpening for slightly blurred scans without blowing up noise."""
    blur = cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(bgr, 1.45, blur, -0.45, 0)


def rescue_image(
    img: Image.Image,
    cfg: Dict | None = None,
    force_stamp_suppress: bool = False,
) -> Tuple[Image.Image, ImageQualityReport, List[str]]:
    """Run adaptive Stage-1 CV rescue. Returns (rescued_pil, report, actions_applied)."""
    cfg = cfg or {}
    report = assess_quality(
        img,
        blur_threshold=cfg.get("blur_laplacian_threshold", 120.0),
        skew_threshold=cfg.get("skew_angle_threshold", 1.2),
        contrast_threshold=cfg.get("contrast_std_threshold", 15.0),
        stamp_sat_min=cfg.get("stamp_saturation_min", 70),
        stamp_ratio_trigger=cfg.get("stamp_area_ratio_trigger", 0.008),
        stamp_ratio_max=cfg.get("stamp_area_ratio_max", 0.18),
        stamp_ink_share_max=cfg.get("stamp_ink_share_max", 0.60),
    )

    bgr = pil_to_bgr(img)
    actions: List[str] = []

    if report.is_skewed:
        bgr = rotate_image(bgr, report.skew_angle_deg)
        actions.append(f"deskew({report.skew_angle_deg:+.1f}deg)")

    if force_stamp_suppress or report.has_heavy_stamp:
        bgr = suppress_colored_stamps(bgr, sat_min=cfg.get("stamp_saturation_min", 65))
        actions.append("stamp_suppress")
    elif report.is_low_contrast:
        bgr = normalize_illumination(bgr)
        actions.append("illumination_clahe")
    elif estimate_paper_brightness(bgr) < cfg.get("dim_paper_luma_threshold", 215.0):
        # Mobile photos with dark outer borders fool global contrast_std; lift dim paper in LAB L-channel
        # while keeping red/blue/black ink colors 100% intact.
        bgr = enhance_color_clahe(bgr, clip_limit=cfg.get("color_clahe_clip_limit", 1.8))
        actions.append("color_clahe")

    if report.is_blurry and report.blur_score >= cfg.get("abstain_blur_threshold", 12.0):
        # Only lightly sharpen moderately blurry pages; ultra-blurry pages should trigger abstention
        bgr = unsharp_light(bgr)
        actions.append("mild_unsharp")

    if not actions:
        actions.append("passthrough_clean")

    return bgr_to_pil(bgr), report, actions


def crop_band(
    img: Image.Image,
    top_frac: float,
    bottom_frac: float,
    left_frac: float = 0.0,
    right_frac: float = 1.0,
    upscale: float = 1.8,
) -> Image.Image:
    """Crop a relative page region and upscale it so small text fills more VLM tokens."""
    w, h = img.size
    box = (
        max(0, int(w * left_frac)),
        max(0, int(h * top_frac)),
        min(w, int(w * right_frac)),
        min(h, int(h * bottom_frac)),
    )
    cropped = img.crop(box)
    if upscale > 1.0:
        nw = min(int(cropped.width * upscale), 2048)
        nh = min(int(cropped.height * upscale), 2048)
        cropped = cropped.resize((nw, nh), Image.Resampling.BICUBIC)
    return cropped


def make_stamp_suppressed_crop(
    img: Image.Image,
    top_frac: float,
    bottom_frac: float,
    left_frac: float = 0.0,
    right_frac: float = 1.0,
    upscale: float = 1.8,
) -> Image.Image:
    """Zoom into a doubtful band AND suppress colored rubber-stamp ink."""
    band = crop_band(img, top_frac, bottom_frac, left_frac, right_frac, upscale=upscale)
    bgr = suppress_colored_stamps(pil_to_bgr(band))
    return bgr_to_pil(bgr)
