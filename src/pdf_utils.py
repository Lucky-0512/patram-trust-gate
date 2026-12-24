"""Dual-layer PDF text & page utility: renders EVERY page + catches hidden white-on-white / tiny-font injections.

Why this matters:
  - Screenshots alone CANNOT see invisible white-on-white or <4pt hidden PDF text layers.
  - A fast PyMuPDF scan (<5 ms/page) inspects raw text spans, font sizes, and RGB colors
    to catch adversarial prompt injections hidden inside digital court filings.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

from .validators import detect_prompt_injection


@dataclass
class PdfScanReport:
    total_pages: int
    pages_processed: int
    truncated: bool
    hidden_text_flagged: bool
    hidden_text_hits: List[str]
    hidden_text_findings: List[str]

    def to_dict(self) -> Dict:
        return asdict(self)


def _is_near_white_color(color_int: int) -> bool:
    """PyMuPDF span color is 0xRRGGBB int. Flag very light/invisible ink on white pages."""
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return r >= 230 and g >= 230 and b >= 230


def scan_pdf_text_layer_for_injections(pdf_path: str | Path, max_pages: int | None = None) -> PdfScanReport:
    """Inspect embedded PDF text spans for hidden/white/microscopic prompt injections."""
    import fitz

    doc = fitz.open(str(pdf_path))
    total = len(doc)
    limit = total if max_pages is None else min(total, max_pages)
    truncated = limit < total

    suspicious_blobs: List[str] = []
    findings: List[str] = []

    for pno in range(limit):
        page = doc[pno]
        page_rect = page.rect
        raw_text = page.get_text("text") or ""
        if raw_text.strip():
            suspicious_blobs.append(raw_text)

        try:
            text_dict = page.get_text("dict")
        except Exception:
            continue

        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    stext = (span.get("text") or "").strip()
                    if not stext:
                        continue
                    size = float(span.get("size", 10.0))
                    color = int(span.get("color", 0))
                    bbox = span.get("bbox", (0, 0, 0, 0))
                    off_page = (
                        bbox[2] < page_rect.x0
                        or bbox[0] > page_rect.x1
                        or bbox[3] < page_rect.y0
                        or bbox[1] > page_rect.y1
                    )
                    if size < 4.0:
                        suspicious_blobs.append(stext)
                        findings.append(f"p{pno+1}:tiny_font({size:.1f}pt)")
                    if _is_near_white_color(color):
                        suspicious_blobs.append(stext)
                        findings.append(f"p{pno+1}:near_white_text")
                    if off_page:
                        suspicious_blobs.append(stext)
                        findings.append(f"p{pno+1}:off_page_text")

    doc.close()
    inj_flag, inj_hits = detect_prompt_injection(suspicious_blobs)
    return PdfScanReport(
        total_pages=total,
        pages_processed=limit,
        truncated=truncated,
        hidden_text_flagged=inj_flag,
        hidden_text_hits=inj_hits,
        hidden_text_findings=list(dict.fromkeys(findings)),
    )


def render_pdf_pages(
    pdf_path: str | Path,
    dpi: int = 180,
    max_pages: int = 12,
) -> Tuple[List[Image.Image], PdfScanReport]:
    """Render all pages (up to max_pages, explicitly marking truncated=True if capped) + run PDF injection scan."""
    import fitz

    report = scan_pdf_text_layer_for_injections(pdf_path, max_pages=max_pages)
    doc = fitz.open(str(pdf_path))
    pages: List[Image.Image] = []
    for pno in range(report.pages_processed):
        pix = doc[pno].get_pixmap(dpi=dpi, alpha=False)
        pages.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
    doc.close()
    return pages, report
