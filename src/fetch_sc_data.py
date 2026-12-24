"""Fetch REAL Indian Supreme Court judgment PDFs + official metadata Parquet from AWS Open Data.

Public S3 bucket (NO AWS account needed):
  https://indian-supreme-court-judgments.s3.ap-south-1.amazonaws.com/

Structure:
  - metadata/parquet/year=YYYY/metadata.parquet
  - data/pdf/year=YYYY/english/<path>.pdf

Also supports `--synthetic-smoke N` ONLY for fast offline CI/pipeline smoke testing.
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests
from PIL import Image, ImageDraw, ImageFont

BUCKET_BASE = "https://indian-supreme-court-judgments.s3.ap-south-1.amazonaws.com"
LAND_KEYWORDS = re.compile(
    r"\b(land|acquisition|property|title|plot|survey|mutation|deed|possession|eviction|lease|revenue|tenancy|encroachment)\b",
    flags=re.IGNORECASE,
)


def _safe_str(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def _render_pdf_page1(pdf_bytes: bytes, out_png: Path, dpi: int = 180) -> bool:
    import fitz  # PyMuPDF

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        if len(doc) == 0:
            return False
        page = doc[0]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out_png))
        doc.close()
        return True
    except Exception as exc:
        print(f"[fetch_sc_data] PDF render failed for {out_png.name}: {exc}")
        return False


def _build_pdf_url(year: int, rel_path: str) -> List[str]:
    clean = rel_path.lstrip("/")
    candidates = [
        f"{BUCKET_BASE}/data/pdf/year={year}/english/{clean}",
        f"{BUCKET_BASE}/data/pdf/year={year}/{clean}",
        f"{BUCKET_BASE}/{clean}",
    ]
    if not clean.lower().endswith(".pdf"):
        candidates = [
            f"{BUCKET_BASE}/data/pdf/year={year}/english/{clean}.pdf",
            f"{BUCKET_BASE}/data/pdf/year={year}/{clean}.pdf",
        ] + candidates
    return candidates


def fetch_sc_judgments(
    years: List[int],
    output_dir: str | Path = "data/court_orders",
    max_per_year: int = 20,
    prefer_land_cases: bool = True,
    dpi: int = 180,
) -> Path:
    out_dir = Path(output_dir)
    img_dir = out_dir / "pages"
    pdf_dir = out_dir / "pdfs"
    img_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict] = []
    session = requests.Session()

    for year in years:
        meta_url = f"{BUCKET_BASE}/metadata/parquet/year={year}/metadata.parquet"
        print(f"[fetch_sc_data] Downloading metadata: {meta_url}")
        resp = session.get(meta_url, timeout=60)
        if resp.status_code != 200:
            print(f"[fetch_sc_data] Skipping year={year} (HTTP {resp.status_code})")
            continue

        df = pd.read_parquet(io.BytesIO(resp.content))
        # Filter to rows that have core metadata needed for automated ground truth
        for col in ("title", "petitioner", "respondent", "decision_date", "path"):
            if col not in df.columns:
                df[col] = ""

        df = df[
            df["title"].astype(str).str.len().gt(3)
            & df["decision_date"].astype(str).str.len().gt(4)
            & df["path"].astype(str).str.len().gt(3)
        ].copy()

        # Tag land/property disputes so we highlight high-impact cases alongside general SC orders
        combined_text = (df["title"].astype(str) + " " + df.get("description", pd.Series([""] * len(df))).astype(str))
        df["is_land_property"] = combined_text.apply(lambda t: bool(LAND_KEYWORDS.search(t)))

        if prefer_land_cases:
            land_df = df[df["is_land_property"]].head(max_per_year // 2)
            other_df = df[~df["is_land_property"]].head(max_per_year - len(land_df))
            picked = pd.concat([land_df, other_df], ignore_index=True)
        else:
            picked = df.head(max_per_year)

        count = 0
        for row_idx, row in picked.iterrows():
            rel_path = _safe_str(row["path"])
            case_id = _safe_str(row.get("case_id") or row.get("cnr") or f"sc_{year}_{row_idx}")
            safe_id = re.sub(r"[^A-Za-z0-9_\-]", "_", case_id)[:48]
            out_png = img_dir / f"{year}_{safe_id}.png"
            out_pdf = pdf_dir / f"{year}_{safe_id}.pdf"

            pdf_bytes: Optional[bytes] = None
            for url in _build_pdf_url(year, rel_path):
                try:
                    r = session.get(url, timeout=45)
                    if r.status_code == 200 and r.content[:4] == b"%PDF":
                        pdf_bytes = r.content
                        break
                except requests.RequestException:
                    continue

            if pdf_bytes is None:
                continue

            out_pdf.write_bytes(pdf_bytes)
            if not _render_pdf_page1(pdf_bytes, out_png, dpi=dpi):
                continue

            gt = {
                "case_title": _safe_str(row.get("title")),
                "petitioner": _safe_str(row.get("petitioner")),
                "respondent": _safe_str(row.get("respondent")),
                "decision_date": _safe_str(row.get("decision_date"))[:10],
                "cnr_or_case_no": _safe_str(row.get("cnr") or row.get("nc_display") or row.get("case_id")),
                "disposal_nature": _safe_str(row.get("disposal_nature")),
                "bench_judges": _safe_str(row.get("judge") or row.get("author_judge")),
            }

            manifest.append(
                {
                    "doc_id": f"sc_{year}_{safe_id}",
                    "year": int(year),
                    "era": "archival_scanned" if int(year) <= 1999 else "modern_control",
                    "source": "aws_indian_supreme_court_judgments",
                    "is_land_property": bool(row.get("is_land_property", False)),
                    "image_path": str(out_png),
                    "pdf_path": str(out_pdf),
                    "ground_truth": gt,
                }
            )
            count += 1

        print(f"[fetch_sc_data] Year {year}: saved {count} rendered SC court orders.")

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[fetch_sc_data] Total saved: {len(manifest)} -> {manifest_path}")
    return manifest_path


def generate_synthetic_smoke(output_dir: str | Path = "data/court_orders", n: int = 4) -> Path:
    """Offline synthetic smoke-test court order pages (NOT used for final evaluation!)."""
    out_dir = Path(output_dir)
    img_dir = out_dir / "pages"
    img_dir.mkdir(parents=True, exist_ok=True)
    samples = [
        {
            "title": "ABC Pvt. Ltd. vs. Union of India",
            "petitioner": "ABC Pvt. Ltd.",
            "respondent": "Union of India",
            "decision_date": "2024-03-15",
            "cnr": "SCIN010012342024",
            "disposal_nature": "Dismissed",
            "judge": "Justice A. Kumar, Justice R. Sharma",
        },
        {
            "title": "Ramesh Rao vs. State of Karnataka",
            "petitioner": "Ramesh Rao",
            "respondent": "State of Karnataka",
            "decision_date": "2023-11-08",
            "cnr": "SCIN010045672023",
            "disposal_nature": "Allowed",
            "judge": "Justice V. Nair, Justice S. Verma",
        },
        {
            "title": "Kiran Housing Trust vs. Municipal Corp.",
            "petitioner": "Kiran Housing Trust",
            "respondent": "Municipal Corp.",
            "decision_date": "2022-07-21",
            "cnr": "SCIN010089102022",
            "disposal_nature": "Partly Allowed",
            "judge": "Justice M. Patel, Justice K. Reddy",
        },
        {
            "title": "Mehta Exports vs. Collector of Customs",
            "petitioner": "Mehta Exports",
            "respondent": "Collector of Customs",
            "decision_date": "2021-02-10",
            "cnr": "SCIN010022112021",
            "disposal_nature": "Disposed of",
            "judge": "Justice D. Joshi, Justice P. Sen",
        },
    ][:n]

    try:
        font = ImageFont.truetype("arial.ttf", 22)
        bold = ImageFont.truetype("arial.ttf", 28)
    except OSError:
        font = ImageFont.load_default()
        bold = font

    manifest = []
    for i, s in enumerate(samples):
        img = Image.new("RGB", (1024, 1320), (252, 251, 248))
        draw = ImageDraw.Draw(img)
        draw.text((220, 60), "SUPREME COURT OF INDIA", fill=(15, 15, 15), font=bold)
        draw.text((120, 120), f"CNR / Case No.: {s['cnr']}", fill=(20, 20, 20), font=font)
        draw.text((120, 170), f"Decision Date: {s['decision_date']}", fill=(20, 20, 20), font=font)
        draw.text((120, 220), f"Bench: {s['judge']}", fill=(20, 20, 20), font=font)
        draw.text((120, 290), s["title"], fill=(10, 10, 10), font=bold)
        draw.text((120, 360), f"Petitioner: {s['petitioner']}", fill=(25, 25, 25), font=font)
        draw.text((120, 410), f"Respondent: {s['respondent']}", fill=(25, 25, 25), font=font)
        draw.text((120, 520), "ORDER", fill=(15, 15, 15), font=bold)
        draw.text(
            (120, 590),
            "Heard learned counsel for the parties. Upon examining the\n"
            "record, the appeal is hereby decided in terms of this order.",
            fill=(30, 30, 30),
            font=font,
        )
        draw.text((120, 960), f"Result / Disposal: {s['disposal_nature']}", fill=(15, 15, 15), font=bold)
        draw.text((640, 1100), "[Signed / Court Seal]", fill=(40, 40, 40), font=font)

        out_png = img_dir / f"smoke_{i}.png"
        img.save(out_png)
        manifest.append(
            {
                "doc_id": f"smoke_{i}",
                "year": int(s["decision_date"][:4]),
                "source": "synthetic_smoke_only",
                "is_land_property": i in (1, 2),
                "image_path": str(out_png),
                "pdf_path": "",
                "ground_truth": {
                    "case_title": s["title"],
                    "petitioner": s["petitioner"],
                    "respondent": s["respondent"],
                    "decision_date": s["decision_date"],
                    "cnr_or_case_no": s["cnr"],
                    "disposal_nature": s["disposal_nature"],
                    "bench_judges": s["judge"],
                },
            }
        )

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[fetch_sc_data] Wrote {len(manifest)} offline smoke docs -> {manifest_path}")
    return manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch Indian Supreme Court judgments from AWS Open Data.")
    parser.add_argument("--years", type=int, nargs="+", default=[1955, 1965, 1975, 1985, 1995, 2024])
    parser.add_argument("--max-per-year", type=int, default=12)
    parser.add_argument("--output-dir", type=str, default="data/court_orders")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--synthetic-smoke", type=int, default=0, help="Offline smoke test only (no S3).")
    args = parser.parse_args()

    if args.synthetic_smoke > 0:
        generate_synthetic_smoke(args.output_dir, n=args.synthetic_smoke)
    else:
        fetch_sc_judgments(args.years, output_dir=args.output_dir, max_per_year=args.max_per_year, dpi=args.dpi)
