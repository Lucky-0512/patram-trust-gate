"""Fetch public historical Indian Land Revenue Settlement / District Gazetteer scans from Internet Archive (DLI).

These are genuinely degraded, legacy-scanned public government documents (yellowed paper,
low-DPI microfilm, dense acreage/revenue tables, archaic terms like fasli/jamabandi/tehsil).
Creates an un-labeled page manifest ready for quick manual ground-truth verification (~20-30 rows/fields).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import requests

IA_SEARCH_URL = "https://archive.org/advancedsearch.php"


def search_ia_items(query: str, rows: int = 5) -> List[Dict]:
    params = {
        "q": f'({query}) AND mediatype:texts AND format:"Text PDF"',
        "fl[]": ["identifier", "title", "year", "downloads"],
        "rows": rows,
        "page": 1,
        "output": "json",
        "sort[]": "downloads desc",
    }
    resp = requests.get(IA_SEARCH_URL, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json().get("response", {}).get("docs", [])


def download_and_render_ia_pages(
    query: str = '"land revenue settlement" India OR "district gazetteer" India',
    output_dir: str | Path = "data/land_archive",
    max_items: int = 3,
    pages_per_item: int = 5,
    start_page_offset: int = 10,
    dpi: int = 180,
) -> Path:
    import fitz  # PyMuPDF

    out_dir = Path(output_dir)
    img_dir = out_dir / "pages"
    pdf_dir = out_dir / "pdfs"
    img_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)

    docs = search_ia_items(query, rows=max_items * 2)
    manifest: List[Dict] = []
    saved_items = 0

    for item in docs:
        if saved_items >= max_items:
            break
        ident = item.get("identifier")
        if not ident:
            continue
        meta_url = f"https://archive.org/metadata/{ident}"
        try:
            meta = requests.get(meta_url, timeout=30).json()
        except Exception:
            continue

        pdf_files = [
            f["name"]
            for f in meta.get("files", [])
            if f.get("name", "").lower().endswith(".pdf") and "encrypted" not in f.get("name", "").lower()
        ]
        if not pdf_files:
            continue

        pdf_name = pdf_files[0]
        dl_url = f"https://archive.org/download/{ident}/{pdf_name}"
        local_pdf = pdf_dir / f"{ident}.pdf"
        print(f"[fetch_ia_archive] Downloading {ident} ({item.get('year', '?')}): {item.get('title', '')[:60]}")
        try:
            with requests.get(dl_url, stream=True, timeout=60) as r:
                if r.status_code != 200:
                    continue
                total_bytes = 0
                with local_pdf.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        f.write(chunk)
                        total_bytes += len(chunk)
                        # Cap single archive volume download at 80 MB to stay friendly on Kaggle
                        if total_bytes > 80 * 1024 * 1024:
                            raise RuntimeError("Volume exceeds 80 MB cap")
        except Exception as exc:
            print(f"[fetch_ia_archive] Skipped {ident}: {exc}")
            if local_pdf.exists():
                local_pdf.unlink(missing_ok=True)
            continue

        try:
            pdf = fitz.open(str(local_pdf))
            end_page = min(len(pdf), start_page_offset + pages_per_item)
            start_page = min(start_page_offset, max(0, len(pdf) - 1))
            for pno in range(start_page, end_page):
                pix = pdf[pno].get_pixmap(dpi=dpi, alpha=False)
                out_png = img_dir / f"{ident}_p{pno+1:03d}.png"
                pix.save(str(out_png))
                manifest.append(
                    {
                        "doc_id": f"{ident}_p{pno+1:03d}",
                        "source": "internet_archive_dli",
                        "identifier": ident,
                        "title": item.get("title", ""),
                        "year": item.get("year", ""),
                        "page_number": pno + 1,
                        "image_path": str(out_png),
                        "ground_truth": {
                            "reported_total": "",
                            "row_values": "",
                            "survey_or_plot_no": "",
                            "amount_digits": "",
                            "amount_words": "",
                        },
                        "labeled": False,
                    }
                )
            pdf.close()
            saved_items += 1
        except Exception as exc:
            print(f"[fetch_ia_archive] Failed rendering {ident}: {exc}")

    out_path = out_dir / "manifest.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[fetch_ia_archive] Saved {len(manifest)} archival pages -> {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch historical Indian Land Revenue/Gazetteer scans from Internet Archive.")
    parser.add_argument("--query", type=str, default='"land revenue settlement" India OR "district gazetteer" India')
    parser.add_argument("--output-dir", type=str, default="data/land_archive")
    parser.add_argument("--max-items", type=int, default=3)
    parser.add_argument("--pages-per-item", type=int, default=5)
    parser.add_argument("--start-page-offset", type=int, default=10)
    args = parser.parse_args()
    download_and_render_ia_pages(
        query=args.query,
        output_dir=args.output_dir,
        max_items=args.max_items,
        pages_per_item=args.pages_per_item,
        start_page_offset=args.start_page_offset,
    )
