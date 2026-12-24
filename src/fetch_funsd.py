"""Fetch the public FUNSD noisy scanned forms benchmark (test split: 50 real forms).

LICENSE DISCLOSURE:
  FUNSD is derived from RVL-CDIP and is restricted to NON-COMMERCIAL / RESEARCH use only.
  Used strictly for evaluation — never for training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def fetch_funsd_test(
    output_dir: str | Path = "data/funsd",
    max_items: int = 50,
    split: str = "test",
) -> Path:
    from datasets import load_dataset

    out_dir = Path(output_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds = None
    used_repo = ""
    for repo in ("nielsr/funsd", "nielsr/funsd-layoutlmv3"):
        try:
            ds = load_dataset(repo, split=split)
            used_repo = repo
            break
        except Exception as exc:
            print(f"[fetch_funsd] Could not load {repo}: {exc}")

    if ds is None:
        raise RuntimeError("Could not load any FUNSD mirror from Hugging Face.")

    manifest: List[Dict] = []
    for idx, row in enumerate(ds):
        if idx >= max_items:
            break
        img = row.get("image")
        if img is None:
            continue
        out_png = img_dir / f"funsd_{idx:03d}.png"
        img.convert("RGB").save(out_png)

        # Build concise key-entity check list from FUNSD BIO tags (QUESTION / ANSWER tokens)
        words = row.get("words") or []
        tags = row.get("ner_tags") or []
        # Group consecutive non-O spans so we can build targeted DocVQA-style checks
        spans = []
        cur_words = []
        cur_tag = None
        for w, t in zip(words, tags):
            # In standard FUNSD: 0=O, 1/2=HEADER, 3/4=QUESTION, 5/6=ANSWER
            if t in (1, 3, 5):
                if cur_words:
                    spans.append((cur_tag, " ".join(cur_words)))
                cur_words = [w]
                cur_tag = t
            elif t in (2, 4, 6) and cur_words:
                cur_words.append(w)
            else:
                if cur_words:
                    spans.append((cur_tag, " ".join(cur_words)))
                    cur_words = []
                    cur_tag = None
        if cur_words:
            spans.append((cur_tag, " ".join(cur_words)))

        # Pick header / question text as verifiable entity anchors
        headers = [text for t, text in spans if t == 1 and len(text) >= 4]
        questions = [text for t, text in spans if t == 3 and len(text) >= 3]
        answers = [text for t, text in spans if t == 5 and len(text) >= 2]

        manifest.append(
            {
                "doc_id": f"funsd_{idx:03d}",
                "source": used_repo,
                "license": "non-commercial_research_only",
                "image_path": str(out_png),
                "headers": headers[:5],
                "questions": questions[:10],
                "answers": answers[:10],
            }
        )

    out_path = out_dir / "manifest.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[fetch_funsd] Saved {len(manifest)} FUNSD forms from {used_repo} -> {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch FUNSD test split (research/non-commercial only).")
    parser.add_argument("--output-dir", type=str, default="data/funsd")
    parser.add_argument("--max-items", type=int, default=50)
    args = parser.parse_args()
    fetch_funsd_test(args.output_dir, max_items=args.max_items)
