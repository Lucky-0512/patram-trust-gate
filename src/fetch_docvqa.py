"""Fetch a clean held-out DocVQA validation slice from Hugging Face (Apache 2.0 benchmark).

Used alongside real Indian Supreme Court orders to prove that our 3-stage
Accuracy Enhancer + Trust Gate generalizes beyond a single document type.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def fetch_docvqa_slice(
    output_dir: str | Path = "data/docvqa",
    max_items: int = 100,
    split: str = "validation",
) -> Path:
    from datasets import load_dataset

    out_dir = Path(output_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Try standard HF mirrors in order
    ds = None
    used_repo = ""
    for repo, cfg in [
        ("lmms-lab/DocVQA", "DocVQA"),
        ("nielsr/docvqa_1200_examples", None),
    ]:
        try:
            kwargs = {"split": split, "streaming": True}
            if cfg:
                ds = load_dataset(repo, cfg, **kwargs)
            else:
                ds = load_dataset(repo, **kwargs)
            used_repo = repo
            break
        except Exception as exc:
            print(f"[fetch_docvqa] Could not load {repo}: {exc}")

    if ds is None:
        raise RuntimeError("Could not load any public DocVQA dataset from Hugging Face.")

    manifest: List[Dict] = []
    for idx, row in enumerate(ds):
        if idx >= max_items:
            break
        img = row.get("image")
        if img is None:
            continue
        question = row.get("question") or ""
        if isinstance(question, dict):
            question = question.get("en", "")
        answers = row.get("answers") or row.get("answer") or []
        if isinstance(answers, str):
            answers = [answers]
        elif isinstance(answers, dict):
            answers = answers.get("en", [])
        if not question or not answers:
            continue

        out_png = img_dir / f"docvqa_{idx:04d}.png"
        img.convert("RGB").save(out_png)
        manifest.append(
            {
                "doc_id": f"docvqa_{idx:04d}",
                "source": used_repo,
                "image_path": str(out_png),
                "question": str(question),
                "answers": [str(a) for a in answers],
            }
        )

    out_path = out_dir / "manifest.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[fetch_docvqa] Saved {len(manifest)} DocVQA samples from {used_repo} -> {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, default="data/docvqa")
    parser.add_argument("--max-items", type=int, default=100)
    parser.add_argument("--split", type=str, default="validation")
    args = parser.parse_args()
    fetch_docvqa_slice(args.output_dir, max_items=args.max_items, split=args.split)
