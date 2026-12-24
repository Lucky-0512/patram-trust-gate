"""Persistent content-addressed disk cache for Patram 1.5 raw generations.

Avoids re-burning Kaggle 2xT4 GPU hours when tuning gate thresholds, validators,
or charts. Keyed by SHA-256 of (model_id, precision, prompt_tag, prompt_text, image_bytes).
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Dict, Optional

from PIL import Image


def compute_image_sha256(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def make_cache_key(
    img: Image.Image,
    prompt_tag: str,
    prompt_text: str,
    model_id: str,
    precision: str,
    max_new_tokens: int,
) -> str:
    img_hash = compute_image_sha256(img)
    raw = f"{model_id}|{precision}|{max_new_tokens}|{prompt_tag}|{img_hash}|{prompt_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class DiskGenerationCache:
    """Append-friendly JSONL disk cache with instant in-memory lookup."""

    def __init__(self, cache_file: str | Path = "outputs/cache/generations.jsonl"):
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._mem: Dict[str, Dict] = {}
        self.hits = 0
        self.misses = 0
        self._load()

    def _load(self) -> None:
        if not self.cache_file.exists():
            return
        with self.cache_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    k = rec.get("key")
                    if k:
                        self._mem[k] = rec["value"]
                except json.JSONDecodeError:
                    continue

    def get(self, key: str) -> Optional[Dict]:
        val = self._mem.get(key)
        if val is not None:
            self.hits += 1
        else:
            self.misses += 1
        return val

    def put(self, key: str, value: Dict) -> None:
        self._mem[key] = value
        with self.cache_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")

    def stats(self) -> Dict[str, int]:
        return {"entries": len(self._mem), "hits": self.hits, "misses": self.misses}
