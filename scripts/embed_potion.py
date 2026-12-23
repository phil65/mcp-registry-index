#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["model2vec", "numpy"]
# ///
"""Compute int8 static embeddings (`minishlab/potion-base-8M`) for site/servers.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from model2vec import StaticModel
import numpy as np

MODEL_ID = "minishlab/potion-base-8M"
VECTOR_KEY = "potion-256"
VECTOR_FILE = "vectors-potion-256.i8.bin"


def embed_site(site_dir: Path, model_id: str = MODEL_ID) -> None:
    servers_path = site_dir / "servers.json"
    meta_path = site_dir / "meta.json"
    vector_path = site_dir / VECTOR_FILE

    servers_payload = json.loads(servers_path.read_text(encoding="utf-8"))
    entries = servers_payload.get("entries", [])
    texts = [
        entry.get("embedText")
        or ". ".join(
            p
            for p in (
                entry.get("title"),
                (entry.get("shortName") or "")
                .replace("-", " ")
                .replace("_", " ")
                .replace(".", " "),
                entry.get("description"),
            )
            if p
        )[:2000]
        or entry.get("name", "")
        for entry in entries
    ]

    model = StaticModel.from_pretrained(model_id)
    if texts:
        raw = model.encode(texts).astype(np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        unit = raw / np.where(norms > 0.0, norms, 1.0)
        quantized = np.rint(np.clip(unit, -1.0, 1.0) * 127.0).astype(np.int8)
        dims = int(quantized.shape[1])
    else:
        sample = model.encode(["mcp"]).astype(np.float32)
        dims = int(sample.shape[1])
        quantized = np.zeros((0, dims), dtype=np.int8)

    data = quantized.tobytes()
    vector_path.write_bytes(data)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.setdefault("vectors", {})[VECTOR_KEY] = {
        "file": VECTOR_FILE,
        "dimensions": dims,
        "dtype": "int8",
        "modelId": model_id,
        "byteLength": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {vector_path} ({len(entries)} vectors x {dims}d int8, {len(data) / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed MCP Registry index with model2vec")
    parser.add_argument("--site-dir", type=Path, default=Path("site"))
    parser.add_argument("--model", type=str, default=MODEL_ID)
    args = parser.parse_args()
    embed_site(args.site_dir, args.model)


if __name__ == "__main__":
    main()
