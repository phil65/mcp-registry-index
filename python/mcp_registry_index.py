"""Drop-in hybrid search client for the daily mcp-registry-index GitHub Pages snapshot.

Downloads & ETag-caches `meta.json`, `servers.json`, and `vectors-potion-256.i8.bin`
and runs the same hybrid RRF search (keyword + exact publisher/name/title boost +
int8 cosine similarity + quality nudge) in <2 ms.
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

DEFAULT_BASE_URL = "https://phil65.github.io/mcp-registry-index"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "mcp-registry-index"
POTION_MODEL_ID = "minishlab/potion-base-8M"
NAMESPACE_WORD_MAX_SHARE = 0.005
RRF_K = 60
QUALITY_WEIGHT = 0.002
_CANDIDATES = 200
_MAX_QUERY_WORDS = 32
_MIN_SEMANTIC_SIM = 0.1
_GENERIC = frozenset({"mcp", "server"})
_STOPWORDS = frozenset(
    {"a", "an", "and", "for", "in", "mcp", "me", "my", "of", "on", "server", "the", "to", "with"}
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if len(w) >= 2]


def _query_words(query: str) -> list[str]:
    raw = [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in _words(query)]
    source = [w for w in raw if w not in _STOPWORDS] or raw
    return list(dict.fromkeys(source))[:_MAX_QUERY_WORDS]


def _has_stdio_package(entry: dict[str, Any]) -> bool:
    if not entry.get("hasPackages"):
        return False
    packages = (entry.get("server") or {}).get("packages")
    if not isinstance(packages, list) or not packages:
        return True
    for pkg in packages:
        if not isinstance(pkg, dict):
            continue
        transport = pkg.get("transport")
        ttype = transport.get("type") if isinstance(transport, dict) else None
        if not isinstance(ttype, str) or not ttype.strip() or ttype.strip().lower() == "stdio":
            return True
    return False


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


class RegistryIndex:
    """ETag-cached hybrid RRF search client over the official MCP Registry snapshot."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        use_vectors: bool = True,
        embedder: Any | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.use_vectors = use_vectors
        self._embedder = embedder
        self.timeout = timeout
        self.entries: list[dict[str, Any]] = []
        self._vectors: np.ndarray | None = None
        self._by_name: dict[str, dict[str, Any]] = {}
        self._text: list[tuple[str, str, str, set[str]]] = []

    def refresh(self) -> None:
        """Fetch latest snapshot with If-None-Match ETag validation; falls back to cache offline."""
        meta_path, etag_path = self.cache_dir / "meta.json", self.cache_dir / "meta.etag"
        servers_path = self.cache_dir / "servers.json"
        vec_path = self.cache_dir / "vectors-potion-256.i8.bin"

        headers = {"Accept": "application/json"}
        if etag_path.exists() and servers_path.exists():
            headers["If-None-Match"] = etag_path.read_text(encoding="utf-8").strip()

        try:
            req = Request(f"{self.base_url}/meta.json", headers=headers)
            with urlopen(req, timeout=self.timeout) as resp:
                meta_bytes = resp.read()
                meta = json.loads(meta_bytes)
                _atomic_write(meta_path, meta_bytes)
                if etag := resp.headers.get("ETag"):
                    _atomic_write(etag_path, etag.encode("utf-8"))
                servers_file = meta.get("serversFile", "servers.json")
                with urlopen(f"{self.base_url}/{servers_file}", timeout=self.timeout) as sresp:
                    _atomic_write(servers_path, sresp.read())
                if self.use_vectors and (vinfo := meta.get("vectors", {}).get("potion-256")):
                    with urlopen(f"{self.base_url}/{vinfo['file']}", timeout=self.timeout) as vresp:
                        _atomic_write(vec_path, vresp.read())
        except HTTPError as exc:
            if exc.code != 304 and not servers_path.exists():
                raise
        except URLError:
            if not servers_path.exists():
                raise

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.entries = json.loads(servers_path.read_text(encoding="utf-8")).get("entries", [])
        self._vectors = None
        vinfo = meta.get("vectors", {}).get("potion-256") if self.use_vectors else None
        if vinfo and vec_path.exists():
            dims = int(vinfo["dimensions"])
            raw = np.frombuffer(vec_path.read_bytes(), dtype=np.int8)
            if raw.size == len(self.entries) * dims:
                self._vectors = raw.reshape(len(self.entries), dims)
        self._build_lookup()

    def _build_lookup(self) -> None:
        self._by_name = {e["name"]: e for e in self.entries}
        ns_sets = [set(_words(e.get("namespace", ""))) for e in self.entries]
        counts = Counter(w for s in ns_sets for w in s)
        limit = max(1.0, NAMESPACE_WORD_MAX_SHARE * len(self.entries))
        common = {w for w, c in counts.items() if c > limit}
        self._text = [
            (
                e["shortName"].lower(),
                (e.get("title") or "").lower(),
                e.get("description", "").lower(),
                (set(_words(e["shortName"])) - _GENERIC) | (ns - common),
            )
            for e, ns in zip(self.entries, ns_sets, strict=True)
        ]

    def _encode_query(self, query: str) -> np.ndarray | None:
        if self._vectors is None:
            return None
        if self._embedder is None:
            try:
                from model2vec import StaticModel  # type: ignore[import-not-found]
            except ImportError:
                return None
            self._embedder = StaticModel.from_pretrained(POTION_MODEL_ID)
        vec = np.asarray(self._embedder.encode([query])[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else None

    def get_by_name(self, name: str) -> dict[str, Any] | None:
        return self._by_name.get(name)

    def search(
        self,
        query: str = "",
        *,
        remote_only: bool = False,
        stdio_only: bool = False,
        transport: str | None = None,
        package_type: str | None = None,
        limit: int = 30,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if not self.entries:
            self.refresh()
        tf = transport.lower() if transport else None
        pf = package_type.lower() if package_type else None
        eligible = [
            i
            for i, e in enumerate(self.entries)
            if (not remote_only or e.get("hasRemote"))
            and (not stdio_only or _has_stdio_package(e))
            and (
                not tf
                or (_has_stdio_package(e) if tf == "stdio" else tf in e.get("remoteTypes", ()))
            )
            and (not pf or pf in e.get("packageTypes", ()))
        ]
        q = query.strip()
        if not q:
            eligible.sort(
                key=lambda i: (self.entries[i]["quality"], self.entries[i]["updatedAt"]),
                reverse=True,
            )
            return [self.entries[i] for i in eligible[offset : offset + limit]]

        term, words = q.lower(), _query_words(q)
        exact: dict[int, float] = {}
        keyword: list[tuple[float, int]] = []
        for i in eligible:
            e = self.entries[i]
            short, title, desc, nwords = self._text[i]
            boost = (
                (10.0 if e["name"].lower() == term else 0.0)
                + (5.0 if e.get("namespace", "").lower() == term else 0.0)
                + (5.0 if e["publisher"] == term else 0.0)
                + (3.0 if short == term or title == term else 0.0)
                + (1.0 if short.startswith(term) else 0.0)
            )
            score = boost + sum(
                1.0 if (w in short or w in title or w in nwords) else (0.3 if w in desc else 0.0)
                for w in words
            )
            if score > 0:
                keyword.append((score, i))
                if boost > 0:
                    exact[i] = boost
        keyword.sort(key=lambda pair: (pair[0], self.entries[pair[1]]["quality"]), reverse=True)

        fused: dict[int, float] = {}
        for rank, (_, i) in enumerate(keyword[:_CANDIDATES]):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank) + exact.get(i, 0.0)

        if self._vectors is not None and eligible and (qvec := self._encode_query(q)) is not None:
            idx_arr = np.asarray(eligible, dtype=np.int64)
            sims = (self._vectors[idx_arr].astype(np.float32) @ qvec) / 127.0
            keep = np.flatnonzero(sims > _MIN_SEMANTIC_SIM)
            order = keep[np.argsort(-sims[keep], kind="stable")[:_CANDIDATES]]
            for rank, pos in enumerate(order):
                i = int(idx_arr[int(pos)])
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)

        ranked = sorted(
            fused,
            key=lambda i: (
                fused[i] + self.entries[i]["quality"] * QUALITY_WEIGHT,
                self.entries[i]["updatedAt"],
            ),
            reverse=True,
        )
        if len(keyword) > _CANDIDATES:
            ranked.extend(i for _, i in keyword[_CANDIDATES:] if i not in fused)
        return [self.entries[i] for i in ranked[offset : offset + limit]]
