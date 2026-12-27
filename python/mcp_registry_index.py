"""Drop-in hybrid search client for the daily mcp-registry-index GitHub Pages snapshot.

Downloads & ETag-caches `meta.json`, `servers.json`, and `vectors-potion-256.i8.bin`
and runs the same hybrid RRF search (keyword + exact publisher/name/title boost +
int8 cosine similarity + quality nudge) in <2 ms.
"""

from __future__ import annotations

from collections import Counter
import http.client
import json
import logging
from pathlib import Path
import re
import tempfile
from typing import Any, NamedTuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

_log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://phil65.github.io/mcp-registry-index"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "mcp-registry-index"
POTION_MODEL_ID = "minishlab/potion-base-8M"
NAMESPACE_WORD_MAX_SHARE = 0.005
RRF_K = 60
QUALITY_WEIGHT = 0.002
_CANDIDATES = 200
_MAX_QUERY_WORDS = 32
_MIN_SEMANTIC_SIM = 0.1
# Weight of an exact match with the query without words like "mcp" and "server": a vendor (5) stays
# ahead of a title that is the full query (3), and that one ahead of a short name (3 + 1).
_CORE_WEIGHT = 0.7
# Score of a query word at the start of another word, and inside of one. A whole word counts 1.
_WORD_START_SCORE = 0.8
_WORD_INSIDE_SCORE = 0.5
# Words up to this length are often part of others by chance ("aws" in "laws"), so they count less there.
_SHORT_WORD_LENGTH = 4
_SHORT_WORD_INSIDE_SCORE = 0.1
# Weight of a query word in the description compared to one in the name or title.
_DESCRIPTION_WEIGHT = 0.3
_GENERIC = frozenset({"mcp", "server"})
# Host labels in front of a vendor's domain: `com.figma.mcp` is Figma's.
_HOST_LABELS = frozenset({"api", "app", "mcp", "server", "www"})
_STOPWORDS = frozenset(
    {"a", "an", "and", "for", "in", "mcp", "me", "my", "of", "on", "server", "the", "to", "with"}
)
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text.lower()) if len(w) >= 2]


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 4 and word.endswith("s") else word


def _vendor(entry: dict[str, Any]) -> str:
    """The publisher, for a namespace like `com.figma.mcp` the label of the domain, not the host."""
    namespace = entry.get("namespace", "")
    labels = namespace.lower().split(".")
    is_domain = len(labels) > 2 and not namespace.startswith("io.github.")
    return labels[-2] if is_domain and entry["publisher"] in _HOST_LABELS else entry["publisher"]


def _query_core(term: str) -> str:
    """What a query is about: "github" for "github mcp server"; the query when nothing else is left."""
    return " ".join(w for w in term.split() if _singular(w) not in _STOPWORDS) or term


def _query_words(query: str) -> list[tuple[str, str]]:
    """The query words as typed and without a simple plural.

    For "redis" the latter is "redi", so only whole words count for it.
    """
    raw = [(w, _singular(w)) for w in _words(query)]
    source = [pair for pair in raw if pair[1] not in _STOPWORDS] or raw
    unique: dict[str, tuple[str, str]] = {}
    for pair in source:
        unique.setdefault(pair[1], pair)
    return list(unique.values())[:_MAX_QUERY_WORDS]


def _is_latin(text: str, at: int) -> bool:
    """Whether a letter or digit of a-z is at `at`; scripts without spaces have no such borders."""
    return 0 <= at < len(text) and ("a" <= text[at] <= "z" or "0" <= text[at] <= "9")


def _match_word(text: str, word: str, stem: str) -> float:
    """How well `text` contains a word: 1 for the word itself, less at the start or inside of another."""
    at = text.find(stem)
    if at < 0:
        return 0.0
    short = len(stem) <= _SHORT_WORD_LENGTH
    inside = _SHORT_WORD_INSIDE_SCORE if short else _WORD_INSIDE_SCORE
    best = 0.0
    while at >= 0:
        if _is_latin(text, at - 1):
            best = max(best, inside)
        else:
            end = at + len(stem)
            if not _is_latin(text, end) or (text[end] == "s" and not _is_latin(text, end + 1)):
                return 1.0
            best = max(best, _WORD_START_SCORE if text.startswith(word, at) else inside)
        at = text.find(stem, at + 1)
    return best


def _word_score(t: _Text, word: str, stem: str) -> float:
    match = (
        1.0 if word in t.name_words or stem in t.name_words else _match_word(t.short, word, stem)
    )
    if match < 1.0:
        match = max(match, _match_word(t.title, word, stem))
    if match < _DESCRIPTION_WEIGHT:
        match = max(match, _DESCRIPTION_WEIGHT * _match_word(t.description, word, stem))
    return match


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


class _Text(NamedTuple):
    """The searched text of an entry, in lower case."""

    name: str
    namespace: str
    vendor: str
    short: str
    title: str
    description: str
    name_words: set[str]


def _exact_lead(t: _Text, term: str) -> float:
    """Lead of an entry whose name, namespace, vendor or title is `term`."""
    return (
        (10.0 if t.name == term else 0.0)
        + (5.0 if t.namespace == term else 0.0)
        + (5.0 if t.vendor == term else 0.0)
        + (3.0 if t.short == term or t.title == term else 0.0)
        + (1.0 if t.short.startswith(term) else 0.0)
    )


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp = Path(f.name)
            f.write(data)
        tmp.replace(path)
    except BaseException:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise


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
        self._embedder_failed = False
        self._encode_warned = False
        self.timeout = timeout
        self.entries: list[dict[str, Any]] = []
        self._vectors: np.ndarray | None = None
        self._by_name: dict[str, dict[str, Any]] = {}
        self._text: list[_Text] = []

    def _read_cache(
        self, meta_path: Path, servers_path: Path, vec_path: Path
    ) -> tuple[dict[str, Any], dict[str, Any], bool] | None:
        """The cached snapshot and whether all of it is there; `None` when it can't be read."""
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            servers = json.loads(servers_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        entries = servers.get("entries") if isinstance(servers, dict) else None
        if not isinstance(meta, dict) or not isinstance(entries, list):
            return None
        built = meta.get("builtAt"), servers.get("builtAt")
        complete = not (all(isinstance(b, str) for b in built) and built[0] != built[1])
        vinfo = meta.get("vectors", {}).get("potion-256") if self.use_vectors else None
        if isinstance(vinfo, dict):
            size = vec_path.stat().st_size if vec_path.exists() else -1
            complete = complete and size == len(entries) * int(vinfo.get("dimensions", 0))
        return meta, servers, complete

    def refresh(self) -> None:
        """Fetch latest snapshot with If-None-Match ETag validation; falls back to cache offline."""
        meta_path, etag_path = self.cache_dir / "meta.json", self.cache_dir / "meta.etag"
        servers_path = self.cache_dir / "servers.json"
        vec_path = self.cache_dir / "vectors-potion-256.i8.bin"

        # Parsed once: servers.json is about 65 MB.
        cached = self._read_cache(meta_path, servers_path, vec_path)
        cache_ready = cached is not None
        headers = {"Accept": "application/json"}
        if etag_path.exists() and cached and cached[2]:
            headers["If-None-Match"] = etag_path.read_text(encoding="utf-8").strip()

        try:
            req = Request(f"{self.base_url}/meta.json", headers=headers)
            with urlopen(req, timeout=self.timeout) as resp:
                meta_bytes = resp.read()
                meta = json.loads(meta_bytes)
                etag = resp.headers.get("ETag")
            cached = None  # not two snapshots in memory at once; read again if the download fails

            servers_file = meta.get("serversFile", "servers.json")
            with urlopen(f"{self.base_url}/{servers_file}", timeout=self.timeout) as sresp:
                servers_bytes = sresp.read()
            servers_payload = json.loads(servers_bytes)
            entries = servers_payload.get("entries") if isinstance(servers_payload, dict) else None
            if not isinstance(entries, list):
                raise ValueError(f"Invalid {servers_file}: missing entries list")
            if (
                isinstance(meta.get("builtAt"), str)
                and isinstance(servers_payload.get("builtAt"), str)
                and meta["builtAt"] != servers_payload["builtAt"]
            ):
                raise ValueError("Snapshot builtAt mismatch between meta.json and servers.json")

            vec_bytes: bytes | None = None
            vectors_complete = True
            vinfo = meta.get("vectors", {}).get("potion-256") if self.use_vectors else None
            if isinstance(vinfo, dict):
                try:
                    with urlopen(f"{self.base_url}/{vinfo['file']}", timeout=self.timeout) as vresp:
                        raw_vec = vresp.read()
                    expected = len(entries) * int(vinfo["dimensions"])
                    if len(raw_vec) != expected:
                        raise ValueError(
                            f"Vector byte length mismatch: expected {expected}, got {len(raw_vec)}"
                        )
                    vec_bytes = raw_vec
                except (HTTPError, URLError, http.client.HTTPException, OSError, ValueError) as exc:
                    vectors_complete = False
                    _log.warning(
                        "Failed to download vectors (%s); continuing with keyword search: %s",
                        vinfo.get("file"),
                        exc,
                    )

            # Write payloads first, then meta.json, and ETag last only when all requested files succeeded.
            _atomic_write(servers_path, servers_bytes)
            if vec_bytes is not None:
                _atomic_write(vec_path, vec_bytes)
            else:
                vec_path.unlink(missing_ok=True)
            _atomic_write(meta_path, meta_bytes)
            if etag and vectors_complete:
                _atomic_write(etag_path, etag.encode("utf-8"))
        except (HTTPError, URLError, http.client.HTTPException, OSError, ValueError):
            if not cache_ready:
                raise
            cached = cached or self._read_cache(meta_path, servers_path, vec_path)
            if cached is None:
                raise
            meta, servers_payload, vectors_complete = cached

        self.entries = servers_payload["entries"]
        self._vectors = None
        vinfo = meta.get("vectors", {}).get("potion-256") if self.use_vectors else None
        if vinfo and vectors_complete and vec_path.exists():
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
            _Text(
                name=e["name"].lower(),
                namespace=e.get("namespace", "").lower(),
                vendor=_vendor(e),
                short=e["shortName"].lower(),
                title=(e.get("title") or "").lower(),
                description=e.get("description", "").lower(),
                name_words=(set(_words(e["shortName"])) - _GENERIC) | (ns - common),
            )
            for e, ns in zip(self.entries, ns_sets, strict=True)
        ]

    def _encode_query(self, query: str) -> np.ndarray | None:
        if self._vectors is None or self._embedder_failed:
            return None
        if self._embedder is None:
            try:
                from model2vec import StaticModel  # type: ignore[import-not-found]
            except ImportError:
                self._embedder_failed = True
                return None
            try:
                self._embedder = StaticModel.from_pretrained(POTION_MODEL_ID)
            except Exception as exc:
                self._embedder_failed = True
                _log.warning(
                    "Failed to load embedding model %s; falling back to keyword search: %s",
                    POTION_MODEL_ID,
                    exc,
                )
                return None
        try:
            vec = np.asarray(self._embedder.encode([query])[0], dtype=np.float32)
        except Exception as exc:
            if not self._encode_warned:
                self._encode_warned = True
                _log.warning("Failed to encode query; falling back to keyword search: %s", exc)
            return None
        if vec.shape != (self._vectors.shape[1],):
            if not self._encode_warned:
                self._encode_warned = True
                _log.warning(
                    "Query embedding shape %s does not match index dimensions (%d,); "
                    "falling back to keyword search",
                    vec.shape,
                    self._vectors.shape[1],
                )
            return None
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0 else None

    def get_by_name(self, name: str) -> dict[str, Any] | None:
        if not self.entries:
            self.refresh()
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
        core = _query_core(term)
        exact: dict[int, float] = {}
        keyword: list[tuple[float, int]] = []
        for i in eligible:
            t = self._text[i]
            boost = _exact_lead(t, term)
            if core != term:
                boost = max(boost, _CORE_WEIGHT * _exact_lead(t, core))
            score = boost
            for word, stem in words:
                score += _word_score(t, word, stem)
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
