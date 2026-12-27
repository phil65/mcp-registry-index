from __future__ import annotations

import http.server
import json
import logging
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from mcp_registry_index import RegistryIndex, _atomic_write


class _MockRegistryServer:
    def __init__(self) -> None:
        self.cur = "old"
        self.fail: tuple[str, int | str] | None = None
        self.log: list[str] = []
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if (
                    self.path == "/meta.json"
                    and self.headers.get("If-None-Match") == f'"{parent.cur}"'
                ):
                    parent.log.append("meta.json 304")
                    self.send_response(304)
                    self.end_headers()
                    return
                parent.log.append(self.path.lstrip("/"))
                entry = {
                    "name": f"a.b/{parent.cur}",
                    "shortName": parent.cur,
                    "namespace": "a.b",
                    "publisher": "b",
                    "quality": 0.0,
                    "updatedAt": "2026-06-01T00:00:00.000Z",
                }
                bodies = {
                    "/meta.json": json.dumps(
                        {
                            "version": 1,
                            "builtAt": parent.cur,
                            "serversFile": "servers.json",
                            "vectors": {"potion-256": {"file": "v.bin", "dimensions": 256}},
                        }
                    ).encode(),
                    "/servers.json": json.dumps(
                        {"version": 1, "builtAt": parent.cur, "entries": [entry]}
                    ).encode(),
                    "/v.bin": bytes(256),
                }
                body = bodies[self.path]
                broken = parent.fail is not None and self.path == parent.fail[0]
                if broken and parent.fail is not None and parent.fail[1] == 503:
                    self.send_response(503)
                    self.send_header("Content-Length", "4")
                    self.end_headers()
                    self.wfile.write(b"down")
                    return
                self.send_response(200)
                self.send_header("ETag", f'"{parent.cur}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[:20] if broken else body)

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._srv.server_port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def test_issue_5_failed_servers_download_does_not_poison_etag(tmp_path: Path) -> None:
    srv = _MockRegistryServer()
    try:
        for mode in (503, "cut"):
            cache = tmp_path / f"case-{mode}"
            srv.cur, srv.fail = "old", None
            ix1 = RegistryIndex(base_url=srv.base_url, cache_dir=cache)
            ix1.refresh()
            assert [e["name"] for e in ix1.entries] == ["a.b/old"]
            assert ix1._vectors is not None

            # Update fails with 503 or mid-stream disconnect: must fall back to cached 'old'
            srv.cur, srv.fail = "new", ("/servers.json", mode)
            ix2 = RegistryIndex(base_url=srv.base_url, cache_dir=cache)
            ix2.refresh()
            assert [e["name"] for e in ix2.entries] == ["a.b/old"]
            assert ix2._vectors is not None

            # Server recovers: next refresh MUST NOT get 304 for stale data; must fetch 'new'
            srv.fail = None
            srv.log.clear()
            ix3 = RegistryIndex(base_url=srv.base_url, cache_dir=cache)
            ix3.refresh()
            assert [e["name"] for e in ix3.entries] == ["a.b/new"]
            assert ix3._vectors is not None
            assert "meta.json 304" not in srv.log
    finally:
        srv.close()


def test_issue_5_missing_vectors_are_fetched_on_subsequent_refresh(tmp_path: Path) -> None:
    srv = _MockRegistryServer()
    try:
        # Case A: first run where vector download fails with 503
        cache_a = tmp_path / "vec-fail"
        srv.cur, srv.fail = "new", ("/v.bin", 503)
        ix1 = RegistryIndex(base_url=srv.base_url, cache_dir=cache_a)
        ix1.refresh()
        assert [e["name"] for e in ix1.entries] == ["a.b/new"]
        assert ix1._vectors is None

        srv.fail = None
        ix2 = RegistryIndex(base_url=srv.base_url, cache_dir=cache_a)
        ix2.refresh()
        assert ix2._vectors is not None

        # Case B: first run with use_vectors=False, then default use_vectors=True
        cache_b = tmp_path / "vec-later"
        ix3 = RegistryIndex(base_url=srv.base_url, cache_dir=cache_b, use_vectors=False)
        ix3.refresh()
        assert ix3._vectors is None

        ix4 = RegistryIndex(base_url=srv.base_url, cache_dir=cache_b, use_vectors=True)
        ix4.refresh()
        assert ix4._vectors is not None

        # Case C: update to new snapshot of same entry count where vector download fails
        # must discard stale old vectors and re-fetch vectors on the next refresh
        cache_c = tmp_path / "vec-stale"
        srv.cur, srv.fail = "old", None
        RegistryIndex(base_url=srv.base_url, cache_dir=cache_c).refresh()
        srv.cur, srv.fail = "new", ("/v.bin", 503)
        ix5 = RegistryIndex(base_url=srv.base_url, cache_dir=cache_c)
        ix5.refresh()
        assert [e["name"] for e in ix5.entries] == ["a.b/new"]
        assert ix5._vectors is None

        srv.fail = None
        ix6 = RegistryIndex(base_url=srv.base_url, cache_dir=cache_c)
        ix6.refresh()
        assert ix6._vectors is not None
    finally:
        srv.close()


def test_unchanged_snapshot_is_parsed_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    srv = _MockRegistryServer()
    try:
        RegistryIndex(base_url=srv.base_url, cache_dir=tmp_path).refresh()
        parsed: list[int] = []
        loads = json.loads

        def counting(text: str | bytes) -> Any:
            parsed.append(1)
            return loads(text)

        monkeypatch.setattr("mcp_registry_index.json.loads", counting)
        ix = RegistryIndex(base_url=srv.base_url, cache_dir=tmp_path)
        ix.refresh()
        assert [e["name"] for e in ix.entries] == ["a.b/old"]
        assert ix._vectors is not None
        assert len(parsed) == 2  # meta.json and servers.json
    finally:
        srv.close()


def test_issue_13_embedding_model_failure_falls_back_to_keyword_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = 0

    class BrokenStaticModel:
        @staticmethod
        def from_pretrained(model_id: str) -> Any:
            nonlocal calls
            calls += 1
            raise ConnectionError(f"cannot reach Hugging Face for {model_id}")

    fake_mod = type(sys)("model2vec")
    fake_mod.StaticModel = BrokenStaticModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "model2vec", fake_mod)

    ix = RegistryIndex(cache_dir=tempfile.mkdtemp())
    ix.entries = [
        {
            "name": "a.b/mail",
            "shortName": "mail",
            "namespace": "a.b",
            "publisher": "b",
            "quality": 0.0,
            "updatedAt": "",
        }
    ]
    ix._build_lookup()
    ix._vectors = np.zeros((1, 256), dtype=np.int8)

    with caplog.at_level(logging.WARNING):
        res1 = ix.search("mail")
        res2 = ix.search("mail")

    assert [e["name"] for e in res1] == ["a.b/mail"]
    assert [e["name"] for e in res2] == ["a.b/mail"]
    assert calls == 1  # must not retry download on every search
    assert any("Failed to load embedding model" in r.message for r in caplog.records)


def test_issue_13_encode_error_falls_back_to_keyword(caplog: pytest.LogCaptureFixture) -> None:
    class BrokenEmbedder:
        def encode(self, texts: list[str]) -> Any:
            raise RuntimeError("encoder exploded")

    ix = RegistryIndex(embedder=BrokenEmbedder())
    ix.entries = [
        {
            "name": "a.b/mail",
            "shortName": "mail",
            "namespace": "a.b",
            "publisher": "b",
            "quality": 0.0,
            "updatedAt": "",
        }
    ]
    ix._build_lookup()
    ix._vectors = np.zeros((1, 256), dtype=np.int8)

    assert [e["name"] for e in ix.search("mail")] == ["a.b/mail"]
    assert [e["name"] for e in ix.search("mail")] == ["a.b/mail"]
    assert sum("Failed to encode query" in r.message for r in caplog.records) == 1


def _index(*entries: tuple[str, str, str, float]) -> RegistryIndex:
    """An index of (name, title, description, quality) without a download."""
    client = RegistryIndex(use_vectors=False)
    client.entries = [
        {
            "name": name,
            "title": title,
            "description": description,
            "namespace": name.split("/")[0],
            "publisher": name.split("/")[0].split(".")[-1].lower(),
            "shortName": name.split("/")[1],
            "quality": quality,
            "updatedAt": "2026-06-01T00:00:00.000Z",
        }
        for name, title, description, quality in entries
    ]
    client._build_lookup()
    return client


def test_vendor_leads_for_queries_with_generic_words() -> None:
    client = _index(
        *((f"io.github.{u}/github-mcp-server", "GitHub MCP Server", "", 3.5) for u in "abc"),
        ("io.github.github/github-mcp-server", "", "", 1.0),
        *((f"com.{u}/figma", "Figma", "", 3.5) for u in "abc"),
        ("com.figma.mcp/mcp", "", "", 1.0),
    )
    for query in ("github", "GitHub MCP", "github mcp server", "mcp servers for github"):
        assert client.search(query)[0]["name"] == "io.github.github/github-mcp-server"
    for query in ("figma", "figma mcp"):
        assert client.search(query)[0]["name"] == "com.figma.mcp/mcp"
    exact = "io.github.a/github-mcp-server"
    assert client.search(exact)[0]["name"] == exact


def test_words_count_more_than_letters_inside_other_words() -> None:
    client = _index(
        ("com.a/homeschool-laws", "Homeschool Laws", "", 1.0),
        ("com.b/groups", "User groups and redirect credits", "", 1.0),
        ("com.c/functions", "", "Deploy to AWS Lambda", 1.0),
        ("com.d/parcels", "", "Track parcels of UPS and others", 1.0),
        ("com.e/cache", "", "Keys in Redis", 1.0),
        ("com.databricks/mcp", "", "", 1.0),
        ("com.f/w", "查询天气预报", "", 1.0),
        ("com.g/w", "", "天气", 1.0),
        ("com.h/myfigmamcp", "", "", 1.0),
    )
    expected = {
        "aws lambda": ["com.c/functions", "com.a/homeschool-laws"],
        "ups": ["com.d/parcels", "com.b/groups"],
        "redis": ["com.e/cache", "com.b/groups"],
        "databricks sql": ["com.databricks/mcp"],
        "天气": ["com.f/w", "com.g/w"],
        "figma": ["com.h/myfigmamcp"],
    }
    assert {query: [e["name"] for e in client.search(query)] for query in expected} == expected


def test_issue_22_atomic_write_thread_safe(tmp_path: Path) -> None:
    target = tmp_path / "servers.json"
    errors: list[Exception] = []
    valid_payloads = {f"data-{i}-{j}".encode() * 100 for i in range(4) for j in range(50)}

    def worker(i: int) -> None:
        for j in range(50):
            try:
                _atomic_write(target, f"data-{i}-{j}".encode() * 100)
            except Exception as exc:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert target.read_bytes() in valid_payloads
    assert list(tmp_path.iterdir()) == [target]


def test_issue_22_atomic_write_cleans_up_temp_file_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Failure during replace (e.g. target is a directory)
    dir_target = tmp_path / "existing_dir"
    dir_target.mkdir()
    with pytest.raises(OSError):
        _atomic_write(dir_target, b"payload")
    assert list(tmp_path.iterdir()) == [dir_target]

    # Failure during write
    file_target = tmp_path / "servers.json"

    class FailingFile:
        def __init__(self, path: Path) -> None:
            self.name = str(path)

        def __enter__(self) -> FailingFile:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def write(self, data: bytes) -> int:
            raise OSError("disk full")

    def fake_named_temp(**kwargs: Any) -> FailingFile:
        tmp = Path(kwargs["dir"]) / f"{kwargs['prefix']}fail{kwargs['suffix']}"
        tmp.write_bytes(b"")
        return FailingFile(tmp)

    monkeypatch.setattr("mcp_registry_index.tempfile.NamedTemporaryFile", fake_named_temp)
    with pytest.raises(OSError, match="disk full"):
        _atomic_write(file_target, b"payload")
    assert not file_target.exists()
    assert list(tmp_path.iterdir()) == [dir_target]


def test_issue_23_get_by_name_lazy_loads_index(tmp_path: Path) -> None:
    srv = _MockRegistryServer()
    try:
        ix = RegistryIndex(base_url=srv.base_url, cache_dir=tmp_path)
        entry = ix.get_by_name("a.b/old")
        assert entry is not None
        assert entry["name"] == "a.b/old"
        assert "meta.json" in srv.log

        # Subsequent lookups do not re-fetch once loaded
        srv.log.clear()
        assert ix.get_by_name("a.b/missing") is None
        assert srv.log == []
    finally:
        srv.close()

    # Fresh instance offline still lazy-loads from disk cache
    offline = RegistryIndex(base_url="http://127.0.0.1:1", cache_dir=tmp_path, timeout=0.5)
    cached = offline.get_by_name("a.b/old")
    assert cached is not None
    assert cached["name"] == "a.b/old"


def test_issue_23_mismatched_embedder_dimensions_falls_back_to_keyword(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class WrongDimEmbedder:
        def encode(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 128), dtype=np.float32)

    ix = RegistryIndex(embedder=WrongDimEmbedder())
    ix.entries = [
        {
            "name": "a.b/mail",
            "shortName": "mail",
            "namespace": "a.b",
            "publisher": "b",
            "quality": 0.0,
            "updatedAt": "",
        }
    ]
    ix._build_lookup()
    ix._vectors = np.zeros((1, 256), dtype=np.int8)

    with caplog.at_level(logging.WARNING):
        res1 = ix.search("mail")
        res2 = ix.search("mail")

    assert [e["name"] for e in res1] == ["a.b/mail"]
    assert [e["name"] for e in res2] == ["a.b/mail"]
    assert sum("does not match index dimensions" in r.message for r in caplog.records) == 1
