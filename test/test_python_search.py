from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from mcp_registry_index import RegistryIndex


def _make_entry(
    name: str,
    *,
    title: str | None = None,
    description: str = "",
    packages: list[dict] | None = None,
    has_remote: bool = False,
) -> dict:
    namespace, short_name = name.split("/", 1)
    return {
        "name": name,
        "title": title,
        "description": description,
        "shortName": short_name,
        "publisher": namespace.split(".")[-1].lower(),
        "namespace": namespace,
        "quality": 0.0,
        "updatedAt": "2026-06-01T00:00:00.000Z",
        "hasRemote": has_remote,
        "hasPackages": bool(packages),
        "remoteTypes": ["streamable-http"] if has_remote else [],
        "packageTypes": [p["registryType"] for p in (packages or []) if "registryType" in p],
        "server": {"name": name, "packages": packages or []},
    }


def test_issue_6_exact_full_name_and_namespace_ranking() -> None:
    ix = RegistryIndex()
    entries = [
        _make_entry(
            f"com.comment{i}/comment-notion-{i}",
            title=f"Comment Notion {i}",
            description="Compare common comments and notion docs",
            has_remote=True,
        )
        for i in range(250)
    ]
    entries.append(
        _make_entry(
            "com.notion/mcp",
            title="Notion",
            description="Workspace docs",
            has_remote=True,
        )
    )
    ix.entries = entries
    ix._build_lookup()

    assert ix.search("com.notion/mcp")[0]["name"] == "com.notion/mcp"
    assert ix.search("com.notion")[0]["name"] == "com.notion/mcp"


def test_issue_10_paging_past_200_and_stdio_filter() -> None:
    ix = RegistryIndex()
    ix.entries = [
        _make_entry(
            f"org.mail{i}/email-tool-{i}",
            title=f"Email Tool {i}",
            description="Send email messages",
            packages=[
                {"registryType": "npm", "identifier": f"email-{i}", "transport": {"type": "stdio"}}
            ],
        )
        for i in range(240)
    ]
    ix._build_lookup()

    all_hits = ix.search("email", limit=300)
    assert len(all_hits) == 240
    tail = ix.search("email", limit=50, offset=200)
    assert len(tail) == 40

    ix2 = RegistryIndex()
    ix2.entries = [
        _make_entry(
            "ai.sosumi/sosumi",
            packages=[
                {
                    "registryType": "npm",
                    "identifier": "sosumi",
                    "transport": {"type": "streamable-http"},
                }
            ],
        ),
        _make_entry(
            "com.example/stdio-srv",
            packages=[
                {"registryType": "npm", "identifier": "stdio-srv", "transport": {"type": "stdio"}}
            ],
        ),
    ]
    ix2._build_lookup()
    assert [e["name"] for e in ix2.search(stdio_only=True)] == ["com.example/stdio-srv"]
    assert [e["name"] for e in ix2.search(transport="stdio")] == ["com.example/stdio-srv"]


def test_issue_14_query_word_dedup_and_cap() -> None:
    ix = RegistryIndex()
    ix.entries = [
        _make_entry(
            "com.example/needle",
            title="Needle",
            description="Contains needle token",
            has_remote=True,
        ),
        _make_entry(
            "com.example/other",
            title="Other",
            description="Contains alpha token",
            has_remote=True,
        ),
    ]
    ix._build_lookup()

    repeated = " ".join(["alpha"] * 50) + " needle"
    once = "alpha needle"
    assert [e["name"] for e in ix.search(repeated)] == [e["name"] for e in ix.search(once)]

    prefix = " ".join(f"filler{i}" for i in range(40))
    assert ix.search(f"{prefix} needle") == []
