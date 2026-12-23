# AGENTS.md

Search client (TypeScript, zero runtime dependencies, and a Python copy) and the daily static index for the
official MCP Registry. Usage, snapshot format and quality scores: `README.md`.

## Commands

```bash
bun install
bun run fmt            # bun fmt
bun run test:all       # everything CI's `verify` job runs: format, lint, build, types, tests, Node and pack smoke tests
bun run build:index    # crawls the live registry into site/ (git-ignored); vectors: uv run scripts/embed_potion.py --site-dir site
uvx ruff check . && uvx ruff format --check .
uv venv && uv pip install ty numpy model2vec && uv run --no-project ty check python scripts
```

## Layout

- `src/client.ts`: `createRegistryIndex`, fetching with ETag, cache and offline fallback; `src/node.ts`: disk cache.
- `src/search.ts`: hybrid search (keyword, exact boosts, vectors, RRF); `src/vectors.ts`: `int8` vector maths.
- `src/quality.ts`: quality score, bulk-publisher filter, registry entry -> index entry.
- `scripts/build-index.ts`: the crawl, `servers.json` and `meta.json`; `scripts/embed_potion.py`: the potion vectors.
- `python/mcp_registry_index.py`: single-file client that other projects copy.
- `.github/workflows/update-index.yml`: builds and deploys the index to GitHub Pages every day (04:00 UTC).

## Rules

- `src/index.ts` and what it imports stay free of `node:*` and of runtime dependencies (browsers, Workers); Node code
  goes into `src/node.ts`.
- The search exists twice: change the constants or the ranking in `src/search.ts` and in the Python client together.
- `meta.json`, `servers.json` and the vector files are read by published clients: only add fields. A breaking change
  needs a new `INDEX_VERSION` (`scripts/build-index.ts`) and a line in `README.md`.
- The Python client needs only `numpy` (`model2vec` optional) and works from Python 3.11 on.
- `typecheck` is `bun check`; `typescript` stays for `tsc`, which builds `dist/`.
- A tag `v*` publishes to npm (Trusted Publishing).
