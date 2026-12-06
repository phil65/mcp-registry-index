import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import path from "node:path";
import type { CacheAdapter } from "./types.js";

let tmpCounter = 0;

function safePath(dir: string, key: string): string {
  const clean = path.basename(key);
  if (!clean || clean === "." || clean === "..") {
    throw new Error(`Invalid cache key: ${key}`);
  }
  return path.join(dir, clean);
}

/**
 * Node.js / Bun filesystem `CacheAdapter` using atomic `.tmp` + `rename` writes
 * so concurrent readers never observe partial files.
 */
export function createFsCache(dir: string): CacheAdapter {
  let dirReady: Promise<void> | null = null;

  const ensureDir = (): Promise<void> => {
    if (!dirReady) {
      dirReady = mkdir(dir, { recursive: true }).then(() => undefined);
    }
    return dirReady;
  };

  async function writeAtomic(
    key: string,
    data: string | Uint8Array,
  ): Promise<void> {
    await ensureDir();
    const target = safePath(dir, key);
    const tmp = `${target}.${process.pid}.${++tmpCounter}.tmp`;
    try {
      if (typeof data === "string") {
        await writeFile(tmp, data, "utf8");
      } else {
        await writeFile(tmp, data);
      }
      await rename(tmp, target);
    } catch (error) {
      await rm(tmp, { force: true }).catch(() => {});
      throw error;
    }
  }

  return {
    async getText(key: string): Promise<string | null> {
      try {
        return await readFile(safePath(dir, key), "utf8");
      } catch {
        return null;
      }
    },

    async setText(key: string, value: string): Promise<void> {
      await writeAtomic(key, value);
    },

    async getBytes(key: string): Promise<Uint8Array | null> {
      try {
        const buf = await readFile(safePath(dir, key));
        return new Uint8Array(
          buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
        );
      } catch {
        return null;
      }
    },

    async setBytes(key: string, value: Uint8Array): Promise<void> {
      await writeAtomic(key, value);
    },
  };
}
