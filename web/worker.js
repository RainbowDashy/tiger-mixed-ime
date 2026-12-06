import initWasm, { TigerWasmSandbox } from "./pkg/tiger_wasm.js";

const CACHE_NAME = "tiger-mixed-ime-pages-v1";

let sandbox = null;
let pendingRefineTimer = null;
let refineSeq = 0;

function nowSecs() {
  return Math.floor(Date.now() / 1000);
}

async function openAssetCache() {
  try {
    if (typeof caches !== "undefined") {
      return await caches.open(CACHE_NAME);
    }
  } catch (_) {}
  return null;
}

async function fetchCachedResponse(url, cache) {
  if (cache) {
    try {
      const hit = await cache.match(url);
      if (hit && hit.ok) return hit;
    } catch (_) {}
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
  }
  if (cache) {
    try {
      await cache.put(url, resp.clone());
    } catch (_) {}
  }
  return resp;
}

async function fetchTextAsset(url, cache) {
  const resp = await fetchCachedResponse(url, cache);
  return resp.text();
}

async function fetchBytesWithProgress(url, cache, onBytes) {
  const resp = await fetchCachedResponse(url, cache);
  if (!resp.body || typeof resp.body.getReader !== "function") {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (onBytes) onBytes(buf.byteLength);
    return buf;
  }
  const reader = resp.body.getReader();
  const chunks = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value && value.byteLength > 0) {
      chunks.push(value);
      total += value.byteLength;
      if (onBytes) onBytes(value.byteLength);
    }
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

async function fetchChunkedModel(modelSpec, cache, onProgress) {
  const totalBytes = Number(modelSpec.total_bytes || 0);
  const parts = Array.isArray(modelSpec.parts) ? modelSpec.parts : [];
  if (parts.length === 0) {
    throw new Error(`Model ${modelSpec.filename || modelSpec.label} has no parts in manifest`);
  }

  let loadedBytes = 0;
  const partBuffers = new Array(parts.length);
  const concurrency = Math.min(2, parts.length);
  let nextIdx = 0;

  async function workerLoop() {
    while (true) {
      const idx = nextIdx++;
      if (idx >= parts.length) break;
      const partUrl = `./assets/models/${parts[idx]}`;
      partBuffers[idx] = await fetchBytesWithProgress(partUrl, cache, (delta) => {
        loadedBytes += delta;
        if (onProgress) {
          onProgress(loadedBytes, totalBytes);
        }
      });
    }
  }

  await Promise.all(Array.from({ length: concurrency }, () => workerLoop()));

  const finalLen = partBuffers.reduce((acc, b) => acc + b.byteLength, 0);
  const merged = new Uint8Array(finalLen);
  let offset = 0;
  for (const buf of partBuffers) {
    merged.set(buf, offset);
    offset += buf.byteLength;
  }
  return merged;
}

function cancelScheduledRefine() {
  refineSeq += 1;
  if (pendingRefineTimer !== null) {
    clearTimeout(pendingRefineTimer);
    pendingRefineTimer = null;
  }
}

function scheduleBackgroundRefine(targetRevision) {
  cancelScheduledRefine();
  const token = refineSeq;
  // Wait briefly after the last keystroke so rapid bursts stay at ~1-2 ms Stage-1 latency,
  // then run Stage-2 Tiger-Qwen-BPE-8L (~60 ms with WASM SIMD128). Commit keys (Space/punct)
  // still run Stage-2 synchronously inside /api/key_fast for 100% parity.
  pendingRefineTimer = setTimeout(() => {
    pendingRefineTimer = null;
    if (token !== refineSeq || !sandbox) return;
    const t0 = performance.now();
    const refinedStr = sandbox.refine_pending(targetRevision, nowSecs());
    if (!refinedStr || token !== refineSeq) return;
    try {
      const snap = JSON.parse(refinedStr);
      snap.decode_us = Math.max(1, Math.round((performance.now() - t0) * 1000));
      self.postMessage({ type: "refined", snapshot: snap, stage2Ms: snap.decode_us / 1000 });
    } catch (_) {}
  }, 180);
}

async function bootEngine(savedSyncJson) {
  const cache = await openAssetCache();
  self.postMessage({
    type: "progress",
    phase: "core",
    label: "正在初始化 WASM 引擎与核心词库…",
    percent: 10
  });

  await initWasm();

  const [coreBytes, rootsTsv, quickSymTsv, pinyinTsv, scenariosJson, manifestText] = await Promise.all([
    fetchBytesWithProgress("./assets/core.tigerdict", cache, null),
    fetchTextAsset("./assets/tiger_roots.tsv", cache),
    fetchTextAsset("./assets/quick_symbols.tsv", cache),
    fetchTextAsset("./assets/pinyin_lookup.tsv", cache),
    fetchTextAsset("./assets/demo_sentences.json", cache).catch(() => "[]"),
    fetchTextAsset("./assets/models/manifest.json", cache).catch(() => "{}")
  ]);

  self.postMessage({
    type: "progress",
    phase: "core",
    label: "正在编译内存词图索引…",
    percent: 80
  });

  sandbox = new TigerWasmSandbox(
    coreBytes,
    rootsTsv,
    quickSymTsv,
    pinyinTsv,
    scenariosJson,
    nowSecs()
  );

  // Register optional built-in extra dictionary packs (e.g. developer pack) if bundled.
  try {
    const devManifest = await fetchTextAsset("./assets/packs/developer/manifest.json", cache);
    const [devEn, devZh] = await Promise.all([
      fetchTextAsset("./assets/packs/developer/en.tsv", cache).catch(() => null),
      fetchTextAsset("./assets/packs/developer/zh_phrases.tsv", cache).catch(() => null)
    ]);
    sandbox.register_pack(devManifest, devEn ?? undefined, devZh ?? undefined);
  } catch (_) {}

  if (savedSyncJson && typeof savedSyncJson === "string") {
    try {
      sandbox.handle_api("POST", "/api/sync/import", savedSyncJson, nowSecs());
    } catch (_) {}
  }

  self.postMessage({
    type: "ready",
    stats: JSON.parse(sandbox.stats_json())
  });

  // Background-mount TGRLM04 (37.8 MB) and Tiger-Qwen-BPE-8L (28.8 MB)
  let manifest = {};
  try {
    manifest = JSON.parse(manifestText || "{}");
  } catch (_) {}

  if (manifest.fivegram) {
    try {
      const label = manifest.fivegram.label || "TGRLM04";
      self.postMessage({
        type: "progress",
        phase: "fivegram",
        label: `正在加载 ${label} 五阶模型…`,
        percent: 0
      });
      const fgBytes = await fetchChunkedModel(manifest.fivegram, cache, (loaded, total) => {
        const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 50;
        self.postMessage({
          type: "progress",
          phase: "fivegram",
          label: `正在加载 ${label} (${(loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB)`,
          percent: pct
        });
      });
      const statsJson = sandbox.mount_fivegram(fgBytes, manifest.fivegram.filename || "tiger-fivegram-trie35m.bin");
      self.postMessage({
        type: "model_mounted",
        tier: "fivegram",
        stats: JSON.parse(statsJson)
      });
    } catch (err) {
      self.postMessage({
        type: "model_error",
        tier: "fivegram",
        error: String(err && err.message ? err.message : err)
      });
    }
  }

  if (manifest.neural) {
    try {
      const label = manifest.neural.label || "Tiger-Qwen-BPE-8L";
      self.postMessage({
        type: "progress",
        phase: "neural",
        label: `正在加载 ${label} 神经重排…`,
        percent: 0
      });
      const nnBytes = await fetchChunkedModel(manifest.neural, cache, (loaded, total) => {
        const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 50;
        self.postMessage({
          type: "progress",
          phase: "neural",
          label: `正在加载 ${label} (${(loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB)`,
          percent: pct
        });
      });
      const statsJson = sandbox.mount_neural(nnBytes, manifest.neural.filename || "tiger-qwen-bpe-8l.tgrnn");
      self.postMessage({
        type: "model_mounted",
        tier: "neural",
        stats: JSON.parse(statsJson)
      });
    } catch (err) {
      self.postMessage({
        type: "model_error",
        tier: "neural",
        error: String(err && err.message ? err.message : err)
      });
    }
  }

  self.postMessage({ type: "models_complete" });
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  if (msg.type === "boot") {
    try {
      await bootEngine(msg.savedSyncJson || null);
    } catch (err) {
      self.postMessage({
        type: "boot_error",
        error: String(err && err.message ? err.message : err)
      });
    }
    return;
  }

  if (msg.type === "api") {
    const { id, method, path, body } = msg;
    if (!sandbox) {
      self.postMessage({ id, ok: false, error: "WASM engine is still initializing" });
      return;
    }
    if (path !== "/api/poll_refined" && path !== "/api/lookup" && path !== "/api/user_store" && path !== "/api/sync/export") {
      cancelScheduledRefine();
    }
    try {
      const bodyStr = body === undefined ? "" : JSON.stringify(body);
      const t0 = performance.now();
      const rawJson = sandbox.handle_api(method || "GET", path, bodyStr, nowSecs());
      const elapsedUs = Math.max(1, Math.round((performance.now() - t0) * 1000));
      const data = JSON.parse(rawJson);

      if (path === "/api/key" || path === "/api/key_fast" || path === "/api/config" || path === "/api/reset") {
        if (data && typeof data === "object") {
          data.decode_us = elapsedUs;
        }
      } else if (path === "/api/batch_keys" && data && data.final_snapshot) {
        data.final_snapshot.decode_us = elapsedUs;
      }

      self.postMessage({ id, ok: true, data });

      if (path === "/api/key_fast" && data && data.neural_pending) {
        scheduleBackgroundRefine(data.revision);
      }
    } catch (err) {
      self.postMessage({
        id,
        ok: false,
        error: String(err && err.message ? err.message : err)
      });
    }
  }
};
