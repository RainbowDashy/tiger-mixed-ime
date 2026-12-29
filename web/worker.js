import initWasm, { TigerWasmSandbox } from "./pkg/tiger_wasm.js";

const CACHE_NAME = "tiger-mixed-ime-pages-v1";
const NON_MUTATING_PATHS = new Set([
  "/api/poll_refined",
  "/api/lookup",
  "/api/user_store",
  "/api/sync/export",
  "/api/packs",
  "/api/stats",
  "/api/config"
]);

let sandbox = null;
let pendingRefineTimer = null;
let refineSeq = 0;

const nowSecs = () => Math.floor(Date.now() / 1000);
const errText = (err) => String(err && err.message ? err.message : err);

async function openAssetCache() {
  if (typeof caches === "undefined") return null;
  try {
    const keys = await caches.keys();
    await Promise.all(
      keys
        .filter((k) => k.startsWith("tiger-mixed-ime-pages-") && k !== CACHE_NAME)
        .map((k) => caches.delete(k))
    );
    return await caches.open(CACHE_NAME);
  } catch (_) {
    return null;
  }
}

async function fetchCachedResponse(url, cache) {
  if (cache) {
    try {
      const hit = await cache.match(url);
      if (hit && hit.ok) return hit;
    } catch (_) {}
  }
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
  if (cache) {
    try {
      await cache.put(url, resp.clone());
    } catch (_) {}
  }
  return resp;
}

const fetchTextAsset = async (url, cache) => (await fetchCachedResponse(url, cache)).text();

async function fetchManifestText(url) {
  const resp = await fetch(url, { cache: "no-cache" });
  if (!resp.ok) throw new Error(`Failed to fetch ${url}: HTTP ${resp.status}`);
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
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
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
  let nextIdx = 0;
  const partBuffers = new Array(parts.length);
  const pullNext = async () => {
    while (nextIdx < parts.length) {
      const idx = nextIdx++;
      const partRef = String(parts[idx]);
      const partUrl = partRef.startsWith("./") || partRef.startsWith("/")
        ? partRef
        : `./assets/models/${partRef}`;
      partBuffers[idx] = await fetchBytesWithProgress(
        partUrl,
        cache,
        (delta) => {
          loadedBytes += delta;
          if (onProgress) onProgress(loadedBytes, totalBytes);
        }
      );
    }
  };
  await Promise.all(Array.from({ length: Math.min(2, parts.length) }, pullNext));

  const merged = new Uint8Array(partBuffers.reduce((acc, b) => acc + b.byteLength, 0));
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

function scheduleBackgroundRefine(targetRevision, delayMs = 180) {
  cancelScheduledRefine();
  const token = refineSeq;
  // Debounce 180 ms during normal rapid typing bursts; drop to <= 30 ms for smart-amend aux1/aux2 reranks.
  pendingRefineTimer = setTimeout(() => {
    pendingRefineTimer = null;
    if (token !== refineSeq || !sandbox) return;
    const t0 = performance.now();
    const refinedStr = sandbox.refine_pending(targetRevision, nowSecs());
    if (!refinedStr || token !== refineSeq) return;
    try {
      const snapshot = JSON.parse(refinedStr);
      snapshot.decode_us = Math.max(1, Math.round((performance.now() - t0) * 1000));
      self.postMessage({ type: "refined", snapshot, stage2Ms: snapshot.decode_us / 1000 });
    } catch (err) {
      console.warn("Failed to parse Stage-2 refined snapshot:", err);
    }
  }, delayMs);
}

async function mountModelTier(tier, spec, fallbackLabel, fallbackFile, mountFn, cache) {
  if (!spec) return;
  const label = spec.label || fallbackLabel;
  try {
    self.postMessage({ type: "progress", phase: tier, label: `正在加载 ${label}…`, percent: 0 });
    const bytes = await fetchChunkedModel(spec, cache, (loaded, total) => {
      const percent = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 50;
      const mb = `${(loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB`;
      self.postMessage({ type: "progress", phase: tier, label: `正在加载 ${label} (${mb})`, percent });
    });
    const statsJson = mountFn(bytes, spec.filename || fallbackFile);
    self.postMessage({ type: "model_mounted", tier, label, stats: JSON.parse(statsJson) });
  } catch (err) {
    self.postMessage({ type: "model_error", tier, label, error: errText(err) });
  }
}

function restorePersistedState(savedSyncJson, savedPhrasesJson, savedConfigJson) {
  if (savedSyncJson && typeof savedSyncJson === "string") {
    try {
      sandbox.handle_api("POST", "/api/sync/import", savedSyncJson, nowSecs());
    } catch (err) {
      console.warn("Failed to restore saved .tigersync snapshot:", err);
    }
  }
  if (savedPhrasesJson && typeof savedPhrasesJson === "string") {
    try {
      const phrases = JSON.parse(savedPhrasesJson);
      if (Array.isArray(phrases)) {
        for (const p of phrases) {
          if (p && typeof p.code === "string" && typeof p.content === "string" && p.code.trim() && p.content.trim()) {
            sandbox.handle_api(
              "POST",
              "/api/phrases/upsert",
              JSON.stringify({
                code: p.code,
                content: p.content,
                comment: typeof p.comment === "string" ? p.comment : "",
                sort_order: Number.isFinite(Number(p.sort_order)) ? Number(p.sort_order) : 1,
                enabled: p.enabled !== false
              }),
              nowSecs()
            );
          }
        }
      }
    } catch (err) {
      console.warn("Failed to restore saved custom phrases:", err);
    }
  }
  if (savedConfigJson && typeof savedConfigJson === "string") {
    try {
      sandbox.handle_api("POST", "/api/config", savedConfigJson, nowSecs());
    } catch (err) {
      console.warn("Failed to restore saved DecodeConfig:", err);
    }
  }
}

async function bootEngine(savedSyncJson, savedPhrasesJson, savedConfigJson) {
  const cache = await openAssetCache();
  self.postMessage({ type: "progress", phase: "core", label: "正在加载 WASM 核心词典…", percent: 10 });
  await initWasm();

  const [coreBytes, scenariosJson, manifestText] = await Promise.all([
    fetchBytesWithProgress("./assets/core.tigerdict", cache, null),
    fetchTextAsset("./assets/demo_sentences.json", cache).catch(() => "[]"),
    fetchManifestText("./assets/models/manifest.json").catch(() => "{}")
  ]);

  self.postMessage({ type: "progress", phase: "core", label: "正在构建双轨词图索引…", percent: 80 });
  sandbox = new TigerWasmSandbox(coreBytes, "", "", "", scenariosJson, nowSecs());

  const devManifest = await fetchTextAsset("./assets/packs/developer/manifest.json", cache).catch(() => null);
  if (devManifest) {
    const [devEn, devZh] = await Promise.all([
      fetchTextAsset("./assets/packs/developer/en.tsv", cache).catch(() => null),
      fetchTextAsset("./assets/packs/developer/zh_phrases.tsv", cache).catch(() => null)
    ]);
    try {
      sandbox.register_pack(devManifest, devEn ?? undefined, devZh ?? undefined);
    } catch (err) {
      console.warn("Failed to register developer pack:", err);
    }
  }

  restorePersistedState(savedSyncJson, savedPhrasesJson, savedConfigJson);

  self.postMessage({ type: "ready", stats: JSON.parse(sandbox.stats_json()) });

  let manifest = {};
  try {
    manifest = JSON.parse(manifestText || "{}");
  } catch (err) {
    console.warn("Failed to parse models manifest.json:", err);
  }

  await mountModelTier(
    "fivegram",
    manifest.fivegram,
    "TGRLM06",
    "tiger-fivegram-tgrlm06-21m.bin",
    (bytes, name) => sandbox.mount_fivegram(bytes, name),
    cache
  );
  await mountModelTier(
    "neural",
    manifest.neural,
    "Tiger-Qwen3-TGRNN03-10L",
    "tiger-qwen3-tgrnn03-10l.tgrnn",
    (bytes, name) => sandbox.mount_neural(bytes, name),
    cache
  );

  self.postMessage({ type: "models_complete" });
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  if (msg.type === "boot") {
    try {
      await bootEngine(
        msg.savedSyncJson || null,
        msg.savedPhrasesJson || null,
        msg.savedConfigJson || null
      );
    } catch (err) {
      self.postMessage({ type: "boot_error", error: errText(err) });
    }
    return;
  }
  if (msg.type === "ack_refined") {
    if (sandbox && Number.isFinite(Number(msg.revision))) {
      sandbox.ack_refined(Number(msg.revision));
    }
    return;
  }
  if (msg.type !== "api") return;

  const { id, method, path, body } = msg;
  if (!sandbox) {
    self.postMessage({ id, ok: false, error: "WASM engine is still initializing" });
    return;
  }
  const cleanPath = String(path || "").trim().split("?")[0];
  if (!NON_MUTATING_PATHS.has(cleanPath)) cancelScheduledRefine();

  try {
    const bodyStr = body === undefined ? "" : JSON.stringify(body);
    const t0 = performance.now();
    const rawJson = sandbox.handle_api(method || "GET", path, bodyStr, nowSecs());
    const elapsedUs = Math.max(1, Math.round((performance.now() - t0) * 1000));
    const data = JSON.parse(rawJson);

    if (cleanPath === "/api/key" || cleanPath === "/api/key_fast" || cleanPath === "/api/config" || cleanPath === "/api/reset") {
      if (data && typeof data === "object") data.decode_us = elapsedUs;
    } else if (cleanPath === "/api/batch_keys" && data && data.final_snapshot) {
      data.final_snapshot.decode_us = elapsedUs;
    }

    self.postMessage({ id, ok: true, data });
    if (cleanPath === "/api/key_fast" && data && data.neural_pending) {
      const amendPhase = data.amend_ui && data.amend_ui.phase;
      const isAmendAuxRefine =
        amendPhase === "capsule_aux1" ||
        (amendPhase === "normal" &&
          typeof data.last_event_note === "string" &&
          data.last_event_note.includes("aux2"));
      scheduleBackgroundRefine(data.revision, isAmendAuxRefine ? 25 : 180);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: errText(err) });
  }
};
