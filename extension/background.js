// Background service worker: proxies paragraph-context segmented conversions and batched
// conversions to the local seiji-seikana server (bypassing strict page CSP) with an in-memory
// LRU cache and automatic 404 fallback to /api/convert_batch for older servers.

const DEFAULT_SETTINGS = {
  enabled: true,
  serverUrl: "http://127.0.0.1:8765",
  kakikae: "standard",
  mazegaki: "on",
  jion: "on",
  you: "conservative",
  sokuon: "large",
  kouki_ivs: false,
  disabledHosts: []
};

const MAX_SEGMENT_CACHE = 4000;
const MAX_BATCH_CACHE = 4000;
const SEGMENT_SEP = "\uE000";
const FALLBACK_TTL_MS = 60_000;

const segmentCache = new Map();
const batchCache = new Map();
const segmentsEndpoint404Until = new Map();

function profileKey(s) {
  const parts = [
    s.kakikae ?? DEFAULT_SETTINGS.kakikae,
    s.mazegaki ?? DEFAULT_SETTINGS.mazegaki,
    s.jion ?? DEFAULT_SETTINGS.jion,
    s.you ?? DEFAULT_SETTINGS.you,
    s.sokuon ?? DEFAULT_SETTINGS.sokuon,
    s.kouki_ivs ? "1" : "0"
  ];
  if (s.douon !== undefined) parts.push(`d:${s.douon}`);
  if (s.odoriji !== undefined) parts.push(`o:${s.odoriji}`);
  return parts.join("|");
}

function groupCacheKey(s, segments) {
  return `${profileKey(s)}\0${segments.join(SEGMENT_SEP)}`;
}

function batchCacheKey(s, text) {
  return `${profileKey(s)}\0${text}`;
}

function lruGet(map, k) {
  if (!map.has(k)) return undefined;
  const v = map.get(k);
  map.delete(k);
  map.set(k, v);
  return v;
}

function lruSet(map, k, v, maxSize) {
  if (map.has(k)) {
    map.delete(k);
  } else if (map.size >= maxSize) {
    const oldestKey = map.keys().next().value;
    map.delete(oldestKey);
  }
  map.set(k, v);
}

function buildProfilePayload(s) {
  const payload = {
    kakikae: s.kakikae ?? DEFAULT_SETTINGS.kakikae,
    mazegaki: s.mazegaki ?? DEFAULT_SETTINGS.mazegaki,
    jion: s.jion ?? DEFAULT_SETTINGS.jion,
    you: s.you ?? DEFAULT_SETTINGS.you,
    sokuon: s.sokuon ?? DEFAULT_SETTINGS.sokuon,
    kouki_ivs: Boolean(s.kouki_ivs)
  };
  if (s.douon !== undefined) payload.douon = s.douon;
  if (s.odoriji !== undefined) payload.odoriji = s.odoriji;
  return payload;
}

async function convertSegmentsWithFallback(groups, settings, deps) {
  const fetchFn = (deps && deps.fetch) || fetch;
  const cacheMap = (deps && deps.segmentCache) || segmentCache;
  const fallbackMap = (deps && deps.fallbackMap) || segmentsEndpoint404Until;
  const maxCache = (deps && deps.maxCache) || MAX_SEGMENT_CACHE;
  const now = (deps && deps.now) ? deps.now() : Date.now();

  if (!Array.isArray(groups) || !groups.length) {
    return { ok: true, groups: [], cached: 0, mode: "segments" };
  }

  const results = new Array(groups.length);
  const missingGroups = [];
  const missingIdx = [];
  let cachedCount = 0;

  for (let i = 0; i < groups.length; i++) {
    const segs = Array.isArray(groups[i]) ? groups[i].map(String) : [];
    const k = groupCacheKey(settings, segs);
    const hit = lruGet(cacheMap, k);
    if (hit !== undefined && hit.length === segs.length) {
      results[i] = hit.slice();
      cachedCount++;
    } else {
      missingGroups.push(segs);
      missingIdx.push(i);
    }
  }

  if (!missingGroups.length) {
    return { ok: true, groups: results, cached: cachedCount, mode: "segments" };
  }

  const base = String(settings.serverUrl || DEFAULT_SETTINGS.serverUrl).replace(/\/+$/, "");
  const profilePayload = buildProfilePayload(settings);
  const skipSegmentsUntil = fallbackMap.get(base) || 0;
  let useBatchFallback = now < skipSegmentsUntil;

  try {
    if (!useBatchFallback) {
      const res = await fetchFn(`${base}/api/convert_segments`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          groups: missingGroups,
          ...profilePayload
        })
      });

      if (res.status === 404 || res.status === 405) {
        fallbackMap.set(base, now + FALLBACK_TTL_MS);
        useBatchFallback = true;
      } else if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      } else {
        const data = await res.json();
        const convGroups = Array.isArray(data.groups) ? data.groups : [];
        for (let j = 0; j < missingIdx.length; j++) {
          const origSegs = missingGroups[j];
          const cand = convGroups[j];
          const out = (Array.isArray(cand) && cand.length === origSegs.length)
            ? cand.map((v, idx) => (typeof v === "string" ? v : origSegs[idx]))
            : origSegs.slice();
          results[missingIdx[j]] = out;
          lruSet(cacheMap, groupCacheKey(settings, origSegs), out.slice(), maxCache);
        }
        return {
          ok: true,
          groups: results,
          cached: cachedCount,
          latency_ms: data.latency_ms,
          mode: "segments"
        };
      }
    }

    // Fallback: flatten segments and call legacy /api/convert_batch
    const flatTexts = [];
    const groupLengths = [];
    for (const segs of missingGroups) {
      groupLengths.push(segs.length);
      for (const s of segs) flatTexts.push(s);
    }

    const batchRes = await fetchFn(`${base}/api/convert_batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        texts: flatTexts,
        ...profilePayload
      })
    });
    if (!batchRes.ok) throw new Error(`HTTP ${batchRes.status}`);
    const batchData = await batchRes.json();
    const flatOuts = Array.isArray(batchData.outputs) ? batchData.outputs : [];

    let offset = 0;
    for (let j = 0; j < missingIdx.length; j++) {
      const len = groupLengths[j];
      const origSegs = missingGroups[j];
      const out = new Array(len);
      for (let k = 0; k < len; k++) {
        const val = flatOuts[offset + k];
        out[k] = typeof val === "string" ? val : origSegs[k];
      }
      offset += len;
      results[missingIdx[j]] = out;
      lruSet(cacheMap, groupCacheKey(settings, origSegs), out.slice(), maxCache);
    }

    return {
      ok: true,
      groups: results,
      cached: cachedCount,
      fallback: true,
      latency_ms: batchData.latency_ms,
      mode: "batch_fallback"
    };
  } catch (e) {
    return { ok: false, offline: true, error: String(e) };
  }
}

async function convertBatchTexts(texts, settings, deps) {
  const fetchFn = (deps && deps.fetch) || fetch;
  const cacheMap = (deps && deps.batchCache) || batchCache;
  const maxCache = (deps && deps.maxCache) || MAX_BATCH_CACHE;

  if (!Array.isArray(texts) || !texts.length) {
    return { ok: true, outputs: [], cached: 0 };
  }

  const outputs = new Array(texts.length);
  const missingTexts = [];
  const missingIdx = [];
  let cachedCount = 0;

  for (let i = 0; i < texts.length; i++) {
    const t = String(texts[i]);
    const k = batchCacheKey(settings, t);
    const hit = lruGet(cacheMap, k);
    if (hit !== undefined) {
      outputs[i] = hit;
      cachedCount++;
    } else {
      missingTexts.push(t);
      missingIdx.push(i);
    }
  }

  if (!missingTexts.length) {
    return { ok: true, outputs, cached: cachedCount };
  }

  const base = String(settings.serverUrl || DEFAULT_SETTINGS.serverUrl).replace(/\/+$/, "");
  try {
    const res = await fetchFn(`${base}/api/convert_batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        texts: missingTexts,
        ...buildProfilePayload(settings)
      })
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const conv = Array.isArray(data.outputs) ? data.outputs : [];
    for (let j = 0; j < missingIdx.length; j++) {
      const out = typeof conv[j] === "string" ? conv[j] : missingTexts[j];
      outputs[missingIdx[j]] = out;
      lruSet(cacheMap, batchCacheKey(settings, missingTexts[j]), out, maxCache);
    }
    return { ok: true, outputs, cached: cachedCount, latency_ms: data.latency_ms };
  } catch (e) {
    return { ok: false, offline: true, error: String(e) };
  }
}

async function getSettings() {
  const stored = await chrome.storage.local.get(DEFAULT_SETTINGS);
  return { ...DEFAULT_SETTINGS, ...stored };
}

if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.onMessage) {
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg !== "object") return false;

    if (msg.type === "HEALTH_CHECK") {
      getSettings().then(async (s) => {
        const base = String(msg.serverUrl || s.serverUrl).replace(/\/+$/, "");
        // Re-check /api/convert_segments availability whenever health is checked
        segmentsEndpoint404Until.delete(base);
        try {
          const res = await fetch(`${base}/api/health`, { method: "GET" });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const data = await res.json();
          sendResponse({
            ok: data.ok !== false,
            engine: data.engine || "hybrid",
            specialists_loaded: Boolean(data.specialists_loaded),
            rss_mb: typeof data.rss_mb === "number" ? data.rss_mb : null
          });
        } catch (e) {
          sendResponse({ ok: false, error: String(e) });
        }
      });
      return true;
    }

    if (msg.type === "CONVERT_SEGMENTS") {
      getSettings().then(async (s) => {
        const effective = msg.settings ? { ...s, ...msg.settings } : s;
        const resp = await convertSegmentsWithFallback(msg.groups || [], effective);
        sendResponse(resp);
      });
      return true;
    }

    if (msg.type === "CONVERT_BATCH") {
      getSettings().then(async (s) => {
        const effective = msg.settings ? { ...s, ...msg.settings } : s;
        const resp = await convertBatchTexts(msg.texts || [], effective);
        sendResponse(resp);
      });
      return true;
    }

    return false;
  });
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    DEFAULT_SETTINGS,
    SEGMENT_SEP,
    profileKey,
    groupCacheKey,
    batchCacheKey,
    lruGet,
    lruSet,
    convertSegmentsWithFallback,
    convertBatchTexts
  };
}
