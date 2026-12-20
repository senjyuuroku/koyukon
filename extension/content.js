// Content script: walks DOM with paragraph-level inline context grouping,
// converts viewport-first in progressive batches via /api/convert_segments,
// restores pristine original DOM text on toggle OFF, and tracks SPA mutations cleanly.

(() => {
  "use strict";

  const S = globalThis.__seijiStitching;
  if (!S) return;

  const {
    JP_RE,
    hasSkippedAncestor,
    collectTextGroups,
    normalizeMutationRoots,
    prioritizeGroupsByViewport,
    snapshotGroupOriginals,
    applyGroupResult,
    restoreNodes
  } = S;

  const VIEWPORT_BATCH_RAMP = [4, 8, 16];
  const OFFSCREEN_BATCH_SIZE = 16;
  const MAX_IN_FLIGHT = 2;
  const MUTATION_DEBOUNCE_MS = 200;

  // Never lose original modern Japanese text: WeakMap<TextNode, string>
  const originals = new WeakMap();
  // Track our own last written nodeValue so MutationObserver never loops on self-writes
  const lastWritten = new WeakMap();
  const convertedNodes = new Set();

  let active = false;
  let settingsKey = "";
  let currentSettings = null;
  let runSeq = 0;
  let observer = null;
  let pendingRoots = new Set();
  let debounceTimer = null;
  let isMutatingSelf = false;
  let originalTitle = null;

  const stats = {
    paragraphs: 0,
    totalGroups: 0,
    pending: false,
    lastMode: "segments"
  };

  const DEFAULT_SETTINGS = {
    enabled: true,
    kakikae: "standard",
    mazegaki: "on",
    jion: "on",
    you: "conservative",
    sokuon: "large",
    kouki_ivs: false,
    disabledHosts: []
  };

  function isOwnPlayground() {
    return (
      location.port === "8765" &&
      (location.hostname === "127.0.0.1" ||
        location.hostname === "localhost" ||
        location.hostname.startsWith("192.168."))
    );
  }

  function makeKey(s) {
    return `${s.kakikae}|${s.mazegaki ?? DEFAULT_SETTINGS.mazegaki}|${s.jion}|${s.you}|${s.sokuon}|${s.kouki_ivs ? 1 : 0}`;
  }

  function withSelfMutation(fn) {
    isMutatingSelf = true;
    try {
      fn();
    } finally {
      if (observer) observer.takeRecords();
      isMutatingSelf = false;
    }
  }

  function yieldToIdle() {
    return new Promise((resolve) => {
      if (typeof requestIdleCallback === "function") {
        requestIdleCallback(() => resolve(), { timeout: 120 });
      } else {
        setTimeout(resolve, 16);
      }
    });
  }

  function sliceProgressiveBatches(prioritized) {
    const batches = [];
    let i = 0;
    let vpBatchIdx = 0;
    while (i < prioritized.length) {
      const isNearViewport = prioritized[i].tier <= 1;
      const maxSize = isNearViewport
        ? VIEWPORT_BATCH_RAMP[Math.min(vpBatchIdx, VIEWPORT_BATCH_RAMP.length - 1)]
        : OFFSCREEN_BATCH_SIZE;
      const chunk = [];
      while (i < prioritized.length && chunk.length < maxSize) {
        // Keep viewport/near-viewport batches separate from off-screen idle batches
        if ((prioritized[i].tier <= 1) !== isNearViewport && chunk.length > 0) break;
        chunk.push(prioritized[i].group);
        i++;
      }
      if (isNearViewport) vpBatchIdx++;
      batches.push({ groups: chunk, isNearViewport });
    }
    return batches;
  }

  async function convertGroupsProgressive(groups, opts) {
    const isFullPass = Boolean(opts && opts.isFullPass);
    const myRun = (opts && typeof opts.runId === "number") ? opts.runId : runSeq;
    const myKey = settingsKey;

    if (!groups.length) {
      if (isFullPass) {
        stats.totalGroups = 0;
        stats.pending = false;
      }
      return;
    }

    const vh = typeof window !== "undefined" ? window.innerHeight : 800;
    const prioritized = prioritizeGroupsByViewport(groups, vh);
    const batches = sliceProgressiveBatches(prioritized);

    if (isFullPass) {
      stats.totalGroups = groups.length;
      stats.paragraphs = 0;
    } else {
      stats.totalGroups += groups.length;
    }
    stats.pending = true;

    const isCancelled = () => !active || settingsKey !== myKey || (isFullPass && runSeq !== myRun);
    let nextBatchIdx = 0;

    async function runWorker() {
      while (true) {
        if (isCancelled()) return;
        const b = nextBatchIdx++;
        if (b >= batches.length) return;

        const batch = batches[b];
        if (!batch.isNearViewport && b > 0) {
          await yieldToIdle();
          if (isCancelled()) return;
        }

        // Snapshot exact original values for every connected group right before dispatch
        const liveGroups = [];
        const payloadGroups = [];
        for (const group of batch.groups) {
          if (!group.nodes.some((n) => n.isConnected)) continue;
          const segs = snapshotGroupOriginals(group, originals);
          liveGroups.push(group);
          payloadGroups.push(segs);
        }
        if (!liveGroups.length) continue;

        let resp;
        try {
          resp = await chrome.runtime.sendMessage({
            type: "CONVERT_SEGMENTS",
            groups: payloadGroups,
            settings: currentSettings
          });
        } catch (_e) {
          return;
        }

        if (!resp || !resp.ok || isCancelled()) {
          return;
        }

        if (resp.mode) stats.lastMode = resp.mode;
        const outGroups = resp.groups || [];

        withSelfMutation(() => {
          for (let j = 0; j < liveGroups.length; j++) {
            const applied = applyGroupResult(liveGroups[j], outGroups[j], convertedNodes, lastWritten);
            if (applied > 0) {
              stats.paragraphs++;
            }
          }
        });
      }
    }

    try {
      const concurrency = Math.min(MAX_IN_FLIGHT, batches.length);
      const workers = [];
      for (let w = 0; w < concurrency; w++) {
        workers.push(runWorker());
      }
      await Promise.all(workers);
    } finally {
      if (!isFullPass || runSeq === myRun) {
        stats.pending = false;
      }
    }
  }

  async function convertTitle(myRun) {
    if (!document.title || !JP_RE.test(document.title)) return;
    if (originalTitle === null) originalTitle = document.title;
    try {
      const resp = await chrome.runtime.sendMessage({
        type: "CONVERT_SEGMENTS",
        groups: [[originalTitle]],
        settings: currentSettings
      });
      if (
        resp &&
        resp.ok &&
        active &&
        runSeq === myRun &&
        Array.isArray(resp.groups) &&
        Array.isArray(resp.groups[0]) &&
        typeof resp.groups[0][0] === "string"
      ) {
        document.title = resp.groups[0][0];
      }
    } catch (_e) {
      // ignore
    }
  }

  function restoreAll() {
    withSelfMutation(() => {
      restoreNodes(convertedNodes, originals, lastWritten);
      if (originalTitle !== null) {
        document.title = originalTitle;
      }
    });
    stats.paragraphs = 0;
    stats.totalGroups = 0;
    stats.pending = false;
  }

  function schedulePending() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(async () => {
      if (!active) return;
      const raw = Array.from(pendingRoots);
      pendingRoots.clear();

      const roots = normalizeMutationRoots(raw);
      if (!roots.length) return;

      const groups = [];
      for (const r of roots) {
        groups.push(...collectTextGroups(r, originals, { convertedNodes, forceReconvert: false }));
      }
      if (groups.length) {
        await convertGroupsProgressive(groups, { isFullPass: false, runId: runSeq });
      }
    }, MUTATION_DEBOUNCE_MS);
  }

  function startObserver() {
    if (observer || !document.body) return;
    observer = new MutationObserver((mutations) => {
      if (!active || isMutatingSelf) return;
      for (const m of mutations) {
        if (m.type === "childList") {
          for (const nd of m.addedNodes) {
            if (!hasSkippedAncestor(nd)) {
              pendingRoots.add(nd);
            }
          }
        } else if (m.type === "characterData" && m.target) {
          const nd = m.target;
          if (hasSkippedAncestor(nd)) continue;
          // Ignore echoes of our own writes
          if (lastWritten.get(nd) === nd.nodeValue) continue;
          // Page script updated text itself; refresh stored original and reconvert its block
          originals.set(nd, nd.nodeValue);
          lastWritten.delete(nd);
          convertedNodes.delete(nd);
          pendingRoots.add(nd);
        }
      }
      if (pendingRoots.size) schedulePending();
    });
    observer.observe(document.body, { childList: true, subtree: true, characterData: true });
  }

  function stopObserver() {
    if (observer) {
      observer.disconnect();
      observer = null;
    }
    pendingRoots.clear();
    clearTimeout(debounceTimer);
  }

  async function applySettings(forceReconvert = false) {
    if (isOwnPlayground()) return;

    const s = { ...DEFAULT_SETTINGS, ...(await chrome.storage.local.get(DEFAULT_SETTINGS)) };
    const host = location.hostname;
    const isDisabledHost = Array.isArray(s.disabledHosts) && s.disabledHosts.includes(host);
    const shouldRun = Boolean(s.enabled) && !isDisabledHost;
    const newKey = makeKey(s);

    if (!shouldRun) {
      runSeq++;
      active = false;
      stopObserver();
      restoreAll();
      return;
    }

    const profileChanged = newKey !== settingsKey;
    settingsKey = newKey;
    currentSettings = {
      kakikae: s.kakikae,
      mazegaki: s.mazegaki ?? DEFAULT_SETTINGS.mazegaki,
      jion: s.jion,
      you: s.you,
      sokuon: s.sokuon,
      kouki_ivs: s.kouki_ivs
    };
    active = true;
    startObserver();

    if (profileChanged || forceReconvert) {
      const myRun = ++runSeq;
      convertedNodes.clear();
      pendingRoots.clear();
      clearTimeout(debounceTimer);

      const titlePromise = convertTitle(myRun);
      if (document.body) {
        const groups = collectTextGroups(document.body, originals, { forceReconvert: true });
        await convertGroupsProgressive(groups, { isFullPass: true, runId: myRun });
      }
      await titlePromise;
    }
  }

  chrome.storage.onChanged.addListener((_changes, area) => {
    if (area === "local") applySettings(false);
  });

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg !== "object") return false;

    if (msg.type === "CONVERT_NOW") {
      applySettings(true).then(() => sendResponse({ ok: true }));
      return true;
    }

    if (msg.type === "GET_STATS") {
      sendResponse({
        ok: true,
        active,
        paragraphs: stats.paragraphs,
        nodes: convertedNodes.size,
        totalGroups: stats.totalGroups,
        pending: stats.pending,
        mode: stats.lastMode
      });
      return false;
    }

    return false;
  });

  if (typeof window !== "undefined") {
    window.addEventListener("pagehide", () => {
      runSeq++;
      active = false;
      stopObserver();
    });
  }

  applySettings(true);
})();
