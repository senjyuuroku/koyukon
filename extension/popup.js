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

let currentHost = "";
let activeTabId = null;

async function checkServer(url) {
  const pill = document.getElementById("srv-pill");
  const dot = document.getElementById("srv-dot");
  const txt = document.getElementById("srv-txt");
  dot.className = "dot";
  txt.textContent = "Checking...";
  if (pill) pill.title = "";

  try {
    const resp = await chrome.runtime.sendMessage({ type: "HEALTH_CHECK", serverUrl: url });
    if (resp && resp.ok) {
      dot.className = "dot ok";
      if (typeof resp.rss_mb === "number" && Number.isFinite(resp.rss_mb)) {
        txt.textContent = `Online · ${Math.round(resp.rss_mb)} MB`;
      } else {
        txt.textContent = `Online (${resp.engine || "hybrid"})`;
      }
      if (pill) {
        const parts = [`Engine: ${resp.engine || "hybrid"}`];
        if (typeof resp.specialists_loaded === "boolean") {
          parts.push(`Specialists: ${resp.specialists_loaded ? "loaded" : "not loaded"}`);
        }
        if (typeof resp.rss_mb === "number" && Number.isFinite(resp.rss_mb)) {
          parts.push(`RAM: ${resp.rss_mb.toFixed(1)} MB`);
        }
        pill.title = parts.join(" · ");
      }
    } else {
      dot.className = "dot err";
      txt.textContent = "Server Offline";
    }
  } catch (_e) {
    dot.className = "dot err";
    txt.textContent = "Server Offline";
  }
}

async function refreshTabStats() {
  const row = document.getElementById("tab-stats");
  const label = document.getElementById("tab-stats-label");
  const val = document.getElementById("tab-stats-val");
  if (!row || !label || !val || activeTabId == null) return;

  try {
    const resp = await chrome.tabs.sendMessage(activeTabId, { type: "GET_STATS" });
    if (!resp || !resp.ok) {
      row.classList.remove("visible");
      return;
    }

    row.classList.add("visible");
    if (!resp.active) {
      label.textContent = "This tab";
      val.textContent = "Paused · original restored";
      return;
    }

    label.textContent = resp.mode === "batch_fallback" ? "Legacy batch" : "Paragraph context";
    const paras = Number(resp.paragraphs) || 0;
    const nodes = Number(resp.nodes) || 0;
    const total = Number(resp.totalGroups) || 0;

    if (resp.pending && total > 0) {
      val.textContent = `${paras}/${total} ¶ · ${nodes} nodes…`;
    } else {
      val.textContent = `${paras} ¶ · ${nodes} nodes`;
    }
  } catch (_e) {
    // Active tab has no content script (chrome://, about:, PDF, etc.)
    row.classList.remove("visible");
  }
}

async function init() {
  const s = { ...DEFAULT_SETTINGS, ...(await chrome.storage.local.get(DEFAULT_SETTINGS)) };
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  activeTabId = tab && typeof tab.id === "number" ? tab.id : null;
  try {
    currentHost = tab && tab.url ? new URL(tab.url).hostname : "";
  } catch (_e) {
    currentHost = "";
  }

  document.getElementById("site-host").textContent = currentHost || "(none)";
  document.getElementById("opt-enabled").checked = Boolean(s.enabled);
  document.getElementById("opt-site-off").checked = Boolean(currentHost && s.disabledHosts.includes(currentHost));
  document.getElementById("opt-kakikae").value = s.kakikae;
  document.getElementById("opt-mazegaki").checked = s.mazegaki !== "off";
  document.getElementById("opt-sokuon").value = s.sokuon;
  document.getElementById("opt-jion").value = s.jion;
  document.getElementById("opt-you").value = s.you;
  document.getElementById("opt-ivs").checked = Boolean(s.kouki_ivs);
  document.getElementById("opt-url").value = s.serverUrl;

  checkServer(s.serverUrl);
  refreshTabStats();

  const save = async () => {
    const cur = { ...DEFAULT_SETTINGS, ...(await chrome.storage.local.get(DEFAULT_SETTINGS)) };
    const hosts = new Set(cur.disabledHosts || []);
    if (currentHost) {
      if (document.getElementById("opt-site-off").checked) hosts.add(currentHost);
      else hosts.delete(currentHost);
    }
    const next = {
      enabled: document.getElementById("opt-enabled").checked,
      serverUrl: document.getElementById("opt-url").value.trim() || DEFAULT_SETTINGS.serverUrl,
      kakikae: document.getElementById("opt-kakikae").value,
      mazegaki: document.getElementById("opt-mazegaki").checked ? "on" : "off",
      sokuon: document.getElementById("opt-sokuon").value,
      jion: document.getElementById("opt-jion").value,
      you: document.getElementById("opt-you").value,
      kouki_ivs: document.getElementById("opt-ivs").checked,
      disabledHosts: Array.from(hosts)
    };
    await chrome.storage.local.set(next);
    setTimeout(refreshTabStats, 250);
  };

  for (const id of ["opt-enabled", "opt-site-off", "opt-kakikae", "opt-mazegaki", "opt-sokuon", "opt-jion", "opt-you", "opt-ivs"]) {
    document.getElementById(id).addEventListener("change", save);
  }
  document.getElementById("opt-url").addEventListener("change", async () => {
    await save();
    checkServer(document.getElementById("opt-url").value.trim());
  });

  document.getElementById("btn-now").addEventListener("click", async () => {
    if (activeTabId != null) {
      try {
        await chrome.tabs.sendMessage(activeTabId, { type: "CONVERT_NOW" });
        await refreshTabStats();
      } catch (_e) {
        // tab might be a chrome:// page
      }
    }
  });

  document.getElementById("btn-open").addEventListener("click", () => {
    const url = document.getElementById("opt-url").value.trim() || DEFAULT_SETTINGS.serverUrl;
    chrome.tabs.create({ url });
  });
}

init();
