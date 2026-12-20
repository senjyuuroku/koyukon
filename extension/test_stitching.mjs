#!/usr/bin/env node
// Fast Node.js verification suite for seiji-seikana browser extension
// Tests paragraph-context DOM grouping, apply/restore, viewport sorting,
// background LRU caching, 404 fallback to /api/convert_batch, and manifest validity.

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

const stitching = require(path.join(__dirname, "stitching.js"));
const bg = require(path.join(__dirname, "background.js"));

// ---------- Minimal Mock DOM ----------

class MockNode {
  constructor(nodeType) {
    this.nodeType = nodeType;
    this.parentNode = null;
    this.parentElement = null;
    this.childNodes = [];
    this.isConnected = true;
  }

  get firstChild() {
    return this.childNodes.length ? this.childNodes[0] : null;
  }

  get nextSibling() {
    if (!this.parentNode) return null;
    const idx = this.parentNode.childNodes.indexOf(this);
    if (idx < 0 || idx + 1 >= this.parentNode.childNodes.length) return null;
    return this.parentNode.childNodes[idx + 1];
  }
}

class MockText extends MockNode {
  constructor(text) {
    super(3);
    this.nodeName = "#text";
    this.nodeValue = String(text);
  }
}

class MockElement extends MockNode {
  constructor(tagName, attrs = {}, rect = null) {
    super(1);
    this.tagName = tagName.toUpperCase();
    this.nodeName = this.tagName;
    this._attrs = new Map();
    for (const [k, v] of Object.entries(attrs)) {
      this._attrs.set(k.toLowerCase(), String(v));
    }
    this._rect = rect;
  }

  get isContentEditable() {
    const attr = this._attrs.get("contenteditable");
    return attr !== undefined && attr.toLowerCase() !== "false";
  }

  getAttribute(name) {
    const key = String(name).toLowerCase();
    return this._attrs.has(key) ? this._attrs.get(key) : null;
  }

  appendChild(child) {
    child.parentNode = this;
    child.parentElement = this;
    this.childNodes.push(child);
    return child;
  }

  contains(other) {
    let cur = other;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentNode;
    }
    return false;
  }

  getBoundingClientRect() {
    return this._rect || { top: 0, bottom: 20, left: 0, right: 100, width: 100, height: 20 };
  }
}

function el(tag, attrsOrChildren, ...rest) {
  let attrs = {};
  let children = [];
  let rect = null;

  if (
    attrsOrChildren &&
    typeof attrsOrChildren === "object" &&
    !(attrsOrChildren instanceof MockNode) &&
    !Array.isArray(attrsOrChildren)
  ) {
    const { _rect, ...cleanAttrs } = attrsOrChildren;
    attrs = cleanAttrs;
    rect = _rect || null;
    children = rest;
  } else if (attrsOrChildren !== undefined) {
    children = [attrsOrChildren, ...rest];
  }

  const node = new MockElement(tag, attrs, rect);
  for (const ch of children.flat()) {
    if (typeof ch === "string") {
      node.appendChild(new MockText(ch));
    } else if (ch instanceof MockNode) {
      node.appendChild(ch);
    }
  }
  return node;
}

// ---------- Test Runner ----------

const tests = [];
function test(name, fn) {
  tests.push({ name, fn });
}

test("1. Wikipedia-style inline tags (<a>, <b>, <span>) grouped as one paragraph + lossless restore", () => {
  const originals = new WeakMap();
  const lastWritten = new WeakMap();
  const convertedNodes = new Set();

  const p = el(
    "p",
    "庭に",
    el("a", { href: "/wiki/いる" }, "いる"),
    "猫は餌が",
    el("b", "いる"),
    el("span", "ので。")
  );
  const root = el("article", p);

  const groups = stitching.collectTextGroups(root, originals);
  assert.equal(groups.length, 1);
  assert.equal(groups[0].anchorEl, p);
  assert.deepEqual(groups[0].segments, ["庭に", "いる", "猫は餌が", "いる", "ので。"]);

  const snapshot = stitching.snapshotGroupOriginals(groups[0], originals);
  assert.deepEqual(snapshot, ["庭に", "いる", "猫は餌が", "いる", "ので。"]);

  const applied = stitching.applyGroupResult(
    groups[0],
    ["庭に", "ゐる", "猫は餌が", "いる", "ので。"],
    convertedNodes,
    lastWritten
  );
  assert.equal(applied, 5);
  assert.equal(convertedNodes.size, 5);
  assert.deepEqual(
    groups[0].nodes.map((n) => n.nodeValue),
    ["庭に", "ゐる", "猫は餌が", "いる", "ので。"]
  );

  // Lossless restore brings every Text node back to exact original
  const restored = stitching.restoreNodes(convertedNodes, originals, lastWritten);
  assert.equal(restored, 5);
  assert.equal(convertedNodes.size, 0);
  assert.deepEqual(
    groups[0].nodes.map((n) => n.nodeValue),
    ["庭に", "いる", "猫は餌が", "いる", "ので。"]
  );
});

test("2. Splits at <br> and nested block elements cleanly", () => {
  const originals = new WeakMap();
  const tree = el(
    "div",
    "先頭の文",
    el("p", "一行目", el("br"), "二行目", el("a", "の続き")),
    "末尾の文"
  );

  const groups = stitching.collectTextGroups(tree, originals);
  assert.deepEqual(
    groups.map((g) => g.segments),
    [["先頭の文"], ["一行目"], ["二行目", "の続き"], ["末尾の文"]]
  );
});

test("3. Nested <ruby>漢字<rt>かんじ</rt></ruby> skips <rt>/<rp> WITHOUT breaking sentence context", () => {
  const originals = new WeakMap();
  const convertedNodes = new Set();

  const rtText = new MockText("かんじ");
  const rpOpen = new MockText("(");
  const rpClose = new MockText(")");
  const tree = el(
    "p",
    "これは",
    el("ruby", "漢字", el("rp", rpOpen), el("rt", rtText), el("rp", rpClose)),
    "です。"
  );

  const groups = stitching.collectTextGroups(tree, originals);
  assert.equal(groups.length, 1);
  assert.deepEqual(groups[0].segments, ["これは", "漢字", "です。"]);

  stitching.snapshotGroupOriginals(groups[0], originals);
  stitching.applyGroupResult(groups[0], ["これは", "漢字", "です。"], convertedNodes);

  // <rt> and <rp> remain completely untouched and excluded from convertedNodes
  assert.equal(rtText.nodeValue, "かんじ");
  assert.equal(rpOpen.nodeValue, "(");
  assert.equal(rpClose.nodeValue, ")");
  assert.equal(convertedNodes.has(rtText), false);
});

test("4. Skips <code>, <pre>, <script>, <style>, and [contenteditable] subtrees", () => {
  const originals = new WeakMap();
  const codeText = new MockText("画数()");
  const preText = new MockText("国語辞書");
  const editableText = new MockText("編集中の文章");
  const scriptText = new MockText("const 国 = 1;");

  const tree = el(
    "div",
    el(
      "p",
      "関数",
      el("code", codeText),
      "で図画を描く。",
      el("span", { contenteditable: "true" }, editableText),
      "以上。"
    ),
    el("pre", preText),
    el("script", scriptText)
  );

  const groups = stitching.collectTextGroups(tree, originals);
  assert.deepEqual(
    groups.map((g) => g.segments),
    [["関数"], ["で図画を描く。"], ["以上。"]]
  );

  assert.equal(stitching.hasSkippedAncestor(codeText), true);
  assert.equal(stitching.hasSkippedAncestor(editableText), true);
  assert.equal(stitching.hasSkippedAncestor(preText), true);
  assert.equal(stitching.hasSkippedAncestor(scriptText), true);
});

test("5. Length-changing conversions apply accurately and restore losslessly", () => {
  const originals = new WeakMap();
  const convertedNodes = new Set();

  const p = el("p", el("a", "きゅう"), "な坂で", el("b", "ちょうちょ"), "を見た。");
  const groups = stitching.collectTextGroups(p, originals);
  assert.equal(groups.length, 1);
  assert.deepEqual(groups[0].segments, ["きゅう", "な坂で", "ちょうちょ", "を見た。"]);

  stitching.snapshotGroupOriginals(groups[0], originals);
  stitching.applyGroupResult(
    groups[0],
    ["きふ", "な坂で", "てふてふ", "を見た。"],
    convertedNodes
  );

  assert.deepEqual(
    groups[0].nodes.map((n) => n.nodeValue),
    ["きふ", "な坂で", "てふてふ", "を見た。"]
  );
  assert.equal(groups[0].nodes[0].nodeValue.length, 2); // shrunk from 3 -> 2
  assert.equal(groups[0].nodes[2].nodeValue.length, 4); // shrunk from 5 -> 4

  stitching.restoreNodes(convertedNodes, originals);
  assert.deepEqual(
    groups[0].nodes.map((n) => n.nodeValue),
    ["きゅう", "な坂で", "ちょうちょ", "を見た。"]
  );
});

test("6. Skips non-Japanese groups, trims outer indentation whitespace, keeps internal whitespace", () => {
  const originals = new WeakMap();
  const tree = el(
    "div",
    "\n  ",
    el("p", "Hello ", el("b", "world"), " 2026!"),
    el("p", "\n  ", el("a", "東京"), " ", el("a", "大学"), "\n"),
    el("p", "カタカナ", el("span", "テスト"))
  );

  const groups = stitching.collectTextGroups(tree, originals);
  assert.deepEqual(
    groups.map((g) => g.segments),
    [
      ["東京", " ", "大学"],
      ["カタカナ", "テスト"]
    ]
  );
});

test("7. Viewport-first prioritization orders visible -> near -> off-screen -> hidden", () => {
  const originals = new WeakMap();
  const pFarBelow = el("p", { _rect: { top: 2500, bottom: 2540, width: 600, height: 40 } }, "遠い下の段落");
  const pFarAbove = el("p", { _rect: { top: -1400, bottom: -1360, width: 600, height: 40 } }, "遠い上の段落");
  const pVisible2 = el("p", { _rect: { top: 320, bottom: 380, width: 600, height: 60 } }, "画面内の二番目");
  const pVisible1 = el("p", { _rect: { top: 40, bottom: 100, width: 600, height: 60 } }, "画面内の一番目");
  const pNearBelow = el("p", { _rect: { top: 920, bottom: 960, width: 600, height: 40 } }, "画面直下の段落");
  const pHidden = el("p", { _rect: { top: 0, bottom: 0, width: 0, height: 0 } }, "非表示の段落");

  const doc = el("main", pFarBelow, pFarAbove, pVisible2, pVisible1, pNearBelow, pHidden);
  const groups = stitching.collectTextGroups(doc, originals);
  const prioritized = stitching.prioritizeGroupsByViewport(groups, 800);

  assert.deepEqual(
    prioritized.map((p) => p.group.segments[0]),
    [
      "画面内の一番目",
      "画面内の二番目",
      "画面直下の段落",
      "遠い上の段落",
      "遠い下の段落",
      "非表示の段落"
    ]
  );
  assert.equal(prioritized[0].tier, 0);
  assert.equal(prioritized[1].tier, 0);
  assert.equal(prioritized[2].tier, 1);
  assert.equal(prioritized[5].tier, 3);
});

test("8. Mutation root normalization promotes inline additions to block ancestor with full context", () => {
  const originals = new WeakMap();
  const convertedNodes = new Set();

  const existingText = new MockText("庭に");
  const p = el("p", existingText);
  const root = el("div", p);

  // First pass converts "庭に"
  const g1 = stitching.collectTextGroups(root, originals);
  stitching.snapshotGroupOriginals(g1[0], originals);
  stitching.applyGroupResult(g1[0], ["庭に"], convertedNodes);

  // SPA dynamically inserts <a>いる</a> inside <p>
  const addedLink = el("a", "いる");
  p.appendChild(addedLink);

  const normalized = stitching.normalizeMutationRoots([addedLink, p]);
  assert.deepEqual(normalized, [p]);

  const g2 = stitching.collectTextGroups(normalized[0], originals, {
    convertedNodes,
    forceReconvert: false
  });
  assert.equal(g2.length, 1);
  assert.deepEqual(g2[0].segments, ["庭に", "いる"]);
});

test("9. Background LRU cache hit and automatic 404 fallback to /api/convert_batch", async () => {
  const settings = {
    serverUrl: "http://127.0.0.1:8765",
    kakikae: "standard",
    jion: "on",
    you: "conservative",
    sokuon: "large",
    kouki_ivs: false
  };

  // Verify exact groupCacheKey format: profileKey + "\0" + segments.join("\uE000")
  const key = bg.groupCacheKey(settings, ["画家は", "画面"]);
  assert.equal(key, `${bg.profileKey(settings)}\0画家は\uE000画面`);

  // Part A: /api/convert_segments succeeds and caches
  let fetchCalls = 0;
  const segCache = new Map();
  const fbMap = new Map();
  const mockFetchOk = async (url, init) => {
    fetchCalls++;
    assert.equal(url, "http://127.0.0.1:8765/api/convert_segments");
    const body = JSON.parse(init.body);
    assert.deepEqual(body.groups, [["画家は", "画面", "を細かく", "区画", "した。"]]);
    return {
      ok: true,
      status: 200,
      json: async () => ({
        groups: [["畫家は", "畫面", "を細かく", "區劃", "した。"]],
        count: 1,
        latency_ms: 4.2
      })
    };
  };

  const r1 = await bg.convertSegmentsWithFallback(
    [["画家は", "画面", "を細かく", "区画", "した。"]],
    settings,
    { fetch: mockFetchOk, segmentCache: segCache, fallbackMap: fbMap }
  );
  assert.equal(r1.ok, true);
  assert.equal(r1.mode, "segments");
  assert.deepEqual(r1.groups, [["畫家は", "畫面", "を細かく", "區劃", "した。"]]);
  assert.equal(fetchCalls, 1);

  // Identical group hits LRU cache in 0 network calls
  const r2 = await bg.convertSegmentsWithFallback(
    [["画家は", "画面", "を細かく", "区画", "した。"]],
    settings,
    { fetch: mockFetchOk, segmentCache: segCache, fallbackMap: fbMap }
  );
  assert.equal(r2.ok, true);
  assert.equal(r2.cached, 1);
  assert.deepEqual(r2.groups, [["畫家は", "畫面", "を細かく", "區劃", "した。"]]);
  assert.equal(fetchCalls, 1);

  // Part B: 404 on /api/convert_segments gracefully falls back to /api/convert_batch
  const seenUrls = [];
  const segCache2 = new Map();
  const fbMap2 = new Map();
  const mockFetch404 = async (url, init) => {
    seenUrls.push(url);
    if (url.endsWith("/api/convert_segments")) {
      return { ok: false, status: 404 };
    }
    if (url.endsWith("/api/convert_batch")) {
      const body = JSON.parse(init.body);
      assert.deepEqual(body.texts, ["庭に", "いる", "学校"]);
      return {
        ok: true,
        status: 200,
        json: async () => ({
          outputs: ["庭に", "ゐる", "學校"],
          latency_ms: 6.1
        })
      };
    }
    throw new Error(`Unexpected URL: ${url}`);
  };

  const r3 = await bg.convertSegmentsWithFallback(
    [["庭に", "いる"], ["学校"]],
    settings,
    { fetch: mockFetch404, segmentCache: segCache2, fallbackMap: fbMap2 }
  );
  assert.equal(r3.ok, true);
  assert.equal(r3.fallback, true);
  assert.equal(r3.mode, "batch_fallback");
  assert.deepEqual(r3.groups, [["庭に", "ゐる"], ["學校"]]);
  assert.deepEqual(seenUrls, [
    "http://127.0.0.1:8765/api/convert_segments",
    "http://127.0.0.1:8765/api/convert_batch"
  ]);
});

test("10. manifest.json is valid JSON and loads stitching.js before content.js", () => {
  const raw = fs.readFileSync(path.join(__dirname, "manifest.json"), "utf8");
  const manifest = JSON.parse(raw);
  assert.equal(manifest.manifest_version, 3);
  assert.ok(Array.isArray(manifest.content_scripts) && manifest.content_scripts.length >= 1);
  const jsList = manifest.content_scripts[0].js;
  assert.deepEqual(jsList, ["stitching.js", "content.js"]);
});

// ---------- Execute ----------

let passed = 0;
for (const t of tests) {
  try {
    await t.fn();
    console.log(`PASS: ${t.name}`);
    passed++;
  } catch (err) {
    console.error(`FAIL: ${t.name}`);
    console.error(err);
    process.exitCode = 1;
  }
}

if (process.exitCode) {
  console.error(`\n${passed}/${tests.length} tests passed.`);
} else {
  console.log(`\nAll ${passed}/${tests.length} tests passed!`);
}
