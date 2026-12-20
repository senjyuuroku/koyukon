// Pure DOM paragraph-context grouping, viewport prioritization, and lossless apply/restore helpers.
// Loaded before content.js in browser content scripts and importable directly from Node.js tests.

((globalObj) => {
  "use strict";

  const ELEMENT_NODE = 1;
  const TEXT_NODE = 3;

  // Japanese Hiragana, Katakana, CJK Extension A, and Unified Ideographs
  const JP_RE = /[\u3040-\u30FF\u3400-\u9FFF]/;
  const WHITESPACE_ONLY_RE = /^\s*$/;

  const SKIP_TAGS = new Set([
    "SCRIPT", "STYLE", "NOSCRIPT", "CODE", "PRE", "KBD", "SAMP",
    "TEXTAREA", "INPUT", "SELECT", "OPTION", "SVG", "MATH",
    "CANVAS", "IFRAME", "RT", "RP"
  ]);

  // Invisible metadata or ruby glosses that should be skipped WITHOUT splitting the surrounding sentence run
  const NON_SPLITTING_SKIP_TAGS = new Set([
    "RT", "RP", "SCRIPT", "STYLE", "NOSCRIPT"
  ]);

  // Hard inline line-break tag that splits paragraph runs
  const BREAK_TAGS = new Set(["BR"]);

  // Block-level container tags that establish paragraph/inline-run boundaries
  const BLOCK_TAGS = new Set([
    "P", "LI", "H1", "H2", "H3", "H4", "H5", "H6",
    "TD", "TH", "BLOCKQUOTE", "FIGCAPTION", "DD", "DT",
    "CAPTION", "SUMMARY", "ARTICLE", "SECTION", "DIV",
    "HEADER", "FOOTER", "MAIN", "ASIDE", "NAV",
    "UL", "OL", "DL", "TABLE", "THEAD", "TBODY", "TFOOT", "TR",
    "FORM", "FIELDSET", "LEGEND", "ADDRESS", "DETAILS", "DIALOG", "HR"
  ]);

  const MAX_GROUP_SEGMENTS = 128;
  const MAX_GROUP_CHARS = 4000;

  function getTagName(el) {
    if (!el) return "";
    return String(el.tagName || el.nodeName || "").toUpperCase();
  }

  function isContentEditableElement(el) {
    if (!el || el.nodeType !== ELEMENT_NODE) return false;
    if (el.isContentEditable === true) return true;
    if (typeof el.getAttribute === "function") {
      const attr = el.getAttribute("contenteditable");
      if (attr !== null && String(attr).toLowerCase() !== "false") return true;
    }
    return false;
  }

  function isSkippedElement(el) {
    if (!el || el.nodeType !== ELEMENT_NODE) return false;
    const tag = getTagName(el);
    if (SKIP_TAGS.has(tag)) return true;
    if (isContentEditableElement(el)) return true;
    return false;
  }

  function hasSkippedAncestor(node) {
    let cur = node && node.nodeType === ELEMENT_NODE ? node : (node ? (node.parentElement || node.parentNode) : null);
    while (cur && cur.nodeType === ELEMENT_NODE) {
      if (isSkippedElement(cur)) return true;
      cur = cur.parentElement || cur.parentNode;
    }
    return false;
  }

  function isBlockElement(el) {
    if (!el || el.nodeType !== ELEMENT_NODE) return false;
    return BLOCK_TAGS.has(getTagName(el));
  }

  function findNearestBlock(node) {
    if (!node) return null;
    if (node.nodeType === ELEMENT_NODE && isBlockElement(node)) {
      return node;
    }
    let cur = node.nodeType === ELEMENT_NODE ? node : (node.parentElement || node.parentNode);
    let lastElement = cur && cur.nodeType === ELEMENT_NODE ? cur : null;
    while (cur && cur.nodeType === ELEMENT_NODE) {
      if (isBlockElement(cur)) return cur;
      lastElement = cur;
      cur = cur.parentElement || cur.parentNode;
    }
    return lastElement;
  }

  function getSourceText(textNode, originals) {
    if (originals && originals.has(textNode)) {
      return originals.get(textNode);
    }
    return textNode.nodeValue;
  }

  /**
   * Walk `root` and group inline Text nodes by their nearest block-level ancestor,
   * splitting at <br>, nested block elements, and visible skipped elements (like <code>),
   * while skipping <rt>/<rp> inside <ruby> WITHOUT breaking sentence context.
   *
   * Returns Array<{ anchorEl: Element|null, nodes: Text[], segments: string[] }>.
   */
  function collectTextGroups(root, originals, options) {
    const opts = options || {};
    const convertedNodes = opts.convertedNodes || null;
    const forceReconvert = opts.forceReconvert !== false;
    const maxSegments = opts.maxGroupSegments || MAX_GROUP_SEGMENTS;
    const maxChars = opts.maxGroupChars || MAX_GROUP_CHARS;

    if (!root) return [];
    if (hasSkippedAncestor(root)) return [];

    const groups = [];
    let currentNodes = [];
    let currentSegments = [];
    let currentChars = 0;
    let activeBlock = findNearestBlock(root);

    function flushRun() {
      if (!currentNodes.length) return;

      // Trim leading/trailing pure-whitespace text nodes (e.g. HTML indentation),
      // while preserving internal whitespace nodes so word/clause spacing stays exact.
      let start = 0;
      let end = currentNodes.length - 1;
      while (start <= end && WHITESPACE_ONLY_RE.test(currentSegments[start])) start++;
      while (end >= start && WHITESPACE_ONLY_RE.test(currentSegments[end])) end--;

      if (start <= end) {
        const nodes = currentNodes.slice(start, end + 1);
        const segments = currentSegments.slice(start, end + 1);
        const joined = segments.join("");
        if (JP_RE.test(joined)) {
          const needsWork = forceReconvert || !convertedNodes || nodes.some((n) => !convertedNodes.has(n));
          if (needsWork) {
            const anchorEl = activeBlock || (nodes[0] && (nodes[0].parentElement || nodes[0].parentNode)) || null;
            groups.push({ anchorEl, nodes, segments });
          }
        }
      }

      currentNodes = [];
      currentSegments = [];
      currentChars = 0;
    }

    function walk(node) {
      if (!node) return;

      if (node.nodeType === TEXT_NODE) {
        if (node.isConnected === false) return;
        const src = getSourceText(node, originals);
        if (!src) return;

        // Guard against pathological single-block pages with thousands of inline text nodes
        if (
          currentNodes.length >= maxSegments ||
          (currentChars > 0 && currentChars + src.length > maxChars)
        ) {
          flushRun();
        }
        currentNodes.push(node);
        currentSegments.push(src);
        currentChars += src.length;
        return;
      }

      if (node.nodeType !== ELEMENT_NODE) return;

      const tag = getTagName(node);
      if (isSkippedElement(node)) {
        if (!NON_SPLITTING_SKIP_TAGS.has(tag)) {
          flushRun();
        }
        return;
      }

      if (BREAK_TAGS.has(tag)) {
        flushRun();
        return;
      }

      if (BLOCK_TAGS.has(tag)) {
        flushRun();
        const prevBlock = activeBlock;
        activeBlock = node;
        for (let child = node.firstChild; child; child = child.nextSibling) {
          walk(child);
        }
        flushRun();
        activeBlock = prevBlock;
        return;
      }

      // Inline container (A, B, SPAN, STRONG, EM, RUBY, RB, SMALL, MARK, SUP, SUB, etc.)
      for (let child = node.firstChild; child; child = child.nextSibling) {
        walk(child);
      }
    }

    walk(root);
    flushRun();
    return groups;
  }

  /**
   * Deduplicate DOM roots (for MutationObserver batches):
   * promotes inline/text nodes to their nearest block ancestor and drops roots contained in another root.
   */
  function normalizeMutationRoots(rawRoots) {
    const candidates = [];
    const seen = new Set();
    for (const r of rawRoots) {
      if (!r || r.isConnected === false) continue;
      if (hasSkippedAncestor(r)) continue;
      const target = (r.nodeType === ELEMENT_NODE && isBlockElement(r))
        ? r
        : (findNearestBlock(r) || r);
      if (!target || target.isConnected === false || hasSkippedAncestor(target)) continue;
      if (seen.has(target)) continue;
      seen.add(target);
      candidates.push(target);
    }

    if (candidates.length <= 1) return candidates;

    return candidates.filter((el) => {
      for (const other of candidates) {
        if (other === el) continue;
        if (typeof other.contains === "function" && other.contains(el)) {
          return false;
        }
      }
      return true;
    });
  }

  /**
   * Sort groups so visible viewport paragraphs come FIRST (top-to-bottom),
   * followed by near-viewport paragraphs, then off-screen paragraphs by distance,
   * and hidden/zero-size elements last.
   *
   * Returns Array<{ group, tier, dist, index }> or sorted groups directly with tier metadata attached.
   */
  function prioritizeGroupsByViewport(groups, viewportHeight) {
    const vh = (typeof viewportHeight === "number" && viewportHeight > 0) ? viewportHeight : 800;
    const nearMargin = Math.round(vh * 0.6);

    const scored = groups.map((group, index) => {
      const el = group.anchorEl || (group.nodes[0] && (group.nodes[0].parentElement || group.nodes[0].parentNode));
      let tier = 2;
      let dist = index;

      if (el && typeof el.getBoundingClientRect === "function") {
        try {
          const rect = el.getBoundingClientRect();
          const hasBox = rect && (rect.width > 0 || rect.height > 0 || rect.top !== 0 || rect.bottom !== 0);
          if (!hasBox) {
            tier = 3;
            dist = index;
          } else if (rect.bottom >= 0 && rect.top <= vh) {
            // Visible inside viewport: top-to-bottom
            tier = 0;
            dist = rect.top;
          } else if (rect.top > vh && rect.top <= vh + nearMargin) {
            // Just below viewport
            tier = 1;
            dist = rect.top - vh;
          } else if (rect.bottom < 0 && rect.bottom >= -nearMargin) {
            // Just above viewport (slight preference to below-viewport at equal distance)
            tier = 1;
            dist = -rect.bottom + 0.5;
          } else if (rect.top > vh) {
            tier = 2;
            dist = rect.top - vh;
          } else {
            tier = 2;
            dist = -rect.bottom + 0.5;
          }
        } catch (_e) {
          tier = 2;
          dist = index;
        }
      }

      return { group, tier, dist, index };
    });

    scored.sort((a, b) => {
      if (a.tier !== b.tier) return a.tier - b.tier;
      if (a.dist !== b.dist) return a.dist - b.dist;
      return a.index - b.index;
    });

    return scored;
  }

  /**
   * Snapshot original modern Japanese text for every Text node in a group before first mutation.
   * Returns the exact original segments array to send to the backend.
   */
  function snapshotGroupOriginals(group, originals) {
    const segments = new Array(group.nodes.length);
    for (let i = 0; i < group.nodes.length; i++) {
      const nd = group.nodes[i];
      if (!originals.has(nd)) {
        originals.set(nd, nd.nodeValue);
      }
      segments[i] = originals.get(nd);
    }
    return segments;
  }

  /**
   * Apply converted segment strings back to their exact Text nodes (handling length-changing conversions).
   * Returns number of nodes applied, or 0 if response length mismatches.
   */
  function applyGroupResult(group, convertedSegments, convertedNodes, lastWritten) {
    if (!group || !Array.isArray(convertedSegments)) return 0;
    if (convertedSegments.length !== group.nodes.length) return 0;

    let applied = 0;
    for (let i = 0; i < group.nodes.length; i++) {
      const nd = group.nodes[i];
      const out = convertedSegments[i];
      if (nd.isConnected === false || typeof out !== "string") continue;
      if (nd.nodeValue !== out) {
        nd.nodeValue = out;
      }
      if (lastWritten) lastWritten.set(nd, out);
      if (convertedNodes) convertedNodes.add(nd);
      applied++;
    }
    return applied;
  }

  /**
   * Losslessly restore every converted Text node to its exact stored original value.
   */
  function restoreNodes(convertedNodes, originals, lastWritten) {
    let restored = 0;
    for (const nd of convertedNodes) {
      if (nd.isConnected !== false && originals.has(nd)) {
        const orig = originals.get(nd);
        if (nd.nodeValue !== orig) {
          nd.nodeValue = orig;
        }
        restored++;
      }
      if (lastWritten) lastWritten.delete(nd);
    }
    convertedNodes.clear();
    return restored;
  }

  const api = {
    ELEMENT_NODE,
    TEXT_NODE,
    JP_RE,
    SKIP_TAGS,
    NON_SPLITTING_SKIP_TAGS,
    BREAK_TAGS,
    BLOCK_TAGS,
    getTagName,
    isContentEditableElement,
    isSkippedElement,
    hasSkippedAncestor,
    isBlockElement,
    findNearestBlock,
    collectTextGroups,
    normalizeMutationRoots,
    prioritizeGroupsByViewport,
    snapshotGroupOriginals,
    applyGroupResult,
    restoreNodes
  };

  if (globalObj) {
    globalObj.__seijiStitching = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
