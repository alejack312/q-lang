/**
 * Interactive documentation application controller for q-lang GitHub Pages.
 *
 * Implements:
 * - Hash routing (`#introduction`, `#playground`, `#manybody-mps`, etc.)
 * - Left sidebar hairline rail + responsive mobile drawer
 * - Sticky right "On this page" TOC with IntersectionObserver scroll-spy
 * - Double-framed syntax-highlighted code shells with tabs, copy, and live inline WASM execution
 * - Cmd+K / Ctrl+K instant fuzzy search modal with keyboard navigation
 * - 3-way System / Light / Dark theme persistence
 * - Full embedded WebAssembly Playground (M1–M10)
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends ./content.js, ./wasm-client.js
 */

import { NAV_SECTIONS, ORDERED_PAGE_IDS, PAGES, PLAYGROUND_PRESETS } from "./content.js";
import { initWasm, runWasmCommand } from "./wasm-client.js";

const sidebarEl = document.getElementById("sidebar");
const sidebarNavEl = document.getElementById("sidebarNav");
const docArticleEl = document.getElementById("docArticle");
const tocListEl = document.getElementById("tocList");
const shellGridEl = document.querySelector(".shell-grid");
const wasmStatusPillEl = document.getElementById("wasmStatusPill");
const wasmStatusTextEl = document.getElementById("wasmStatusText");
const mobileMenuBtn = document.getElementById("mobileMenuBtn");
const mobileBackdrop = document.getElementById("mobileBackdrop");
const searchModal = document.getElementById("searchModal");
const searchInput = document.getElementById("searchInput");
const searchResultsEl = document.getElementById("searchResults");
const copyPageMdBtn = document.getElementById("copyPageMdBtn");
const copyPageMdLabel = document.getElementById("copyPageMdLabel");

let currentPageId = "introduction";
let activeScrollObserver = null;
let searchMatches = [];
let searchSelectedIdx = 0;

/* ==========================================================================
   Theme Management (System / Light / Dark)
   ========================================================================== */
function applyTheme(pref) {
  const dark =
    pref === "dark" ||
    (pref === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
  document.documentElement.setAttribute("data-theme-pref", pref);
  try {
    localStorage.setItem("qlang-theme", pref);
  } catch (_) {}
  document.querySelectorAll(".theme-seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.themeSet === pref);
  });
}

function initThemeControls() {
  const initialPref = document.documentElement.getAttribute("data-theme-pref") || "system";
  applyTheme(initialPref);

  document.querySelectorAll(".theme-seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.themeSet));
  });

  document.getElementById("quickThemeBtn")?.addEventListener("click", () => {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    applyTheme(isDark ? "light" : "dark");
  });

  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    const pref = document.documentElement.getAttribute("data-theme-pref") || "system";
    if (pref === "system") applyTheme("system");
  });
}

/* ==========================================================================
   Lightweight Syntax Highlighter (Zero External Dependencies)
   ========================================================================== */
function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function highlightCode(raw, lang) {
  if (lang === "plain") {
    return escapeHtml(raw);
  }

  const lines = raw.split("\n");
  const kwPattern =
    lang === "py"
      ? /\b(import|from|as|def|return|assert|if|else|for|in|print|True|False|None)\b/g
      : lang === "bash"
        ? /\b(git|cd|cargo|node|python3|qlang|cp)\b/g
        : /\b(let|int|const|param|circuit|qfree|mfree|adjoint|for|while|if|else|return|import|from|await|async|export|in)\b/g;

  const tyPattern =
    /\b(Qubit|QRegister|Bit|Int|Float|Bool|String|Graph|Hypergraph|Init|DensityMatrix|Channel|POVM|Measurement|WalkResult|SearchResult|PhaseResult|Array)\b/g;

  return lines
    .map((line) => {
      // Split comments cleanly before tokenizing code portion
      const cmtIdx =
        lang === "py" || lang === "bash" ? line.indexOf("#") : line.indexOf("//");
      let codePart = cmtIdx >= 0 ? line.slice(0, cmtIdx) : line;
      const commentPart = cmtIdx >= 0 ? line.slice(cmtIdx) : "";

      // Protect string literals with placeholders
      const strings = [];
      codePart = escapeHtml(codePart).replace(/(&quot;[^&]*?&quot;|'[^']*?')/g, (m) => {
        const idx = strings.push(`<span class="tok-str">${m}</span>`) - 1;
        return `\u0000STR${idx}\u0000`;
      });

      codePart = codePart
        .replace(kwPattern, '<span class="tok-kw">$1</span>')
        .replace(tyPattern, '<span class="tok-ty">$1</span>')
        .replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="tok-num">$1</span>')
        .replace(/\.([a-zA-Z_][a-zA-Z0-9_]*)(?=\s*\()/g, '.<span class="tok-fn">$1</span>')
        .replace(/\u0000STR(\d+)\u0000/g, (_, idx) => strings[Number(idx)]);

      const cmtHtml = commentPart ? `<span class="tok-cmt">${escapeHtml(commentPart)}</span>` : "";
      return codePart + cmtHtml;
    })
    .join("\n");
}

/* ==========================================================================
   Sidebar Navigation & Mobile Drawer
   ========================================================================== */
function renderSidebar() {
  sidebarNavEl.innerHTML = NAV_SECTIONS.map(
    (section) => `
      <div class="sidebar-group">
        <div class="sidebar-group-title">${escapeHtml(section.title)}</div>
        <ul class="sidebar-list">
          ${section.items
            .map(
              (item) => `
            <li>
              <a
                href="#${item.id}"
                class="sidebar-link${item.id === currentPageId ? " active" : ""}"
                data-route="${item.id}"
              >
                <span>${escapeHtml(item.title)}</span>
                ${item.badge ? `<span class="sidebar-badge">${escapeHtml(item.badge)}</span>` : ""}
              </a>
            </li>`,
            )
            .join("")}
        </ul>
      </div>`,
  ).join("");
}

function setMobileMenu(open) {
  sidebarEl.classList.toggle("open", open);
  mobileBackdrop.hidden = !open;
  mobileMenuBtn.setAttribute("aria-expanded", String(open));
}

/* ==========================================================================
   Double-Framed Code Shell Renderer + Live Inline WASM Runner
   ========================================================================== */
function renderCodeShell(block, uid) {
  const tabs = block.tabs || [
    { label: block.filename || "Code", lang: block.lang || "plain", code: block.code, runArgs: block.runArgs },
  ];
  const initial = tabs[0];
  const tabsHtml =
    tabs.length > 1
      ? `<div class="code-tabs" role="tablist">
          ${tabs
            .map(
              (t, idx) =>
                `<button type="button" class="code-tab${idx === 0 ? " active" : ""}" data-tab-idx="${idx}">${escapeHtml(t.label)}</button>`,
            )
            .join("")}
        </div>`
      : `<span class="code-filename">${escapeHtml(block.filename || initial.label)}</span>`;

  return `
    <div class="code-shell" data-code-uid="${uid}">
      <div class="code-header">
        ${tabsHtml}
        <div class="code-actions">
          <button type="button" class="code-btn code-btn-run" data-run-btn ${initial.runArgs ? "" : "hidden"}>
            ▶ Run in WASM
          </button>
          <button type="button" class="code-btn" data-copy-btn>Copy</button>
        </div>
      </div>
      <div class="code-inner">
        <pre><code data-code-el>${highlightCode(initial.code, initial.lang)}</code></pre>
      </div>
      <pre class="code-output" data-output-el hidden></pre>
    </div>`;
}

function hydrateCodeShells(container, codeRegistry) {
  container.querySelectorAll(".code-shell").forEach((shell) => {
    const uid = shell.getAttribute("data-code-uid");
    const tabs = codeRegistry.get(uid);
    if (!tabs) return;

    let activeIdx = 0;
    const codeEl = shell.querySelector("[data-code-el]");
    const copyBtn = shell.querySelector("[data-copy-btn]");
    const runBtn = shell.querySelector("[data-run-btn]");
    const outEl = shell.querySelector("[data-output-el]");

    shell.querySelectorAll(".code-tab").forEach((tabBtn) => {
      tabBtn.addEventListener("click", () => {
        activeIdx = Number(tabBtn.dataset.tabIdx);
        const tab = tabs[activeIdx];
        shell.querySelectorAll(".code-tab").forEach((b, i) => b.classList.toggle("active", i === activeIdx));
        codeEl.innerHTML = highlightCode(tab.code, tab.lang);
        runBtn.hidden = !tab.runArgs;
        outEl.hidden = true;
      });
    });

    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(tabs[activeIdx].code);
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1400);
      } catch (_) {
        copyBtn.textContent = "Failed";
      }
    });

    runBtn.addEventListener("click", async () => {
      const tab = tabs[activeIdx];
      if (!tab.runArgs) return;
      outEl.hidden = false;
      outEl.className = "code-output";
      outEl.textContent = "Running in q_lang.wasm…";

      const args = [...tab.runArgs];
      if (args[args.length - 1] === "--code") {
        args.push(tab.code);
      }

      try {
        const { output, elapsedMs } = await runWasmCommand(args);
        outEl.className = "code-output";
        outEl.textContent = `${prettyIfJson(output)}\n\n[Executed in-browser via q_lang.wasm in ${elapsedMs.toFixed(2)} ms]`;
      } catch (err) {
        outEl.className = "code-output error";
        outEl.textContent = err instanceof Error ? err.message : String(err);
      }
    });
  });
}

function prettyIfJson(text) {
  const trimmed = text.trim();
  if ((trimmed.startsWith("{") && trimmed.endsWith("}")) || (trimmed.startsWith("[") && trimmed.endsWith("]"))) {
    try {
      return JSON.stringify(JSON.parse(trimmed), null, 2);
    } catch (_) {
      return text;
    }
  }
  return text;
}

/* ==========================================================================
   Embedded Full Interactive Playground Renderer
   ========================================================================== */
function renderPlaygroundView() {
  const presetOptions = Object.entries(PLAYGROUND_PRESETS)
    .map(([key, p]) => `<option value="${key}">${escapeHtml(p.label)}</option>`)
    .join("");

  return `
    <div class="eyebrow">Interactive Runtime</div>
    <h1>Live WebAssembly Playground</h1>
    <p class="lead">
      Execute the complete zero-dependency Rust compiler, affine no-cloning &amp; <code>qfree</code>/<code>mfree</code> uncomputation checker, CFG-aware SABRE router, 1,000q CHP &amp; 64q+ MPS simulators, and 4EU+ Many-Body DMRG directly inside your browser.
    </p>

    <div class="playground-shell">
      <div class="pg-panel">
        <div class="pg-toolbar">
          <select id="pgPreset" class="pg-select" aria-label="Example preset">${presetOptions}</select>
          <button id="pgRunBtn" type="button" class="pg-btn primary">▶ Run</button>
          <button id="pgMpsBtn" type="button" class="pg-btn accent">MPS (64q+)</button>
          <button id="pgStabBtn" type="button" class="pg-btn accent">Stabilizer (1,000q)</button>
          <button id="pgVerifyBtn" type="button" class="pg-btn">Verify</button>
          <button id="pgSymBtn" type="button" class="pg-btn">Symbolic Verify (ZX/CHP)</button>
          <button id="pgQasmBtn" type="button" class="pg-btn">OpenQASM 3.0</button>
        </div>
        <div class="pg-toolbar">
          <select id="pgTarget" class="pg-select" aria-label="Coupling map">
            <option value="heavy-hex">Target: IBM Heavy-Hex (16q)</option>
            <option value="grid">Target: 2D Grid</option>
            <option value="linear">Target: Linear Chain</option>
            <option value="all-to-all">Target: All-to-All</option>
          </select>
          <select id="pgBasis" class="pg-select" aria-label="Native basis">
            <option value="ibm-heron">Basis: IBM Heron (RZ, SX, X, CZ)</option>
            <option value="ibm-eagle">Basis: IBM Eagle (RZ, SX, X, CX)</option>
            <option value="ionq">Basis: IonQ (RX, RY, RZ, CX)</option>
            <option value="elementary">Basis: Elementary</option>
          </select>
          <button id="pgTranspileBtn" type="button" class="pg-btn">Transpile (CFG SABRE + DD)</button>
          <button id="pgResourcesBtn" type="button" class="pg-btn">Resources &amp; Warnings</button>
        </div>
        <div class="pg-toolbar">
          <select id="pgMbModel" class="pg-select" aria-label="4EU+ Many-Body MPS model">
            <option value="aklt">4EU+ MPS: Spin-1 AKLT (Injective SPT)</option>
            <option value="ghz">4EU+ MPS: GHZ (Non-Injective)</option>
            <option value="cluster">4EU+ MPS: 1D Cluster (SPT)</option>
            <option value="product">4EU+ MPS: Spin-1 Product (Trivial)</option>
          </select>
          <button id="pgMbInspectBtn" type="button" class="pg-btn">Transfer Matrix &amp; C1</button>
          <button id="pgMbParentBtn" type="button" class="pg-btn">Parent Hamiltonian</button>
          <button id="pgMbSptBtn" type="button" class="pg-btn">SPT H² &amp; String Order</button>
          <button id="pgMbDmrgBtn" type="button" class="pg-btn">Two-Site DMRG (AKLT)</button>
        </div>
        <textarea id="pgEditor" class="pg-editor" spellcheck="false"></textarea>
      </div>

      <div class="pg-output-card">
        <div class="pg-output-header">
          <span id="pgOutLabel">q_lang.wasm output</span>
          <span id="pgOutTiming">Ready</span>
        </div>
        <pre id="pgOutput" class="pg-output">Click any button above to run in WebAssembly…</pre>
      </div>
    </div>`;
}

function hydratePlayground() {
  const presetEl = document.getElementById("pgPreset");
  const editorEl = document.getElementById("pgEditor");
  const outputEl = document.getElementById("pgOutput");
  const outLabelEl = document.getElementById("pgOutLabel");
  const outTimingEl = document.getElementById("pgOutTiming");
  const targetEl = document.getElementById("pgTarget");
  const basisEl = document.getElementById("pgBasis");
  const mbModelEl = document.getElementById("pgMbModel");

  editorEl.value = PLAYGROUND_PRESETS.teleport.code;
  presetEl.value = "teleport";

  presetEl.addEventListener("change", () => {
    editorEl.value = PLAYGROUND_PRESETS[presetEl.value].code;
  });

  async function exec(label, args) {
    outLabelEl.textContent = label;
    outTimingEl.textContent = "Executing…";
    outputEl.className = "pg-output";
    outputEl.textContent = "Running in q_lang.wasm…";
    try {
      const { output, elapsedMs } = await runWasmCommand(args);
      outputEl.className = "pg-output";
      outputEl.textContent = prettyIfJson(output);
      outTimingEl.textContent = `q_lang.wasm · ${elapsedMs.toFixed(2)} ms`;
    } catch (err) {
      outputEl.className = "pg-output error";
      outputEl.textContent = err instanceof Error ? err.message : String(err);
      outTimingEl.textContent = "Diagnostic / Error";
    }
  }

  document.getElementById("pgRunBtn").addEventListener("click", () =>
    exec("qlang eval", ["eval", "--code", editorEl.value]),
  );
  document.getElementById("pgMpsBtn").addEventListener("click", () =>
    exec("qlang mps --max-bond 16", ["mps", "--code", editorEl.value, "--max-bond", "16", "--shots", "64"]),
  );
  document.getElementById("pgStabBtn").addEventListener("click", () =>
    exec("qlang stabilizer (CHP)", ["stabilizer", "--code", editorEl.value, "--shots", "64"]),
  );
  document.getElementById("pgVerifyBtn").addEventListener("click", () =>
    exec("qlang verify", ["verify", "--code", editorEl.value]),
  );
  document.getElementById("pgSymBtn").addEventListener("click", () =>
    exec("qlang verify-symbolic (ZX/CHP)", ["verify-symbolic", "--code", editorEl.value]),
  );
  document.getElementById("pgQasmBtn").addEventListener("click", () =>
    exec("qlang qasm (OpenQASM 3.0)", ["qasm", "--code", editorEl.value]),
  );
  document.getElementById("pgTranspileBtn").addEventListener("click", () =>
    exec(`qlang transpile --target ${targetEl.value} --basis ${basisEl.value} --dd`, [
      "transpile",
      "--code",
      editorEl.value,
      "--target",
      targetEl.value,
      "--basis",
      basisEl.value,
      "--dd",
    ]),
  );
  document.getElementById("pgResourcesBtn").addEventListener("click", () =>
    exec(`qlang resources --target ${targetEl.value}`, [
      "resources",
      "--code",
      editorEl.value,
      "--target",
      targetEl.value,
      "--basis",
      basisEl.value,
    ]),
  );
  document.getElementById("pgMbInspectBtn").addEventListener("click", () =>
    exec(`qlang manybody inspect --model ${mbModelEl.value}`, [
      "manybody",
      "inspect",
      "--model",
      mbModelEl.value,
      "--max-block",
      "3",
    ]),
  );
  document.getElementById("pgMbParentBtn").addEventListener("click", () =>
    exec(`qlang manybody parent --model ${mbModelEl.value}`, [
      "manybody",
      "parent",
      "--model",
      mbModelEl.value,
      "--block",
      "2",
      "--sites",
      "4",
    ]),
  );
  document.getElementById("pgMbSptBtn").addEventListener("click", () => {
    const m = mbModelEl.value === "ghz" ? "aklt" : mbModelEl.value;
    exec(`qlang manybody spt --model ${m}`, ["manybody", "spt", "--model", m, "--max-r", "6"]);
  });
  document.getElementById("pgMbDmrgBtn").addEventListener("click", () =>
    exec("qlang manybody dmrg --model aklt", [
      "manybody",
      "dmrg",
      "--model",
      "aklt",
      "--sites",
      "6",
      "--max-bond",
      "8",
      "--sweeps",
      "6",
    ]),
  );

  // Auto-run initial preset once WASM is ready
  exec("qlang eval (dynamic_teleportation.ql)", ["eval", "--code", editorEl.value]);
}

/* ==========================================================================
   Page Renderer & Right TOC Scroll-Spy
   ========================================================================== */
function renderPage(pageId) {
  const page = PAGES[pageId] || PAGES.introduction;
  currentPageId = page.id;

  shellGridEl.classList.toggle("playground-mode", Boolean(page.isPlayground));
  renderSidebar();

  // Highlight active topnav links
  document.querySelectorAll(".topnav-link").forEach((a) => {
    const r = a.dataset.route;
    if (r) {
      a.classList.toggle("active", r === currentPageId);
    } else if (a.dataset.navGroup === "docs") {
      a.classList.toggle(
        "active",
        currentPageId !== "playground" && currentPageId !== "manybody-mps" && currentPageId !== "pitfalls",
      );
    }
  });

  if (page.isPlayground) {
    docArticleEl.innerHTML = renderPlaygroundView();
    tocListEl.innerHTML = "";
    hydratePlayground();
    document.title = `${page.title} — q-lang`;
    window.scrollTo({ top: 0, behavior: "instant" });
    return;
  }

  const codeRegistry = new Map();
  let codeCounter = 0;

  let html = `
    <div class="eyebrow">${escapeHtml(page.group)}</div>
    <h1>${escapeHtml(page.title)}</h1>
    <p class="lead">${escapeHtml(page.lead)}</p>`;

  if (page.hero) {
    html += `
      <div class="hero-actions">
        <a href="#quickstart" class="btn btn-primary" data-route="quickstart">Get Started</a>
        <a href="#playground" class="btn btn-accent" data-route="playground">▶ Launch Live WASM Playground</a>
        <a href="https://github.com/alejack312/q-lang" target="_blank" rel="noopener noreferrer" class="btn">GitHub Repository</a>
      </div>`;
  }

  if (page.stats) {
    html += `
      <div class="stats-strip">
        ${page.stats
          .map(
            (s) => `
          <div class="stat-cell">
            <div class="stat-value">${escapeHtml(s.value)}</div>
            <div class="stat-label">${escapeHtml(s.label)}</div>
          </div>`,
          )
          .join("")}
      </div>`;
  }

  for (const block of page.blocks) {
    if (block.type === "heading") {
      const tag = block.level === 3 ? "h3" : "h2";
      html += `<${tag} id="${escapeHtml(block.id)}">${escapeHtml(block.text)}</${tag}>`;
    } else if (block.type === "p") {
      html += `<p>${block.html}</p>`;
    } else if (block.type === "ul") {
      html += `<ul>${block.items.map((item) => `<li>${item}</li>`).join("")}</ul>`;
    } else if (block.type === "cards") {
      html += `<div class="card-grid">${block.items
        .map((c) => {
          const inner = `
            <span class="card-kicker">${escapeHtml(c.kicker)}</span>
            <span class="card-title">${escapeHtml(c.title)}${c.route ? " <span aria-hidden='true'>→</span>" : ""}</span>
            <p class="card-desc">${escapeHtml(c.desc)}</p>`;
          return c.route
            ? `<a href="#${c.route}" class="feature-card" data-route="${c.route}">${inner}</a>`
            : `<div class="feature-card">${inner}</div>`;
        })
        .join("")}</div>`;
    } else if (block.type === "steps") {
      html += `<div class="steps-list">${block.items
        .map((step) => {
          let codeHtml = "";
          if (step.code) {
            const uid = `code-${++codeCounter}`;
            codeRegistry.set(uid, [step.code]);
            codeHtml = renderCodeShell({ filename: step.code.filename, tabs: [step.code] }, uid);
          }
          return `
            <div class="step-item">
              <span class="step-num">${escapeHtml(step.num)}</span>
              <div class="step-body">
                <h3>${escapeHtml(step.title)}</h3>
                <p>${step.body}</p>
                ${codeHtml}
              </div>
            </div>`;
        })
        .join("")}</div>`;
    } else if (block.type === "callout") {
      const icon = block.kind === "warn" ? "!" : "i";
      html += `
        <div class="callout callout-${block.kind || "info"}">
          <span class="callout-icon" aria-hidden="true">${icon}</span>
          <div class="callout-content">
            <p><strong>${escapeHtml(block.title)}</strong></p>
            <p>${block.body}</p>
          </div>
        </div>`;
    } else if (block.type === "table") {
      html += `
        <div class="table-wrap">
          <table class="doc-table">
            <thead>
              <tr>${block.headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}</tr>
            </thead>
            <tbody>
              ${block.rows
                .map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`)
                .join("")}
            </tbody>
          </table>
        </div>`;
    } else if (block.type === "code") {
      const uid = `code-${++codeCounter}`;
      codeRegistry.set(uid, block.tabs);
      html += renderCodeShell(block, uid);
    }
  }

  // Prev / Next pager
  const idx = ORDERED_PAGE_IDS.indexOf(currentPageId);
  const prevPage = idx > 0 ? PAGES[ORDERED_PAGE_IDS[idx - 1]] : null;
  const nextPage = idx < ORDERED_PAGE_IDS.length - 1 ? PAGES[ORDERED_PAGE_IDS[idx + 1]] : null;
  html += `
    <nav class="pager" aria-label="Pagination">
      ${
        prevPage
          ? `<a href="#${prevPage.id}" class="pager-link prev" data-route="${prevPage.id}">
              <span class="pager-dir">← Previous</span>
              <span class="pager-title">${escapeHtml(prevPage.title)}</span>
            </a>`
          : `<div></div>`
      }
      ${
        nextPage
          ? `<a href="#${nextPage.id}" class="pager-link next" data-route="${nextPage.id}">
              <span class="pager-dir">Next →</span>
              <span class="pager-title">${escapeHtml(nextPage.title)}</span>
            </a>`
          : `<div></div>`
      }
    </nav>`;

  docArticleEl.innerHTML = html;
  hydrateCodeShells(docArticleEl, codeRegistry);
  renderToc();
  document.title = `${page.title} — q-lang Docs`;
  window.scrollTo({ top: 0, behavior: "instant" });
}

function renderToc() {
  if (activeScrollObserver) {
    activeScrollObserver.disconnect();
    activeScrollObserver = null;
  }

  const headings = [...docArticleEl.querySelectorAll("h2[id], h3[id]")];
  if (headings.length === 0) {
    tocListEl.innerHTML = `<li class="toc-link">Overview</li>`;
    return;
  }

  tocListEl.innerHTML = headings
    .map(
      (h, i) => `
      <li>
        <a
          href="#${currentPageId}/${h.id}"
          class="toc-link depth-${h.tagName === "H3" ? "3" : "2"}${i === 0 ? " active" : ""}"
          data-anchor-id="${h.id}"
        >${escapeHtml(h.textContent)}</a>
      </li>`,
    )
    .join("");

  tocListEl.querySelectorAll(".toc-link").forEach((link) => {
    link.addEventListener("click", (ev) => {
      ev.preventDefault();
      const target = document.getElementById(link.dataset.anchorId);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
  });

  activeScrollObserver = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          const id = entry.target.id;
          tocListEl.querySelectorAll(".toc-link").forEach((l) => {
            l.classList.toggle("active", l.dataset.anchorId === id);
          });
          break;
        }
      }
    },
    { rootMargin: "-72px 0px -70% 0px", threshold: 0.1 },
  );

  headings.forEach((h) => activeScrollObserver.observe(h));
}

/* ==========================================================================
   Copy Page as Markdown (Vercel Docs-inspired Agent-Friendly Action)
   ========================================================================== */
function pageToMarkdown(page) {
  const lines = [`# ${page.title}`, "", page.lead, ""];
  for (const b of page.blocks || []) {
    if (b.type === "heading") {
      lines.push(`${"#".repeat(b.level || 2)} ${b.text}`, "");
    } else if (b.type === "p") {
      lines.push(b.html.replace(/<[^>]+>/g, ""), "");
    } else if (b.type === "ul") {
      for (const item of b.items) {
        lines.push(`- ${item.replace(/<[^>]+>/g, "")}`);
      }
      lines.push("");
    } else if (b.type === "code" && b.tabs?.[0]) {
      lines.push("```" + (b.tabs[0].lang || ""), b.tabs[0].code, "```", "");
    }
  }
  return lines.join("\n");
}

copyPageMdBtn?.addEventListener("click", async () => {
  const page = PAGES[currentPageId];
  if (!page) return;
  try {
    await navigator.clipboard.writeText(pageToMarkdown(page));
    copyPageMdLabel.textContent = "Copied Markdown!";
    setTimeout(() => {
      copyPageMdLabel.textContent = "Copy page as Markdown";
    }, 1600);
  } catch (_) {}
});

/* ==========================================================================
   Cmd+K Instant Search Palette
   ========================================================================== */
const SEARCH_INDEX = Object.values(PAGES).flatMap((page) => {
  const entries = [
    {
      pageId: page.id,
      anchor: null,
      group: page.group,
      title: page.title,
      snippet: page.lead,
      haystack: `${page.title} ${page.group} ${page.lead}`.toLowerCase(),
    },
  ];
  for (const b of page.blocks || []) {
    if (b.type === "heading") {
      entries.push({
        pageId: page.id,
        anchor: b.id,
        group: page.title,
        title: b.text,
        snippet: page.lead,
        haystack: `${b.text} ${page.title} ${page.group}`.toLowerCase(),
      });
    } else if (b.type === "table") {
      const tableText = b.rows.flat().join(" ").replace(/<[^>]+>/g, "");
      entries[0].haystack += " " + tableText.toLowerCase();
    } else if (b.type === "p") {
      entries[0].haystack += " " + b.html.replace(/<[^>]+>/g, "").toLowerCase();
    }
  }
  return entries;
});

function renderSearchResults(query) {
  const q = query.trim().toLowerCase();
  const terms = q ? q.split(/\s+/) : [];
  searchMatches = terms.length
    ? SEARCH_INDEX.filter((item) => terms.every((t) => item.haystack.includes(t))).slice(0, 12)
    : SEARCH_INDEX.filter((item) => !item.anchor).slice(0, 10);
  searchSelectedIdx = 0;

  if (searchMatches.length === 0) {
    searchResultsEl.innerHTML = `<div class="search-empty">No results for "${escapeHtml(query)}".</div>`;
    return;
  }

  searchResultsEl.innerHTML = searchMatches
    .map(
      (item, idx) => `
      <button type="button" class="search-result-item${idx === 0 ? " selected" : ""}" data-search-idx="${idx}">
        <div class="search-result-top">
          <span class="search-result-title">${escapeHtml(item.title)}</span>
          <span class="search-result-group">${escapeHtml(item.group)}</span>
        </div>
        <div class="search-result-snippet">${escapeHtml(item.snippet.slice(0, 110))}</div>
      </button>`,
    )
    .join("");

  searchResultsEl.querySelectorAll(".search-result-item").forEach((btn) => {
    btn.addEventListener("click", () => selectSearchMatch(Number(btn.dataset.searchIdx)));
  });
}

function updateSearchSelection() {
  searchResultsEl.querySelectorAll(".search-result-item").forEach((btn, idx) => {
    btn.classList.toggle("selected", idx === searchSelectedIdx);
    if (idx === searchSelectedIdx) {
      btn.scrollIntoView({ block: "nearest" });
    }
  });
}

function selectSearchMatch(idx) {
  const match = searchMatches[idx];
  if (!match) return;
  closeSearch();
  navigate(match.pageId, match.anchor);
}

function openSearch() {
  searchModal.hidden = false;
  searchInput.value = "";
  renderSearchResults("");
  searchInput.focus();
}

function closeSearch() {
  searchModal.hidden = true;
}

/* ==========================================================================
   Routing & Global Listeners
   ========================================================================== */
function navigate(pageId, anchorId = null) {
  const resolved = PAGES[pageId] ? pageId : "introduction";
  const nextHash = anchorId ? `#${resolved}/${anchorId}` : `#${resolved}`;
  if (location.hash !== nextHash) {
    history.pushState(null, "", nextHash);
  }
  renderPage(resolved);
  setMobileMenu(false);
  if (anchorId) {
    requestAnimationFrame(() => {
      document.getElementById(anchorId)?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
}

function handleHashChange() {
  const raw = location.hash.replace(/^#/, "");
  const [pageId, anchorId] = raw.split("/");
  const resolved = PAGES[pageId] ? pageId : "introduction";
  renderPage(resolved);
  if (anchorId) {
    requestAnimationFrame(() => {
      document.getElementById(anchorId)?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
}

document.addEventListener("click", (ev) => {
  const link = ev.target.closest("a[data-route]");
  if (!link) return;
  ev.preventDefault();
  navigate(link.dataset.route);
});

mobileMenuBtn?.addEventListener("click", () => {
  setMobileMenu(!sidebarEl.classList.contains("open"));
});
mobileBackdrop?.addEventListener("click", () => setMobileMenu(false));

document.getElementById("searchTrigger")?.addEventListener("click", openSearch);
searchModal?.addEventListener("click", (ev) => {
  if (ev.target === searchModal) closeSearch();
});
searchInput?.addEventListener("input", () => renderSearchResults(searchInput.value));

document.addEventListener("keydown", (ev) => {
  if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
    ev.preventDefault();
    if (searchModal.hidden) openSearch();
    else closeSearch();
    return;
  }
  if (searchModal.hidden) return;
  if (ev.key === "Escape") {
    closeSearch();
  } else if (ev.key === "ArrowDown") {
    ev.preventDefault();
    if (searchMatches.length > 0) {
      searchSelectedIdx = (searchSelectedIdx + 1) % searchMatches.length;
      updateSearchSelection();
    }
  } else if (ev.key === "ArrowUp") {
    ev.preventDefault();
    if (searchMatches.length > 0) {
      searchSelectedIdx = (searchSelectedIdx - 1 + searchMatches.length) % searchMatches.length;
      updateSearchSelection();
    }
  } else if (ev.key === "Enter") {
    ev.preventDefault();
    selectSearchMatch(searchSelectedIdx);
  }
});

window.addEventListener("hashchange", handleHashChange);

/* ==========================================================================
   Bootstrap
   ========================================================================== */
initThemeControls();
handleHashChange();

initWasm()
  .then(({ version, sizeKb }) => {
    wasmStatusPillEl.classList.remove("loading");
    wasmStatusPillEl.classList.add("ready");
    wasmStatusTextEl.textContent = `WASM v${version} · ${sizeKb} KB`;
  })
  .catch((err) => {
    wasmStatusPillEl.classList.remove("loading");
    wasmStatusPillEl.classList.add("error");
    wasmStatusTextEl.textContent = "WASM offline";
    console.error("Failed to initialize q_lang.wasm:", err);
  });
