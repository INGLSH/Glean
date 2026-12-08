/**
 * 朝花夕拾 · ChatGPT 极简风前端交互逻辑
 * - 零构建依赖 / 零 XSS / 零原生 prompt & confirm / 全线性 SVG
 * - 对话框左下角「检索设置」「检索范围」向上弹出式多选框
 * - 左侧独立「笔记录入」居中单栏 + 底部同款输入框（左下角选库 + 默认标签「默认」+ Enter 秒存）
 * - 左侧栏底部自动显隐「一键整理」提示条 + 「设置」入口
 * - 笔记库（知识库列表 & 笔记卡片）右键上下文菜单「重命名（就地内联输入）」「删除」
 */

(function () {
  const ICONS = {
    more: `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><circle cx="5" cy="12" r="1.8"/><circle cx="12" cy="12" r="1.8"/><circle cx="19" cy="12" r="1.8"/></svg>`,
    edit: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4Z"/></svg>`,
    trash: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/></svg>`,
    pin: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"/></svg>`,
    copy: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`,
    check: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>`,
    chevron: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>`,
    book: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/></svg>`,
    plus: `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>`,
    moon: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`,
    sun: `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>`,
  };

  const state = {
    view: "chat",
    theme: "light",
    health: null,
    settings: {},
    notebooks: [],
    allTags: [],
    captureTags: [],
    sessions: [],
    currentSessionId: null,
    messages: [],
    pendingCount: 0,
    captureNotebookId: null,
    notesFilter: { notebook_id: null, status: "", q: "" },
    chatPrefs: {
      enable_kg: true,
      enable_rag: true,
      enable_query_rewrite: true,
      selected_notebook_ids: [],
    },
    streamingChat: false,
    organizing: false,
    graphCanvas: null,
    graphData: { nodes: [], edges: [], communities: [], global_map: "" },
    contextTarget: null, // { type: 'notebook' | 'note', id: number, element: HTMLElement }
    confirmResolver: null,
    settingsSaveTimer: null,
    sidebarPeekTimer: null,
    streamRenderTimer: null,
    activeSources: [],
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(msg, type = "info") {
    const stack = $("toastStack");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => el.remove(), 3200);
  }

  function askConfirm(title, message, okLabel = "确认删除") {
    return new Promise((resolve) => {
      state.confirmResolver = resolve;
      $("confirmModalTitle").textContent = title;
      $("confirmModalMessage").textContent = message;
      $("confirmOkBtn").textContent = okLabel;
      $("confirmModal").showModal();
    });
  }

  function finishConfirm(accepted) {
    const dlg = $("confirmModal");
    if (dlg.open) dlg.close();
    if (state.confirmResolver) {
      const fn = state.confirmResolver;
      state.confirmResolver = null;
      fn(accepted);
    }
  }

  async function apiJson(url, opts = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.detail || data.error || `请求失败（HTTP ${resp.status}）`);
    }
    return data;
  }

  async function consumeSSE(url, payload, onEvent) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || err.error || `流式请求失败（HTTP ${resp.status}）`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buf = "";

    const dispatchBlock = (block) => {
      let eventName = "message";
      const dataLines = [];
      for (const rawLine of block.split("\n")) {
        const line = rawLine.replace(/\r$/, "");
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) return;
      try {
        onEvent(eventName, JSON.parse(dataLines.join("\n")));
      } catch (_e) {
        onEvent(eventName, { raw: dataLines.join("\n") });
      }
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const part of parts) {
        if (part.trim()) dispatchBlock(part);
      }
    }
    if (buf.trim()) dispatchBlock(buf);
  }

  // ---------------- 完整离线 Markdown + 代码语法高亮 + KaTeX 数学公式 + 行内来源引用 ----------------
  let markdownConfigured = false;
  function ensureMarkdownEngine() {
    if (markdownConfigured || !window.marked) return;
    markdownConfigured = true;
    const renderer = new window.marked.Renderer();
    renderer.code = function (token) {
      const codeStr = typeof token === "string" ? token : String(token?.text ?? "");
      const langRaw = typeof token === "string" ? "" : String(token?.lang ?? "").trim();
      const lang = langRaw.split(/\s+/)[0] || "";
      let highlighted = escapeHtml(codeStr);
      let displayLang = lang || "text";
      if (window.hljs && codeStr.trim()) {
        try {
          if (lang && window.hljs.getLanguage(lang)) {
            highlighted = window.hljs.highlight(codeStr, { language: lang, ignoreIllegals: true }).value;
          } else if (!lang && codeStr.trim().length >= 12) {
            const auto = window.hljs.highlightAuto(codeStr);
            highlighted = auto.value;
            if (auto.language) displayLang = auto.language;
          }
        } catch (_e) {
          highlighted = escapeHtml(codeStr);
        }
      }
      return `<div class="code-block-wrap"><div class="code-block-head"><span>${escapeHtml(displayLang)}</span><button class="code-copy-btn" type="button">复制</button></div><pre><code class="hljs">${highlighted}</code></pre></div>`;
    };
    window.marked.use({
      gfm: true,
      breaks: true,
      renderer,
    });
  }

  /**
   * 在不误伤围栏代码块与行内代码的前提下，提取 LaTeX 公式占位符：
   * 支持 $$...$$、\[...\] 块级公式，以及 $...$（避开货币数字如 $100）与 \(...\) 行内公式。
   */
  function extractMathTokens(rawText) {
    const mathTokens = [];
    const tokenPattern =
      /(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]+`|\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|(?<!\\|\$)\$(?!\s)((?:\\\$|[^$\n])+?)(?<!\s)\$(?!\$|\d))/g;

    const replaced = String(rawText || "").replace(
      tokenPattern,
      (match, _whole, blockDollar, blockBracket, inlineParen, inlineDollar) => {
        if (blockDollar !== undefined) {
          const idx = mathTokens.length;
          mathTokens.push({ expr: blockDollar.trim(), display: true });
          return `\n\n@@MATH_BLOCK_${idx}@@\n\n`;
        }
        if (blockBracket !== undefined) {
          const idx = mathTokens.length;
          mathTokens.push({ expr: blockBracket.trim(), display: true });
          return `\n\n@@MATH_BLOCK_${idx}@@\n\n`;
        }
        if (inlineParen !== undefined) {
          const idx = mathTokens.length;
          mathTokens.push({ expr: inlineParen.trim(), display: false });
          return `@@MATH_INLINE_${idx}@@`;
        }
        if (inlineDollar !== undefined) {
          const idx = mathTokens.length;
          mathTokens.push({ expr: inlineDollar.trim(), display: false });
          return `@@MATH_INLINE_${idx}@@`;
        }
        // 命中代码块或行内代码：原样放行
        return match;
      }
    );
    return { text: replaced, mathTokens };
  }

  function renderLatexExpr(expr, displayMode) {
    if (!window.katex) {
      return displayMode
        ? `<div class="math-block-wrap"><code>${escapeHtml(expr)}</code></div>`
        : `<code>${escapeHtml(expr)}</code>`;
    }
    try {
      const rendered = window.katex.renderToString(expr, {
        displayMode,
        throwOnError: false,
        trust: false,
        strict: "ignore",
      });
      return displayMode
        ? `<div class="math-block-wrap">${rendered}</div>`
        : `<span class="math-inline-wrap">${rendered}</span>`;
    } catch (_e) {
      return `<code>${escapeHtml(expr)}</code>`;
    }
  }

  function renderMarkdown(mdText) {
    ensureMarkdownEngine();
    const raw = String(mdText || "");
    if (!raw.trim()) return "";

    const { text: mathProtected, mathTokens } = extractMathTokens(raw);

    let html = "";
    if (window.marked) {
      html = window.marked.parse(mathProtected);
    } else {
      html = `<p>${escapeHtml(mathProtected).replace(/\n/g, "<br/>")}</p>`;
    }

    if (window.DOMPurify) {
      html = window.DOMPurify.sanitize(html, {
        USE_PROFILES: { html: true },
        ADD_ATTR: ["target", "rel", "class", "type"],
      });
    }

    // 还原已受 trust:false 保护的 KaTeX 公式（避免 <p> 包裹块级 <div>）
    html = html.replace(/<p>\s*@@MATH_BLOCK_(\d+)@@\s*<\/p>/g, (_m, idxStr) => {
      const item = mathTokens[Number(idxStr)];
      return item ? renderLatexExpr(item.expr, true) : "";
    });
    html = html.replace(/@@MATH_BLOCK_(\d+)@@/g, (_m, idxStr) => {
      const item = mathTokens[Number(idxStr)];
      return item ? renderLatexExpr(item.expr, true) : "";
    });
    html = html.replace(/@@MATH_INLINE_(\d+)@@/g, (_m, idxStr) => {
      const item = mathTokens[Number(idxStr)];
      return item ? renderLatexExpr(item.expr, false) : "";
    });

    return html;
  }

  function getMessageSources(msg) {
    if (!msg) return [];
    if (Array.isArray(msg.meta?.sources) && msg.meta.sources.length) {
      return msg.meta.sources;
    }
    // 兼容历史已保存消息：从 rag_refs 与 kg_context 自动合成编号来源表
    const sources = [];
    const seenNotes = new Set();
    (msg.rag_refs || []).forEach((r, idx) => {
      const nid = Number(r.note_id || 0);
      if (nid) seenNotes.add(nid);
      sources.push({
        index: idx + 1,
        kind: "rag",
        note_id: nid,
        title: r.note_title || r.title || `笔记 #${nid}`,
        tags: Array.isArray(r.tags) ? r.tags : [],
        snippet: String(r.content || "").slice(0, 240),
        score: r.score,
        tag_matched: Boolean(r.tag_matched),
      });
    });
    for (const e of msg.kg_context?.edges || []) {
      const nid = Number(e.source_note_id || 0);
      if (!nid || seenNotes.has(nid)) continue;
      seenNotes.add(nid);
      sources.push({
        index: sources.length + 1,
        kind: "kg",
        note_id: nid,
        title: e.source_note_title || `笔记 #${nid}`,
        tags: [],
        snippet: `${e.source_name || ""} —[${e.relation || "关联"}]→ ${e.target_name || ""}${e.evidence ? `：${e.evidence}` : ""}`,
        confidence: e.confidence || "EXTRACTED",
      });
      if (sources.length >= 9) break;
    }
    return sources;
  }

  function hideCiteHoverCard() {
    const card = $("citeHoverCard");
    if (card) card.style.display = "none";
  }

  function showCiteHoverCard(anchorEl, src) {
    const card = $("citeHoverCard");
    if (!card || !src) return;
    const tagStr = (src.tags || []).slice(0, 3).map((t) => `#${t}`).join(" ");
    const kindText = src.kind === "kg" ? `知识图谱 · ${src.confidence || "EXTRACTED"}` : `RAG 原文${src.score != null ? ` · 相关度 ${src.score}` : ""}`;
    card.innerHTML = `
      <div class="cite-hover-head">
        <span class="source-idx-badge">${escapeHtml(src.index)}</span>
        <span style="min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(src.title)}</span>
      </div>
      <div class="cite-hover-body">${escapeHtml(src.snippet || "点击查看完整笔记原文")}</div>
      <div class="cite-hover-foot">${escapeHtml(kindText)}${tagStr ? ` · ${escapeHtml(tagStr)}` : ""}</div>`;
    card.style.display = "flex";

    const rect = anchorEl.getBoundingClientRect();
    const cw = 292;
    const ch = card.offsetHeight || 110;
    const left = Math.max(12, Math.min(rect.left + rect.width / 2 - cw / 2, window.innerWidth - cw - 12));
    const top = rect.top - ch - 10 > 12 ? rect.top - ch - 10 : Math.min(window.innerHeight - ch - 12, rect.bottom + 10);
    card.style.left = `${left}px`;
    card.style.top = `${top}px`;
  }

  function openSourceDrawer(sources, highlightIndex = null) {
    if (!sources || !sources.length) return;
    state.activeSources = sources;
    const drawer = $("sourceDrawer");
    const body = $("sourceDrawerBody");
    $("sourceDrawerTitle").textContent = `参考来源（${sources.length}）`;
    $("sourceDrawerSub").textContent = "点击卡片打开原笔记进行查看或编辑";

    body.innerHTML = sources
      .map((s) => {
        const isHi = highlightIndex != null && Number(s.index) === Number(highlightIndex);
        const kindBadge = s.kind === "kg" ? `知识图谱 · ${escapeHtml(s.confidence || "EXTRACTED")}` : `RAG 原文${s.score != null ? ` · ${escapeHtml(s.score)}` : ""}`;
        const tagsHtml = (s.tags || []).length
          ? `<div class="tag-row">${s.tags.map((t) => `<span class="tag-chip">#${escapeHtml(t)}</span>`).join("")}</div>`
          : "";
        return `<article class="source-card ${isHi ? "highlighted" : ""}" data-src-idx="${s.index}">
          <div class="source-card-top">
            <span class="source-idx-badge">${escapeHtml(s.index)}</span>
            <span class="source-kind-pill">${kindBadge}</span>
            ${s.tag_matched ? `<span class="source-kind-pill">标签增强命中</span>` : ""}
          </div>
          <div class="source-card-title">${escapeHtml(s.title)}</div>
          ${tagsHtml}
          <div class="source-card-snippet">${escapeHtml(s.snippet || "")}</div>
          <div class="source-card-foot">
            <span class="muted-text" style="font-size:12px;">笔记 #${escapeHtml(s.note_id || "")}</span>
            ${s.note_id ? `<button class="btn btn-outline btn-xs" data-open-src-note="${s.note_id}" type="button">查看原笔记</button>` : ""}
          </div>
        </article>`;
      })
      .join("");

    body.querySelectorAll("[data-open-src-note]").forEach((btn) => {
      btn.addEventListener("click", () => openEditNoteModal(Number(btn.dataset.openSrcNote)));
    });

    drawer.style.display = "flex";
    if (highlightIndex != null) {
      const target = body.querySelector(`[data-src-idx="${highlightIndex}"]`);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function hydrateMarkdownElement(mdEl, sources) {
    if (!mdEl) return;

    // 1. 表格包裹横向滚动容器
    mdEl.querySelectorAll("table").forEach((tbl) => {
      if (tbl.parentElement?.classList.contains("md-table-wrap")) return;
      const wrap = document.createElement("div");
      wrap.className = "md-table-wrap";
      tbl.parentNode.insertBefore(wrap, tbl);
      wrap.appendChild(tbl);
    });

    // 2. 外部链接安全属性
    mdEl.querySelectorAll("a[href]").forEach((a) => {
      a.setAttribute("target", "_blank");
      a.setAttribute("rel", "noopener noreferrer");
    });

    // 3. 代码块一键复制
    bindCodeCopy(mdEl);

    // 4. 在非代码文本节点中将 [1]、[2] 渲染为 ChatGPT 风格可点击行内「来源」胶囊
    if (sources && sources.length) {
      const srcMap = new Map(sources.map((s) => [Number(s.index), s]));
      const walker = document.createTreeWalker(mdEl, NodeFilter.SHOW_TEXT, {
        acceptNode(node) {
          if (!node.nodeValue || !node.nodeValue.includes("[")) return NodeFilter.FILTER_REJECT;
          const p = node.parentElement;
          if (!p) return NodeFilter.FILTER_REJECT;
          if (p.closest("code, pre, button, a, .katex, .code-block-wrap")) return NodeFilter.FILTER_REJECT;
          return NodeFilter.FILTER_ACCEPT;
        },
      });
      const textNodes = [];
      let cur = walker.nextNode();
      while (cur) {
        textNodes.push(cur);
        cur = walker.nextNode();
      }
      const citeRe = /\[(\d{1,2}(?:\s*[,，]\s*\d{1,2})*)\]/g;
      for (const tn of textNodes) {
        const val = tn.nodeValue;
        citeRe.lastIndex = 0;
        let match;
        let lastPos = 0;
        let mutated = false;
        const frag = document.createDocumentFragment();
        while ((match = citeRe.exec(val)) !== null) {
          const nums = match[1]
            .split(/[,，]/)
            .map((x) => Number(x.trim()))
            .filter((n) => srcMap.has(n));
          if (!nums.length) continue;
          mutated = true;
          if (match.index > lastPos) {
            frag.appendChild(document.createTextNode(val.slice(lastPos, match.index)));
          }
          for (const num of nums) {
            const src = srcMap.get(num);
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "cite-pill";
            btn.dataset.citeIdx = String(num);
            btn.setAttribute("aria-label", `来源 ${num}：${src.title}`);
            btn.innerHTML = `<span class="cite-pill-num">${num}</span><span class="cite-pill-title">${escapeHtml(src.title)}</span>`;
            btn.addEventListener("mouseenter", () => showCiteHoverCard(btn, src));
            btn.addEventListener("mouseleave", hideCiteHoverCard);
            btn.addEventListener("focus", () => showCiteHoverCard(btn, src));
            btn.addEventListener("blur", hideCiteHoverCard);
            btn.addEventListener("click", (ev) => {
              ev.stopPropagation();
              hideCiteHoverCard();
              openSourceDrawer(sources, num);
            });
            frag.appendChild(btn);
          }
          lastPos = match.index + match[0].length;
        }
        if (mutated) {
          if (lastPos < val.length) {
            frag.appendChild(document.createTextNode(val.slice(lastPos)));
          }
          tn.parentNode.replaceChild(frag, tn);
        }
      }
    }
  }

  function bindCodeCopy(container) {
    container.querySelectorAll(".code-copy-btn").forEach((btn) => {
      if (btn.dataset.bound) return;
      btn.dataset.bound = "1";
      btn.addEventListener("click", async () => {
        const code = btn.closest(".code-block-wrap")?.querySelector("code")?.textContent || "";
        try {
          await navigator.clipboard.writeText(code);
          btn.textContent = "已复制";
          setTimeout(() => (btn.textContent = "复制"), 1500);
        } catch (_e) {
          showToast("复制失败", "error");
        }
      });
    });
  }

  // ---------------- 主题、侧栏与弹出层管理 ----------------
  function applyTheme(theme) {
    state.theme = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", state.theme);
    const meta = $("metaThemeColor");
    if (meta) meta.setAttribute("content", state.theme === "dark" ? "#212121" : "#FFFFFF");
    localStorage.setItem("zhaohua_theme", state.theme);
    $("themeToggleBtn").innerHTML = state.theme === "dark" ? ICONS.sun : ICONS.moon;
    if (state.graphCanvas) state.graphCanvas.render();
  }

  function closeAllPopovers() {
    [
      ["retrievalSettingsTrigger", "retrievalSettingsMenu"],
      ["retrievalScopeTrigger", "retrievalScopeMenu"],
      ["captureNotebookTrigger", "captureNotebookMenu"],
      ["captureTagTrigger", "captureTagMenu"],
    ].forEach(([trigId, menuId]) => {
      const trig = $(trigId);
      const menu = $(menuId);
      if (menu) menu.style.display = "none";
      if (trig) trig.setAttribute("aria-expanded", "false");
    });
    hideCiteHoverCard();
  }

  function hideContextMenu() {
    const menu = $("contextMenu");
    if (menu) menu.style.display = "none";
    state.contextTarget = null;
  }

  function openContextMenu(x, y, targetInfo) {
    closeAllPopovers();
    state.contextTarget = targetInfo;
    const menu = $("contextMenu");
    menu.style.display = "block";
    const mw = 164;
    const mh = 96;
    menu.style.left = `${Math.max(8, Math.min(x, window.innerWidth - mw))}px`;
    menu.style.top = `${Math.max(8, Math.min(y, window.innerHeight - mh))}px`;
  }

  function switchView(viewName) {
    closeAllPopovers();
    hideContextMenu();
    state.view = viewName;

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    $("navSettingsBtn").classList.toggle("active", viewName === "settings");

    document.querySelectorAll(".view-panel").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });

    if (window.innerWidth <= 860) {
      $("appShell").classList.add("sidebar-collapsed");
    }

    if (viewName === "capture") {
      loadCaptureStream();
    } else if (viewName === "notes") {
      loadNotesView();
    } else if (viewName === "graph") {
      loadGraphView();
    } else if (viewName === "settings") {
      fillSettingsForm();
    }
  }

  // ---------------- 全局状态刷新 ----------------
  async function refreshHealthAndMeta() {
    const [health, nbRes, sessRes, setRes, tagsRes] = await Promise.all([
      apiJson("/api/health"),
      apiJson("/api/notebooks"),
      apiJson("/api/sessions"),
      apiJson("/api/settings"),
      apiJson("/api/tags?include_default=false").catch(() => ({ items: [] })),
    ]);
    state.health = health;
    state.notebooks = nbRes.items || [];
    state.sessions = sessRes.items || [];
    state.settings = setRes.settings || {};
    state.allTags = tagsRes.items || [];
    state.pendingCount = health.stats?.notes_pending || 0;

    if (!state.captureNotebookId || !state.notebooks.some((x) => x.id === state.captureNotebookId)) {
      state.captureNotebookId = state.notebooks[0]?.id || null;
    }

    state.chatPrefs.enable_kg = state.settings.enable_kg !== "false";
    state.chatPrefs.enable_rag = state.settings.enable_rag !== "false";
    state.chatPrefs.enable_query_rewrite = state.settings.enable_query_rewrite !== "false";
    const savedNbIds = (state.settings.selected_notebook_ids || "")
      .split(",")
      .map((x) => Number(x))
      .filter((x) => Number.isFinite(x) && x > 0 && state.notebooks.some((n) => n.id === x));
    state.chatPrefs.selected_notebook_ids = savedNbIds;

    renderSidebarMeta();
    renderNotebookControls();
    renderCaptureTagPicker();
    renderChatComposerControls();
    renderSessions();
    if (state.view === "capture") await loadCaptureStream();
  }

  function renderSidebarMeta() {
    const s = state.health?.stats || {};
    $("navNotesTotalBadge").textContent = String(s.notes_total || 0);
    $("navNodeBadge").textContent = String(s.nodes_total || 0);
    $("modelNameText").textContent = state.health?.deepseek_model || "deepseek-chat";
    $("headerStatsMeta").textContent = `${s.nodes_total || 0} 概念 · ${s.edges_total || 0} 关系 · ${s.communities_total || 0} 社区`;

    const p = state.pendingCount;
    const navPending = $("navPendingBadge");
    const orgBar = $("sidebarOrganizeBar");
    const capOrgBtn = $("captureOrganizeBtn");

    if (p > 0) {
      navPending.textContent = String(p);
      navPending.style.display = "inline-block";
      $("sidebarOrganizeText").textContent = `待整理 ${p} 篇`;
      orgBar.style.display = "flex";
      capOrgBtn.textContent = `整理待同步（${p}）`;
      capOrgBtn.style.display = "inline-flex";
    } else {
      navPending.style.display = "none";
      orgBar.style.display = "none";
      capOrgBtn.style.display = "none";
    }

    const dot = $("configStatusDot");
    if (state.health?.has_deepseek_key && state.health?.has_siliconflow_key) {
      dot.className = "status-dot ok";
      dot.title = "DeepSeek 与硅基流动已就绪";
    } else if (state.health?.has_deepseek_key) {
      dot.className = "status-dot";
      dot.title = "缺少硅基流动 API Key";
    } else {
      dot.className = "status-dot err";
      dot.title = "请前往设置填写 API Key";
    }
  }

  function renderNotebookControls() {
    const optionsHtml = state.notebooks
      .map((nb) => `<option value="${nb.id}">${escapeHtml(nb.name)}</option>`)
      .join("");

    ["noteModalNotebook", "importNotebookSelect", "pickNotebookSelect"].forEach((id) => {
      const el = $(id);
      if (!el) return;
      const old = el.value;
      el.innerHTML = optionsHtml;
      if (old && state.notebooks.some((n) => String(n.id) === String(old))) el.value = old;
    });

    const graphNb = $("graphNotebookFilter");
    if (graphNb) {
      const old = graphNb.value;
      graphNb.innerHTML = `<option value="">全部知识库</option>` + optionsHtml;
      if (old) graphNb.value = old;
    }

    // 笔记录入框左下角：所属知识库选择菜单
    const curNb = state.notebooks.find((n) => n.id === state.captureNotebookId) || state.notebooks[0];
    $("quickNotebookId").value = curNb ? String(curNb.id) : "";
    $("captureNotebookLabel").textContent = curNb ? curNb.name : "随手记";

    const menuList = $("captureNotebookMenuList");
    menuList.innerHTML = state.notebooks
      .map((nb) => {
        const selected = curNb && nb.id === curNb.id;
        return `<button class="popover-radio-item ${selected ? "selected" : ""}" data-cap-nb="${nb.id}" type="button">
          <span>${escapeHtml(nb.name)}</span>
          ${selected ? ICONS.check : ""}
        </button>`;
      })
      .join("");

    menuList.querySelectorAll("[data-cap-nb]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.captureNotebookId = Number(btn.dataset.capNb);
        renderNotebookControls();
        closeAllPopovers();
      });
    });
  }

  // ---------------- 对话框左下角「检索设置」「检索范围」多选浮层 ----------------
  function renderChatComposerControls() {
    $("chkEnableKg").checked = state.chatPrefs.enable_kg;
    $("chkEnableRag").checked = state.chatPrefs.enable_rag;
    $("chkEnableRewrite").checked = state.chatPrefs.enable_query_rewrite;

    const activeCount = [
      state.chatPrefs.enable_kg,
      state.chatPrefs.enable_rag,
      state.chatPrefs.enable_query_rewrite,
    ].filter(Boolean).length;
    $("retrievalSettingsLabel").textContent = `检索设置 (${activeCount})`;

    const selectedSet = new Set(state.chatPrefs.selected_notebook_ids);
    const isAll = selectedSet.size === 0;
    const scopeList = $("retrievalScopeList");

    let html = `<label class="check-option">
      <input type="checkbox" id="chkScopeAll" ${isAll ? "checked" : ""} />
      <span class="check-label">
        <strong>全部</strong>
        <small>跨所有知识库联合检索</small>
      </span>
    </label>`;

    for (const nb of state.notebooks) {
      html += `<label class="check-option">
        <input type="checkbox" class="scope-nb-chk" value="${nb.id}" ${selectedSet.has(nb.id) ? "checked" : ""} />
        <span class="check-label">
          <strong>${escapeHtml(nb.name)}</strong>
          <small>${nb.note_count || 0} 篇笔记</small>
        </span>
      </label>`;
    }
    scopeList.innerHTML = html;

    if (isAll) {
      $("retrievalScopeLabel").textContent = "检索范围：全部";
    } else if (selectedSet.size === 1) {
      const one = state.notebooks.find((n) => selectedSet.has(n.id));
      $("retrievalScopeLabel").textContent = `范围：${one ? one.name : "1 个库"}`;
    } else {
      $("retrievalScopeLabel").textContent = `范围：已选 ${selectedSet.size} 库`;
    }

    const chkAll = $("chkScopeAll");
    chkAll.addEventListener("change", () => {
      state.chatPrefs.selected_notebook_ids = [];
      renderChatComposerControls();
    });

    scopeList.querySelectorAll(".scope-nb-chk").forEach((chk) => {
      chk.addEventListener("change", () => {
        const id = Number(chk.value);
        if (chk.checked) {
          if (!state.chatPrefs.selected_notebook_ids.includes(id)) {
            state.chatPrefs.selected_notebook_ids.push(id);
          }
        } else {
          state.chatPrefs.selected_notebook_ids = state.chatPrefs.selected_notebook_ids.filter((x) => x !== id);
        }
        renderChatComposerControls();
      });
    });
  }

  // ---------------- 历史会话与对话流 ----------------
  function renderSessions() {
    const list = $("sessionList");
    if (!state.sessions.length) {
      list.innerHTML = `<div class="muted-empty">暂无历史对话</div>`;
      return;
    }
    list.innerHTML = state.sessions
      .map(
        (s) => `
      <div class="session-item ${s.id === state.currentSessionId && state.view === "chat" ? "active" : ""}" data-sid="${s.id}">
        <button class="session-title-btn" data-open-sid="${s.id}" type="button" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</button>
        <div class="session-actions">
          <button class="mini-icon-btn" data-rename-sid="${s.id}" type="button" aria-label="重命名对话" title="重命名">${ICONS.edit}</button>
          <button class="mini-icon-btn" data-delete-sid="${s.id}" type="button" aria-label="删除对话" title="删除">${ICONS.trash}</button>
        </div>
      </div>`
      )
      .join("");

    list.querySelectorAll("[data-open-sid]").forEach((btn) => {
      btn.addEventListener("click", () => selectSession(Number(btn.dataset.openSid)));
    });
    list.querySelectorAll("[data-rename-sid]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        startInlineSessionRename(Number(btn.dataset.renameSid), btn.closest(".session-item"));
      });
    });
    list.querySelectorAll("[data-delete-sid]").forEach((btn) => {
      btn.addEventListener("click", async (ev) => {
        ev.stopPropagation();
        await deleteSession(Number(btn.dataset.deleteSid));
      });
    });
  }

  function startInlineSessionRename(sid, rowEl) {
    const titleBtn = rowEl?.querySelector(".session-title-btn");
    if (!titleBtn) return;
    const oldTitle = titleBtn.textContent.trim();
    const input = document.createElement("input");
    input.type = "text";
    input.className = "inline-rename-input";
    input.value = oldTitle;
    input.maxLength = 80;
    titleBtn.replaceWith(input);
    input.focus();
    input.select();

    let finished = false;
    const done = async (commit) => {
      if (finished) return;
      finished = true;
      const next = input.value.trim();
      if (commit && next && next !== oldTitle) {
        try {
          await apiJson(`/api/sessions/${sid}`, { method: "PUT", body: JSON.stringify({ title: next }) });
        } catch (err) {
          showToast(err.message, "error");
        }
      }
      await refreshHealthAndMeta();
    };
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.isComposing) {
        e.preventDefault();
        done(true);
      } else if (e.key === "Escape") {
        e.preventDefault();
        done(false);
      }
    });
    input.addEventListener("blur", () => done(true));
  }

  async function selectSession(sid) {
    state.currentSessionId = sid;
    switchView("chat");
    renderSessions();
    try {
      const res = await apiJson(`/api/sessions/${sid}/messages`);
      state.messages = res.items || [];
      renderChatMessages();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function deleteSession(sid) {
    const ok = await askConfirm("删除对话", "确定删除这条历史对话及其上下文记忆吗？此操作无法撤销。");
    if (!ok) return;
    try {
      await apiJson(`/api/sessions/${sid}`, { method: "DELETE" });
      if (state.currentSessionId === sid) {
        state.currentSessionId = null;
        state.messages = [];
        renderChatMessages();
      }
      await refreshHealthAndMeta();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function buildTraceHtml(kg, rag, meta) {
    const edges = kg?.edges || [];
    const nodes = kg?.nodes || [];
    const refs = rag || [];
    const usage = meta?.usage || {};
    const hitRate = meta?.cache_hit_rate;

    const pills = [];
    if (meta?.kg_enabled !== false) pills.push(`<span class="trace-pill">图谱 ${nodes.length} 概念 · ${edges.length} 关系</span>`);
    if (meta?.rag_enabled !== false) pills.push(`<span class="trace-pill">RAG ${refs.length} 片段</span>`);
    if (meta?.elapsed_ms != null) pills.push(`<span class="trace-pill">${meta.elapsed_ms}&nbsp;ms</span>`);
    if (usage.prompt_tokens > 0) {
      const cls = hitRate >= 30 ? "trace-pill cache-good" : "trace-pill";
      pills.push(`<span class="${cls}">前缀缓存命中 ${hitRate}%</span>`);
    }
    if (meta?.has_rolling_summary) {
      pills.push(`<span class="trace-pill">含早期摘要</span>`);
    }
    if (!pills.length && !edges.length && !refs.length) return "";

    let body = "";
    if (meta?.rewritten && meta?.search_query) {
      body += `<div class="muted-text">追问改写检索词：<code>${escapeHtml(meta.search_query)}</code></div>`;
    }
    if (Array.isArray(meta?.matched_tags) && meta.matched_tags.length) {
      body += `<div class="tag-row" style="align-items:center;"><span class="muted-text" style="font-size:12px;">AI 自动提取检索标签：</span>${meta.matched_tags.map((t) => `<span class="tag-chip">#${escapeHtml(t)}</span>`).join("")}</div>`;
    }
    if (meta?.warnings?.length) {
      body += `<div class="muted-text">${escapeHtml(meta.warnings.join("；"))}</div>`;
    }
    if (edges.length) {
      body += `<div><div class="trace-section-title">知识图谱关联脉络</div>`;
      for (const e of edges) {
        body += `<div class="kg-edge-chip">
          <strong>${escapeHtml(e.source_name)}</strong> —[<em>${escapeHtml(e.relation)}</em>]→ <strong>${escapeHtml(e.target_name)}</strong>
          <span class="conf-tag conf-${escapeHtml(e.confidence)}">${escapeHtml(e.confidence)}</span>
          <span class="muted-text"> · 出自《${escapeHtml(e.source_note_title || "")}》</span>
        </div>`;
      }
      body += `</div>`;
    }
    if (refs.length) {
      body += `<div><div class="trace-section-title">RAG 精排笔记原文</div>`;
      refs.forEach((r, idx) => {
        const tagChips = (r.tags || []).slice(0, 3).map((t) => `#${escapeHtml(t)}`).join(" ");
        body += `<div class="rag-ref-card">
          <div class="rag-ref-head">
            <span>[${idx + 1}] 《${escapeHtml(r.note_title || r.title || "笔记")}》${tagChips ? ` · ${tagChips}` : ""}</span>
            <span class="tabular-text">相关度 ${escapeHtml(r.score)}</span>
          </div>
          <div class="rag-ref-text">${escapeHtml(r.content)}</div>
        </div>`;
      });
      body += `</div>`;
    }
    if (!edges.length && !refs.length) {
      body += `<div class="muted-text">本次未命中直接关联的图谱边或原文片段，已结合全局地图与通用知识作答。</div>`;
    }

    return `<details class="trace-panel">
      <summary>
        <span class="trace-summary-left">${ICONS.chevron} <span>检索溯源与缓存统计</span></span>
        <div class="trace-pills">${pills.join("")}</div>
      </summary>
      <div class="trace-body">${body}</div>
    </details>`;
  }

  // ---------------- 对话区左侧浮动「当前对话历史消息大纲」 ----------------
  function renderChatOutline() {
    const rail = $("chatOutlineRail");
    const ticksEl = $("chatOutlineTicks");
    const listEl = $("chatOutlineList");
    const countEl = $("chatOutlineCount");
    const box = $("chatMessages");
    if (!rail || !ticksEl || !listEl || !box) return;

    const userRows = Array.from(box.querySelectorAll(".msg-row.user[data-turn-idx]"));
    if (!userRows.length) {
      rail.style.display = "none";
      return;
    }

    rail.style.display = "flex";
    countEl.textContent = `${userRows.length} 轮`;

    ticksEl.innerHTML = userRows
      .map((row, idx) => {
        const tIdx = row.dataset.turnIdx;
        const preview = (row.textContent || "").trim().slice(0, 48);
        return `<button class="chat-outline-tick ${idx === userRows.length - 1 ? "active" : ""}" data-jump-turn="${tIdx}" type="button" aria-label="跳转到第 ${idx + 1} 轮：${escapeHtml(preview)}" title="${escapeHtml(preview)}"></button>`;
      })
      .join("");

    listEl.innerHTML = userRows
      .map((row, idx) => {
        const tIdx = row.dataset.turnIdx;
        const text = (row.textContent || "").trim().replace(/\s+/g, " ");
        const num = String(idx + 1).padStart(2, "0");
        return `<button class="chat-outline-item ${idx === userRows.length - 1 ? "active" : ""}" data-jump-turn="${tIdx}" type="button" title="${escapeHtml(text)}">
          <span class="chat-outline-idx">${num}</span>
          <span class="chat-outline-text">${escapeHtml(text)}</span>
        </button>`;
      })
      .join("");

    rail.querySelectorAll("[data-jump-turn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = box.querySelector(`.msg-row.user[data-turn-idx="${btn.dataset.jumpTurn}"]`);
        if (!target) return;
        target.scrollIntoView({ behavior: "smooth", block: "start" });
        target.classList.add("turn-highlight");
        setTimeout(() => target.classList.remove("turn-highlight"), 1200);
        setActiveOutlineTurn(btn.dataset.jumpTurn);
      });
    });
  }

  function setActiveOutlineTurn(turnIdx) {
    const rail = $("chatOutlineRail");
    if (!rail) return;
    rail.querySelectorAll("[data-jump-turn]").forEach((el) => {
      el.classList.toggle("active", String(el.dataset.jumpTurn) === String(turnIdx));
    });
  }

  function syncActiveOutlineTurn() {
    const box = $("chatMessages");
    if (!box) return;
    const rows = Array.from(box.querySelectorAll(".msg-row.user[data-turn-idx]"));
    if (!rows.length) return;
    const boxTop = box.getBoundingClientRect().top;
    let best = rows[0];
    let bestDist = Infinity;
    for (const r of rows) {
      const dist = Math.abs(r.getBoundingClientRect().top - boxTop - 24);
      if (dist < bestDist) {
        bestDist = dist;
        best = r;
      }
    }
    setActiveOutlineTurn(best.dataset.turnIdx);
  }

  function renderChatMessages() {
    const box = $("chatMessages");
    hideCiteHoverCard();
    if (!state.messages.length) {
      box.innerHTML = `
        <div class="welcome-minimal">
          <h1>今天想从笔记里回味什么？</h1>
          <p>在下方输入问题，自动结合知识图谱关联、多标签增强与 RAG 原文作答；左下角可随时按需勾选检索策略与知识库范围。</p>
        </div>`;
      $("sourceDrawer").style.display = "none";
      renderChatOutline();
      return;
    }

    let userTurnCounter = 0;
    const sourcesByRow = [];
    box.innerHTML = state.messages
      .map((m, idx) => {
        if (m.role === "user") {
          const tIdx = userTurnCounter++;
          return `<div class="msg-row user" data-turn-idx="${tIdx}"><div class="msg-content-wrap">${escapeHtml(m.content)}</div></div>`;
        }
        const traceHtml = buildTraceHtml(m.kg_context, m.rag_refs, m.meta);
        const reasoningHtml = m.reasoning
          ? `<details class="reasoning-panel"><summary>深度思考过程</summary><div class="reasoning-body">${escapeHtml(m.reasoning)}</div></details>`
          : "";
        const picked = Boolean(m.picked_note_id);
        const sources = getMessageSources(m);
        sourcesByRow.push({ msgIndex: idx, sources });
        const sourcesBtn = sources.length
          ? `<button class="sources-footer-btn" data-open-sources="${idx}" type="button">${ICONS.book}<span>来源 (${sources.length})</span></button>`
          : "";
        return `<div class="msg-row assistant" data-msg-id="${m.id || ""}" data-msg-idx="${idx}">
          <div class="msg-content-wrap">
            ${traceHtml}
            ${reasoningHtml}
            <div class="md-body">${renderMarkdown(m.content)}</div>
            <div class="msg-actions">
              ${sourcesBtn}
              <button class="msg-action-btn ${picked ? "picked" : ""}" data-pick-msg="${m.id || ""}" type="button">
                ${ICONS.pin}<span>${picked ? "已拾取成笔记" : "拾取成笔记"}</span>
              </button>
              <button class="msg-action-btn" data-copy-msg="${m.id || ""}" type="button">
                ${ICONS.copy}<span>复制</span>
              </button>
            </div>
          </div>
        </div>`;
      })
      .join("");

    // 对每条助手消息执行表格包装、代码复制与行内 [1][2] 来源胶囊增强
    for (const item of sourcesByRow) {
      const mdEl = box.querySelector(`.msg-row.assistant[data-msg-idx="${item.msgIndex}"] .md-body`);
      hydrateMarkdownElement(mdEl, item.sources);
    }

    box.querySelectorAll("[data-open-sources]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const msg = state.messages[Number(btn.dataset.openSources)];
        const srcs = getMessageSources(msg);
        openSourceDrawer(srcs);
      });
    });
    box.querySelectorAll("[data-pick-msg]").forEach((btn) => {
      btn.addEventListener("click", () => openPickNoteModal(Number(btn.dataset.pickMsg)));
    });
    box.querySelectorAll("[data-copy-msg]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const msg = state.messages.find((x) => String(x.id) === String(btn.dataset.copyMsg));
        if (!msg) return;
        await navigator.clipboard.writeText(msg.content);
        showToast("已复制回答");
      });
    });
    renderChatOutline();
    box.scrollTop = box.scrollHeight;
  }

  function renderStreamingBubble(wrapEl, msg, immediate = false) {
    if (!wrapEl) return;
    const doRender = () => {
      state.streamRenderTimer = null;
      const traceHtml = buildTraceHtml(msg.kg_context, msg.rag_refs, msg.meta);
      const reasoningHtml = msg.reasoning
        ? `<details class="reasoning-panel" open><summary>正在思考…</summary><div class="reasoning-body">${escapeHtml(msg.reasoning)}</div></details>`
        : "";
      wrapEl.innerHTML = `${traceHtml}${reasoningHtml}<div class="md-body">${renderMarkdown(msg.content || "正在生成回答…")}</div>`;
      const mdEl = wrapEl.querySelector(".md-body");
      hydrateMarkdownElement(mdEl, getMessageSources(msg));
      const scroll = $("chatMessages");
      scroll.scrollTop = scroll.scrollHeight;
    };
    if (immediate) {
      if (state.streamRenderTimer) {
        clearTimeout(state.streamRenderTimer);
        state.streamRenderTimer = null;
      }
      doRender();
      return;
    }
    if (!state.streamRenderTimer) {
      state.streamRenderTimer = setTimeout(doRender, 45);
    }
  }

  async function handleSendChat(ev) {
    ev.preventDefault();
    if (state.streamingChat) return;
    closeAllPopovers();
    const input = $("chatInput");
    const query = input.value.trim();
    if (!query) return;

    state.streamingChat = true;
    $("sendChatBtn").disabled = true;
    input.value = "";
    input.style.height = "auto";

    if (!state.messages.length) $("chatMessages").innerHTML = "";
    state.messages.push({ role: "user", content: query });
    const tempAssistant = { id: 0, role: "assistant", content: "", reasoning: "", kg_context: {}, rag_refs: [], meta: {} };
    state.messages.push(tempAssistant);
    renderChatMessages();

    const box = $("chatMessages");
    const lastWrap = box.querySelector(".msg-row.assistant:last-child .msg-content-wrap");
    if (lastWrap) {
      lastWrap.innerHTML = `<div class="muted-text">正在检索知识图谱与 RAG 原文…</div>`;
    }

    let gotError = false;
    try {
      await consumeSSE(
        "/api/chat/stream",
        {
          query,
          session_id: state.currentSessionId,
          notebook_ids: state.chatPrefs.selected_notebook_ids,
          enable_kg: state.chatPrefs.enable_kg,
          enable_rag: state.chatPrefs.enable_rag,
          enable_query_rewrite: state.chatPrefs.enable_query_rewrite,
        },
        (evt, data) => {
          if (evt === "status") {
            if (data.session_id) state.currentSessionId = data.session_id;
          } else if (evt === "references") {
            if (data.session_id) state.currentSessionId = data.session_id;
            tempAssistant.kg_context = data.kg || {};
            tempAssistant.rag_refs = data.rag || [];
            tempAssistant.meta = { ...(data.meta || {}), sources: data.sources || data.meta?.sources || [] };
            renderStreamingBubble(lastWrap, tempAssistant, true);
          } else if (evt === "reasoning") {
            tempAssistant.reasoning += data.text || "";
            renderStreamingBubble(lastWrap, tempAssistant);
          } else if (evt === "delta") {
            tempAssistant.content += data.text || "";
            renderStreamingBubble(lastWrap, tempAssistant);
          } else if (evt === "done") {
            tempAssistant.id = data.assistant_msg_id;
            tempAssistant.meta = data.meta || tempAssistant.meta;
            state.currentSessionId = data.session_id;
            renderStreamingBubble(lastWrap, tempAssistant, true);
          } else if (evt === "error") {
            gotError = true;
            tempAssistant.content = data.message || "生成失败";
            showToast(data.message || "生成失败", "error");
          }
        }
      );
    } catch (err) {
      gotError = true;
      tempAssistant.content = err.message;
      showToast(err.message, "error");
    } finally {
      state.streamingChat = false;
      $("sendChatBtn").disabled = false;
      if (!gotError && state.currentSessionId) {
        const res = await apiJson(`/api/sessions/${state.currentSessionId}/messages`).catch(() => null);
        if (res?.items) state.messages = res.items;
      }
      renderChatMessages();
      await refreshHealthAndMeta();
    }
  }

  // ---------------- 视图 2：笔记录入（可搜索标签选择器 + 居中流 + 底部输入框） ----------------
  function renderCaptureTagPicker() {
    const labelEl = $("captureTagLabel");
    const selRow = $("captureTagSelectedRow");
    const listEl = $("captureTagList");
    const searchEl = $("captureTagSearchInput");
    if (!labelEl || !selRow || !listEl || !searchEl) return;

    const selected = state.captureTags;
    if (!selected.length) {
      labelEl.textContent = "标签：默认";
    } else if (selected.length <= 2) {
      labelEl.textContent = selected.map((t) => `#${t}`).join(" ");
    } else {
      labelEl.textContent = `#${selected[0]} #${selected[1]} +${selected.length - 2}`;
    }

    if (selected.length) {
      selRow.style.display = "flex";
      selRow.innerHTML = selected
        .map(
          (t) =>
            `<span class="tag-selected-chip">#${escapeHtml(t)}<button type="button" data-rm-cap-tag="${escapeHtml(t)}" aria-label="移除标签 ${escapeHtml(t)}">&times;</button></span>`
        )
        .join("");
      selRow.querySelectorAll("[data-rm-cap-tag]").forEach((btn) => {
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          toggleCaptureTag(btn.dataset.rmCapTag);
        });
      });
    } else {
      selRow.style.display = "none";
      selRow.innerHTML = "";
    }

    const q = searchEl.value.trim().replace(/^#+/, "");
    const qLow = q.toLowerCase();
    const filtered = state.allTags.filter((item) => !qLow || item.name.toLowerCase().includes(qLow));
    const exactExists =
      qLow === "默认" ||
      state.allTags.some((item) => item.name.toLowerCase() === qLow) ||
      selected.some((t) => t.toLowerCase() === qLow);

    let html = "";
    if (q && !exactExists) {
      html += `<button class="tag-picker-item tag-picker-create" data-create-cap-tag="${escapeHtml(q)}" type="button">
        <span style="display:inline-flex;align-items:center;gap:6px;">${ICONS.plus}<span>创建并选用「#${escapeHtml(q)}」</span></span>
      </button>`;
    }

    if (filtered.length) {
      html += filtered
        .map((item) => {
          const isSel = selected.some((t) => t.toLowerCase() === item.name.toLowerCase());
          return `<button class="tag-picker-item ${isSel ? "selected" : ""}" data-pick-cap-tag="${escapeHtml(item.name)}" type="button">
            <span>#${escapeHtml(item.name)}</span>
            <span class="tag-picker-item-right">
              <span>${item.count} 篇</span>
              ${isSel ? ICONS.check : ""}
            </span>
          </button>`;
        })
        .join("");
    } else if (!q) {
      html += `<div class="muted-empty" style="padding:14px 8px;">暂无已有标签，直接输入名称并回车创建，或留空使用「默认」</div>`;
    }

    listEl.innerHTML = html;

    listEl.querySelectorAll("[data-pick-cap-tag]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        toggleCaptureTag(btn.dataset.pickCapTag);
        searchEl.focus();
      });
    });
    listEl.querySelectorAll("[data-create-cap-tag]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        addCaptureTag(btn.dataset.createCapTag);
        searchEl.value = "";
        renderCaptureTagPicker();
        searchEl.focus();
      });
    });
  }

  function addCaptureTag(rawTag) {
    const clean = String(rawTag || "").trim().replace(/^#+/, "").slice(0, 30);
    if (!clean || clean === "默认") return;
    if (!state.captureTags.some((t) => t.toLowerCase() === clean.toLowerCase()) && state.captureTags.length < 6) {
      state.captureTags.push(clean);
    }
    renderCaptureTagPicker();
  }

  function toggleCaptureTag(tagName) {
    const low = String(tagName || "").toLowerCase();
    const exists = state.captureTags.some((t) => t.toLowerCase() === low);
    if (exists) {
      state.captureTags = state.captureTags.filter((t) => t.toLowerCase() !== low);
    } else if (state.captureTags.length < 6) {
      state.captureTags.push(tagName);
    }
    renderCaptureTagPicker();
  }

  async function loadCaptureStream() {
    const res = await apiJson("/api/notes?status=pending_all&limit=50").catch(() => ({ items: [] }));
    const items = res.items || [];
    const box = $("captureStream");

    if (!items.length) {
      box.innerHTML = `
        <div class="welcome-minimal">
          <h1>随时记下零星所悟</h1>
          <p>在下方写下笔记、心得或摘录，按 Enter 秒存至待整理池；积攒好后点击左下角「整理」即可自动提炼标题、标签并增量写入知识图谱与知识库。</p>
        </div>`;
      return;
    }

    const cardsHtml = items
      .map(
        (n) => `
      <article class="capture-note-item" data-cap-note-id="${n.id}">
        <div class="capture-item-top">
          <div class="capture-item-title">${escapeHtml(n.title || "无标题随手记（整理时自动提炼）")}</div>
          <span class="status-pill status-${escapeHtml(n.sync_status)}">${n.sync_status === "dirty" ? "已修订待重整" : "待整理"}</span>
        </div>
        <div class="capture-item-body">${escapeHtml(n.content)}</div>
        <div class="capture-item-meta">
          ${(n.tags?.length ? n.tags : ["默认"]).map((t) => `<span class="tag-chip">#${escapeHtml(t)}</span>`).join("")}
          <span style="margin-left:auto;">${escapeHtml(n.updated_at)}</span>
        </div>
      </article>`
      )
      .join("");

    box.innerHTML = `<div class="capture-feed">
      <div class="capture-feed-head">
        <span>待整理队列（${items.length} 篇）</span>
        <span>点击卡片可继续编辑</span>
      </div>
      ${cardsHtml}
    </div>`;

    box.querySelectorAll("[data-cap-note-id]").forEach((el) => {
      el.addEventListener("click", () => openEditNoteModal(Number(el.dataset.capNoteId)));
    });
  }

  async function handleQuickNoteSave(ev) {
    ev.preventDefault();
    closeAllPopovers();
    const content = $("quickContentInput").value.trim();
    if (!content) return;
    const title = $("quickTitleInput").value.trim();
    const notebook_id = Number($("quickNotebookId").value) || state.captureNotebookId || null;
    const tags = state.captureTags.length ? [...state.captureTags] : ["默认"];

    $("saveQuickNoteBtn").disabled = true;
    try {
      await apiJson("/api/notes", {
        method: "POST",
        body: JSON.stringify({ notebook_id, title, content, tags }),
      });
      $("quickTitleInput").value = "";
      state.captureTags = [];
      if ($("captureTagSearchInput")) $("captureTagSearchInput").value = "";
      renderCaptureTagPicker();
      $("quickContentInput").value = "";
      $("quickContentInput").style.height = "auto";
      $("quickSaveHint").textContent = "已存入待整理 ✓";
      setTimeout(() => ($("quickSaveHint").textContent = "Enter 存入待整理"), 1800);
      await refreshHealthAndMeta();
      await loadCaptureStream();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      $("saveQuickNoteBtn").disabled = false;
    }
  }

  // ---------------- 全局增量整理弹窗（从左下角提示条触发） ----------------
  async function triggerIncrementalOrganize(noteIds = null) {
    if (state.organizing) {
      $("organizeModal").showModal();
      return;
    }
    state.organizing = true;
    $("sidebarOrganizeBtn").disabled = true;
    $("captureOrganizeBtn").disabled = true;

    const modal = $("organizeModal");
    const logEl = $("organizeProgressLog");
    const sumBox = $("organizeSummaryBox");
    const barEl = $("organizeProgressBar");
    logEl.innerHTML = "";
    sumBox.style.display = "none";
    barEl.style.width = "6%";
    $("organizeProgressTitle").textContent = "整理待同步笔记";
    $("organizeProgressSub").textContent = "正在启动 LangGraph 增量整理 Agent…";
    $("organizeProgressCount").textContent = "";
    $("organizeDoneCloseBtn").disabled = true;
    modal.showModal();

    const appendLog = (text) => {
      const row = document.createElement("div");
      row.textContent = text;
      logEl.appendChild(row);
      logEl.scrollTop = logEl.scrollHeight;
    };

    let totalNotes = 1;
    let doneNotes = 0;

    try {
      await consumeSSE("/api/organize/stream", { note_ids: noteIds }, (evt, data) => {
        if (evt === "start") {
          totalNotes = Math.max(1, data.total_notes || 1);
          $("organizeProgressCount").textContent = `0 / ${totalNotes}`;
          $("organizeProgressSub").textContent = data.message;
          appendLog(data.message);
        } else if (evt === "note_start") {
          $("organizeProgressSub").textContent = `正在处理：${data.title}`;
          appendLog(`[${data.index}/${data.total}] ${data.title}`);
        } else if (evt === "step") {
          appendLog(`  · ${data.message}`);
        } else if (evt === "warning") {
          appendLog(`  ! ${data.message}`);
        } else if (evt === "note_done") {
          doneNotes += 1;
          barEl.style.width = `${Math.min(92, Math.round((doneNotes / totalNotes) * 85) + 8)}%`;
          $("organizeProgressCount").textContent = `${doneNotes} / ${totalNotes}`;
          appendLog(`  完成：+${data.chunks_added} 切片，+${data.new_nodes} 新实体（复用 ${data.reused_nodes} 旧实体），+${data.new_edges} 边`);
        } else if (evt === "complete") {
          barEl.style.width = "100%";
          $("organizeProgressTitle").textContent = "增量整理已完成";
          $("organizeProgressSub").textContent = `耗时 ${data.elapsed_ms || 0} ms`;
          sumBox.style.display = "block";
          sumBox.textContent = `${data.message} 当前图谱共 ${data.graph_stats?.nodes || 0} 概念、${data.graph_stats?.edges || 0} 关系、${data.graph_stats?.communities || 0} 社区。`;
        } else if (evt === "error") {
          appendLog(`失败：${data.message}`);
          showToast(data.message, "error");
        }
      });
    } catch (err) {
      appendLog(`失败：${err.message}`);
      showToast(err.message, "error");
    } finally {
      state.organizing = false;
      $("sidebarOrganizeBtn").disabled = false;
      $("captureOrganizeBtn").disabled = false;
      $("organizeDoneCloseBtn").disabled = false;
      await refreshHealthAndMeta();
      if (state.view === "capture") await loadCaptureStream();
      if (state.view === "notes") await loadNotesView();
      if (state.view === "graph") await loadGraphView();
    }
  }

  // ---------------- 视图 3：笔记库 + 右键上下文菜单 + 就地内联重命名 ----------------
  async function loadNotesView() {
    renderNotebooksColumn();
    const params = new URLSearchParams();
    if (state.notesFilter.notebook_id) params.set("notebook_id", String(state.notesFilter.notebook_id));
    if (state.notesFilter.status) params.set("status", state.notesFilter.status);
    if (state.notesFilter.q) params.set("q", state.notesFilter.q);

    const res = await apiJson(`/api/notes?${params.toString()}`);
    const items = res.items || [];
    const grid = $("notesGrid");

    if (!items.length) {
      grid.innerHTML = `<div class="muted-empty" style="grid-column:1/-1;padding:64px 12px;">当前筛选下暂无笔记</div>`;
      return;
    }

    const statusLabel = { pending: "待整理", dirty: "已修订", organized: "已整理" };
    grid.innerHTML = items
      .map(
        (n) => `
      <article class="note-card" data-note-id="${n.id}" data-ctx-type="note">
        <div class="note-card-head">
          <div class="note-card-title ctx-name">${escapeHtml(n.title || `无标题随手记 #${n.id}`)}</div>
          <span class="status-pill status-${escapeHtml(n.sync_status)}">${statusLabel[n.sync_status] || n.sync_status}</span>
          <button class="row-more-btn" data-more-note="${n.id}" type="button" aria-label="更多操作" title="重命名或删除">${ICONS.more}</button>
        </div>
        <div class="note-card-body">${escapeHtml(n.content)}</div>
        <div class="tag-row">
          ${(n.tags?.length ? n.tags : ["默认"]).map((t) => `<span class="tag-chip">#${escapeHtml(t)}</span>`).join("")}
        </div>
        <div class="note-card-foot">
          <span>${n.chunk_count || 0} 切片 · ${n.entity_count || 0} 概念</span>
          <span>${escapeHtml(n.updated_at)}</span>
        </div>
      </article>`
      )
      .join("");

    grid.querySelectorAll(".note-card").forEach((card) => {
      const nid = Number(card.dataset.noteId);
      card.addEventListener("contextmenu", (ev) => {
        ev.preventDefault();
        openContextMenu(ev.clientX, ev.clientY, { type: "note", id: nid, element: card });
      });
      card.querySelector("[data-more-note]")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const rect = ev.currentTarget.getBoundingClientRect();
        openContextMenu(rect.right - 140, rect.bottom + 6, { type: "note", id: nid, element: card });
      });
      card.addEventListener("click", (ev) => {
        if (ev.target.closest(".inline-rename-input")) return;
        openEditNoteModal(nid);
      });
    });
  }

  function renderNotebooksColumn() {
    const list = $("notebookList");
    const totalNotes = state.notebooks.reduce((acc, x) => acc + (x.note_count || 0), 0);

    let html = `<div class="nb-row ${state.notesFilter.notebook_id === null ? "active" : ""}" data-nb-all="1">
      <span class="nb-row-name">全部笔记</span>
      <span class="nb-row-count">${totalNotes}</span>
    </div>`;

    for (const nb of state.notebooks) {
      html += `<div class="nb-row ${state.notesFilter.notebook_id === nb.id ? "active" : ""}" data-nb-id="${nb.id}" data-ctx-type="notebook">
        <span class="nb-row-name ctx-name" title="${escapeHtml(nb.description || nb.name)}">${escapeHtml(nb.name)}</span>
        <span class="nb-row-count">${nb.note_count || 0}</span>
        <button class="row-more-btn" data-more-nb="${nb.id}" type="button" aria-label="知识库操作" title="重命名或删除">${ICONS.more}</button>
      </div>`;
    }
    list.innerHTML = html;

    list.querySelector("[data-nb-all]")?.addEventListener("click", () => {
      state.notesFilter.notebook_id = null;
      loadNotesView();
    });

    list.querySelectorAll("[data-nb-id]").forEach((row) => {
      const nbId = Number(row.dataset.nbId);
      row.addEventListener("click", (ev) => {
        if (ev.target.closest(".inline-rename-input")) return;
        state.notesFilter.notebook_id = nbId;
        loadNotesView();
      });
      row.addEventListener("contextmenu", (ev) => {
        ev.preventDefault();
        openContextMenu(ev.clientX, ev.clientY, { type: "notebook", id: nbId, element: row });
      });
      row.querySelector("[data-more-nb]")?.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const rect = ev.currentTarget.getBoundingClientRect();
        openContextMenu(rect.right - 140, rect.bottom + 6, { type: "notebook", id: nbId, element: row });
      });
    });
  }

  function startInlineRenameTarget(target) {
    if (!target || !target.element) return;
    const nameEl = target.element.querySelector(".ctx-name");
    if (!nameEl) return;

    const oldName = nameEl.textContent.trim();
    const input = document.createElement("input");
    input.type = "text";
    input.className = "inline-rename-input";
    input.value = oldName;
    input.maxLength = target.type === "notebook" ? 60 : 200;
    input.addEventListener("click", (e) => e.stopPropagation());

    nameEl.replaceWith(input);
    input.focus();
    input.select();

    let settled = false;
    const commitOrCancel = async (shouldCommit) => {
      if (settled) return;
      settled = true;
      const nextName = input.value.trim();
      if (shouldCommit && nextName && nextName !== oldName) {
        try {
          if (target.type === "notebook") {
            const nb = state.notebooks.find((x) => x.id === target.id);
            await apiJson(`/api/notebooks/${target.id}`, {
              method: "PUT",
              body: JSON.stringify({
                name: nextName,
                description: nb?.description || "",
                color: nb?.color || "#0D0D0D",
              }),
            });
            showToast("知识库已重命名");
          } else {
            await apiJson(`/api/notes/${target.id}`, {
              method: "PUT",
              body: JSON.stringify({ title: nextName }),
            });
            showToast("笔记标题已更新");
          }
          await refreshHealthAndMeta();
          await loadNotesView();
          return;
        } catch (err) {
          showToast(err.message, "error");
        }
      }
      // 取消或无变更时复原
      const restored = document.createElement(nameEl.tagName);
      restored.className = nameEl.className;
      restored.textContent = oldName;
      if (input.isConnected) input.replaceWith(restored);
    };

    input.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.isComposing && ev.keyCode !== 229) {
        ev.preventDefault();
        commitOrCancel(true);
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        commitOrCancel(false);
      }
    });
    input.addEventListener("blur", () => commitOrCancel(true));
  }

  async function handleDeleteTarget(target) {
    if (!target) return;
    if (target.type === "notebook") {
      const nb = state.notebooks.find((x) => x.id === target.id);
      const ok = await askConfirm(
        "删除知识库",
        `确定删除知识库「${nb?.name || ""}」吗？其中的笔记将自动安全迁移至默认保留知识库，不会丢失。`
      );
      if (!ok) return;
      try {
        await apiJson(`/api/notebooks/${target.id}`, { method: "DELETE" });
        if (state.notesFilter.notebook_id === target.id) state.notesFilter.notebook_id = null;
        showToast("知识库已删除");
        await refreshHealthAndMeta();
        await loadNotesView();
      } catch (err) {
        showToast(err.message, "error");
      }
    } else {
      const ok = await askConfirm(
        "删除笔记",
        "确定删除该笔记吗？系统会同步精准清理其贡献的知识切片与图谱边（其他笔记共享的概念会自动保留）。"
      );
      if (!ok) return;
      try {
        const res = await apiJson(`/api/notes/${target.id}`, { method: "DELETE" });
        showToast(`已删除笔记（清理 ${res.removed_chunks} 切片、${res.removed_edges} 边）`);
        await refreshHealthAndMeta();
        await loadNotesView();
        if (state.view === "graph") await loadGraphView();
      } catch (err) {
        showToast(err.message, "error");
      }
    }
  }

  // ---------------- 笔记弹窗编辑与拾取 ----------------
  async function openEditNoteModal(noteId) {
    try {
      const res = await apiJson(`/api/notes/${noteId}`);
      const n = res.item;
      $("noteModalTitle").textContent = "编辑笔记";
      $("noteEditId").value = String(n.id);
      $("noteModalNotebook").value = String(n.notebook_id);
      $("noteModalTitleInput").value = n.title || "";
      $("noteModalTags").value = (n.tags || []).join(", ");
      $("noteModalContentInput").value = n.content || "";
      $("noteEditStatusHint").textContent =
        n.sync_status === "organized"
          ? "修改已整理笔记后，将标记为「已修订」，下次点击左下角「整理」仅精准更新本篇。"
          : "当前处于待整理状态，保存后点击左下角「整理」即可增量入图入库。";
      $("noteModal").showModal();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function openNewNoteModal() {
    $("noteModalTitle").textContent = "写新笔记";
    $("noteEditId").value = "";
    if (state.notesFilter.notebook_id) $("noteModalNotebook").value = String(state.notesFilter.notebook_id);
    $("noteModalTitleInput").value = "";
    $("noteModalTags").value = "默认";
    $("noteModalContentInput").value = "";
    $("noteEditStatusHint").textContent = "保存后自动进入待整理池。";
    $("noteModal").showModal();
  }

  async function handleSaveNoteModal(ev) {
    ev.preventDefault();
    const editId = $("noteEditId").value;
    const rawTags = $("noteModalTags")
      .value.split(/[,，]/)
      .map((s) => s.trim())
      .filter(Boolean);
    const payload = {
      notebook_id: Number($("noteModalNotebook").value) || null,
      title: $("noteModalTitleInput").value.trim(),
      content: $("noteModalContentInput").value.trim(),
      tags: rawTags.length ? rawTags : ["默认"],
    };
    if (!payload.content) return;
    try {
      if (editId) {
        await apiJson(`/api/notes/${editId}`, { method: "PUT", body: JSON.stringify(payload) });
        showToast("笔记已保存");
      } else {
        await apiJson("/api/notes", { method: "POST", body: JSON.stringify(payload) });
        showToast("新笔记已存入待整理池");
      }
      $("noteModal").close();
      await refreshHealthAndMeta();
      if (state.view === "capture") await loadCaptureStream();
      if (state.view === "notes") await loadNotesView();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  function openPickNoteModal(msgId) {
    const idx = state.messages.findIndex((m) => m.id === msgId);
    const msg = state.messages[idx];
    if (!msg) return;
    const prevUser = idx > 0 && state.messages[idx - 1].role === "user" ? state.messages[idx - 1].content : "";
    $("pickMsgId").value = String(msgId);
    $("pickTitleInput").value = prevUser.slice(0, 120);
    $("pickContentInput").value = msg.content || "";
    $("pickTagsInput").value = "默认";
    $("pickNoteModal").showModal();
  }

  async function handleConfirmPickNote(ev) {
    ev.preventDefault();
    const msgId = Number($("pickMsgId").value);
    const tags = $("pickTagsInput")
      .value.split(/[,，]/)
      .map((s) => s.trim())
      .filter(Boolean);
    try {
      const res = await apiJson(`/api/messages/${msgId}/pick-note`, {
        method: "POST",
        body: JSON.stringify({
          notebook_id: Number($("pickNotebookSelect").value) || null,
          title: $("pickTitleInput").value.trim(),
          content: $("pickContentInput").value.trim(),
          tags: tags.length ? tags : ["默认"],
        }),
      });
      $("pickNoteModal").close();
      const target = state.messages.find((m) => m.id === msgId);
      if (target) target.picked_note_id = res.note?.id || 1;
      renderChatMessages();
      showToast(res.message);
      await refreshHealthAndMeta();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ---------------- 视图 4：知识图谱 ----------------
  async function loadGraphView() {
    if (!state.graphCanvas) {
      state.graphCanvas = new window.OfflineGraphCanvas($("graphCanvas"), openNodeDetailDrawer);
    }
    state.graphCanvas.resize();

    const params = new URLSearchParams();
    const nb = $("graphNotebookFilter").value;
    const comm = $("graphCommunityFilter").value;
    const conf = $("graphConfidenceFilter").value;
    const q = $("graphSearchInput").value.trim();
    if (nb) params.set("notebook_id", nb);
    if (comm !== "") params.set("community_id", comm);
    if (conf) params.set("confidence", conf);
    if (q) params.set("q", q);

    try {
      const data = await apiJson(`/api/graph?${params.toString()}`);
      state.graphData = data;
      const commSelect = $("graphCommunityFilter");
      const oldComm = commSelect.value;
      commSelect.innerHTML =
        `<option value="">全部社区 (${(data.communities || []).length})</option>` +
        (data.communities || [])
          .map((c) => `<option value="${c.community_id}">[社区 ${c.community_id + 1}] ${escapeHtml(c.label)} (${c.node_count})</option>`)
          .join("");
      if (oldComm !== "") commSelect.value = oldComm;

      $("graphStatsPill").textContent = `${data.nodes.length} 节点 · ${data.edges.length} 边 · ${(data.communities || []).length} 社区`;
      $("graphEmptyOverlay").style.display = data.nodes.length ? "none" : "grid";
      $("globalMapPre").textContent = data.global_map || "暂无全局地图，请先整理笔记。";
      state.graphCanvas.setData(data.nodes || [], data.edges || []);
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function openNodeDetailDrawer(nodeId) {
    try {
      const data = await apiJson(`/api/graph/nodes/${encodeURIComponent(nodeId)}`);
      const n = data.node;
      $("drawerNodeName").textContent = n.name;
      $("drawerNodeBadges").innerHTML = `
        <span class="tag-chip">${escapeHtml(n.entity_type)}</span>
        <span class="tag-chip">${escapeHtml(n.community_label)}</span>
        <span class="tag-chip">连接度 ${n.degree}</span>`;

      let html = "";
      if (n.summary) {
        html += `<div class="drawer-section"><h4>概念释义</h4><p class="muted-text">${escapeHtml(n.summary)}</p></div>`;
      }
      if (n.aliases?.length) {
        html += `<div class="drawer-section"><h4>已对齐别名</h4><div class="tag-row">${n.aliases.map((a) => `<span class="tag-chip">${escapeHtml(a)}</span>`).join("")}</div></div>`;
      }
      html += `<div class="drawer-section"><h4>关联脉络（${data.edges.length}）</h4>`;
      if (!data.edges.length) {
        html += `<p class="muted-text">暂无连边</p>`;
      } else {
        for (const e of data.edges) {
          html += `<div class="kg-edge-chip">
            <strong>${escapeHtml(e.source_name)}</strong> —[<em>${escapeHtml(e.relation)}</em>]→ <strong>${escapeHtml(e.target_name)}</strong>
            <span class="conf-tag conf-${escapeHtml(e.confidence)}">${escapeHtml(e.confidence)}</span>
            ${e.evidence ? `<div class="muted-text" style="margin-top:4px;font-size:12px;">${escapeHtml(e.evidence)}</div>` : ""}
          </div>`;
        }
      }
      html += `</div>`;

      html += `<div class="drawer-section"><h4>溯源笔记（${data.notes.length}）</h4>`;
      for (const nt of data.notes) {
        html += `<button class="drawer-note-link" data-open-note="${nt.id}" type="button">
          <div style="font-weight:600;margin-bottom:3px;">${escapeHtml(nt.title)}</div>
          <div class="muted-text" style="font-size:12px;margin-bottom:4px;">${escapeHtml(nt.notebook_name)} · ${escapeHtml(nt.updated_at)}</div>
          <div class="muted-text" style="font-size:12.5px;">${escapeHtml(nt.snippet)}</div>
        </button>`;
      }
      html += `</div>`;

      $("drawerNodeBody").innerHTML = html;
      $("drawerNodeBody")
        .querySelectorAll("[data-open-note]")
        .forEach((el) => el.addEventListener("click", () => openEditNoteModal(Number(el.dataset.openNote))));
      $("nodeDrawer").style.display = "flex";
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  // ---------------- 视图 5：设置（防抖自动保存，无手动保存按钮） ----------------
  function setAutoSaveBadge(text, mode = "") {
    const el = $("settingsAutoSaveStatus");
    if (!el) return;
    el.textContent = text;
    el.className = `autosave-status ${mode}`.trim();
  }

  function fillSettingsForm() {
    const s = state.settings || {};
    $("setDsKey").value = s.deepseek_api_key || "";
    $("setDsUrl").value = s.deepseek_base_url || "https://api.deepseek.com";
    $("setDsModel").value = s.deepseek_model || "deepseek-chat";
    $("setOrgModel").value = s.organize_model || "deepseek-chat";
    $("setHistWin").value = s.history_window || "8";
    $("setSummaryTrigger").value = s.summary_trigger_turns || "10";
    $("setSysPrompt").value = s.system_prompt || "";
    $("setSfKey").value = s.siliconflow_api_key || "";
    $("setSfUrl").value = s.siliconflow_base_url || "https://api.siliconflow.cn/v1";
    $("setEmbModel").value = s.embedding_model || "BAAI/bge-m3";
    $("setRerankModel").value = s.rerank_model || "BAAI/bge-reranker-v2-m3";
    $("setTopK").value = s.top_k || "5";
    $("setThreshold").value = s.score_threshold || "0.22";
    $("setKgHops").value = s.kg_hops || "2";
    $("setKgMaxEdges").value = s.kg_max_edges || "18";
    setAutoSaveBadge("修改后自动保存");
  }

  function collectSettingsPayload() {
    return {
      settings: {
        deepseek_api_key: $("setDsKey").value.trim(),
        deepseek_base_url: $("setDsUrl").value.trim(),
        deepseek_model: $("setDsModel").value,
        organize_model: $("setOrgModel").value.trim(),
        history_window: $("setHistWin").value,
        summary_trigger_turns: $("setSummaryTrigger").value,
        system_prompt: $("setSysPrompt").value.trim(),
        siliconflow_api_key: $("setSfKey").value.trim(),
        siliconflow_base_url: $("setSfUrl").value.trim(),
        embedding_model: $("setEmbModel").value.trim(),
        rerank_model: $("setRerankModel").value.trim(),
        top_k: $("setTopK").value,
        score_threshold: $("setThreshold").value,
        kg_hops: $("setKgHops").value,
        kg_max_edges: $("setKgMaxEdges").value,
      },
    };
  }

  async function saveSettingsNow() {
    if (state.settingsSaveTimer) {
      clearTimeout(state.settingsSaveTimer);
      state.settingsSaveTimer = null;
    }
    setAutoSaveBadge("正在保存…", "saving");
    try {
      const res = await apiJson("/api/settings", { method: "POST", body: JSON.stringify(collectSettingsPayload()) });
      state.settings = res.settings || state.settings;
      const health = await apiJson("/api/health").catch(() => null);
      if (health) {
        state.health = health;
        renderSidebarMeta();
      }
      setAutoSaveBadge("已自动保存", "saved");
    } catch (err) {
      setAutoSaveBadge("保存失败", "error");
      showToast(err.message, "error");
    }
  }

  function scheduleAutoSaveSettings(immediate = false) {
    if (state.settingsSaveTimer) clearTimeout(state.settingsSaveTimer);
    if (immediate) {
      saveSettingsNow();
      return;
    }
    setAutoSaveBadge("待保存…", "saving");
    state.settingsSaveTimer = setTimeout(() => {
      saveSettingsNow();
    }, 450);
  }

  async function handleTestConnectivity() {
    const btn = $("testConnectivityBtn");
    const box = $("connectivityResult");
    btn.disabled = true;
    box.style.display = "block";
    box.textContent = "正在测试连通性…";
    try {
      const res = await apiJson("/api/settings/test", {
        method: "POST",
        body: JSON.stringify({
          deepseek_api_key: $("setDsKey").value.trim(),
          deepseek_base_url: $("setDsUrl").value.trim(),
          deepseek_model: $("setDsModel").value,
          siliconflow_api_key: $("setSfKey").value.trim(),
          siliconflow_base_url: $("setSfUrl").value.trim(),
          embedding_model: $("setEmbModel").value.trim(),
          rerank_model: $("setRerankModel").value.trim(),
        }),
      });
      box.innerHTML = `
        <div><strong>DeepSeek：</strong>${res.deepseek_ok ? "已连通 · " : "失败 · "}${escapeHtml(res.deepseek_msg)}</div>
        <div><strong>硅基流动：</strong>${res.silicon_ok ? "已连通 · " : "失败 · "}${escapeHtml(res.silicon_msg)}</div>`;
    } catch (err) {
      box.textContent = `测试失败：${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  // ---------------- 事件绑定 ----------------
  function bindPopoverToggle(triggerId, menuId) {
    const trig = $(triggerId);
    const menu = $(menuId);
    trig.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const willOpen = menu.style.display === "none";
      closeAllPopovers();
      hideContextMenu();
      if (willOpen) {
        menu.style.display = "block";
        trig.setAttribute("aria-expanded", "true");
      }
    });
    menu.addEventListener("click", (ev) => ev.stopPropagation());
  }

  function bindEvents() {
    $("themeToggleBtn").addEventListener("click", () => applyTheme(state.theme === "dark" ? "light" : "dark"));
    $("collapseSidebarBtn").addEventListener("click", () => {
      const shell = $("appShell");
      if (shell.classList.contains("sidebar-collapsed")) {
        // 浮动预览态下点击侧栏图标：直接固定展开侧边栏
        shell.classList.remove("sidebar-collapsed", "sidebar-peek");
      } else {
        shell.classList.remove("sidebar-peek");
        shell.classList.add("sidebar-collapsed");
      }
    });
    $("expandSidebarBtn").addEventListener("click", () => {
      $("appShell").classList.remove("sidebar-peek");
      $("appShell").classList.remove("sidebar-collapsed");
    });
    document.querySelectorAll("[data-expand-sidebar]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("appShell").classList.remove("sidebar-peek");
        $("appShell").classList.remove("sidebar-collapsed");
      });
    });

    // 侧边栏收起时：鼠标移到页面左边缘自动浮出「历史对话」侧栏
    const hotzone = $("sidebarEdgeHotzone");
    const sidebarEl = $("sidebar");
    const showSidebarPeek = () => {
      if (window.innerWidth <= 860) return;
      if (!$("appShell").classList.contains("sidebar-collapsed")) return;
      if (state.sidebarPeekTimer) {
        clearTimeout(state.sidebarPeekTimer);
        state.sidebarPeekTimer = null;
      }
      $("appShell").classList.add("sidebar-peek");
    };
    const hideSidebarPeekDelayed = () => {
      if (state.sidebarPeekTimer) clearTimeout(state.sidebarPeekTimer);
      state.sidebarPeekTimer = setTimeout(() => {
        $("appShell").classList.remove("sidebar-peek");
        state.sidebarPeekTimer = null;
      }, 220);
    };
    hotzone?.addEventListener("mouseenter", showSidebarPeek);
    hotzone?.addEventListener("mouseleave", hideSidebarPeekDelayed);
    sidebarEl?.addEventListener("mouseenter", showSidebarPeek);
    sidebarEl?.addEventListener("mouseleave", hideSidebarPeekDelayed);

    $("closeSourceDrawerBtn")?.addEventListener("click", () => {
      $("sourceDrawer").style.display = "none";
    });
    $("chatMessages")?.addEventListener("scroll", () => {
      hideCiteHoverCard();
      syncActiveOutlineTurn();
    });

    $("brandHomeBtn").addEventListener("click", () => switchView("chat"));
    $("modelBadgeBtn").addEventListener("click", () => switchView("settings"));
    $("navSettingsBtn").addEventListener("click", () => switchView("settings"));

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    $("newSessionBtn").addEventListener("click", () => {
      state.currentSessionId = null;
      state.messages = [];
      switchView("chat");
      renderSessions();
      renderChatMessages();
      $("chatInput").focus();
    });

    // 左下角弹出式多选框 & 可搜索标签选择器绑定
    bindPopoverToggle("retrievalSettingsTrigger", "retrievalSettingsMenu");
    bindPopoverToggle("retrievalScopeTrigger", "retrievalScopeMenu");
    bindPopoverToggle("captureNotebookTrigger", "captureNotebookMenu");
    bindPopoverToggle("captureTagTrigger", "captureTagMenu");

    $("captureTagTrigger")?.addEventListener("click", () => {
      if ($("captureTagMenu").style.display !== "none") {
        renderCaptureTagPicker();
        setTimeout(() => $("captureTagSearchInput")?.focus(), 20);
      }
    });
    $("captureTagSearchInput")?.addEventListener("input", () => renderCaptureTagPicker());
    $("captureTagSearchInput")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.isComposing && ev.keyCode !== 229) {
        ev.preventDefault();
        ev.stopPropagation();
        const q = $("captureTagSearchInput").value.trim().replace(/^#+/, "");
        if (!q) return;
        const matched = state.allTags.find((x) => x.name.toLowerCase() === q.toLowerCase());
        if (matched) {
          addCaptureTag(matched.name);
        } else {
          addCaptureTag(q);
        }
        $("captureTagSearchInput").value = "";
        renderCaptureTagPicker();
      }
    });

    $("chkEnableKg").addEventListener("change", () => {
      state.chatPrefs.enable_kg = $("chkEnableKg").checked;
      renderChatComposerControls();
    });
    $("chkEnableRag").addEventListener("change", () => {
      state.chatPrefs.enable_rag = $("chkEnableRag").checked;
      renderChatComposerControls();
    });
    $("chkEnableRewrite").addEventListener("change", () => {
      state.chatPrefs.enable_query_rewrite = $("chkEnableRewrite").checked;
      renderChatComposerControls();
    });

    document.addEventListener("click", () => {
      closeAllPopovers();
      hideContextMenu();
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        closeAllPopovers();
        hideContextMenu();
      }
    });

    // 右键上下文菜单动作
    $("contextMenu").addEventListener("click", (ev) => ev.stopPropagation());
    $("ctxRenameBtn").addEventListener("click", () => {
      const target = state.contextTarget;
      hideContextMenu();
      startInlineRenameTarget(target);
    });
    $("ctxDeleteBtn").addEventListener("click", async () => {
      const target = state.contextTarget;
      hideContextMenu();
      await handleDeleteTarget(target);
    });

    // 自定义删除确认弹窗
    $("confirmOkBtn").addEventListener("click", () => finishConfirm(true));
    $("confirmCancelBtn").addEventListener("click", () => finishConfirm(false));
    $("confirmCancelIconBtn").addEventListener("click", () => finishConfirm(false));
    $("confirmModal").addEventListener("cancel", (ev) => {
      ev.preventDefault();
      finishConfirm(false);
    });

    // 对话发送（Enter 发送，Shift+Enter 换行，兼容 IME）
    $("chatForm").addEventListener("submit", handleSendChat);
    $("chatInput").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing && ev.keyCode !== 229) {
        ev.preventDefault();
        $("chatForm").requestSubmit();
      }
    });
    $("chatInput").addEventListener("input", () => {
      const el = $("chatInput");
      el.style.height = "auto";
      el.style.height = `${Math.min(180, el.scrollHeight)}px`;
    });

    // 笔记录入（Enter 存入待整理，Shift+Enter 换行，兼容 IME）
    $("quickNoteForm").addEventListener("submit", handleQuickNoteSave);
    $("quickContentInput").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing && ev.keyCode !== 229) {
        ev.preventDefault();
        $("quickNoteForm").requestSubmit();
      }
    });
    $("quickContentInput").addEventListener("input", () => {
      const el = $("quickContentInput");
      el.style.height = "auto";
      el.style.height = `${Math.min(180, el.scrollHeight)}px`;
    });

    // 一键整理按钮（左下角常驻条 & 录入页顶栏）
    $("sidebarOrganizeBtn").addEventListener("click", () => triggerIncrementalOrganize(null));
    $("captureOrganizeBtn").addEventListener("click", () => triggerIncrementalOrganize(null));

    // 笔记库筛选与新建
    $("notesSearchInput").addEventListener("input", () => {
      state.notesFilter.q = $("notesSearchInput").value.trim();
      loadNotesView();
    });
    $("notesStatusTabs").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("notesStatusTabs").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.notesFilter.status = btn.dataset.status;
        loadNotesView();
      });
    });
    $("openNewNoteModalBtn").addEventListener("click", openNewNoteModal);
    $("noteModalForm").addEventListener("submit", handleSaveNoteModal);

    // 新建知识库
    $("createNotebookBtn").addEventListener("click", () => {
      $("notebookNameInput").value = "";
      $("notebookDescInput").value = "";
      $("notebookModal").showModal();
    });
    $("notebookModalForm").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        await apiJson("/api/notebooks", {
          method: "POST",
          body: JSON.stringify({
            name: $("notebookNameInput").value.trim(),
            description: $("notebookDescInput").value.trim(),
            color: "#0D0D0D",
          }),
        });
        $("notebookModal").close();
        showToast("已新建知识库");
        await refreshHealthAndMeta();
        if (state.view === "notes") await loadNotesView();
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    // 导入 MD / TXT
    const openImport = () => {
      $("importFileInput").value = "";
      $("importTagsInput").value = "默认";
      $("importMdModal").showModal();
    };
    $("openImportMdBtn").addEventListener("click", openImport);
    $("captureImportMdBtn").addEventListener("click", openImport);
    $("importSplitMode").addEventListener("change", () => {
      $("importSepRow").style.display = $("importSplitMode").value === "separator" ? "flex" : "none";
    });
    $("importMdForm").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const file = $("importFileInput").files?.[0];
      if (!file) return;
      const text = await file.text();
      const tags = $("importTagsInput")
        .value.split(/[,，]/)
        .map((s) => s.trim())
        .filter(Boolean);
      try {
        const res = await apiJson("/api/notes/import-md", {
          method: "POST",
          body: JSON.stringify({
            notebook_id: Number($("importNotebookSelect").value) || null,
            filename: file.name,
            text,
            split_mode: $("importSplitMode").value,
            separator: $("importSepInput").value,
            tags: tags.length ? tags : ["默认"],
          }),
        });
        $("importMdModal").close();
        showToast(res.message);
        await refreshHealthAndMeta();
        if (state.view === "capture") await loadCaptureStream();
        if (state.view === "notes") await loadNotesView();
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("pickNoteForm").addEventListener("submit", handleConfirmPickNote);

    // 图谱工具栏与原生导出
    ["graphNotebookFilter", "graphCommunityFilter", "graphConfidenceFilter"].forEach((id) => {
      $(id).addEventListener("change", () => loadGraphView());
    });
    $("graphSearchInput").addEventListener("input", () => loadGraphView());
    $("graphResetBtn").addEventListener("click", () => state.graphCanvas?.resetView());
    $("closeNodeDrawerBtn").addEventListener("click", () => ($("nodeDrawer").style.display = "none"));
    $("toggleGlobalMapBtn").addEventListener("click", () => $("globalMapModal").showModal());
    $("exportGraphBtn").addEventListener("click", async () => {
      if (window.pywebview?.api?.save_text_file) {
        try {
          const data = await apiJson("/api/graph/export");
          const res = await window.pywebview.api.save_text_file(
            "zhaohua_xishi_graph.json",
            JSON.stringify(data, null, 2),
            "Graphify 图谱文件 (*.json)"
          );
          if (res?.ok) showToast(`已导出至：${res.path}`);
          else if (!res?.cancelled) showToast(res?.error || "导出失败", "error");
        } catch (err) {
          showToast(err.message, "error");
        }
        return;
      }
      window.location.href = "/api/graph/export";
    });

    // 设置页自动保存（移除手动保存按钮与旧知库迁移）
    const settingsForm = $("settingsForm");
    settingsForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      scheduleAutoSaveSettings(true);
    });
    settingsForm.querySelectorAll("input, textarea").forEach((el) => {
      el.addEventListener("input", () => scheduleAutoSaveSettings(false));
      el.addEventListener("change", () => scheduleAutoSaveSettings(true));
    });
    settingsForm.querySelectorAll("select").forEach((el) => {
      el.addEventListener("change", () => scheduleAutoSaveSettings(true));
    });
    $("testConnectivityBtn").addEventListener("click", handleTestConnectivity);

    document.querySelectorAll("[data-close-dialog]").forEach((btn) => {
      btn.addEventListener("click", () => $(btn.dataset.closeDialog)?.close());
    });
  }

  async function bootstrap() {
    applyTheme(localStorage.getItem("zhaohua_theme") || "light");
    if (window.innerWidth <= 860) {
      $("appShell").classList.add("sidebar-collapsed");
    }
    bindEvents();
    renderChatMessages();
    try {
      await refreshHealthAndMeta();
    } catch (err) {
      showToast(`初始化失败：${err.message}`, "error");
    }
  }

  document.addEventListener("DOMContentLoaded", bootstrap);
})();
