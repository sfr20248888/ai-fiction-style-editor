/* 在线演示页：访客自带 DeepSeek Key，只存浏览器 sessionStorage，随请求头发送。 */
(function () {
  "use strict";

  const KEY_STORAGE = "novel_demo_deepseek_key";
  const CODE_STORAGE = "novel_demo_access_code";

  const state = {
    config: null,
    loading: false,
    maxChars: 500,
    maxParagraphs: 10,
    demoText: "",
    results: [],
    codeTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function readStorage(key) {
    try {
      return sessionStorage.getItem(key) || "";
    } catch (error) {
      return "";
    }
  }

  function writeStorage(key, value) {
    try {
      if (value) sessionStorage.setItem(key, value);
      else sessionStorage.removeItem(key);
    } catch (error) {
      /* 隐私模式下不可用时忽略，只影响刷新后的记忆 */
    }
  }

  function buildHeaders() {
    const headers = {};
    const code = $("accessCodeInput").value.trim();
    if (code) headers["X-Demo-Code"] = code;
    return headers;
  }

  function splitParagraphs(text) {
    return String(text || "")
      .split(/\n+/)
      .map((item) => item.trim())
      .filter(Boolean);
  }

  function setError(message) {
    const box = $("errorBox");
    if (!message) {
      box.hidden = true;
      box.textContent = "";
      return;
    }
    box.hidden = false;
    box.textContent = message;
  }

  function setRunStatus(text) {
    $("runStatus").textContent = text;
  }

  function updateKeyHint() {
    const hasKey = Boolean($("apiKeyInput").value.trim());
    $("keyHint").textContent = hasKey
      ? "已保存在当前标签页的 sessionStorage，关闭标签页后自动清除。"
      : "只存在当前标签页的 sessionStorage，关闭标签页后自动清除。";
  }

  function updateCounter() {
    const text = $("demoText").value;
    const length = text.length;
    const paragraphs = splitParagraphs(text).length;
    const counter = $("charCounter");
    counter.textContent = `${length} / ${state.maxChars} 字`;
    counter.classList.toggle("over", length > state.maxChars);
    $("textHint").textContent = `已输入 ${length} 字、${paragraphs} 段；演示版单次最多 ${state.maxChars} 字、${state.maxParagraphs} 段，不保存结果。`;
  }

  function updateRunState() {
    const key = $("apiKeyInput").value.trim();
    const text = $("demoText").value.trim();
    const length = text.length;
    const paragraphs = splitParagraphs(text).length;
    const style = $("styleSelect").value;
    const button = $("runBtn");

    if (state.loading) {
      button.disabled = true;
      button.textContent = "正在润色…";
      setRunStatus("正在润色，请稍候…");
      return;
    }

    button.textContent = "开始演示润色";
    let reason = "";
    if (!state.config) reason = "请先加载演示数据";
    else if (!key) reason = "请先填写 DeepSeek Key";
    else if (!text) reason = "请输入要润色的文字";
    else if (!style) reason = "请选择一个演示风格";
    else if (length > state.maxChars) reason = `已超过单次 ${state.maxChars} 字上限，请精简后再试`;
    else if (paragraphs > state.maxParagraphs) reason = `已超过单次 ${state.maxParagraphs} 段上限，请精简后再试`;

    if (reason) {
      button.disabled = true;
      setRunStatus(reason);
    } else {
      button.disabled = false;
      setRunStatus(`准备就绪：${paragraphs} 段 / ${length} 字`);
    }
  }

  function renderQuota(limits) {
    if (!limits) return;
    const daily = limits.daily_limit || 20;
    const remaining = limits.remaining == null ? daily : limits.remaining;
    $("quotaChip").textContent = `今日剩余 ${remaining} / ${daily} 次`;
    const footer = $("footerLimits");
    if (footer) {
      footer.textContent = `限额：每 IP 每日 ${daily} 次 · 单次最多 ${limits.max_chars || 500} 字 / ${limits.max_paragraphs || 10} 段 · 同时处理 ${limits.concurrency || 2} 段。演示地址只用于简历展示，不公开推广。`;
    }
  }

  function renderWork(work) {
    if (!work) return;
    $("demoWorkMeta").textContent = `《${work.name || "演示作品"}》· 演示库预置的只读章节，不可修改。`;
    $("demoChapterTitle").textContent = work.chapter_title || "演示章节";
    $("demoChapterContent").textContent = work.content || "";
  }

  function populateStyles(styles) {
    const select = $("styleSelect");
    const previous = select.value;
    select.innerHTML = "";
    if (!styles || !styles.length) {
      const option = document.createElement("option");
      option.value = "";
      option.textContent = "演示风格正在准备中，请稍后刷新";
      select.appendChild(option);
      select.disabled = true;
      return;
    }
    styles.forEach((item) => {
      const option = document.createElement("option");
      option.value = item.name;
      option.textContent = `${item.name}（${item.source || "公版"}）`;
      select.appendChild(option);
    });
    if (previous && styles.some((item) => item.name === previous)) {
      select.value = previous;
    } else {
      select.value = styles[0].name;
    }
    select.disabled = false;
    $("styleHint").textContent = `当前演示库共 ${styles.length} 个公版风格，每个风格内置 ${styles[0].excerpt_count || 12} 条文段用于检索。`;
  }

  async function loadConfig() {
    setError("");
    setRunStatus("正在加载演示数据…");
    try {
      const response = await fetch("/api/demo/config", { headers: buildHeaders() });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = data.detail || {};
        if (detail.code === "access_code_required") {
          $("accessCodeField").hidden = false;
          setRunStatus("请输入演示访问码后加载演示数据");
          state.config = null;
          updateRunState();
          return;
        }
        throw new Error(detail.message || "加载演示数据失败，请稍后重试");
      }
      state.config = data;
      state.maxChars = (data.limits && data.limits.max_chars) || 500;
      state.maxParagraphs = (data.limits && data.limits.max_paragraphs) || 10;
      state.demoText = data.demo_text || "";
      $("accessCodeField").hidden = !data.access_code_required;
      populateStyles(data.styles || []);
      if (!$("demoText").value.trim()) {
        $("demoText").value = state.demoText;
      }
      renderWork(data.demo_work);
      renderQuota(data.limits);
      updateCounter();
      updateRunState();
    } catch (error) {
      state.config = null;
      updateRunState();
      showError(error && error.message ? error.message : "加载演示数据失败，请稍后重试");
      setRunStatus("演示数据加载失败，请刷新页面重试");
    }
  }

  function showError(message) {
    setError(message);
  }

  function summaryItem(label, value) {
    return `<div class="summary-item"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`;
  }

  function renderParagraph(paragraph, index) {
    const metrics = paragraph.quality_metrics || {};
    const usage = paragraph.usage || {};
    const evidence = paragraph.evidence || [];
    const reasons = [];

    if (paragraph.auto_retried && paragraph.retry_reasons && paragraph.retry_reasons.length) {
      reasons.push(`首轮未通过：${paragraph.retry_reasons.join("；")}`);
      if (paragraph.quality_passed) reasons.push("已自动带原因重写并修正通过。");
    }
    if (!paragraph.quality_passed && paragraph.quality_reasons && paragraph.quality_reasons.length) {
      reasons.push(`最终仍未通过：${paragraph.quality_reasons.join("；")}`);
    }

    const qualityBadge = paragraph.quality_passed
      ? (paragraph.auto_retried
        ? '<span class="badge badge-amber">自动重试后通过</span>'
        : '<span class="badge badge-green">质量门禁通过</span>')
      : '<span class="badge badge-red">质量门禁未通过</span>';
    const retryBadge = paragraph.auto_retried
      ? '<span class="badge badge-amber">自动重试 1 次</span>'
      : '<span class="badge badge-gray">未触发重试</span>';

    const reasonsHtml = reasons.length
      ? `<ul class="reason-list">${reasons.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`
      : "";

    let evidenceHtml = "";
    if (evidence.length) {
      const items = evidence.map((item) => {
        const meta = [
          item.source_book ? `来源《${item.source_book}》` : "",
          item.scene ? `场景 ${item.scene}` : "",
          `相似度 ${Number(item.score || 0).toFixed(2)}`,
          item.style_fit ? `文风贴合 ${Number(item.style_fit).toFixed(2)}` : "",
        ].filter(Boolean).join(" · ");
        return `<li class="evidence-item"><div class="evidence-meta">${escapeHtml(meta)}</div><div class="evidence-text">${escapeHtml(item.text)}</div></li>`;
      }).join("");
      evidenceHtml = `<details class="evidence" open><summary>RAG 检索证据：本次参考了 ${evidence.length} 条风格片段（只学写法，不抄内容）</summary><ul class="evidence-list">${items}</ul></details>`;
    } else {
      evidenceHtml = '<details class="evidence"><summary>RAG 检索证据：本次没有检索到可用参考片段</summary><p class="hint">可能原文与演示风格库的相似度偏低，系统仍会按风格要求润色。</p></details>';
    }

    const originalText = paragraph.original || "";
    const polishedText = paragraph.polished || "";

    return `
      <article class="result-card">
        <div class="result-head">
          <h3>第 ${escapeHtml(paragraph.index || index + 1)} 段</h3>
          <span class="badge badge-blue">${escapeHtml(paragraph.style || "")}</span>
          ${qualityBadge}
          ${retryBadge}
          <span class="badge badge-gray">${escapeHtml(usage.total_tokens || 0)} Token</span>
        </div>
        <div class="compare-grid">
          <div class="pane">
            <div class="pane-label"><span>原文</span><span>${escapeHtml(originalText.length)} 字</span></div>
            <div class="pane-text">${escapeHtml(originalText)}</div>
          </div>
          <div class="pane polished">
            <div class="pane-label">
              <span>润色结果</span>
              <button type="button" class="btn ghost small copy-btn" data-index="${index}">复制</button>
            </div>
            <div class="pane-text">${escapeHtml(polishedText)}</div>
          </div>
        </div>
        <div class="metrics-row">
          <span>字数比 <strong>${Number(metrics.length_ratio || 0).toFixed(2)}×</strong></span>
          <span>语义相似度 <strong>${Number(metrics.content_similarity || 0).toFixed(3)}</strong></span>
          <span>字符相似度 <strong>${Number(metrics.char_similarity || 0).toFixed(3)}</strong></span>
          <span>输入 / 输出 Token <strong>${escapeHtml(usage.prompt_tokens || 0)} / ${escapeHtml(usage.completion_tokens || 0)}</strong></span>
        </div>
        ${reasonsHtml}
        ${evidenceHtml}
      </article>
    `;
  }

  function renderResults(data) {
    const paragraphs = data.paragraphs || [];
    const usage = data.usage || {};
    state.results = paragraphs;

    const summary = [
      summaryItem("目标风格", data.style || ""),
      summaryItem("段落数", `${data.paragraph_count || paragraphs.length} 段`),
      summaryItem("质量门禁", `${data.passed_count || 0} / ${data.paragraph_count || paragraphs.length} 通过`),
      summaryItem("自动重试", `${data.quality_retries || 0} 段`),
      summaryItem("Token 合计", `${usage.total_tokens || 0}（输入 ${usage.prompt_tokens || 0} / 输出 ${usage.completion_tokens || 0}）`),
      summaryItem("总耗时", `${((usage.latency_ms || 0) / 1000).toFixed(1)} 秒`),
    ].join("");

    $("summaryGrid").innerHTML = summary;
    $("resultList").innerHTML = paragraphs.map((item, index) => renderParagraph(item, index)).join("");
    $("resultsSection").hidden = false;
    $("resultsSection").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  async function runPolish() {
    if (state.loading) return;
    const key = $("apiKeyInput").value.trim();
    const text = $("demoText").value.trim();
    const style = $("styleSelect").value;
    const polishMode = $("polishModeSelect").value;

    if (!key) {
      showError("请先填写你自己的 DeepSeek API Key");
      updateRunState();
      return;
    }
    if (!text) {
      showError("请先输入要润色的文字");
      updateRunState();
      return;
    }

    state.loading = true;
    setError("");
    updateRunState();
    const startedAt = performance.now();
    let finalStatus = "润色未完成，请查看上方提示";

    try {
      const headers = Object.assign({}, buildHeaders(), {
        "Content-Type": "application/json",
        "X-DeepSeek-Key": key,
      });
      const response = await fetch("/api/demo/polish", {
        method: "POST",
        headers,
        body: JSON.stringify({ text, style, polish_mode: polishMode }),
      });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = data.detail;
        const message = typeof detail === "string"
          ? detail
          : (detail && detail.message) || "演示润色失败，请稍后重试";
        if (detail && detail.code === "access_code_required") {
          $("accessCodeField").hidden = false;
        }
        if (detail && detail.quota) renderQuota(detail.quota);
        throw new Error(message);
      }
      renderResults(data);
      if (data.quota) renderQuota(data.quota);
      const seconds = ((performance.now() - startedAt) / 1000).toFixed(1);
      finalStatus = `完成：${data.paragraph_count} 段，用时 ${seconds} 秒`;
    } catch (error) {
      showError(error && error.message ? error.message : "演示润色失败，请稍后重试");
    } finally {
      state.loading = false;
      updateRunState();
      setRunStatus(finalStatus);
    }
  }

  async function copyText(text, button) {
    try {
      await navigator.clipboard.writeText(text);
      const original = button.textContent;
      button.textContent = "已复制";
      setTimeout(() => { button.textContent = original; }, 1200);
    } catch (error) {
      showError("复制失败，请手动选中文字复制");
    }
  }

  function bindEvents() {
    $("apiKeyInput").addEventListener("input", () => {
      writeStorage(KEY_STORAGE, $("apiKeyInput").value.trim());
      updateKeyHint();
      updateRunState();
    });
    $("clearKeyBtn").addEventListener("click", () => {
      $("apiKeyInput").value = "";
      writeStorage(KEY_STORAGE, "");
      updateKeyHint();
      updateRunState();
    });
    $("accessCodeInput").addEventListener("input", () => {
      writeStorage(CODE_STORAGE, $("accessCodeInput").value.trim());
      clearTimeout(state.codeTimer);
      state.codeTimer = setTimeout(() => {
        if ($("accessCodeInput").value.trim()) loadConfig();
      }, 500);
    });
    $("demoText").addEventListener("input", () => {
      updateCounter();
      updateRunState();
    });
    $("resetTextBtn").addEventListener("click", () => {
      if (!state.demoText) return;
      $("demoText").value = state.demoText;
      updateCounter();
      updateRunState();
    });
    $("styleSelect").addEventListener("change", updateRunState);
    $("runBtn").addEventListener("click", runPolish);
    $("resultList").addEventListener("click", (event) => {
      const button = event.target.closest(".copy-btn");
      if (!button) return;
      const index = Number(button.getAttribute("data-index"));
      const item = state.results[index];
      if (item) copyText(item.polished || "", button);
    });
  }

  function init() {
    $("apiKeyInput").value = readStorage(KEY_STORAGE);
    $("accessCodeInput").value = readStorage(CODE_STORAGE);
    bindEvents();
    updateKeyHint();
    updateCounter();
    updateRunState();
    loadConfig();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
