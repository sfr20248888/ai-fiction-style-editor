const SETTINGS_KEY = "novel_polisher_settings";
const TUTORIAL_SEEN_KEY = "morun_tutorial_seen_v1";
const TUTORIAL_DISABLED_KEY = "morun_tutorial_disabled_v1";
const ENABLED_STYLES_KEY = "novel_polisher_enabled_styles";
const CHAPTER_DRAFT_PREFIX = "novel_chapter_draft_v1_";

const DEFAULT_SETTINGS = {
  polishMode: "normal",
  skipShortParagraphs: true,
  serial: false,
  qualityGate: "medium",
  temperature: 0.7,
  systemRole: "master_writer",
  styleReview: false,
  chapterContext: true,
  chapterConcurrency: 3,
  theme: "system",
};

const TAB_META = {
  works: { eyebrow: "作品润色", title: "作品润色", subtitle: "管理作品与章节，按自建风格库润色整章。" },
  styles: { eyebrow: "风格库", title: "风格库", subtitle: "左侧选择风格，右侧查看、修改或扩充文段。" },
  history: { eyebrow: "润色记录", title: "最近润色", subtitle: "找回最近一次整章润色结果，支持查看、复制和导出。" },
  settings: { eyebrow: "系统", title: "设置", subtitle: "使用习惯、用量与高级设置。" },
};

const state = {
  styles: [],
  styleStats: [],
  hiddenStyles: [],
  enabledStyles: [],
  chapterFallbackStyle: "",
  works: [],
  currentWorkId: null,
  chapters: [],
  currentChapterId: null,
  currentChapter: null,
  settings: { ...DEFAULT_SETTINGS },
  chapterHealth: null,
  analysisResults: [],
  analysisOptions: [],
  chapterResults: [],
  detailStyle: "",
  detailItems: [],
  detailTotal: 0,
  detailLoadingMore: false,
  detailStats: null,
  detailFilters: { q: "", source_file: "", batch_id: "", sort: "newest" },
  detailSelected: new Set(),
  candidates: [],
  screenMeta: null,
  screenMode: "reference",
  agentJobId: null,
  agentJob: null,
  agentPollTimer: null,
  fullImportJobId: null,
  fullImportPollTimer: null,
  lastFullImportFile: null,
  lastImportFailure: null,
  fusionEditorIdx: null,
  fusionEditorWeights: {},
  detailStyleCard: null,
  workTab: "polish",
  styleDetailTab: "card",
  health: null,
  chapterPlan: [],
  chapterUsage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
  chapterRunning: false,
  chapterStopRequested: false,
  activeChapterRuns: new Set(),
  usageSummary: null,
  chapterHistoryId: null,
  historyItems: [],
  historyDetail: null,
  analysisFilter: "",
  resultsFilter: { search: "", onlyFailed: false },
  singleLast: null,
  singleView: "diff",
  singleFusionSelected: [],
  singleFusionWeights: {},
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

async function api(path, options = {}) {
  const headers = options.body instanceof FormData
    ? options.headers
    : { "Content-Type": "application/json", ...(options.headers || {}) };
  const response = await fetch(path, { ...options, headers });
  if (!response.ok) {
    let message = `请求失败（${response.status}）`;
    let detail = null;
    const rawText = await response.text();
    try {
      const payload = JSON.parse(rawText);
      detail = payload.detail || null;
      if (detail) {
        message = typeof detail === "string" ? detail : (detail.message || JSON.stringify(detail));
      } else if (rawText) {
        message = rawText;
      }
    } catch (_) {
      if (rawText) message = rawText;
    }
    const error = new Error(message);
    error.status = response.status;
    error.detail = detail;
    error.code = detail && typeof detail === "object" ? (detail.code || "") : "";
    throw error;
  }
  return response.json();
}

function describeError(error) {
  const raw = String(error?.message || "操作失败");
  const status = Number(error?.status || 0);
  const statusMatch = raw.match(/\b(401|402|413|429|500|502|503|504)\b/);
  const effectiveStatus = status || (statusMatch ? Number(statusMatch[1]) : 0);
  const code = String(error?.code || "");
  const lower = raw.toLowerCase();
  const refreshAction = { label: "刷新页面", onClick: () => window.location.reload() };
  const configAction = { label: "查看配置方法", onClick: () => openConfigHelp() };
  const healthAction = { label: "查看配置诊断", onClick: () => { $("healthPanel").hidden = false; } };
  const usageAction = { label: "查看用量", onClick: () => switchTab("settings") };
  if (code === "timeout" || lower.includes("timeout") || lower.includes("timed out") || lower.includes("超时")) {
    return { message: "这段等了太久：可以点重试，或检查网络后再试。", action: null };
  }
  if (code === "style_card_conflict" || lower.includes("风格卡") || lower.includes("文风卡")) {
    return { message: "文风卡有待确认的修改冲突：请先处理冲突弹窗，再继续润色。", action: null };
  }
  if (error instanceof TypeError || lower.includes("failed to fetch") || lower.includes("networkerror")) {
    return { message: "后端服务没起来：请确认 Docker 正在运行，然后刷新页面。", action: refreshAction };
  }
  if (effectiveStatus === 503 || lower.includes("数据库") || lower.includes("database") || lower.includes("could not connect") || lower.includes("connection refused")) {
    return { message: "数据库没准备好：请稍等片刻或查看部署文档；也可以点右上角状态看具体哪一项异常。", action: healthAction };
  }
  if (effectiveStatus === 401 || effectiveStatus === 402 || lower.includes("未配置 deepseek_api_key") || lower.includes("deepseek key") || lower.includes("invalid api key") || lower.includes("insufficient balance") || lower.includes("余额不足")) {
    return { message: "DeepSeek Key 无效或余额不足：请到 .env 检查 DEEPSEEK_API_KEY，改好后重启服务。", action: configAction };
  }
  if (effectiveStatus === 429 || lower.includes("额度") || lower.includes("上限") || lower.includes("rate limit") || lower.includes("quota")) {
    return {
      message: "额度不够或请求太频繁：请到「设置 → 用量」查看是哪项额度，或在 .env 调整 AGENT_DAILY_TOKEN_CAP / AGENT_CHAPTER_TOKEN_CAP。",
      action: usageAction,
    };
  }
  if (effectiveStatus === 413 || lower.includes("文件过大") || lower.includes("too large")) {
    return { message: "文件太大了：单个 TXT 请控制在 5MB 以内，可以截取其中几章再上传。", action: null };
  }
  if (lower.includes("格式") || lower.includes("不支持") || lower.includes("utf-8") || lower.includes("decode")) {
    return { message: "文件格式不对：目前只支持 TXT 文本文件（UTF-8 或 GB18030 编码）。", action: null };
  }
  if (effectiveStatus >= 500 || lower.includes("traceback") || lower.includes("internal server error")) {
    return { message: "服务内部出错了：请稍后重试；如果一直失败，点右上角状态查看诊断或查看 Docker 日志。", action: healthAction };
  }
  return { message: raw, action: null };
}

function friendlyPolishError(error) {
  return describeError(error).message;
}

function showError(error) {
  const info = describeError(error);
  showToast(info.message, "error", info.action);
}

function showToast(message, type = "info", action = null) {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  const text = document.createElement("span");
  text.textContent = message;
  toast.appendChild(text);
  if (action && action.label) {
    toast.classList.add("has-action");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "toast-action";
    button.textContent = action.label;
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      toast.remove();
      if (typeof action.onClick === "function") action.onClick();
    });
    toast.appendChild(button);
  }
  toast.title = "点击关闭";
  toast.addEventListener("click", () => toast.remove());
  $("toastContainer").appendChild(toast);
  setTimeout(() => toast.remove(), action ? 8000 : 4500);
}

/* ---------------- 主题与弹窗可访问性 ---------------- */
const THEME_KEY = "novel_polisher_theme";

function applyTheme(mode) {
  const saved = mode || localStorage.getItem(THEME_KEY) || "system";
  const resolved = saved === "system"
    ? (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")
    : saved;
  document.documentElement.dataset.theme = resolved === "dark" ? "dark" : "light";
  const select = $("settingTheme");
  if (select) select.value = saved;
}

function setupModalAccessibility() {
  document.querySelectorAll(".modal-overlay").forEach((overlay) => {
    let wasHidden = overlay.hidden;
    const observer = new MutationObserver(() => {
      const isHidden = overlay.hidden;
      if (wasHidden && !isHidden) {
        const active = document.activeElement;
        overlay._returnFocus = active && !overlay.contains(active) ? active : null;
      }
      if (!wasHidden && isHidden) {
        const target = overlay._returnFocus;
        overlay._returnFocus = null;
        if (target && document.contains(target) && typeof target.focus === "function") {
          setTimeout(() => target.focus(), 0);
        }
        if (!document.querySelector(".modal-overlay:not([hidden])")) document.body.style.overflow = "";
      }
      wasHidden = isHidden;
    });
    observer.observe(overlay, { attributes: true, attributeFilter: ["hidden"] });
  });
}

function closeTopModalByEscape() {
  const visible = Array.from(document.querySelectorAll(".modal-overlay:not([hidden])")).pop();
  if (!visible) return false;
  if (visible.id === "appModalOverlay") { closeModal(null); return true; }
  if (visible.id === "saveChapterOverlay") { closeSaveChapterModal(null); return true; }
  if (visible.id === "configHelpOverlay") { $("configHelpCloseBtn")?.click(); return true; }
  if (visible.id === "tutorialOverlay") { closeTutorialOverlay(); return true; }
  if (visible.id === "inspireScrim") { closeInspirePanel(); return true; }
  if (visible.id === "conflictModalOverlay") { $("conflictCloseBtn")?.click(); return true; }
  if (visible.id === "fusionEditorOverlay") { closeFusionEditor(); return true; }
  if (visible.id === "historyDetailOverlay") { closeHistoryDetail(); return true; }
  const closeBtn = visible.querySelector('[id$="CloseBtn"], [id$="CancelBtn"], [data-modal-close]');
  if (closeBtn) closeBtn.click();
  else visible.hidden = true;
  return true;
}

function trapFocus(event) {
  if (event.key !== "Tab") return;
  const overlay = Array.from(document.querySelectorAll(".modal-overlay:not([hidden])")).pop();
  if (!overlay) return;
  const focusable = Array.from(overlay.querySelectorAll(
    'button:not([disabled]), [href], input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
  )).filter((el) => el.offsetParent !== null);
  if (!focusable.length) return;
  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  }
}

/* ---------------- 弹窗 ---------------- */
let modalResolve = null;
let saveChapterResolve = null;

function closeModal(value = null) {
  $("appModalOverlay").hidden = true;
  document.body.style.overflow = "";
  const resolve = modalResolve;
  modalResolve = null;
  if (resolve) resolve(value);
}

function openModal({
  title, message = "", mode = "confirm", label = "名称", defaultValue = "",
  confirmText = "确认", cancelText = "取消", danger = false, hideCancel = false, readonly = false,
}) {
  return new Promise((resolve) => {
    modalResolve = resolve;
    $("appModalTitle").textContent = title;
    const messageEl = $("appModalMessage");
    messageEl.textContent = message;
    messageEl.hidden = !message;
    const field = $("appModalField");
    const input = $("appModalInput");
    const textarea = $("appModalTextarea");
    $("appModalLabel").textContent = label;
    field.hidden = mode === "confirm";
    input.hidden = mode !== "prompt";
    textarea.hidden = mode !== "textarea";
    if (mode === "prompt") input.value = defaultValue;
    if (mode === "textarea") {
      textarea.value = defaultValue;
      textarea.readOnly = readonly;
    }
    const confirmBtn = $("appModalConfirmBtn");
    confirmBtn.textContent = confirmText;
    confirmBtn.className = `btn ${danger ? "danger" : "primary"}`;
    const cancelBtn = $("appModalCancelBtn");
    cancelBtn.textContent = cancelText;
    cancelBtn.hidden = hideCancel;
    $("appModalOverlay").hidden = false;
    document.body.style.overflow = "hidden";
    setTimeout(() => {
      if (mode === "prompt") input.focus();
      else if (mode === "textarea" && !readonly) textarea.focus();
      else confirmBtn.focus();
    }, 20);
  });
}

function confirmAction(title, message, { danger = false, confirmText = "确认" } = {}) {
  return openModal({ title, message, mode: "confirm", danger, confirmText });
}

function promptAction(title, label, defaultValue = "", { multiline = false, confirmText = "保存" } = {}) {
  return openModal({ title, mode: multiline ? "textarea" : "prompt", label, defaultValue, confirmText });
}

function readModalValue() {
  if (!$("appModalInput").hidden) return $("appModalInput").value;
  if (!$("appModalTextarea").hidden) return $("appModalTextarea").value;
  return true;
}

/* ---------------- 通用 ---------------- */
function setLoading(button, loading, text = "处理中...") {
  if (!button) return;
  if (loading) {
    button.dataset.originalText = button.textContent;
    button.dataset.loading = "1";
    button.textContent = text;
    button.disabled = true;
  } else {
    button.textContent = button.dataset.originalText || button.textContent;
    delete button.dataset.loading;
    button.disabled = false;
  }
}

function formatTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}

function downloadText(filename, text) {
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

async function readTextFile(file) {
  const buffer = await file.arrayBuffer();
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(buffer);
  } catch (_) {
    try {
      return new TextDecoder("gb18030").decode(buffer);
    } catch (__) {
      return new TextDecoder("utf-8").decode(buffer);
    }
  }
}

function switchTab(name) {
  if (!TAB_META[name]) return;
  document.querySelectorAll(".tab").forEach((btn) => {
    const active = btn.dataset.tab === name;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${name}`);
    panel.hidden = panel.id !== `panel-${name}`;
  });
  $("pageEyebrow").textContent = TAB_META[name].eyebrow;
  $("pageTitle").textContent = TAB_META[name].title;
  $("pageSubtitle").textContent = TAB_META[name].subtitle;
  $("sidebar").classList.remove("open");
  if (name === "styles") loadStylesPage();
  if (name === "works") loadWorks();
  if (name === "history") loadHistory();
  if (name === "settings") {
    renderSettingsForm();
    loadUsageSummary();
  }
}

function renderUsageSummary(data) {
  const box = $("usageSummary");
  if (!box) return;
  if (!data || data.status !== "ok") {
    box.innerHTML = `<p class="muted small">暂时读不到用量：${escapeHtml(data?.message || "请稍后重试")}</p>`;
    return;
  }
  const today = data.today || {};
  const dailyCap = Number(data.daily_cap || 0);
  const chapterCap = Number(data.chapter_cap || 0);
  const perParagraph = Number(data.estimated_tokens_per_paragraph || 5000);
  const remaining = data.remaining;
  box.innerHTML = `
    <div class="usage-row"><span>今日已用</span><strong>${Number(today.total_tokens || 0).toLocaleString()} Token</strong></div>
    <div class="usage-sub muted small">输入 ${Number(today.prompt_tokens || 0).toLocaleString()} · 输出 ${Number(today.completion_tokens || 0).toLocaleString()} · ${Number(today.total_requests || 0)} 次调用</div>
    <div class="usage-row"><span>每日上限</span><strong>${dailyCap > 0 ? `${dailyCap.toLocaleString()} Token` : "不限"}</strong></div>
    <div class="usage-row"><span>今日剩余</span><strong>${remaining === null || remaining === undefined ? "不限" : `${Number(remaining).toLocaleString()} Token`}</strong></div>
    <div class="usage-row"><span>单章上限</span><strong>${chapterCap > 0 ? `${chapterCap.toLocaleString()} Token（约 ${Math.floor(chapterCap / perParagraph)} 段）` : "不限"}</strong></div>
  `;
}

async function loadDiagnostics() {
  const button = $("diagnosticsBtn");
  const output = $("diagnosticsOutput");
  setLoading(button, true, "检查中...");
  try {
    const data = await api("/api/diagnostics");
    const lines = [];
    lines.push(`总体状态：${data.status === "ok" ? "正常" : "有异常（见下）"}（请求编号：${data.request_id || "-"}）`);
    const db = data.database || {};
    lines.push(`${db.ok ? "[正常]" : "[异常]"} 数据库：${db.message || ""}（schema 版本 ${db.schema_version || "未知"}）`);
    const model = data.model || {};
    lines.push(`${model.ok ? "[正常]" : "[异常]"} 向量模型：${model.message || ""}`);
    const worker = data.worker || {};
    lines.push(`${worker.ok ? "[正常]" : "[异常]"} Worker：${worker.message || ""}`);
    const disk = data.disk || {};
    lines.push(`${disk.ok ? "[正常]" : "[异常]"} 磁盘：${disk.message || ""}（data ${disk.data_dir_mb ?? 0} MB，core_assets ${disk.core_assets_mb ?? 0} MB）`);
    if (data.jobs && data.jobs.by_status && Object.keys(data.jobs.by_status).length) {
      lines.push(`后台任务：${Object.entries(data.jobs.by_status).map(([key, value]) => `${key} ${value}`).join("，")}`);
    }
    const usage = data.usage_today || {};
    if (usage.ok) lines.push(`今日调用：${usage.requests || 0} 次，Token ${usage.total_tokens || 0}`);
    const errors = data.recent_errors || [];
    if (errors.length) {
      lines.push("最近错误：");
      errors.forEach((item) => lines.push(`  - ${item.time || ""} [${item.task_type || ""}] ${item.error || ""}`));
    } else {
      lines.push("最近错误：无");
    }
    output.textContent = lines.join("\n");
    output.hidden = false;
  } catch (error) {
    output.textContent = `诊断失败：${describeError(error).message}`;
    output.hidden = false;
  } finally {
    setLoading(button, false);
  }
}

async function loadUsageSummary() {
  try {
    const data = await api("/api/usage/summary");
    state.usageSummary = data;
    renderUsageSummary(data);
  } catch (error) {
    renderUsageSummary({ status: "error", message: error.message });
  }
}

const HEALTH_LABELS = {
  server: "服务",
  database: "数据库",
  model: "向量模型",
  llm: "DeepSeek Key",
  worker: "Worker",
};

function renderHealth(errorMessage = "") {
  const badge = $("statusBadge");
  const items = $("healthItems");
  if (!items) return;
  const data = state.health;
  if (!data || data.status === "down") {
    badge.textContent = "服务未连接";
    badge.classList.add("error");
    badge.classList.remove("warn");
    items.innerHTML = `
      <div class="health-item fail">
        <span class="health-dot"></span>
        <div><strong>服务</strong><span>${escapeHtml(errorMessage || "无法连接后端服务")}</span></div>
      </div>`;
    return;
  }
  const count = data.style_count ?? state.styles.length;
  const components = data.components || {};
  const allOk = Object.values(components).every((item) => item && item.ok);
  if (data.status === "ok" && allOk) {
    badge.textContent = `服务正常 · ${count} 个风格`;
    badge.classList.remove("error", "warn");
  } else if (data.status === "ok") {
    badge.textContent = `服务正常 · ${count} 个风格（有提示）`;
    badge.classList.remove("error");
    badge.classList.add("warn");
  } else {
    badge.textContent = "部分功能异常";
    badge.classList.remove("warn");
    badge.classList.add("error");
  }
  const order = ["server", "database", "model", "llm", "worker"];
  items.innerHTML = order.map((key) => {
    const item = components[key];
    if (!item) return "";
    const stateClass = item.ok ? "ok" : (key === "llm" || key === "worker" ? "warn" : "fail");
    return `
      <div class="health-item ${stateClass}">
        <span class="health-dot"></span>
        <div><strong>${HEALTH_LABELS[key] || key}</strong><span>${escapeHtml(item.message || (item.ok ? "正常" : "异常"))}</span></div>
      </div>`;
  }).join("");
}

function polishBlocked() {
  return Boolean(state.health && state.health.api_key_configured === false);
}

function polishBlockedMessage() {
  if (state.health && state.health.status === "down") {
    return "服务未连接，请先确认后端已启动，再点右上角状态刷新";
  }
  return "还没配置 DeepSeek Key，暂时不能润色。请点页面顶部提示查看配置方法";
}

function applyConfigGate() {
  const blocked = polishBlocked();
  const banner = $("configBanner");
  if (banner) {
    banner.hidden = !blocked;
    if (blocked) {
      $("configBannerText").textContent = state.health && state.health.status === "down"
        ? "服务未连接：请确认 Docker 服务已启动，然后点右上角状态刷新。"
        : "还没配置 DeepSeek Key，暂时不能润色。";
    }
  }
  const confirmBtn = $("confirmBtn");
  if (confirmBtn && !confirmBtn.dataset.loading) confirmBtn.disabled = blocked;
  const singleBtn = $("singleBtn");
  if (singleBtn && !singleBtn.dataset.loading) singleBtn.disabled = blocked;
}

async function loadHealth() {
  try {
    const data = await api("/api/health");
    state.health = data;
    renderHealth();
  } catch (error) {
    state.health = { status: "down", api_key_configured: false, style_count: state.styles.length, components: {} };
    renderHealth(error.message);
  }
  applyConfigGate();
}

/* ---------------- 设置与教程 ---------------- */
function loadSettings() {
  try {
    state.settings = { ...DEFAULT_SETTINGS, ...JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}") };
  } catch (_) {
    state.settings = { ...DEFAULT_SETTINGS };
  }
  const concurrency = Number(state.settings.chapterConcurrency || 3);
  state.settings.chapterConcurrency = Math.max(1, Math.min(8, Number.isFinite(concurrency) ? concurrency : 3));
  if (!state.settings.theme) state.settings.theme = localStorage.getItem(THEME_KEY) || "system";
  applyTheme(state.settings.theme);
}

function renderSettingsForm() {
  $("settingPolishMode").value = state.settings.polishMode || "normal";
  $("settingSkipShort").checked = Boolean(state.settings.skipShortParagraphs);
  $("settingSerial").checked = Boolean(state.settings.serial);
  $("settingQuality").value = state.settings.qualityGate || "medium";
  $("settingTemp").value = state.settings.temperature ?? 0.7;
  $("settingTempValue").textContent = String(state.settings.temperature ?? 0.7);
  $("settingRole").value = state.settings.systemRole || "master_writer";
  $("settingStyleReview").checked = Boolean(state.settings.styleReview);
  $("settingChapterContext").checked = state.settings.chapterContext !== false;
  $("settingConcurrency").value = String(state.settings.chapterConcurrency || 3);
  $("settingTheme").value = state.settings.theme || "system";
  $("settingTutorialDisabled").checked = localStorage.getItem(TUTORIAL_DISABLED_KEY) === "1";
  $("singleMode").value = state.settings.polishMode || "normal";
  applyTheme(state.settings.theme || "system");
}

function collectSettingsFromForm() {
  return {
    polishMode: $("settingPolishMode").value,
    skipShortParagraphs: $("settingSkipShort").checked,
    serial: $("settingSerial").checked,
    qualityGate: $("settingQuality").value,
    temperature: Number($("settingTemp").value || 0.7),
    systemRole: $("settingRole").value,
    styleReview: $("settingStyleReview").checked,
    chapterContext: $("settingChapterContext").checked,
    chapterConcurrency: Math.max(1, Math.min(8, Number($("settingConcurrency").value || 3))),
    theme: $("settingTheme").value || "system",
  };
}

function saveSettings() {
  state.settings = collectSettingsFromForm();
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
  localStorage.setItem(THEME_KEY, state.settings.theme);
  applyTheme(state.settings.theme);
  $("settingsSavedHint").textContent = "已保存";
  showToast("设置已保存", "success");
  setTimeout(() => { $("settingsSavedHint").textContent = ""; }, 2000);
}

async function resetSettings() {
  const ok = await confirmAction("恢复默认设置", "会把所有设置恢复成默认值（外观、润色方式、同时润色几段等），但不会删除作品和风格库。", { confirmText: "恢复默认" });
  if (!ok) return;
  state.settings = { ...DEFAULT_SETTINGS };
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
  localStorage.setItem(THEME_KEY, state.settings.theme);
  renderSettingsForm();
  applyTheme(state.settings.theme);
  showToast("已恢复默认设置", "success");
}

function openConfigHelp() {
  $("configHelpOverlay").hidden = false;
  document.body.style.overflow = "hidden";
}

function openTutorialOverlay() {
  $("tutorialDisableCheck").checked = localStorage.getItem(TUTORIAL_DISABLED_KEY) === "1";
  $("tutorialOverlay").hidden = false;
  document.body.style.overflow = "hidden";
}

function closeTutorialOverlay() {
  localStorage.setItem(TUTORIAL_SEEN_KEY, "1");
  const disabled = $("tutorialDisableCheck").checked;
  if (disabled) localStorage.setItem(TUTORIAL_DISABLED_KEY, "1");
  else localStorage.removeItem(TUTORIAL_DISABLED_KEY);
  $("settingTutorialDisabled").checked = disabled;
  $("tutorialOverlay").hidden = true;
  document.body.style.overflow = "";
}

function maybeShowFirstTutorial() {
  const seen = localStorage.getItem(TUTORIAL_SEEN_KEY) === "1";
  const disabled = localStorage.getItem(TUTORIAL_DISABLED_KEY) === "1";
  if (!seen && !disabled) openTutorialOverlay();
}

/* ---------------- 风格加载 ---------------- */
async function loadStyles() {
  try {
    const overview = await api("/api/library/overview");
    state.styleStats = overview.styles || [];
    state.hiddenStyles = state.styleStats.filter((item) => item.hidden).map((item) => item.name);
    state.styles = state.styleStats.filter((item) => !item.hidden).map((item) => item.name);
    let savedEnabled = [];
    try {
      savedEnabled = JSON.parse(localStorage.getItem(ENABLED_STYLES_KEY) || "[]");
    } catch (_) {
      savedEnabled = [];
    }
    const hadSaved = Array.isArray(savedEnabled) && savedEnabled.length > 0;
    const kept = savedEnabled.filter((style) => state.styles.includes(style));
    state.enabledStyles = hadSaved && kept.length ? kept : [...state.styles];
    if (!state.chapterFallbackStyle || !state.styles.includes(state.chapterFallbackStyle)) {
      state.chapterFallbackStyle = state.enabledStyles[0] || state.styles[0] || "";
    }
    renderChapterStyleControls();
    renderOnboarding();
  } catch (error) {
    state.styles = [];
    state.styleStats = [];
    renderChapterStyleControls();
    renderOnboarding();
    showError(error);
  }
}

function renderOnboarding() {
  const card = $("onboardingCard");
  if (!card) return;
  const hasStyles = state.styles.length > 0;
  const hasWorks = state.works.length > 0;
  card.hidden = hasStyles && hasWorks;
  if (card.hidden) return;
  $("onboardingStepStyle").classList.toggle("done", hasStyles);
  $("onboardingStepWork").classList.toggle("done", hasWorks);
  $("onboardingStepStyle").classList.toggle("active", !hasStyles);
  $("onboardingStepWork").classList.toggle("active", hasStyles && !hasWorks);
  const styleBtn = $("onboardingStyleBtn");
  styleBtn.textContent = hasStyles ? "再建一个风格" : "去建风格";
  styleBtn.className = `btn ${hasStyles ? "ghost" : "primary"} small-btn`;
  const workBtn = $("onboardingWorkBtn");
  workBtn.disabled = !hasStyles;
  workBtn.textContent = hasWorks ? "再建一部作品" : "新建作品";
  workBtn.className = `btn ${hasStyles ? "primary" : "ghost"} small-btn`;
}

function renderSingleWorkOptions() {
  const select = $("singleWorkSelect");
  if (!select) return;
  const current = select.value;
  select.innerHTML = `<option value="">不参考作品前文</option>` + (state.works || []).map((work) => (
    `<option value="${escapeHtml(work.id)}">${escapeHtml(work.name || work.id)}</option>`
  )).join("");
  if (current && (state.works || []).some((work) => work.id === current)) select.value = current;
}

function renderSingleFusionPicker() {
  const picker = $("singleFusionPicker");
  if (!picker) return;
  const styles = state.styles || [];
  state.singleFusionSelected = (state.singleFusionSelected || []).filter((style) => styles.includes(style));
  if (!styles.length) {
    picker.innerHTML = `<div class="empty-state small">还没有风格库，请先创建风格。</div>`;
    renderSingleFusionSliders();
    return;
  }
  picker.innerHTML = styles.map((style) => `
    <label class="style-option ${state.singleFusionSelected.includes(style) ? "selected" : ""}">
      <input type="checkbox" data-role="single-fusion-style" value="${escapeHtml(style)}" ${state.singleFusionSelected.includes(style) ? "checked" : ""} />
      <span>${escapeHtml(style)}</span>
    </label>
  `).join("");
  renderSingleFusionSliders();
}

function renderSingleFusionSliders() {
  const panel = $("singleFusionWeights");
  const container = $("singleFusionSliders");
  if (!panel || !container) return;
  const selected = state.singleFusionSelected || [];
  if (selected.length < 2) {
    panel.hidden = true;
    container.innerHTML = "";
    $("singleFusionTotal").textContent = "0%";
    return;
  }
  state.singleFusionWeights = normalizeWeights(selected, state.singleFusionWeights || {});
  panel.hidden = false;
  container.innerHTML = selected.map((style) => `
    <div class="weight-row">
      <span title="${escapeHtml(style)}">${escapeHtml(style)}</span>
      <input type="range" min="0" max="100" step="1" value="${state.singleFusionWeights[style]}" data-role="single-fusion-weight" data-style="${escapeHtml(style)}" aria-label="${escapeHtml(style)}权重" />
      <span class="weight-value" data-single-fusion-value="${escapeHtml(style)}">${state.singleFusionWeights[style]}%</span>
    </div>
  `).join("");
  $("singleFusionTotal").textContent = "100%";
}

function getSingleFusionWeights() {
  const selected = state.singleFusionSelected || [];
  if (selected.length < 2) return null;
  const total = selected.reduce((sum, style) => sum + Number(state.singleFusionWeights?.[style] || 0), 0);
  if (total <= 0) return null;
  const weights = {};
  selected.forEach((style) => { weights[style] = Number(state.singleFusionWeights[style] || 0) / total; });
  return weights;
}

function renderSingleResult() {
  const last = state.singleLast;
  const area = $("singleResultArea");
  if (!area || !last) return;
  area.hidden = false;
  const original = last.original || "";
  const polished = last.polished || "";
  $("singleResultTextarea").value = polished;
  $("singleWordCount").textContent = wordCountChangeLabel(original, polished);
  document.querySelectorAll("[data-single-view]").forEach((button) => {
    const active = button.dataset.singleView === state.singleView;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", active ? "true" : "false");
  });
  const diffBox = $("singleDiffView");
  const editWrap = document.querySelector(".single-result-edit");
  if (state.singleView === "diff") {
    diffBox.hidden = false;
    diffBox.innerHTML = buildDiffPanesHtml(original, polished);
    if (editWrap) editWrap.hidden = false;
  } else {
    diffBox.hidden = true;
    diffBox.innerHTML = "";
    if (editWrap) editWrap.hidden = false;
  }
}

function setSingleView(view) {
  state.singleView = view === "result" ? "result" : "diff";
  renderSingleResult();
}

function renderChapterStyleControls() {
  const picker = $("chapterStylePicker");
  const fallbackSelect = $("chapterStyle");
  const singleSelect = $("singleStyleSelect");
  if (!picker) return;
  renderSingleWorkOptions();
  if (!state.styles.length) {
    picker.innerHTML = `<div class="empty-state small">还没有风格库，请先到「风格库」上传范文创建风格。</div>`;
    fallbackSelect.innerHTML = `<option value="">暂无风格</option>`;
    singleSelect.innerHTML = "";
    renderSingleFusionPicker();
    return;
  }
  picker.innerHTML = state.styles.map((style) => `
    <label class="style-option ${state.enabledStyles.includes(style) ? "selected" : ""}">
      <input type="checkbox" data-role="enabled-style" value="${escapeHtml(style)}" ${state.enabledStyles.includes(style) ? "checked" : ""} />
      <span>${escapeHtml(style)}</span>
    </label>
  `).join("");
  fallbackSelect.innerHTML = state.styles.map((style) => `<option value="${escapeHtml(style)}" ${style === state.chapterFallbackStyle ? "selected" : ""}>${escapeHtml(style)}</option>`).join("");
  singleSelect.innerHTML = state.styles.map((style) => `<option value="${escapeHtml(style)}">${escapeHtml(style)}</option>`).join("");
  if (state.chapterFallbackStyle) singleSelect.value = state.chapterFallbackStyle;
  renderSingleFusionPicker();
}

/* ---------------- 作品 ---------------- */
async function loadWorks() {
  try {
    const data = await api("/api/memory/list");
    state.works = data.memories || [];
    if (state.currentWorkId && !state.works.some((work) => work.id === state.currentWorkId)) {
      state.currentWorkId = null;
    }
    if (!state.currentWorkId && state.works.length) {
      const lastWorkId = localStorage.getItem("novel_polisher_last_work");
      state.currentWorkId = state.works.some((work) => work.id === lastWorkId)
        ? lastWorkId
        : state.works[0].id;
      await openWork(state.currentWorkId);
      return;
    }
    renderWorks();
    syncWorksView();
    renderSingleWorkOptions();
    if (state.currentWorkId) renderWorkHeader();
  } catch (error) {
    showError(error);
  }
}

let worksDrawerTimer = null;

function setWorksDrawer(open) {
  const drawer = $("worksDrawer");
  const handle = $("worksDrawerHandle");
  if (!drawer || !handle) return;
  const expanded = Boolean(open);
  drawer.classList.toggle("open", expanded);
  handle.setAttribute("aria-expanded", expanded ? "true" : "false");
}

function scheduleWorksDrawer(open, delay = 140) {
  if (worksDrawerTimer) clearTimeout(worksDrawerTimer);
  worksDrawerTimer = setTimeout(() => setWorksDrawer(open), delay);
}

function renderWorks() {
  const list = $("worksList");
  const totalChapters = state.works.reduce((sum, work) => sum + Number(work.chapter_count || 0), 0);
  $("worksTotalBadge").textContent = state.works.length
    ? `${state.works.length} 部作品 · ${totalChapters} 章`
    : "还没有作品";
  if ($("worksDrawerCount")) $("worksDrawerCount").textContent = state.works.length ? String(state.works.length) : "";
  renderOnboarding();
  if (!state.works.length) {
    list.innerHTML = `<div class="empty-state small">还没有作品，点击上方「新建作品」开始。</div>`;
    return;
  }
  list.innerHTML = state.works.map((work) => {
    const active = work.id === state.currentWorkId;
    const latest = work.latest_chapter_title ? `最新：${work.latest_chapter_title}` : "还没有保存过章节";
    return `
      <button type="button" class="work-list-item ${active ? "active" : ""}" data-work-id="${escapeHtml(work.id)}">
        <span class="work-list-top">
          <strong>${escapeHtml(work.name)}</strong>
          <span class="work-chip">${Number(work.chapter_count || 0)} 章</span>
        </span>
        <span class="work-list-meta">${Number(work.count || 0)} 条记忆片段 · ${escapeHtml(latest)}</span>
      </button>
    `;
  }).join("");
}

function syncWorksView() {
  const hasWorks = state.works.length > 0;
  const creating = !$("createWorkCard").hidden;
  const onboardingVisible = $("onboardingCard") && !$("onboardingCard").hidden;
  $("worksEmptyCard").hidden = hasWorks || creating || onboardingVisible;
  $("workWorkspace").hidden = !hasWorks || !state.currentWorkId;
}

async function createWork() {
  const name = $("newWorkName").value.trim();
  if (!name) return showToast("请填写作品名称", "warn");
  const fileInput = $("newWorkFile");
  const button = $("createWorkSubmitBtn");
  setLoading(button, true, "创建中...");
  try {
    const created = await api("/api/memory/create", { method: "POST", body: JSON.stringify({ name }) });
    const memId = created.memory.id;
    let importMessage = "";
    if (fileInput.files && fileInput.files[0]) {
      const mode = document.querySelector('input[name="newWorkImportMode"]:checked')?.value || "memory";
      if (mode === "chapters") {
        const text = await readTextFile(fileInput.files[0]);
        if (!text.trim()) throw new Error("上传的正文为空");
        const result = await api("/api/memory/chapters/import", {
          method: "POST",
          body: JSON.stringify({ mem_id: memId, text }),
        });
        importMessage = result.message || `已按章节保存 ${result.count || 0} 章`;
      } else {
        const form = new FormData();
        form.append("mem_id", memId);
        form.append("file", fileInput.files[0]);
        const result = await api("/api/memory/upload", { method: "POST", body: form });
        importMessage = `${result.message || "已写入前文记忆"}（不会出现在已保存章节）`;
      }
    }
    $("newWorkName").value = "";
    fileInput.value = "";
    $("newWorkFileName").textContent = "选择已写正文 TXT 文件，系统会自动记住前文";
    const defaultMode = document.querySelector('input[name="newWorkImportMode"][value="memory"]');
    if (defaultMode) defaultMode.checked = true;
    $("createWorkCard").hidden = true;
    state.currentWorkId = memId;
    await loadWorks();
    await openWork(memId);
    showToast(importMessage ? `作品创建成功；${importMessage}` : "作品创建成功", "success");
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

/* ---------------- 草稿自动保存（浏览器本地） ---------------- */
function chapterDraftKey(workId) {
  return `${CHAPTER_DRAFT_PREFIX}${workId}`;
}

function normalizeUsage(usage) {
  const promptTokens = Number(usage?.prompt_tokens || 0);
  const completionTokens = Number(usage?.completion_tokens || 0);
  const totalTokens = Number(usage?.total_tokens || (promptTokens + completionTokens));
  return {
    prompt_tokens: Number.isFinite(promptTokens) ? promptTokens : 0,
    completion_tokens: Number.isFinite(completionTokens) ? completionTokens : 0,
    total_tokens: Number.isFinite(totalTokens) ? totalTokens : 0,
  };
}

function saveChapterDraftNow(workId = state.currentWorkId) {
  if (!workId || workId !== state.currentWorkId) return;
  const snapshot = {
    workId,
    savedAt: Date.now(),
    chapterText: $("chapterText").value || "",
    chapterPolishMode: $("chapterPolishMode").value || "normal",
    chapterHealth: state.chapterHealth,
    analysisResults: state.analysisResults,
    analysisOptions: state.analysisOptions,
    chapterPlan: state.chapterPlan,
    chapterResults: state.chapterResults,
    chapterUsage: state.chapterUsage,
    chapterHistoryId: state.chapterHistoryId,
  };
  const hasContent = Boolean(snapshot.chapterText.trim())
    || snapshot.analysisResults.length > 0
    || snapshot.chapterResults.length > 0;
  if (!hasContent) {
    clearChapterDraft(workId);
    return;
  }
  try {
    localStorage.setItem(chapterDraftKey(workId), JSON.stringify(snapshot));
  } catch (_) {
    // 浏览器空间不足时，只保留当前作品最近一份草稿
    Object.keys(localStorage)
      .filter((key) => key.startsWith(CHAPTER_DRAFT_PREFIX) && key !== chapterDraftKey(workId))
      .forEach((key) => localStorage.removeItem(key));
    try {
      localStorage.setItem(chapterDraftKey(workId), JSON.stringify(snapshot));
    } catch (__) {
      // 仍然存不下就不阻塞页面
    }
  }
}

let chapterDraftTimer = null;

function scheduleSaveDraft() {
  if (chapterDraftTimer) clearTimeout(chapterDraftTimer);
  chapterDraftTimer = setTimeout(() => {
    chapterDraftTimer = null;
    saveChapterDraftNow();
  }, 500);
}

function clearChapterDraft(workId) {
  if (!workId) return;
  if (chapterDraftTimer) {
    clearTimeout(chapterDraftTimer);
    chapterDraftTimer = null;
  }
  try {
    localStorage.removeItem(chapterDraftKey(workId));
  } catch (_) {
    // 忽略本地存储异常
  }
}

function readChapterDraft(workId) {
  try {
    const raw = localStorage.getItem(chapterDraftKey(workId));
    if (!raw) return null;
    const data = JSON.parse(raw);
    return data && typeof data === "object" ? data : null;
  } catch (_) {
    return null;
  }
}

async function maybeRestoreChapterDraft(workId) {
  const draft = readChapterDraft(workId);
  if (!draft) return;
  const hasContent = Boolean(String(draft.chapterText || "").trim())
    || (Array.isArray(draft.analysisResults) && draft.analysisResults.length > 0)
    || (Array.isArray(draft.chapterResults) && draft.chapterResults.length > 0);
  if (!hasContent) {
    clearChapterDraft(workId);
    return;
  }
  const when = draft.savedAt ? formatTime(new Date(draft.savedAt).toISOString()) : "";
  const analysisCount = Array.isArray(draft.analysisResults) ? draft.analysisResults.length : 0;
  const resultCount = Array.isArray(draft.chapterResults) ? draft.chapterResults.length : 0;
  const ok = await confirmAction(
    "发现上次未保存的润色草稿",
    `上次${when ? `在 ${when} ` : ""}有一份还没保存的草稿：原文 ${String(draft.chapterText || "").length} 字，分析 ${analysisCount} 段，润色 ${resultCount} 段。是否恢复？`,
    { confirmText: "恢复草稿" },
  );
  if (!ok) {
    clearChapterDraft(workId);
    return;
  }
  if (state.currentWorkId !== workId) return;
  applyChapterDraft(draft);
}

function applyChapterDraft(draft) {
  $("chapterText").value = draft.chapterText || "";
  if (draft.chapterPolishMode) $("chapterPolishMode").value = draft.chapterPolishMode;
  state.chapterHealth = draft.chapterHealth || null;
  state.analysisOptions = Array.isArray(draft.analysisOptions) ? draft.analysisOptions : [];
  state.analysisResults = Array.isArray(draft.analysisResults) ? draft.analysisResults : [];
  state.chapterPlan = Array.isArray(draft.chapterPlan) ? draft.chapterPlan : [];
  state.chapterHistoryId = draft.chapterHistoryId || null;
  state.chapterResults = Array.isArray(draft.chapterResults)
    ? draft.chapterResults.map((item) => normalizeChapterResult(item))
    : [];
  recalculateChapterUsage();
  if (state.chapterHealth) {
    renderRhythmReport(state.chapterHealth);
  } else {
    $("rhythmReport").hidden = true;
    $("rhythmReport").innerHTML = "";
  }
  if (state.analysisResults.length) {
    $("chapterWorkEmpty").hidden = true;
    renderAnalysisResults();
    $("confirmBar").hidden = state.chapterResults.length > 0;
    $("chapterMeta").textContent = `已恢复草稿：${state.analysisResults.length} 个段落`;
    $("chapterStatus").textContent = "已恢复上次未保存的草稿";
  }
  if (state.chapterResults.length) {
    $("chapterWorkEmpty").hidden = true;
    $("analysisList").hidden = true;
    $("confirmBar").hidden = true;
    renderChapterResults();
    const hasReady = state.chapterResults.some(isResultReady);
    $("saveChapterBar").hidden = !hasReady;
    $("downloadBtn").disabled = !hasReady;
    $("copyResultBtn").disabled = !hasReady;
  }
  applyConfigGate();
}

function resetChapterWork() {
  state.chapterHealth = null;
  state.analysisResults = [];
  state.analysisOptions = [];
  state.chapterPlan = [];
  state.chapterResults = [];
  state.chapterUsage = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };
  state.chapterRunning = false;
  state.chapterStopRequested = false;
  state.activeChapterRuns = new Set();
  state.chapterHistoryId = null;
  state.resultsFilter = { search: "", onlyFailed: false };
  $("resultsToolbar").hidden = true;
  $("resultsSearchInput").value = "";
  $("onlyFailedToggle").checked = false;
  $("rhythmReport").hidden = true;
  $("rhythmReport").innerHTML = "";
  $("analysisList").hidden = true;
  $("analysisList").innerHTML = "";
  $("confirmBar").hidden = true;
  $("chapterResults").hidden = true;
  $("chapterResults").innerHTML = "";
  $("chapterWorkEmpty").hidden = false;
  $("saveChapterBar").hidden = true;
  $("chapterRunBar").hidden = true;
  $("chapterUsageSummary").hidden = true;
  $("chapterUsageSummary").textContent = "";
  $("downloadBtn").disabled = true;
  $("copyResultBtn").disabled = true;
  $("chapterProgress").hidden = true;
  $("chapterProgressBar").style.width = "0%";
  $("chapterStatus").textContent = "";
  $("chapterMeta").textContent = "先完成段落分析，再逐段确认风格并开始润色。";
}

function setWorkTab(tab) {
  const allowed = ["polish", "chapters", "single", "memory"];
  const target = allowed.includes(tab) ? tab : "polish";
  state.workTab = target;
  document.querySelectorAll(".work-tab[data-work-tab]").forEach((button) => {
    const active = button.dataset.workTab === target;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", active ? "true" : "false");
  });
  const panels = {
    polish: $("workTabPolish"),
    chapters: $("workTabChapters"),
    single: $("workTabSingle"),
    memory: $("workTabMemory"),
  };
  Object.entries(panels).forEach(([name, panel]) => {
    if (panel) panel.hidden = name !== target;
  });
  if (target === "memory") loadWorkMemory();
}

/* ---------------- 作品记忆 ---------------- */
let workMemoryProfile = null;

function memoryChips(items, labelKey = "name", metaKey = "mentions") {
  return (items || []).map((item) => {
    const name = typeof item === "string" ? item : String(item?.[labelKey] || "");
    if (!name) return "";
    const meta = typeof item === "object" && item && metaKey && item[metaKey]
      ? `<span class="muted small"> ×${Number(item[metaKey])}</span>`
      : "";
    return `<span class="memory-chip">${escapeHtml(name)}${meta}</span>`;
  }).join("");
}

function renderWorkMemory() {
  const body = $("workMemoryBody");
  if (!body) return;
  const profile = workMemoryProfile || {};
  const hasAny = (profile.characters || []).length || (profile.places || []).length
    || (profile.relationships || []).length || (profile.chapter_summaries || []).length
    || profile.notes || (profile.manual_characters || []).length
    || (profile.manual_places || []).length || (profile.manual_relationships || []).length;
  if (!hasAny) {
    body.innerHTML = `<div class="empty-state small">还没有可整理的作品记忆。先保存几章，或点右上角「修正记忆」手动补充人物、地点和设定。</div>`;
    return;
  }
  const sections = [];
  if ((profile.characters || []).length || (profile.manual_characters || []).length) {
    sections.push(`<div class="memory-section"><h4>人物</h4><div class="memory-chips">${
      memoryChips(profile.characters) + memoryChips(profile.manual_characters)
    }</div></div>`);
  }
  if ((profile.places || []).length || (profile.manual_places || []).length) {
    sections.push(`<div class="memory-section"><h4>地点</h4><div class="memory-chips">${
      memoryChips(profile.places) + memoryChips(profile.manual_places)
    }</div></div>`);
  }
  const relations = [
    ...(profile.relationships || []).map((item) => `${item.subject}—${item.relation}—${item.object}`),
    ...(profile.manual_relationships || []),
  ];
  if (relations.length) {
    sections.push(`<div class="memory-section"><h4>人物关系</h4><ul class="memory-list">${
      relations.slice(0, 40).map((line) => `<li>${escapeHtml(line)}</li>`).join("")
    }</ul></div>`);
  }
  if ((profile.chapter_summaries || []).length) {
    sections.push(`<div class="memory-section"><h4>章节摘要与时间线</h4><ol class="memory-list">${
      (profile.chapter_summaries || []).map((item) => `<li><strong>${escapeHtml(item.title || "")}</strong>：${escapeHtml(item.summary || "")}</li>`).join("")
    }</ol></div>`);
  }
  if (profile.notes) {
    sections.push(`<div class="memory-section"><h4>作者补充设定</h4><p class="memory-notes">${escapeHtml(profile.notes)}</p></div>`);
  }
  if ((profile.contradictions || []).length) {
    sections.push(`<div class="memory-section"><h4>可能的前后矛盾</h4><ul class="memory-list memory-warnings">${
      (profile.contradictions || []).map((item) => `<li>${escapeHtml(item.message || "")}</li>`).join("")
    }</ul></div>`);
  }
  body.innerHTML = sections.join("");
}

async function loadWorkMemory(force = false) {
  if (!state.currentWorkId) return;
  const body = $("workMemoryBody");
  if (body && force) body.innerHTML = `<div class="empty-state small">正在重新整理作品记忆...</div>`;
  try {
    const suffix = force ? "&refresh=1" : "";
    const data = await api(`/api/memory/profile?mem_id=${encodeURIComponent(state.currentWorkId)}${suffix}`);
    workMemoryProfile = data.profile || {};
    renderWorkMemory();
    if (force) showToast("作品记忆已重新整理", "success");
  } catch (error) {
    if (body) body.innerHTML = `<div class="empty-state small">作品记忆加载失败</div>`;
    showError(error);
  }
}

function openWorkMemoryEditor() {
  const profile = workMemoryProfile || {};
  $("workMemoryNotes").value = profile.notes || "";
  $("workMemoryCharacters").value = (profile.manual_characters || []).join("\n");
  $("workMemoryPlaces").value = (profile.manual_places || []).join("\n");
  $("workMemoryRelationships").value = (profile.manual_relationships || []).join("\n");
  $("workMemoryEditArea").hidden = false;
  $("workMemoryNotes").focus();
}

async function saveWorkMemoryEdits() {
  if (!state.currentWorkId) return;
  const button = $("workMemorySaveBtn");
  const toLines = (value) => String(value || "").split("\n").map((line) => line.trim()).filter(Boolean);
  setLoading(button, true, "保存中...");
  try {
    const data = await api("/api/memory/profile", {
      method: "PUT",
      body: JSON.stringify({
        mem_id: state.currentWorkId,
        notes: $("workMemoryNotes").value,
        manual_characters: toLines($("workMemoryCharacters").value),
        manual_places: toLines($("workMemoryPlaces").value),
        manual_relationships: toLines($("workMemoryRelationships").value),
      }),
    });
    workMemoryProfile = data.profile || {};
    renderWorkMemory();
    $("workMemoryEditArea").hidden = true;
    showToast("作品记忆修正已保存", "success");
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

async function openWork(memId) {
  if (state.currentWorkId && state.currentWorkId !== memId) {
    saveChapterDraftNow(state.currentWorkId);
  }
  if (chapterDraftTimer) {
    clearTimeout(chapterDraftTimer);
    chapterDraftTimer = null;
  }
  state.currentWorkId = memId;
  try {
    localStorage.setItem("novel_polisher_last_work", memId);
  } catch (_) {
    // 忽略本地存储异常
  }
  state.currentChapterId = null;
  state.currentChapter = null;
  setWorksDrawer(false);
  $("createWorkCard").hidden = true;
  renderWorks();
  syncWorksView();
  setWorkTab("polish");
  $("chapterText").value = "";
  $("chapterPolishMode").value = state.settings.polishMode || "normal";
  resetChapterWork();
  $("chaptersList").innerHTML = `<div class="empty-state small">正在加载章节...</div>`;
  await loadStyles();
  renderWorkHeader();
  await loadChapters();
  await maybeRestoreChapterDraft(memId);
}

function renderWorkHeader() {
  const work = state.works.find((item) => item.id === state.currentWorkId);
  if (!work) return;
  $("workTitle").textContent = work.name;
  const latest = work.latest_chapter_title ? `最新：${work.latest_chapter_title}` : "还没有保存章节";
  $("workMeta").textContent = `${Number(work.chapter_count || 0)} 个已保存章节 · ${Number(work.count || 0)} 条记忆片段 · ${latest}`;
}

async function renameWork() {
  const work = state.works.find((item) => item.id === state.currentWorkId);
  if (!work) return;
  const name = await promptAction("重命名作品", "新的作品名称", work.name);
  if (name === null) return;
  const trimmed = String(name).trim();
  if (!trimmed) return showToast("作品名称不能为空", "warn");
  try {
    await api("/api/memory/rename", { method: "POST", body: JSON.stringify({ mem_id: work.id, name: trimmed }) });
    await loadWorks();
    renderWorkHeader();
    showToast("已重命名", "success");
  } catch (error) {
    showError(error);
  }
}

async function deleteWorkById(memId) {
  const work = state.works.find((item) => item.id === memId);
  if (!work) return;
  const ok = await confirmAction(
    "删除作品",
    `确认删除作品「${work.name}」？里面的章节和记忆片段都会一起删除，无法恢复。建议先到「已保存章节」点「导出整本 TXT」，或运行 python scripts/backup.py 备份后再删除。`,
    { danger: true, confirmText: "确认删除" },
  );
  if (!ok) return;
  try {
    await api("/api/memory/delete", { method: "DELETE", body: JSON.stringify({ mem_id: memId }) });
    if (state.currentWorkId === memId) {
      state.currentWorkId = null;
    }
    await loadWorks();
    showToast("作品已删除", "success");
  } catch (error) {
    showError(error);
  }
}

/* ---------------- 章节列表与正文预览 ---------------- */
async function loadChapters() {
  if (!state.currentWorkId) return;
  try {
    const data = await api(`/api/memory/chapters?mem_id=${encodeURIComponent(state.currentWorkId)}`);
    state.chapters = data.chapters || [];
    const exists = state.chapters.some((item) => Number(item.id) === Number(state.currentChapterId));
    if (!exists) {
      state.currentChapterId = state.chapters.length ? Number(state.chapters[0].id) : null;
      state.currentChapter = null;
    }
    renderChapters();
    if (state.currentChapterId) {
      await showChapterDetail(state.currentChapterId);
    } else {
      renderChapterDetailEmpty();
    }
  } catch (error) {
    $("chaptersList").innerHTML = `<div class="empty-state small">章节加载失败</div>`;
    renderChapterDetailEmpty();
    showError(error);
  }
}

function renderChapters() {
  const container = $("chaptersList");
  if (!state.chapters.length) {
    container.innerHTML = `<div class="empty-state small">还没有保存过章节。润色完成后点「确认并保存到作品」就会出现在这里。</div>`;
    if ($("chapterSearchInfo")) $("chapterSearchInfo").textContent = "";
    return;
  }
  const keyword = String($("chapterSearchInput")?.value || "").trim().toLowerCase();
  const filtered = state.chapters.filter((chapter) => {
    if (!keyword) return true;
    const hay = `${chapter.title || ""}\n${chapter.preview || ""}`.toLowerCase();
    return hay.includes(keyword);
  });
  if ($("chapterSearchInfo")) {
    $("chapterSearchInfo").textContent = keyword ? `找到 ${filtered.length}/${state.chapters.length} 章` : `共 ${state.chapters.length} 章`;
  }
  if (!filtered.length) {
    container.innerHTML = `<div class="empty-state small">没有找到包含「${escapeHtml(keyword)}」的章节。</div>`;
    return;
  }
  container.innerHTML = filtered.map((chapter) => {
    const active = Number(chapter.id) === Number(state.currentChapterId);
    const savedAt = chapter.updated_at || chapter.created_at;
    return `
      <button type="button" class="chapter-item ${active ? "active" : ""}" data-chapter-id="${chapter.id}" aria-current="${active ? "true" : "false"}">
        <strong>${escapeHtml(chapter.title)}</strong>
        <span class="muted small">${Number(chapter.word_count || 0)} 字 · 保存于 ${escapeHtml(formatTime(savedAt))}</span>
      </button>
    `;
  }).join("");
}

function renderChapterDetailEmpty() {
  $("chapterViewerEmpty").hidden = false;
  $("chapterDetail").hidden = true;
  $("chapterDetailTitle").textContent = "";
  $("chapterDetailMeta").textContent = "";
  $("chapterDetailContent").textContent = "";
  if ($("chapterMoveUpBtn")) $("chapterMoveUpBtn").disabled = true;
  if ($("chapterMoveDownBtn")) $("chapterMoveDownBtn").disabled = true;
}

async function fetchChapter(chapterId) {
  const data = await api(`/api/memory/chapters/${chapterId}`);
  return data.chapter;
}

async function showChapterDetail(chapterId) {
  try {
    const chapter = await fetchChapter(chapterId);
    if (Number(state.currentChapterId) !== Number(chapterId)) return;
    state.currentChapter = chapter;
    $("chapterViewerEmpty").hidden = true;
    $("chapterDetail").hidden = false;
    $("chapterDetailTitle").textContent = chapter.title || "未命名章节";
    const savedAt = chapter.updated_at || chapter.created_at;
    $("chapterDetailMeta").textContent = `${Number(chapter.word_count || 0)} 字 · 保存于 ${formatTime(savedAt)}`;
    $("chapterDetailContent").textContent = chapter.content || "";
    $("chapterDetailContent").hidden = false;
    $("chapterEditArea").hidden = true;
    $("chapterEditTextarea").value = "";
    const position = state.chapters.findIndex((item) => Number(item.id) === Number(chapterId));
    if ($("chapterMoveUpBtn")) $("chapterMoveUpBtn").disabled = position <= 0;
    if ($("chapterMoveDownBtn")) $("chapterMoveDownBtn").disabled = position < 0 || position >= state.chapters.length - 1;
  } catch (error) {
    renderChapterDetailEmpty();
    showError(error);
  }
}

function startChapterEdit() {
  if (!state.currentChapter) return;
  $("chapterEditTextarea").value = state.currentChapter.content || "";
  $("chapterDetailContent").hidden = true;
  $("chapterEditArea").hidden = false;
  $("chapterEditTextarea").focus();
}

function cancelChapterEdit() {
  $("chapterEditArea").hidden = true;
  $("chapterEditTextarea").value = "";
  $("chapterDetailContent").hidden = false;
}

async function saveChapterEdit() {
  if (!state.currentChapter) return;
  const content = $("chapterEditTextarea").value.trim();
  if (!content) return showToast("章节内容不能为空", "warn");
  const button = $("chapterSaveEditBtn");
  setLoading(button, true, "保存中...");
  try {
    const result = await api(`/api/memory/chapters/${state.currentChapter.id}`, {
      method: "PUT",
      body: JSON.stringify({ content }),
    });
    showToast(result.message || "章节已更新", "success");
    await loadChapters();
    await loadWorks();
    renderWorkHeader();
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

async function renameChapter() {
  if (!state.currentChapter) return;
  const title = await promptAction("重命名章节", "新的章节标题", state.currentChapter.title || "");
  if (title === null) return;
  const trimmed = String(title).trim();
  if (!trimmed) return showToast("章节标题不能为空", "warn");
  const button = $("chapterRenameBtn");
  setLoading(button, true, "保存中...");
  try {
    const result = await api(`/api/memory/chapters/${state.currentChapter.id}`, {
      method: "PUT",
      body: JSON.stringify({ title: trimmed }),
    });
    showToast(result.message || "章节已重命名", "success");
    await loadChapters();
    await loadWorks();
    renderWorkHeader();
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

async function selectChapter(chapterId) {
  state.currentChapterId = Number(chapterId);
  state.currentChapter = null;
  renderChapters();
  renderChapterDetailEmpty();
  await showChapterDetail(state.currentChapterId);
}

async function moveChapter(delta) {
  if (!state.currentChapterId || !state.currentWorkId || !state.chapters.length) return;
  const position = state.chapters.findIndex((item) => Number(item.id) === Number(state.currentChapterId));
  const target = position + delta;
  if (position < 0 || target < 0 || target >= state.chapters.length) return;
  const orderedIds = state.chapters.map((item) => Number(item.id));
  [orderedIds[position], orderedIds[target]] = [orderedIds[target], orderedIds[position]];
  const button = delta < 0 ? $("chapterMoveUpBtn") : $("chapterMoveDownBtn");
  if (button) button.disabled = true;
  try {
    const data = await api("/api/memory/chapters/reorder", {
      method: "POST",
      body: JSON.stringify({ mem_id: state.currentWorkId, chapter_ids: orderedIds }),
    });
    state.chapters = data.chapters || [];
    renderChapters();
    await showChapterDetail(state.currentChapterId);
    showToast(delta < 0 ? "章节已上移" : "章节已下移", "success");
  } catch (error) {
    showError(error);
  }
}

async function exportChapter(chapterId) {
  if (!chapterId) return;
  try {
    const chapter = await fetchChapter(chapterId);
    downloadText(`${chapter.title}.txt`, chapter.content);
  } catch (error) {
    showError(error);
  }
}

async function exportCurrentWork() {
  if (!state.currentWorkId) return showToast("请先进入一部作品", "warn");
  const button = $("exportWorkBtn");
  setLoading(button, true, "导出中...");
  try {
    const data = await api(`/api/memory/export?mem_id=${encodeURIComponent(state.currentWorkId)}`);
    if (!data.chapter_count) {
      showToast("这部作品还没有保存过章节，先保存或导入章节后再导出整本", "warn");
      return;
    }
    downloadText(data.filename || "作品_全本.txt", data.content || "");
    showToast(`已导出 ${data.chapter_count} 章，共 ${Number(data.word_count || 0)} 字`, "success");
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

async function deleteChapter(chapterId) {
  const chapter = state.chapters.find((item) => Number(item.id) === Number(chapterId));
  const ok = await confirmAction("删除章节", `确认删除章节「${chapter?.title || chapterId}」？它从作品记忆里移除后，下一章不会再参考它。`, { danger: true, confirmText: "确认删除" });
  if (!ok) return;
  const button = $("chapterDeleteBtn");
  setLoading(button, true, "删除中...");
  try {
    await api(`/api/memory/chapters/${chapterId}`, { method: "DELETE" });
    await loadChapters();
    await loadWorks();
    renderWorkHeader();
    showToast("章节已删除", "success");
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

async function importExistingText(file) {
  if (!file || !state.currentWorkId) return;
  const mode = $("importExistingMode")?.value || "memory";
  try {
    if (mode === "chapters") {
      const text = await readTextFile(file);
      if (!text.trim()) return showToast("文件内容为空", "warn");
      showToast("正在按章节保存...");
      const result = await api("/api/memory/chapters/import", {
        method: "POST",
        body: JSON.stringify({ mem_id: state.currentWorkId, text }),
      });
      await loadWorks();
      renderWorkHeader();
      await loadChapters();
      showToast(result.message || `已按章节保存 ${result.count || 0} 章`, "success");
    } else {
      const form = new FormData();
      form.append("mem_id", state.currentWorkId);
      form.append("file", file);
      showToast("正在导入前文记忆...");
      const result = await api("/api/memory/upload", { method: "POST", body: form });
      await loadWorks();
      renderWorkHeader();
      await loadChapters();
      showToast(`${result.message || "已写入前文记忆"}（不会出现在已保存章节）`, "success");
    }
  } catch (error) {
    showError(error);
  } finally {
    $("importExistingInput").value = "";
  }
}

/* ---------------- 章节体检与灵感 ---------------- */
function renderRhythmReport(data) {
  const dialoguePercent = Math.round(Number(data.dialogue_ratio || 0) * 100);
  const feedbackHtml = (data.pacing_feedback || []).map((item) => `
    <div class="feedback-item ${escapeHtml(item.level || "info")}">${escapeHtml(item.message || "")}</div>
  `).join("");
  $("rhythmReport").hidden = false;
  $("rhythmReport").innerHTML = `
    <div class="rhythm-head">
      <div>
        <div class="section-label">章节体检</div>
        <h3>章节体检报告</h3>
      </div>
      <span class="badge">主导风格：${escapeHtml(data.dominant_style || "通用")}</span>
    </div>
    <div class="rhythm-grid">
      <div class="rhythm-metric"><span>平均句长</span><strong>${Number(data.avg_sentence_length || 0).toFixed(1)} 字</strong></div>
      <div class="rhythm-metric"><span>对话占比</span><strong>${dialoguePercent}%</strong></div>
      <div class="rhythm-metric"><span>短句占比</span><strong>${Math.round(Number(data.short_sentence_ratio || 0) * 100)}%</strong></div>
    </div>
    <div class="rhythm-bar"><div class="rhythm-bar-fill" style="width:${Math.min(100, dialoguePercent)}%"></div></div>
    <div class="rhythm-feedback">${feedbackHtml || '<div class="feedback-item info">暂未生成节奏评语</div>'}</div>
    <p class="muted small">扫描 ${data.paragraphs || 0} 个自然段 · ${data.sentence_count || 0} 个完整句 / ${data.clause_count || 0} 个分句 · ${data.total_chars || 0} 字</p>
  `;
}

async function analyzeRhythm() {
  const chapterText = $("chapterText").value.trim();
  if (!chapterText) return showToast("请先输入整章文本", "warn");
  const button = $("rhythmBtn");
  setLoading(button, true, "体检中...");
  try {
    const data = await api("/api/web/chapter/rhythm", { method: "POST", body: JSON.stringify({ chapter_text: chapterText }) });
    state.chapterHealth = data;
    renderRhythmReport(data);
    showToast("章节体检报告已生成，后续润色会自动继承节奏约束", "success");
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

function openInspirePanel() {
  $("inspireScrim").hidden = false;
  document.body.style.overflow = "hidden";
}

function closeInspirePanel() {
  $("inspireScrim").hidden = true;
  document.body.style.overflow = "";
}

function renderInspirations(inspirations) {
  const meta = {
    A: "突发变故与冲突",
    B: "人物内心的情感反转",
    C: "环境氛围烘托与过渡",
  };
  $("inspireCards").innerHTML = ["A", "B", "C"].map((key) => {
    const branch = inspirations?.[key];
    const isStructured = branch && typeof branch === "object";
    const ok = isStructured ? branch.ok !== false : Boolean(branch);
    const content = (isStructured ? branch.text : branch) || "暂未生成该方向灵感。";
    return `
      <article class="inspire-card ${ok ? "" : "is-disabled"}">
        <div class="inspire-card-head">
          <span class="inspire-letter">${key}</span>
          <h3>${meta[key]}</h3>
        </div>
        <p>${escapeHtml(content)}</p>
        <button type="button" class="btn ghost small-btn" data-action="adopt-inspiration" data-key="${key}" ${ok ? "" : "disabled"}>${ok ? "采用此灵感" : "生成失败，请重试"}</button>
      </article>
    `;
  }).join("");
}

async function generateInspirations() {
  const contextText = $("chapterText").value.trim();
  if (contextText.length < 20) return showToast("请先写一段前文（至少 20 字）", "warn");
  const button = $("inspireBtn");
  setLoading(button, true, "正在构思...");
  try {
    const data = await api("/api/web/chapter/inspire", {
      method: "POST",
      body: JSON.stringify({
        context_text: contextText,
        memory_id: state.currentWorkId || null,
        style: $("chapterStyle").value || "通用",
      }),
    });
    renderInspirations(data.inspirations || {});
    openInspirePanel();
    showToast("三条剧情灵感已生成", "success");
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

function adoptInspiration(key) {
  const button = $("inspireCards").querySelector(`[data-key="${CSS.escape(key)}"]`);
  if (!button || button.disabled) return showToast("这条灵感生成失败，请重新生成", "warn");
  const content = button.closest(".inspire-card")?.querySelector("p")?.textContent || "";
  if (!content.trim()) return showToast("灵感内容为空，无法采用", "warn");
  const textarea = $("chapterText");
  const separator = textarea.value.trim() ? "\n\n" : "";
  textarea.value = `${textarea.value}${separator}${content}`;
  textarea.scrollTop = textarea.scrollHeight;
  textarea.focus();
  closeInspirePanel();
  showToast(`已采用灵感 ${key}，可继续润色`, "success");
}

/* ---------------- 段落分析与路由 ---------------- */
function applyAnalysisFilters() {
  const bar = $("analysisBatchBar");
  if (!bar) return;
  const items = state.analysisResults || [];
  bar.hidden = !items.length;
  if (!items.length) return;
  const options = state.analysisOptions.length ? state.analysisOptions : state.enabledStyles;
  const batchSelect = $("batchStyleSelect");
  if (batchSelect && batchSelect.dataset.ready !== "1") {
    batchSelect.innerHTML = options.map((style) => `<option value="${escapeHtml(style)}">${escapeHtml(style)}</option>`).join("");
    batchSelect.dataset.ready = "1";
  } else if (batchSelect && batchSelect.options.length !== options.length) {
    batchSelect.innerHTML = options.map((style) => `<option value="${escapeHtml(style)}">${escapeHtml(style)}</option>`).join("");
  }
  const keyword = String(state.analysisFilter || "").trim().toLowerCase();
  let visible = 0;
  let skipped = 0;
  items.forEach((item) => {
    const article = $("analysisList").querySelector(`.analysis-item[data-idx="${item.idx}"]`);
    if (!article) return;
    const skipInput = article.querySelector('input[data-role="skip"]');
    if (skipInput && skipInput.checked) skipped += 1;
    const hay = `${item.original || ""}\n${item.finalStyle || ""}`.toLowerCase();
    const show = !keyword || hay.includes(keyword);
    article.hidden = !show;
    if (show) visible += 1;
  });
  $("analysisSearchInfo").textContent = `显示 ${visible}/${items.length} 段${skipped ? ` · 已跳过 ${skipped} 段` : ""}`;
}

function applyBatchStyle() {
  const style = $("batchStyleSelect").value;
  if (!style) return showToast("请先选择一个风格", "warn");
  state.analysisResults.forEach((item) => {
    item.finalStyle = style;
    item.fusionSelected = [];
    item.fusionWeights = {};
  });
  renderAnalysisResults();
  scheduleSaveDraft();
  showToast(`已把全部段落设为「${style}」`, "success");
}

function setAllAnalysisSkip(skip) {
  state.analysisResults.forEach((item) => { item.skipDefault = skip; });
  renderAnalysisResults();
  scheduleSaveDraft();
  showToast(skip ? "已把全部段落设为跳过" : "已取消全部跳过", "success");
}

function renderAnalysisResults() {
  const container = $("analysisList");
  const options = state.analysisOptions.length ? state.analysisOptions : state.enabledStyles;
  if (!state.analysisResults.length) {
    container.hidden = true;
    container.innerHTML = "";
    $("analysisBatchBar").hidden = true;
    return;
  }
  container.hidden = false;
  container.innerHTML = state.analysisResults.map((item) => {
    const routeLabel = item.routed_by === "fallback" ? "用默认风格" : "智能推荐";
    const routeClass = item.routed_by === "fallback" ? "route-fallback" : "route-classifier";
    const predictedNote = item.routed_by === "fallback" ? `，曾推荐 ${item.predicted_style}（未参与本次分析）` : "";
    const finalStyle = options.includes(item.finalStyle) ? item.finalStyle : (options[0] || item.suggested_style);
    const fusionSelected = (item.fusionSelected || []).filter((style) => options.includes(style));
    const skipByDefault = item.skipDefault ?? false;
    return `
      <article class="analysis-item" data-idx="${item.idx}">
        <div class="analysis-head">
          <h3>第 ${item.idx + 1} 段</h3>
          <span class="badge ${routeClass}" title="${item.routed_by === "fallback" ? "没有匹配到合适的风格，先使用默认风格" : "系统根据文字特点推荐的风格，可以随时手动修改"}">${routeLabel} · 把握 ${Math.round(Number(item.confidence || 0) * 100)}%${escapeHtml(predictedNote)}</span>
        </div>
        <div class="analysis-text">${escapeHtml(item.original)}</div>
        <div class="analysis-select-row">
          <label for="analysisStyle_${item.idx}">最终风格</label>
          <select id="analysisStyle_${item.idx}" data-role="analysis-style" data-idx="${item.idx}">
            ${options.map((style) => `<option value="${escapeHtml(style)}" ${style === finalStyle ? "selected" : ""}>${escapeHtml(style)}</option>`).join("")}
          </select>
        </div>
        <label class="check-row">
          <input type="checkbox" data-role="skip" data-idx="${item.idx}" ${skipByDefault ? "checked" : ""} />
          <span>本段不改（保留原文，跳过润色）</span>
        </label>
        <details class="advanced">
          <summary>多风格融合（可选）</summary>
          <p class="muted small">勾选至少两个风格后启用；每个段落独立配置，默认平分权重。</p>
          <div class="style-picker">
            ${options.map((style) => `
              <label class="style-option">
                <input type="checkbox" data-role="fusion-style" data-idx="${item.idx}" value="${escapeHtml(style)}" ${fusionSelected.includes(style) ? "checked" : ""} />
                <span>${escapeHtml(style)}</span>
              </label>
            `).join("")}
          </div>
          <div class="weights-panel" data-fusion-weights="${item.idx}" hidden>
            <div class="card-head-row" style="margin-bottom:8px">
              <p class="muted small" style="margin:0">拖动任一滑块，其余风格自动补齐到 100%。</p>
              <strong class="badge" data-fusion-total="${item.idx}">0%</strong>
            </div>
            <div class="weight-sliders" data-fusion-sliders="${item.idx}"></div>
          </div>
        </details>
      </article>
    `;
  }).join("");
  state.analysisResults.forEach((item) => {
    const selected = (item.fusionSelected || []).filter((style) => options.includes(style));
    if (selected.length >= 2) renderAnalysisFusionSliders(item.idx);
  });
  applyAnalysisFilters();
}

function normalizeWeights(selected, weights) {
  const active = selected.filter((style) => Number.isFinite(Number(weights[style])) && Number(weights[style]) > 0);
  if (active.length !== selected.length || !selected.length) {
    const base = Math.floor(100 / selected.length);
    const next = {};
    selected.forEach((style, index) => {
      next[style] = index === 0 ? 100 - base * (selected.length - 1) : base;
    });
    return next;
  }
  const total = selected.reduce((sum, style) => sum + Number(weights[style] || 0), 0);
  const result = {};
  selected.forEach((style) => { result[style] = Math.round(Number(weights[style] || 0) / total * 100); });
  const diff = 100 - Object.values(result).reduce((sum, value) => sum + value, 0);
  if (diff !== 0) result[selected[0]] = Math.max(0, result[selected[0]] + diff);
  return result;
}

function adjustWeights(selected, weights, changedStyle, rawValue) {
  const value = Math.max(0, Math.min(100, Math.round(Number(rawValue) || 0)));
  const others = selected.filter((style) => style !== changedStyle);
  if (!others.length) return { [changedStyle]: 100 };
  const remaining = 100 - value;
  const otherTotal = others.reduce((sum, style) => sum + Number(weights[style] || 0), 0);
  const shares = others.map((style, order) => {
    const exact = otherTotal > 0 ? remaining * Number(weights[style] || 0) / otherTotal : remaining / others.length;
    return { style, order, base: Math.floor(exact), fraction: exact - Math.floor(exact) };
  });
  let leftover = remaining - shares.reduce((sum, share) => sum + share.base, 0);
  shares.sort((a, b) => b.fraction - a.fraction || a.order - b.order);
  for (let i = 0; i < shares.length && leftover > 0; i += 1, leftover -= 1) shares[i].base += 1;
  const next = { [changedStyle]: value };
  shares.forEach((share) => { next[share.style] = share.base; });
  return next;
}

function renderAnalysisFusionSliders(idx) {
  const item = state.analysisResults.find((entry) => entry.idx === idx);
  if (!item) return;
  const options = state.analysisOptions.length ? state.analysisOptions : state.enabledStyles;
  const selected = (item.fusionSelected || []).filter((style) => options.includes(style));
  const panel = $("analysisList").querySelector(`[data-fusion-weights="${idx}"]`);
  const container = $("analysisList").querySelector(`[data-fusion-sliders="${idx}"]`);
  const totalEl = $("analysisList").querySelector(`[data-fusion-total="${idx}"]`);
  if (!panel || !container) return;
  if (selected.length < 2) {
    panel.hidden = true;
    container.innerHTML = "";
    return;
  }
  item.fusionWeights = normalizeWeights(selected, item.fusionWeights || {});
  panel.hidden = false;
  container.innerHTML = selected.map((style) => `
    <div class="weight-row">
      <span title="${escapeHtml(style)}">${escapeHtml(style)}</span>
      <input type="range" min="0" max="100" step="1" value="${item.fusionWeights[style]}" data-role="analysis-weight" data-idx="${idx}" data-style="${escapeHtml(style)}" />
      <span class="weight-value" data-weight-label="${idx}:${escapeHtml(style)}">${item.fusionWeights[style]}%</span>
    </div>
  `).join("");
  if (totalEl) totalEl.textContent = "100%";
}

function getAnalysisWeights(idx) {
  const item = state.analysisResults.find((entry) => entry.idx === idx);
  if (!item) return null;
  const options = state.analysisOptions.length ? state.analysisOptions : state.enabledStyles;
  const selected = (item.fusionSelected || []).filter((style) => options.includes(style));
  if (selected.length < 2) return null;
  const total = selected.reduce((sum, style) => sum + Number(item.fusionWeights?.[style] || 0), 0);
  if (total <= 0) return null;
  const weights = {};
  selected.forEach((style) => { weights[style] = Number(item.fusionWeights[style] || 0) / total; });
  return weights;
}

async function analyzeChapter() {
  const text = $("chapterText").value.trim();
  if (!text) return showToast("请输入整章文本", "warn");
  if (!state.enabledStyles.length) return showToast("请先勾选至少一个参与分析的风格", "warn");
  const button = $("analyzeBtn");
  setLoading(button, true, "分析中...");
  $("chapterStatus").textContent = "正在切分段落并预测风格...";
  try {
    const data = await api("/api/web/chapter/analyze", {
      method: "POST",
      body: JSON.stringify({
        text,
        enabled_styles: state.enabledStyles,
        fallback_style: $("chapterStyle").value || state.enabledStyles[0],
        memory_id: state.currentWorkId || null,
        use_memory: Boolean(state.currentWorkId),
      }),
    });
    const options = data.enabled_styles || state.enabledStyles;
    state.analysisOptions = options;
    state.analysisResults = (data.paragraphs || []).map((item) => {
      const compact = String(item.original || "").replace(/\s+/g, "").length;
      const skipDefault = Boolean(item.is_system_panel) || (Boolean(state.settings.skipShortParagraphs) && compact < 10);
      return {
        ...item,
        finalStyle: options.includes(item.suggested_style) ? item.suggested_style : options[0],
        fusionSelected: [],
        fusionWeights: {},
        skipDefault,
      };
    });
    state.chapterResults = [];
    state.chapterPlan = [];
    state.chapterHistoryId = null;
    state.chapterUsage = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };
    state.resultsFilter = { search: "", onlyFailed: false };
    $("resultsToolbar").hidden = true;
    $("chapterWorkEmpty").hidden = true;
    $("chapterResults").hidden = true;
    $("chapterResults").innerHTML = "";
    $("saveChapterBar").hidden = true;
    $("chapterRunBar").hidden = true;
    $("chapterUsageSummary").hidden = true;
    $("chapterUsageSummary").textContent = "";
    $("downloadBtn").disabled = true;
    $("copyResultBtn").disabled = true;
    renderAnalysisResults();
    $("confirmBar").hidden = false;
    if (data.count > 80) {
      $("chapterMeta").textContent = `已识别 ${data.count} 个段落（超过 80 段，会自动分批处理），请确认每段风格后再开始润色`;
      showToast(`这一章有 ${data.count} 段，超过 80 段，润色时会自动分批处理`, "warn");
    } else {
      $("chapterMeta").textContent = `已识别 ${data.count} 个段落，请确认每段风格后再开始润色`;
    }
    $("chapterStatus").textContent = `分析完成，共 ${data.count} 段。`;
    scheduleSaveDraft();
    showToast(`段落分析完成，共 ${data.count} 段`, "success");
  } catch (error) {
    $("chapterStatus").textContent = "分析失败";
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

/* ---------------- 润色请求 ---------------- */
function buildChapterContext(previousContext = "", previousContextLabel = "上文参考（上一段）") {
  if (state.settings.chapterContext === false) return "";
  const parts = [];
  const contextText = String(previousContext || "").slice(0, 240);
  if (contextText) parts.push(`上文：${contextText}`);
  const health = state.chapterHealth;
  if (health && typeof health === "object") {
    const metrics = [];
    if (health.dominant_style) metrics.push(`主导风格：${health.dominant_style}`);
    if (Number.isFinite(Number(health.avg_sentence_length))) metrics.push(`平均句长：${Number(health.avg_sentence_length).toFixed(1)} 字`);
    if (Number.isFinite(Number(health.dialogue_ratio))) metrics.push(`对话占比：${Math.round(Number(health.dialogue_ratio) * 100)}%`);
    if (metrics.length) parts.push(`章节体检：${metrics.join("，")}`);
    const feedback = (health.pacing_feedback || []).map((item) => String(item.message || "").trim()).filter(Boolean).slice(0, 3);
    if (feedback.length) parts.push(`节奏提示：${feedback.join("；")}`);
  }
  if (!parts.length) return "";
  parts.push("衔接：仅核对人物/场景/称谓；不照抄、不加过渡词；不确定说话人/指代时不补主语人名；只输出当前段。");
  return "【章节上下文】\n" + parts.join("\n");
}

function plainStyleWeightsLabel(weights) {
  return Object.entries(weights || {})
    .map(([style, value]) => [style, Number(value)])
    .filter(([, value]) => Number.isFinite(value) && value > 0)
    .sort((a, b) => b[1] - a[1])
    .map(([style, value]) => `${style} ${Math.round(value * 100)}%`)
    .join(" + ");
}

async function waitForRun(runId, timeoutMs = 600000, control = null) {
  const startedAt = Date.now();
  while (Date.now() - startedAt < timeoutMs) {
    if (control && control.stopRequested && control.stopRequested()) {
      try {
        await api(`/api/web/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" });
      } catch (_) {
        // 取消失败也继续按停止处理
      }
      const error = new Error("已停止润色");
      error.code = "stopped";
      throw error;
    }
    const detail = await api(`/api/web/runs/${encodeURIComponent(runId)}`);
    if (detail.status === "succeeded") return detail;
    if (["failed", "cancelled", "approval_rejected"].includes(detail.status)) {
      if (detail.status === "cancelled") {
        const error = new Error("润色已取消");
        error.code = control && control.stopRequested && control.stopRequested() ? "stopped" : "cancelled";
        throw error;
      }
      const error = new Error(detail.error_message || `润色失败：${detail.status}`);
      error.code = detail.error_code || "failed";
      throw error;
    }
    await new Promise((resolve) => setTimeout(resolve, 1200));
  }
  const error = new Error("这段等了太久（超过 10 分钟），可以点「重试全部失败段」再试");
  error.code = "timeout";
  throw error;
}

async function runPolish(params, retried = false, control = null) {
  if (polishBlocked()) {
    throw new Error(polishBlockedMessage());
  }
  try {
    return await runPolishOnce(params, control);
  } catch (error) {
    if (error.code === "style_card_conflict" && !retried) {
      const styles = (error.detail && error.detail.styles) || [];
      const resolved = await openStyleConflictModal(styles);
      if (!resolved) {
        throw new Error("文风卡还有待确认的修改冲突，处理后再润色");
      }
      return runPolish(params, true, control);
    }
    throw error;
  }
}

async function runPolishOnce({ text, style, styleWeights, polishMode, memoryId, context }, control = null) {
  const goal = styleWeights
    ? `润色为复合风格（${plainStyleWeightsLabel(styleWeights)}），主风格【${style}】，保持剧情人物`
    : `润色为【${style}】，保持剧情人物`;
  const created = await api("/api/web/polish", {
    method: "POST",
    body: JSON.stringify({
      source_text: text,
      style,
      style_weights: styleWeights || {},
      goal,
      polish_mode: polishMode,
      memory_id: memoryId || null,
      quality_gate: state.settings.qualityGate || "medium",
      constraints: context ? { chapter_context: context } : {},
      options: {
        auto_approve: true,
        max_repairs: 2,
        top_k: 3,
        temperature: Number(state.settings.temperature || 0.7),
        system_role: state.settings.systemRole || "master_writer",
        style_review: Boolean(state.settings.styleReview),
      },
    }),
  });
  if (!created.run_id) throw new Error("润色服务没有返回任务编号");
  if (control?.onRunId) control.onRunId(created.run_id);
  try {
    const detail = await waitForRun(created.run_id, 600000, control);
    const artifacts = await api(`/api/web/runs/${encodeURIComponent(created.run_id)}/artifacts`);
    const draft = String(artifacts.draft || "").trim();
    if (!draft) throw new Error("没有返回润色结果");
    return {
      draft,
      repairs: Number(detail.repairs || 0),
      evidence: artifacts.evidence || [],
      usage: artifacts.usage || detail.usage || {},
    };
  } finally {
    if (control?.onRunDone) control.onRunDone(created.run_id);
  }
}

function extractMemoryContext(evidence, memoryId) {
  if (!memoryId) return [];
  return (evidence || [])
    .filter((item) => item && item.source === memoryId)
    .map((item) => String(item.text || "").trim())
    .filter(Boolean)
    .slice(0, 2);
}

/* ---------------- 确认润色与结果 ---------------- */
function findChapterResult(idx) {
  return state.chapterResults.find((item) => item.idx === idx) || null;
}

function formatStyleWeightsLabel(weights) {
  const entries = Object.entries(weights || {})
    .map(([style, value]) => [style, Number(value)])
    .filter(([, value]) => Number.isFinite(value) && value > 0)
    .sort((a, b) => b[1] - a[1]);
  if (!entries.length) return "";
  return entries.map(([style, value]) => `${escapeHtml(style)} (${Math.round(value * 100)}%)`).join(" + ");
}

function hasFusionWeights(result) {
  const entries = Object.entries(result?.style_weights || {})
    .filter(([, value]) => Number.isFinite(Number(value)) && Number(value) > 0);
  return entries.length >= 2;
}

function renderRetryBadge(result) {
  if (!result?.auto_retried) return "";
  const reasons = (result.retry_reasons || []).join("；");
  return `<span class="badge retry-badge" title="${escapeHtml(reasons)}">已触发自动纠错</span>`;
}

/* ---------------- 前后对比与字数统计 ---------------- */
function countTextChars(text) {
  return String(text || "").replace(/\s+/g, "").length;
}

function wordCountChangeLabel(original, polished) {
  const before = countTextChars(original);
  const after = countTextChars(polished);
  const diff = after - before;
  const percent = before > 0 ? Math.round((diff / before) * 100) : (after > 0 ? 100 : 0);
  const diffText = diff === 0 ? "字数不变" : `${diff > 0 ? "+" : ""}${diff} 字（${percent > 0 ? "+" : ""}${percent}%）`;
  return `原文 ${before} 字 → 结果 ${after} 字 · ${diffText}`;
}

function tokenizeForDiff(text) {
  const raw = String(text || "");
  if (!raw) return [];
  if (window.Intl && Intl.Segmenter) {
    try {
      const segmenter = new Intl.Segmenter("zh", { granularity: "word" });
      return Array.from(segmenter.segment(raw), (item) => item.segment);
    } catch (_) {
      // 浏览器不支持时退回逐字切分
    }
  }
  return raw.match(/[\u4e00-\u9fff]|[A-Za-z0-9]+|\s+|[^\s]/g) || [];
}

function computeDiffOps(original, polished) {
  const a = tokenizeForDiff(original);
  const b = tokenizeForDiff(polished);
  let start = 0;
  while (start < a.length && start < b.length && a[start] === b[start]) start += 1;
  let endA = a.length;
  let endB = b.length;
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) {
    endA -= 1;
    endB -= 1;
  }
  const ops = [];
  const push = (type, text) => {
    if (!text) return;
    const last = ops[ops.length - 1];
    if (last && last.type === type) last.text += text;
    else ops.push({ type, text });
  };
  push("equal", a.slice(0, start).join(""));
  const midA = a.slice(start, endA);
  const midB = b.slice(start, endB);
  const n = midA.length;
  const m = midB.length;
  if (!n) {
    push("insert", midB.join(""));
  } else if (!m) {
    push("delete", midA.join(""));
  } else if (n * m > 250000) {
    push("delete", midA.join(""));
    push("insert", midB.join(""));
  } else {
    const width = m + 1;
    const dp = new Uint32Array((n + 1) * width);
    for (let i = n - 1; i >= 0; i -= 1) {
      for (let j = m - 1; j >= 0; j -= 1) {
        dp[i * width + j] = midA[i] === midB[j]
          ? dp[(i + 1) * width + j + 1] + 1
          : Math.max(dp[(i + 1) * width + j], dp[i * width + j + 1]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < n && j < m) {
      if (midA[i] === midB[j]) {
        push("equal", midA[i]);
        i += 1;
        j += 1;
      } else if (dp[(i + 1) * width + j] >= dp[i * width + j + 1]) {
        push("delete", midA[i]);
        i += 1;
      } else {
        push("insert", midB[j]);
        j += 1;
      }
    }
    if (i < n) push("delete", midA.slice(i).join(""));
    if (j < m) push("insert", midB.slice(j).join(""));
  }
  push("equal", a.slice(endA).join(""));
  return ops;
}

function buildDiffHtml(original, polished) {
  const ops = computeDiffOps(original, polished);
  let originalHtml = "";
  let resultHtml = "";
  ops.forEach((op) => {
    if (op.type === "equal") {
      originalHtml += escapeHtml(op.text);
      resultHtml += escapeHtml(op.text);
    } else if (op.type === "delete") {
      originalHtml += `<del class="diff-del">${escapeHtml(op.text)}</del>`;
    } else {
      resultHtml += `<ins class="diff-add">${escapeHtml(op.text)}</ins>`;
    }
  });
  return { originalHtml, resultHtml, changed: ops.some((op) => op.type !== "equal") };
}

function buildDiffPanesHtml(original, polished) {
  const diff = buildDiffHtml(original, polished);
  return `
    <div class="diff-pane diff-original">
      <div class="diff-pane-label">原文 <span class="muted small">（红色删除线是被删改的内容）</span></div>
      <div class="diff-text">${diff.originalHtml || "（空）"}</div>
    </div>
    <div class="diff-pane diff-result">
      <div class="diff-pane-label">润色结果 <span class="muted small">（绿色高亮是新增或改写的内容）</span></div>
      <div class="diff-text">${diff.resultHtml || "（空）"}</div>
    </div>
  `;
}

function renderStyleControl(result, index) {
  const idx = result.idx ?? index;
  const fusionLabel = formatStyleWeightsLabel(result.style_weights);
  const hasFusion = hasFusionWeights(result);
  const options = state.enabledStyles.length ? state.enabledStyles : state.styles;
  return `
    <select data-role="result-style" data-idx="${idx}" aria-label="第 ${idx + 1} 段主风格" ${hasFusion ? "disabled" : ""}>
      ${options.map((style) => `<option value="${escapeHtml(style)}" ${style === result.style ? "selected" : ""}>${escapeHtml(style)}</option>`).join("")}
    </select>
    <button type="button" class="fusion-edit-button" data-action="edit-fusion" data-idx="${idx}">
      ${hasFusion ? `修改融合比例（${fusionLabel}）` : "添加多风格融合"}
    </button>
    ${hasFusion ? `<button type="button" class="btn ghost small-btn" data-action="clear-fusion" data-idx="${idx}">清空融合</button>` : ""}
  `;
}

const CHAPTER_STATUS_LABELS = {
  queued: "排队中",
  running: "润色中",
  success: "成功",
  error: "失败",
  skipped: "已跳过",
  pending: "未处理",
};

function resultStatus(item) {
  if (!item) return "pending";
  if (item.status) return item.status;
  if (item.skipped) return "skipped";
  if (item.error) return "error";
  return "success";
}

function isResultReady(item) {
  const status = resultStatus(item);
  return status === "success" || status === "error" || status === "skipped";
}

function normalizeChapterResult(item) {
  return { ...item, status: resultStatus(item) };
}

function recalculateChapterUsage() {
  const totals = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };
  (state.chapterResults || []).forEach((item) => {
    const usage = normalizeUsage(item?.usage);
    totals.prompt_tokens += usage.prompt_tokens;
    totals.completion_tokens += usage.completion_tokens;
    totals.total_tokens += usage.total_tokens;
  });
  state.chapterUsage = totals;
  renderChapterUsageSummary();
}

function renderChapterUsageSummary() {
  const el = $("chapterUsageSummary");
  if (!el) return;
  if (!state.chapterResults.length) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  const usage = normalizeUsage(state.chapterUsage);
  el.hidden = false;
  el.textContent = `本次用量：输入 ${usage.prompt_tokens} Token · 输出 ${usage.completion_tokens} Token · 合计 ${usage.total_tokens} Token`;
}

function updateChapterRunBar() {
  const bar = $("chapterRunBar");
  if (!bar) return;
  const results = state.chapterResults || [];
  if (!results.length) {
    bar.hidden = true;
    return;
  }
  const failed = results.filter((item) => resultStatus(item) === "error").length;
  const pending = results.filter((item) => resultStatus(item) === "pending").length;
  const queued = results.filter((item) => resultStatus(item) === "queued").length;
  const running = results.filter((item) => resultStatus(item) === "running").length;
  $("stopPolishBtn").hidden = !state.chapterRunning;
  $("stopPolishBtn").disabled = !state.chapterRunning;
  $("retryFailedBtn").hidden = state.chapterRunning || !failed;
  $("retryFailedBtn").textContent = failed ? `重试全部失败段（${failed}）` : "重试全部失败段";
  $("continuePendingBtn").hidden = state.chapterRunning || !pending;
  $("continuePendingBtn").textContent = pending ? `继续润色未完成段（${pending}）` : "继续润色未完成段";
  const hints = [];
  if (running) hints.push(`${running} 段润色中`);
  if (queued) hints.push(`${queued} 段排队中`);
  if (failed) hints.push(`${failed} 段失败`);
  if (pending) hints.push(`${pending} 段未处理`);
  $("chapterRunHint").textContent = hints.join(" · ");
  bar.hidden = !state.chapterRunning && !failed && !pending;
}

function applyResultsFilters() {
  const toolbar = $("resultsToolbar");
  if (!toolbar) return;
  const results = state.chapterResults || [];
  toolbar.hidden = !results.length;
  if (!results.length) return;
  const keyword = String(state.resultsFilter.search || "").trim().toLowerCase();
  const onlyFailed = Boolean(state.resultsFilter.onlyFailed);
  $("onlyFailedToggle").checked = onlyFailed;
  let visible = 0;
  const failedCount = results.filter((item) => resultStatus(item) === "error").length;
  results.forEach((result, index) => {
    const idx = result.idx ?? index;
    const article = $("chapterResults").querySelector(`.result-item[data-idx="${idx}"]`);
    if (!article) return;
    const hay = `${result.original || ""}\n${result.polished || ""}`.toLowerCase();
    const show = (!keyword || hay.includes(keyword)) && (!onlyFailed || resultStatus(result) === "error");
    article.hidden = !show;
    if (show) visible += 1;
  });
  $("resultsFilterInfo").textContent = `显示 ${visible}/${results.length} 段${failedCount ? ` · 失败 ${failedCount} 段` : ""}`;
  const jump = $("resultJumpSelect");
  if (jump) {
    jump.innerHTML = `<option value="">快速定位段落...</option>` + results.map((result, index) => {
      const idx = result.idx ?? index;
      const label = CHAPTER_STATUS_LABELS[resultStatus(result)] || resultStatus(result);
      return `<option value="${idx}">第 ${idx + 1} 段 · ${label}</option>`;
    }).join("");
  }
}

function setResultView(idx, view) {
  const result = findChapterResult(idx);
  if (!result) return;
  result.viewMode = ["diff", "result", "original"].includes(view) ? view : "diff";
  renderChapterResults();
  scheduleSaveDraft();
}

function copyParagraphResult(idx) {
  const result = findChapterResult(idx);
  if (!result) return;
  const text = result.skipped ? (result.original || "") : (result.polished || result.original || "");
  if (!text) return;
  copyTextToClipboard(text, "已复制本段");
}

function copyTextToClipboard(text, successMessage = "已复制") {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text)
      .then(() => showToast(successMessage, "success"))
      .catch(() => showToast("复制失败，请手动选中文字复制", "error"));
    return;
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  document.body.appendChild(textarea);
  textarea.select();
  document.execCommand("copy");
  textarea.remove();
  showToast(successMessage, "success");
}

function updateResultComparisonDom(idx) {
  const result = findChapterResult(idx);
  if (!result) return;
  const article = $("chapterResults").querySelector(`.result-item[data-idx="${idx}"]`);
  if (!article) return;
  const wordEl = article.querySelector(`[data-word-count="${idx}"]`);
  if (wordEl) wordEl.textContent = wordCountChangeLabel(result.original || "", result.polished || result.original || "");
  const preview = article.querySelector(`[data-diff-preview="${idx}"]`);
  if (preview) preview.innerHTML = buildDiffPanesHtml(result.original || "", result.polished || result.original || "");
}

function renderChapterResults() {
  const container = $("chapterResults");
  if (!state.chapterResults.length) {
    container.innerHTML = `<div class="empty-state">润色完成后，可在此逐段查看并重新生成。</div>`;
    container.hidden = false;
    $("downloadBtn").disabled = true;
    $("copyResultBtn").disabled = true;
    $("resultsToolbar").hidden = true;
    updateChapterRunBar();
    renderChapterUsageSummary();
    return;
  }
  container.hidden = false;
  container.innerHTML = state.chapterResults.map((result, index) => {
    const idx = result.idx ?? index;
    const status = resultStatus(result);
    const statusLabel = CHAPTER_STATUS_LABELS[status] || status;
    const statusChip = `<span class="status-chip status-${status}">${statusLabel}</span>`;
    if (status === "skipped") {
      return `
        <article class="result-item" data-idx="${idx}">
          <div class="result-item-head">
            <h3>第 ${idx + 1} 段</h3>
            <div class="head-actions">
              ${statusChip}
              <span class="badge">保留原文 · 未改写</span>
              <button type="button" class="btn ghost small-btn" data-action="copy-paragraph" data-idx="${idx}">复制本段</button>
            </div>
          </div>
          <span class="result-label">原文</span>
          <div class="result-content original-content">${escapeHtml(result.original)}</div>
        </article>
      `;
    }
    const fusionLabel = formatStyleWeightsLabel(result.style_weights);
    const styleLabel = result.style || state.enabledStyles[0] || state.styles[0] || "";
    if (status === "queued" || status === "running" || status === "pending") {
      const placeholderText = status === "queued"
        ? "排队中，等待开始润色..."
        : status === "running"
          ? "正在润色，请稍候..."
          : "这一段还没有润色，可以点「继续润色未完成段」，或在下面单独润色本段。";
      return `
        <article class="result-item" data-idx="${idx}">
          <div class="result-item-head">
            <h3>第 ${idx + 1} 段</h3>
            <div class="head-actions">
              ${statusChip}
              <span class="badge ${hasFusionWeights(result) ? "fusion-badge" : ""}">${
                hasFusionWeights(result) ? `融合 · ${fusionLabel}` : escapeHtml(styleLabel)
              }</span>
            </div>
          </div>
          <span class="result-label">原文</span>
          <div class="original-text">${escapeHtml(result.original)}</div>
          <div class="result-placeholder">${placeholderText}</div>
          ${status === "pending" ? `
            <div class="rewrite-row">
              ${renderStyleControl({ ...result, style: styleLabel }, index)}
              <button type="button" class="btn ghost small-btn" data-action="rewrite" data-idx="${idx}" ${polishBlocked() ? "disabled" : ""}>润色本段</button>
            </div>
          ` : ""}
        </article>
      `;
    }
    const viewMode = ["diff", "result", "original"].includes(result.viewMode) ? result.viewMode : "diff";
    const original = result.original || "";
    const polished = result.polished || original;
    const viewButtons = [
      ["diff", "对比"],
      ["result", "只看结果"],
      ["original", "只看原文"],
    ].map(([value, label]) => `
      <button type="button" class="seg-btn ${viewMode === value ? "active" : ""}" data-action="set-result-view" data-idx="${idx}" data-view="${value}" aria-pressed="${viewMode === value ? "true" : "false"}">${label}</button>
    `).join("");
    const compareBlock = viewMode === "original"
      ? `<span class="result-label">原文</span><div class="original-text">${escapeHtml(original)}</div>`
      : (viewMode === "diff"
        ? `<div class="diff-panes" data-diff-preview="${idx}">${buildDiffPanesHtml(original, polished)}</div>`
        : "");
    const editBlock = viewMode === "original"
      ? ""
      : `<span class="result-label">润色结果（可直接修改）</span>
         <textarea data-role="chapter-polished" data-idx="${idx}" rows="4">${escapeHtml(polished)}</textarea>`;
    return `
      <article class="result-item ${status === "error" ? "has-error" : ""}" data-idx="${idx}">
        <div class="result-item-head">
          <h3>第 ${idx + 1} 段</h3>
          <div class="head-actions">
            ${statusChip}
            <span class="badge ${hasFusionWeights(result) ? "fusion-badge" : ""}">${
              hasFusionWeights(result) ? `融合 · ${fusionLabel}` : `${escapeHtml(styleLabel)} · ${Number(result.confidence ?? 1).toFixed(2)}`
            }</span>
            ${renderRetryBadge(result)}
          </div>
        </div>
        <div class="compare-toolbar">
          <div class="segmented" role="group" aria-label="第 ${idx + 1} 段查看方式">${viewButtons}</div>
          <span class="word-count-line" data-word-count="${idx}">${wordCountChangeLabel(original, polished)}</span>
        </div>
        ${compareBlock}
        ${editBlock}
        ${result.memory_context?.length ? `
          <div class="memory-note">
            <span class="result-label">参考前文</span>
            ${result.memory_context.map((text) => `<div class="memory-note-item">${escapeHtml(text)}</div>`).join("")}
          </div>
        ` : ""}
        ${result.error ? `<p class="small" style="color:var(--danger);margin-top:6px">本段失败：${escapeHtml(result.error)}</p>` : ""}
        <div class="rewrite-row">
          ${renderStyleControl({ ...result, style: styleLabel }, index)}
          <button type="button" class="btn ghost small-btn" data-action="copy-paragraph" data-idx="${idx}">复制本段</button>
          <button type="button" class="btn ghost small-btn" data-action="rewrite" data-idx="${idx}" ${polishBlocked() ? "disabled" : ""}>${status === "error" ? "重试本段" : "重新生成"}</button>
        </div>
      </article>
    `;
  }).join("");
  const hasReady = state.chapterResults.some(isResultReady);
  $("downloadBtn").disabled = !hasReady;
  $("copyResultBtn").disabled = !hasReady;
  applyResultsFilters();
  updateChapterRunBar();
  renderChapterUsageSummary();
}

function buildChapterParagraphsFromAnalysis() {
  return state.analysisResults.map((item, index) => {
    const idx = item.idx ?? index;
    const select = $("analysisList").querySelector(`select[data-role="analysis-style"][data-idx="${idx}"]`);
    const skipInput = $("analysisList").querySelector(`input[data-role="skip"][data-idx="${idx}"]`);
    return {
      idx,
      text: item.original,
      style: select ? select.value : item.finalStyle,
      style_weights: getAnalysisWeights(idx),
      skip: Boolean(skipInput && skipInput.checked),
    };
  });
}

function syncPlanFromResults(paragraphs) {
  return paragraphs.map((paragraph) => {
    const result = state.chapterResults.find((item) => Number(item.idx) === Number(paragraph.idx));
    if (!result) return paragraph;
    return {
      ...paragraph,
      style: result.style || paragraph.style,
      style_weights: result.style_weights || paragraph.style_weights,
    };
  });
}

function chapterPolishControl() {
  return {
    stopRequested: () => state.chapterStopRequested,
    onRunId: (runId) => state.activeChapterRuns.add(runId),
    onRunDone: (runId) => state.activeChapterRuns.delete(runId),
  };
}

async function stopChapterPolish() {
  if (!state.chapterRunning) return;
  state.chapterStopRequested = true;
  const button = $("stopPolishBtn");
  if (button) {
    button.disabled = true;
    button.textContent = "正在停止...";
  }
  const runIds = Array.from(state.activeChapterRuns || []);
  await Promise.all(runIds.map((runId) => (
    api(`/api/web/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" }).catch(() => null)
  )));
  showToast("正在停止，已完成的段落会保留", "info");
}

async function runChapterPolish(paragraphs, positions) {
  const isSerial = Boolean(state.settings.serial);
  const polishMode = $("chapterPolishMode").value || "normal";
  const memoryId = state.currentWorkId;
  const targetPositions = Array.from(new Set(positions)).sort((a, b) => a - b);
  const targetSet = new Set(targetPositions);
  const configuredConcurrency = Math.max(1, Math.min(8, Number(state.settings.chapterConcurrency || 3)));
  const concurrency = isSerial ? 1 : Math.min(configuredConcurrency, Math.max(targetPositions.length, 1));

  state.chapterPlan = paragraphs;
  state.chapterRunning = true;
  state.chapterStopRequested = false;
  state.activeChapterRuns = new Set();
  $("confirmBar").hidden = true;
  $("analysisList").hidden = true;
  $("chapterWorkEmpty").hidden = true;
  $("chapterResults").hidden = false;
  $("chapterProgress").hidden = false;
  $("stopPolishBtn").textContent = "停止润色";

  const existingByIdx = new Map((state.chapterResults || []).map((item) => [Number(item.idx), item]));
  const results = paragraphs.map((paragraph, position) => {
    const existing = existingByIdx.get(Number(paragraph.idx));
    if (paragraph.skip) {
      return normalizeChapterResult({
        ...(existing || {}),
        idx: paragraph.idx,
        original: paragraph.text,
        polished: paragraph.text,
        style: "保留原文",
        confidence: 1,
        skipped: true,
        status: "skipped",
        error: "",
      });
    }
    if (targetSet.has(position)) {
      return normalizeChapterResult({
        ...(existing || {}),
        idx: paragraph.idx,
        original: paragraph.text,
        style: paragraph.style,
        style_weights: paragraph.style_weights || null,
        polished: "",
        error: "",
        skipped: false,
        status: "queued",
        usage: normalizeUsage(null),
      });
    }
    if (existing) return normalizeChapterResult(existing);
    return normalizeChapterResult({
      idx: paragraph.idx,
      original: paragraph.text,
      polished: "",
      style: paragraph.style,
      style_weights: paragraph.style_weights || null,
      skipped: false,
      status: "pending",
    });
  });
  state.chapterResults = results;
  recalculateChapterUsage();
  renderChapterResults();
  scheduleSaveDraft();

  const total = targetPositions.length;
  let nextTarget = 0;
  let failed = 0;
  const bar = $("chapterProgressBar");
  const status = $("chapterStatus");

  const updateProgress = () => {
    const done = targetPositions.filter((position) => isResultReady(results[position])).length;
    const ratio = total ? done / total : 1;
    bar.style.width = `${Math.max(4, Math.round(ratio * 100))}%`;
    $("chapterMeta").textContent = state.chapterStopRequested
      ? `已停止：完成 ${done}/${total} 段`
      : `正在润色 ${done}/${total} 段${failed ? `（${failed} 段失败）` : ""}`;
    status.textContent = state.chapterStopRequested
      ? `已停止润色，已完成 ${done}/${total} 段`
      : `润色中：已完成 ${done}/${total} 段${failed ? `，${failed} 段失败` : ""}`;
  };

  const consume = async () => {
    while (!state.chapterStopRequested) {
      const position = targetPositions[nextTarget];
      if (position === undefined) return;
      nextTarget += 1;
      const paragraph = paragraphs[position];
      const result = results[position];
      result.status = "running";
      result.error = "";
      renderChapterResults();
      updateProgress();
      scheduleSaveDraft();

      let previousContext = "";
      let previousContextLabel = "";
      if (position > 0) {
        const previousParagraph = paragraphs[position - 1];
        const previousResult = results[position - 1];
        if (isSerial) {
          previousContext = previousResult?.polished || previousParagraph.text || "";
          previousContextLabel = "上文参考（上一段润色稿）";
        } else {
          previousContext = previousParagraph.text || "";
          previousContextLabel = "上文参考（上一段原文，仅核对人物、场景与称谓）";
        }
      }
      try {
        const { draft, repairs, evidence, usage } = await runPolish({
          text: paragraph.text,
          style: paragraph.style,
          styleWeights: paragraph.style_weights,
          polishMode,
          memoryId,
          context: buildChapterContext(previousContext, previousContextLabel),
        }, false, chapterPolishControl());
        result.polished = draft;
        result.style = paragraph.style;
        result.style_weights = paragraph.style_weights || null;
        result.fusion_mode = Boolean(paragraph.style_weights);
        result.confidence = 1;
        result.auto_retried = repairs > 0;
        result.retry_reasons = repairs > 0 ? [`系统自动修复 ${repairs} 次`] : [];
        result.memory_context = extractMemoryContext(evidence, memoryId);
        result.usage = normalizeUsage(usage);
        result.error = "";
        result.status = "success";
      } catch (error) {
        if (error.code === "stopped" || error.code === "cancelled" || state.chapterStopRequested) {
          result.status = "pending";
          result.polished = "";
          result.error = "";
        } else {
          failed += 1;
          result.status = "error";
          result.polished = paragraph.text;
          result.error = friendlyPolishError(error);
          result.error_code = error.code || "";
        }
      }
      recalculateChapterUsage();
      renderChapterResults();
      updateProgress();
      scheduleSaveDraft();
    }
  };

  try {
    await Promise.all(Array.from({ length: concurrency }, () => consume()));
  } finally {
    state.chapterRunning = false;
    const stopped = state.chapterStopRequested;
    results.forEach((item) => {
      if (resultStatus(item) === "queued") {
        item.status = "pending";
        item.polished = "";
        item.error = "";
      }
    });
    state.chapterStopRequested = false;
    state.chapterResults = results;
    renderChapterResults();
    updateProgress();
    const readyCount = results.filter(isResultReady).length;
    const pendingCount = results.filter((item) => resultStatus(item) === "pending").length;
    const failedCount = results.filter((item) => resultStatus(item) === "error").length;
    if (stopped) {
      status.textContent = `已停止：完成 ${readyCount}/${paragraphs.length} 段，未处理 ${pendingCount} 段。可以点「继续润色未完成段」或直接保存已完成内容。`;
      $("chapterMeta").textContent = `已停止 · 已完成 ${readyCount}/${paragraphs.length} 段${pendingCount ? ` · 未处理 ${pendingCount} 段` : ""}`;
      showToast("已停止润色，已完成的内容已保留", "warn");
    } else if (failedCount) {
      status.textContent = `润色完成，${failedCount} 段失败，可点「重试全部失败段」重试。`;
      $("chapterMeta").textContent = `共 ${paragraphs.length} 段${failedCount ? `，${failedCount} 段失败` : ""}`;
      showToast("部分段落润色失败，可一键重试", "warn");
    } else {
      status.textContent = "润色完成，可逐段检查并修改，确认后保存到作品。";
      $("chapterMeta").textContent = `共 ${paragraphs.length} 段，全部完成`;
      showToast("整章润色完成", "success");
    }
    bar.style.width = `${Math.max(4, Math.round(readyCount / Math.max(paragraphs.length, 1) * 100))}%`;
    const hasReady = results.some(isResultReady);
    $("saveChapterBar").hidden = !hasReady;
    $("downloadBtn").disabled = !hasReady;
    $("copyResultBtn").disabled = !hasReady;
    renderChapterUsageSummary();
    updateChapterRunBar();
    scheduleSaveDraft();
    const historyStatus = stopped ? "stopped" : (failedCount ? "partial" : "success");
    persistChapterHistory(historyStatus);
    setTimeout(() => { $("chapterProgress").hidden = true; }, 800);
  }
}

async function confirmChapter() {
  if (polishBlocked()) {
    showToast(polishBlockedMessage(), "warn");
    return;
  }
  if (!state.analysisResults.length) return showToast("请先执行段落分析", "warn");
  if (!state.enabledStyles.length) return showToast("请先勾选至少一个风格", "warn");

  const paragraphs = buildChapterParagraphsFromAnalysis();
  const targetPositions = paragraphs
    .map((paragraph, position) => (paragraph.skip ? -1 : position))
    .filter((position) => position >= 0);
  if (!targetPositions.length) return showToast("所有段落都勾选了「本段不改」，没有需要润色的段落", "warn");
  if (paragraphs.length > 80) {
    const ok = await confirmAction(
      "长章节提醒",
      `这一章有 ${paragraphs.length} 段，超过 80 段，系统会自动分批处理（同时最多 ${state.settings.serial ? 1 : Math.max(1, Math.min(8, Number(state.settings.chapterConcurrency || 3)))} 段）。耗时会更长，确定继续吗？`,
      { confirmText: "继续润色" },
    );
    if (!ok) return;
  }

  const button = $("confirmBtn");
  const status = $("chapterStatus");
  setLoading(button, true, state.settings.serial ? "逐段润色中..." : "批量润色中...");
  try {
    try {
      const check = await api(`/api/usage/chapter-check?paragraphs=${targetPositions.length}`);
      if (!check.ok) {
        const ok = await confirmAction("额度提醒", `${check.message}\n\n仍然开始润色吗？`, { confirmText: "仍然开始" });
        if (!ok) {
          status.textContent = "已取消：额度可能不够，请先调整额度或减少段落";
          return;
        }
      } else {
        status.textContent = `${check.message}，准备开始...`;
      }
    } catch (_) {
      // 额度检查失败不阻塞正常润色
    }
    $("saveChapterBar").hidden = true;
    $("chapterResults").hidden = false;
    $("chapterResults").innerHTML = `<div class="empty-state">${
      state.settings.serial
        ? "正在逐段生成，请稍候..."
        : `正在同时润色多段（最多同时 ${Math.max(1, Math.min(8, Number(state.settings.chapterConcurrency || 3)))} 段），请稍候...`
    }</div>`;
    $("chapterProgress").hidden = false;
    $("chapterProgressBar").style.width = "4%";
    await runChapterPolish(paragraphs, targetPositions);
  } finally {
    setLoading(button, false);
    applyConfigGate();
  }
}

async function retryFailedChapter() {
  if (state.chapterRunning) return;
  if (polishBlocked()) {
    showToast(polishBlockedMessage(), "warn");
    return;
  }
  const basePlan = state.chapterPlan && state.chapterPlan.length
    ? state.chapterPlan
    : buildChapterParagraphsFromAnalysis();
  const paragraphs = syncPlanFromResults(basePlan);
  if (!paragraphs.length) return showToast("没有可重试的段落", "warn");
  const positions = [];
  paragraphs.forEach((paragraph, position) => {
    const result = state.chapterResults.find((item) => Number(item.idx) === Number(paragraph.idx));
    if (result && resultStatus(result) === "error") positions.push(position);
  });
  if (!positions.length) return showToast("没有失败的段落", "info");
  await runChapterPolish(paragraphs, positions);
}

async function continuePendingChapter() {
  if (state.chapterRunning) return;
  if (polishBlocked()) {
    showToast(polishBlockedMessage(), "warn");
    return;
  }
  const basePlan = state.chapterPlan && state.chapterPlan.length
    ? state.chapterPlan
    : buildChapterParagraphsFromAnalysis();
  const paragraphs = syncPlanFromResults(basePlan);
  if (!paragraphs.length) return showToast("没有可继续的段落", "warn");
  const positions = [];
  paragraphs.forEach((paragraph, position) => {
    const result = state.chapterResults.find((item) => Number(item.idx) === Number(paragraph.idx));
    if (!result || resultStatus(result) === "pending") positions.push(position);
  });
  if (!positions.length) return showToast("没有未处理的段落", "info");
  await runChapterPolish(paragraphs, positions);
}

function getPreviousParagraphContext(idx) {
  const position = state.chapterResults.findIndex((item) => item.idx === idx);
  if (position <= 0) return "";
  const previous = state.chapterResults[position - 1];
  const isSerial = Boolean(state.settings.serial);
  return String((isSerial ? (previous.polished || previous.original) : previous.original) || "");
}

async function rewriteParagraph(index, button) {
  const result = findChapterResult(index);
  if (!result) return;
  if (polishBlocked()) {
    showToast(polishBlockedMessage(), "warn");
    return;
  }
  const select = $("chapterResults").querySelector(`select[data-role="result-style"][data-idx="${index}"]`);
  const forcedStyle = select?.value || result.style || state.enabledStyles[0] || state.styles[0];
  if (!forcedStyle) return showToast("请先选择主风格", "warn");
  const preservedWeights = hasFusionWeights(result) ? result.style_weights : null;
  button.disabled = true;
  button.textContent = "生成中...";
  try {
    const previousContext = getPreviousParagraphContext(index);
    const isSerial = Boolean(state.settings.serial);
    const { draft, repairs, evidence, usage } = await runPolish({
      text: result.original,
      style: forcedStyle,
      styleWeights: preservedWeights,
      polishMode: $("chapterPolishMode").value || "normal",
      memoryId: state.currentWorkId,
      context: buildChapterContext(previousContext, isSerial ? "上文参考（上一段润色稿）" : "上文参考（上一段原文，仅核对人物、场景与称谓）"),
    });
    const position = state.chapterResults.findIndex((item) => item.idx === index);
    const next = {
      ...result, polished: draft, style: forcedStyle, style_weights: preservedWeights,
      fusion_mode: Boolean(preservedWeights), confidence: 1, error: "", status: "success",
      auto_retried: repairs > 0, retry_reasons: repairs > 0 ? [`系统自动修复 ${repairs} 次`] : [],
      memory_context: extractMemoryContext(evidence, state.currentWorkId),
      usage: normalizeUsage(usage),
    };
    if (position >= 0) state.chapterResults[position] = next;
    recalculateChapterUsage();
    renderChapterResults();
    scheduleSaveDraft();
    const hasOtherFailures = state.chapterResults.some((item) => resultStatus(item) === "error");
    persistChapterHistory(hasOtherFailures ? "partial" : "success");
    showToast(preservedWeights ? `本段已按【${forcedStyle}】+ 融合权重重新生成` : `本段已按【${forcedStyle}】重新生成`, "success");
  } catch (error) {
    button.disabled = false;
    button.textContent = resultStatus(result) === "pending" ? "润色本段" : "重新生成";
    applyConfigGate();
    showToast(friendlyPolishError(error), "error");
  }
}

function clearParagraphFusion(idx) {
  const result = findChapterResult(idx);
  if (!result) return;
  result.style_weights = null;
  result.fusion_mode = false;
  renderChapterResults();
  scheduleSaveDraft();
  showToast("已清空多风格融合，现在可以直接选择主风格", "success");
}

/* ---------------- 融合编辑器 ---------------- */
function openFusionEditor(idx) {
  const result = findChapterResult(idx);
  if (!result) return;
  const enabled = state.enabledStyles.length ? state.enabledStyles : state.styles;
  const existing = {};
  Object.entries(result.style_weights || {}).forEach(([style, weight]) => {
    if (enabled.includes(style) && Number(weight) > 0) existing[style] = Number(weight);
  });
  state.fusionEditorIdx = idx;
  const keys = Object.keys(existing);
  if (keys.length >= 2) {
    const total = keys.reduce((sum, style) => sum + existing[style], 0);
    state.fusionEditorWeights = {};
    keys.forEach((style) => { state.fusionEditorWeights[style] = Math.round(existing[style] / total * 100); });
    const diff = 100 - Object.values(state.fusionEditorWeights).reduce((a, b) => a + b, 0);
    if (diff !== 0) state.fusionEditorWeights[keys[0]] = Math.max(0, state.fusionEditorWeights[keys[0]] + diff);
  } else {
    const primary = enabled.includes(result.style) ? result.style : enabled[0];
    state.fusionEditorWeights = primary ? { [primary]: 100 } : {};
  }
  renderFusionEditor();
  $("fusionEditorOverlay").hidden = false;
}

function renderFusionEditor() {
  const enabled = state.enabledStyles.length ? state.enabledStyles : state.styles;
  $("fusionEditorPicker").innerHTML = enabled.map((style) => `
    <label class="style-option ${state.fusionEditorWeights[style] !== undefined ? "selected" : ""}">
      <input type="checkbox" data-role="fusion-editor-style" value="${escapeHtml(style)}" ${state.fusionEditorWeights[style] !== undefined ? "checked" : ""} />
      <span>${escapeHtml(style)}</span>
    </label>
  `).join("");
  renderFusionEditorSliders();
}

function getSelectedFusionEditorStyles() {
  return Array.from($("fusionEditorPicker").querySelectorAll("input:checked")).map((input) => input.value);
}

function renderFusionEditorSliders() {
  const selected = getSelectedFusionEditorStyles();
  const panel = $("fusionEditorWeights");
  const container = $("fusionEditorSliders");
  if (selected.length < 2) {
    panel.hidden = true;
    container.innerHTML = "";
    $("fusionEditorTotal").textContent = "0%";
    return;
  }
  const base = Math.floor(100 / selected.length);
  selected.forEach((style, index) => {
    if (state.fusionEditorWeights[style] === undefined) {
      state.fusionEditorWeights[style] = index === 0 ? 100 - base * (selected.length - 1) : base;
    }
  });
  Object.keys(state.fusionEditorWeights).forEach((style) => {
    if (!selected.includes(style)) delete state.fusionEditorWeights[style];
  });
  panel.hidden = false;
  container.innerHTML = selected.map((style) => `
    <div class="weight-row">
      <span title="${escapeHtml(style)}">${escapeHtml(style)}</span>
      <input type="range" min="0" max="100" step="1" value="${state.fusionEditorWeights[style]}" data-role="fusion-editor-weight" data-style="${escapeHtml(style)}" />
      <span class="weight-value" data-fusion-value="${escapeHtml(style)}">${state.fusionEditorWeights[style]}%</span>
    </div>
  `).join("");
  $("fusionEditorTotal").textContent = "100%";
}

function closeFusionEditor() {
  $("fusionEditorOverlay").hidden = true;
  state.fusionEditorIdx = null;
  state.fusionEditorWeights = {};
}

function confirmFusionEditor() {
  const result = findChapterResult(state.fusionEditorIdx);
  if (!result) return closeFusionEditor();
  const selected = getSelectedFusionEditorStyles();
  if (selected.length < 2) {
    result.style_weights = null;
    result.fusion_mode = false;
    closeFusionEditor();
    renderChapterResults();
    scheduleSaveDraft();
    showToast("已清空融合权重，重新生成将使用单风格", "success");
    return;
  }
  const total = selected.reduce((sum, style) => sum + Number(state.fusionEditorWeights[style] || 0), 0);
  if (total <= 0) return showToast("权重总和必须大于 0", "warn");
  const normalized = {};
  selected.forEach((style) => { normalized[style] = Number(state.fusionEditorWeights[style] || 0) / total; });
  const primary = Object.entries(normalized).sort((a, b) => b[1] - a[1])[0][0];
  result.style_weights = normalized;
  result.style = primary;
  result.fusion_mode = true;
  closeFusionEditor();
  renderChapterResults();
  scheduleSaveDraft();
  showToast(`融合比例已更新：${formatStyleWeightsLabel(normalized)}`, "success");
}

/* ---------------- 结果导出与保存 ---------------- */
function collectChapterFinalText() {
  return [...state.chapterResults]
    .filter((item) => isResultReady(item))
    .sort((a, b) => a.idx - b.idx)
    .map((item) => (item.skipped ? item.original : (item.polished || item.original)))
    .join("\n\n");
}

function buildChapterHistoryPayload(status = "success") {
  const work = state.works.find((item) => item.id === state.currentWorkId);
  const results = state.chapterResults || [];
  const successCount = results.filter((item) => resultStatus(item) === "success").length;
  const failedCount = results.filter((item) => resultStatus(item) === "error").length;
  const skippedCount = results.filter((item) => resultStatus(item) === "skipped").length;
  const styles = Array.from(new Set(results.map((item) => item.style).filter(Boolean)));
  const paragraphs = results.map((item, index) => ({
    idx: item.idx ?? index,
    original: item.original || "",
    polished: item.skipped ? (item.original || "") : (item.polished || item.original || ""),
    style: item.style || "",
    style_weights: item.style_weights || null,
    skipped: Boolean(item.skipped),
    status: resultStatus(item),
    error: item.error || "",
    usage: normalizeUsage(item.usage),
    memory_context: item.memory_context || [],
  }));
  return {
    work_id: state.currentWorkId || "",
    work_name: work?.name || "未命名作品",
    style: styles.length > 1 ? "多风格" : (styles[0] || ""),
    polish_mode: $("chapterPolishMode").value || "normal",
    status,
    total_paragraphs: results.length,
    success_count: successCount,
    failed_count: failedCount,
    skipped_count: skippedCount,
    usage: normalizeUsage(state.chapterUsage),
    paragraphs,
  };
}

async function persistChapterHistory(status = "success") {
  if (!state.currentWorkId || !state.chapterResults.length) return null;
  const payload = buildChapterHistoryPayload(status);
  try {
    let data;
    if (state.chapterHistoryId) {
      try {
        data = await api(`/api/history/${state.chapterHistoryId}`, { method: "PUT", body: JSON.stringify(payload) });
      } catch (_) {
        state.chapterHistoryId = null;
        data = await api("/api/history", { method: "POST", body: JSON.stringify(payload) });
      }
    } else {
      data = await api("/api/history", { method: "POST", body: JSON.stringify(payload) });
    }
    if (data?.item?.id) state.chapterHistoryId = data.item.id;
    return data?.item || null;
  } catch (_) {
    // 历史快照保存失败不影响当前润色结果
    return null;
  }
}

function copyChapterResult() {
  const text = collectChapterFinalText();
  if (!text) return;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => showToast("已复制全文", "success")).catch(() => showToast("复制失败", "error"));
  } else {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    document.body.appendChild(textarea);
    textarea.select();
    document.execCommand("copy");
    textarea.remove();
    showToast("已复制全文", "success");
  }
}

function downloadChapterResult() {
  const text = collectChapterFinalText();
  if (!text) return;
  const work = state.works.find((item) => item.id === state.currentWorkId);
  downloadText(`${work?.name || "作品"}_润色章节.txt`, text);
}

function openSaveChapterModal(defaultTitle) {
  return new Promise((resolve) => {
    saveChapterResolve = resolve;
    $("saveChapterTitleInput").value = defaultTitle;
    const newRadio = document.querySelector('input[name="saveChapterMode"][value="new"]');
    if (newRadio) newRadio.checked = true;
    const target = $("saveChapterTarget");
    target.innerHTML = state.chapters.map((chapter) => (
      `<option value="${chapter.id}">${escapeHtml(chapter.title || "未命名章节")}（${Number(chapter.word_count || 0)} 字）</option>`
    )).join("");
    const hasChapters = state.chapters.length > 0;
    const overwriteRadio = document.querySelector('input[name="saveChapterMode"][value="overwrite"]');
    if (overwriteRadio) overwriteRadio.disabled = !hasChapters;
    target.hidden = true;
    $("saveChapterOverwriteHint").hidden = true;
    $("saveChapterInfo").textContent = hasChapters
      ? "可以选择「覆盖已有章节」替换之前保存过的章节；覆盖前会再确认一次。"
      : "还没有已保存章节，这次会另存为新章节。";
    $("saveChapterOverlay").hidden = false;
    document.body.style.overflow = "hidden";
    setTimeout(() => $("saveChapterTitleInput").focus(), 20);
  });
}

function closeSaveChapterModal(value = null) {
  $("saveChapterOverlay").hidden = true;
  document.body.style.overflow = "";
  const resolve = saveChapterResolve;
  saveChapterResolve = null;
  if (resolve) resolve(value);
}

async function saveChapterToWork() {
  if (!state.currentWorkId) return showToast("请先进入一部作品", "warn");
  if (!state.chapterResults.length) return showToast("还没有润色结果", "warn");
  const content = collectChapterFinalText().trim();
  if (!content) return showToast("还没有已完成的段落可以保存，请先润色或继续润色", "warn");
  const work = state.works.find((item) => item.id === state.currentWorkId);
  const defaultTitle = `第${Number(work?.chapter_count || 0) + 1}章`;
  const choice = await openSaveChapterModal(defaultTitle);
  if (!choice) return;
  const trimmed = String(choice.title || "").trim();
  if (!trimmed) return showToast("章节标题不能为空", "warn");
  if (choice.mode === "overwrite") {
    const target = state.chapters.find((chapter) => Number(chapter.id) === Number(choice.chapterId));
    if (!target) return showToast("请选择要覆盖的章节", "warn");
    const confirmed = await confirmAction(
      "覆盖已有章节",
      `确认用当前内容覆盖章节「${target.title}」？原来的正文会被替换，无法恢复。`,
      { confirmText: "确认覆盖", danger: true },
    );
    if (!confirmed) return;
  }
  const button = $("saveChapterBtn");
  setLoading(button, true, "保存中...");
  try {
    let result;
    if (choice.mode === "overwrite") {
      result = await api(`/api/memory/chapters/${choice.chapterId}`, {
        method: "PUT",
        body: JSON.stringify({ title: trimmed, content }),
      });
    } else {
      result = await api("/api/memory/chapters/save", {
        method: "POST",
        body: JSON.stringify({ mem_id: state.currentWorkId, title: trimmed, content }),
      });
    }
    showToast(result.message || "已保存到作品", "success");
    persistChapterHistory(state.chapterResults.some((item) => resultStatus(item) === "error") ? "partial" : "success");
    clearChapterDraft(state.currentWorkId);
    await loadChapters();
    await loadWorks();
    renderWorkHeader();
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
    applyConfigGate();
  }
}

/* ---------------- 最近润色历史 ---------------- */
const HISTORY_STATUS_LABELS = {
  success: "完成",
  partial: "部分失败",
  stopped: "已停止",
  failed: "失败",
};

function historyTextFromItem(item) {
  return [...(item.paragraphs || [])]
    .filter((entry) => ["success", "error", "skipped"].includes(entry.status) || entry.polished)
    .sort((a, b) => Number(a.idx || 0) - Number(b.idx || 0))
    .map((entry) => entry.polished || entry.original || "")
    .filter(Boolean)
    .join("\n\n");
}

async function loadHistory() {
  const filter = $("historyWorkFilter");
  if (filter) {
    const current = filter.value;
    filter.innerHTML = `<option value="">全部作品</option>` + (state.works || []).map((work) => (
      `<option value="${escapeHtml(work.id)}">${escapeHtml(work.name || work.id)}</option>`
    )).join("");
    filter.value = current;
  }
  const workId = filter?.value || "";
  const container = $("historyList");
  if (container) container.innerHTML = `<div class="empty-state small">正在读取最近润色记录...</div>`;
  try {
    const query = workId ? `?work_id=${encodeURIComponent(workId)}` : "";
    const data = await api(`/api/history${query}`);
    state.historyItems = data.items || [];
    renderHistoryList();
  } catch (error) {
    if (container) container.innerHTML = `<div class="empty-state small">读取历史记录失败：${escapeHtml(describeError(error).message)}</div>`;
  }
}

function renderHistoryList() {
  const container = $("historyList");
  if (!container) return;
  const items = state.historyItems || [];
  if (!items.length) {
    container.innerHTML = `<div class="empty-state small">还没有润色记录。完成一次整章润色后，这里会出现可恢复的结果。</div>`;
    return;
  }
  container.innerHTML = items.map((item) => {
    const statusLabel = HISTORY_STATUS_LABELS[item.status] || item.status || "完成";
    return `
      <article class="history-item" data-history-id="${item.id}">
        <div class="history-item-main">
          <div class="history-item-title">
            <strong>${escapeHtml(item.work_name || "未命名作品")}</strong>
            <span class="status-chip status-${item.status === "success" ? "success" : item.status === "failed" ? "error" : "queued"}">${escapeHtml(statusLabel)}</span>
          </div>
          <div class="history-item-meta muted small">
            ${escapeHtml(formatTime(item.created_at))} · 风格：${escapeHtml(item.style || "未记录")} · 共 ${Number(item.total_paragraphs || 0)} 段 · 成功 ${Number(item.success_count || 0)} · 失败 ${Number(item.failed_count || 0)} · 跳过 ${Number(item.skipped_count || 0)} · 用量 ${Number(item.total_tokens || 0).toLocaleString()} Token
          </div>
        </div>
        <div class="head-actions">
          <button type="button" class="btn primary small-btn" data-history-action="view" data-history-id="${item.id}">查看结果</button>
          <button type="button" class="btn ghost small-btn" data-history-action="copy" data-history-id="${item.id}">复制</button>
          <button type="button" class="btn ghost small-btn" data-history-action="export" data-history-id="${item.id}">导出</button>
          <button type="button" class="btn ghost danger small-btn" data-history-action="delete" data-history-id="${item.id}">删除</button>
        </div>
      </article>
    `;
  }).join("");
}

async function fetchHistoryDetail(historyId) {
  if (state.historyDetail && Number(state.historyDetail.id) === Number(historyId)) return state.historyDetail;
  const data = await api(`/api/history/${historyId}`);
  return data.item;
}

async function openHistoryDetail(historyId) {
  try {
    const item = await fetchHistoryDetail(historyId);
    state.historyDetail = item;
    $("historyDetailTitle").textContent = `${item.work_name || "未命名作品"} · ${HISTORY_STATUS_LABELS[item.status] || item.status || "完成"}`;
    $("historyDetailMeta").textContent = `${formatTime(item.created_at)} · 风格：${item.style || "未记录"} · 共 ${item.total_paragraphs || 0} 段 · 用量 ${Number(item.total_tokens || 0).toLocaleString()} Token`;
    const paragraphs = [...(item.paragraphs || [])].sort((a, b) => Number(a.idx || 0) - Number(b.idx || 0));
    $("historyDetailContent").innerHTML = paragraphs.length
      ? paragraphs.map((entry) => {
        const status = entry.status || "success";
        const label = CHAPTER_STATUS_LABELS[status] || status;
        const original = entry.original || "";
        const polished = entry.polished || original;
        const changed = original !== polished;
        return `
          <article class="history-paragraph">
            <div class="result-item-head">
              <h4>第 ${Number(entry.idx || 0) + 1} 段</h4>
              <div class="head-actions">
                <span class="status-chip status-${escapeHtml(status)}">${escapeHtml(label)}</span>
                <span class="muted small">${escapeHtml(wordCountChangeLabel(original, polished))}</span>
              </div>
            </div>
            ${changed ? `<div class="diff-panes">${buildDiffPanesHtml(original, polished)}</div>` : `<div class="original-text">${escapeHtml(polished)}</div>`}
            ${entry.error ? `<p class="small" style="color:var(--danger)">本段失败：${escapeHtml(entry.error)}</p>` : ""}
          </article>
        `;
      }).join("")
      : `<div class="empty-state small">这次记录没有可显示的段落内容。</div>`;
    $("historyDetailOverlay").hidden = false;
    document.body.style.overflow = "hidden";
  } catch (error) {
    showError(error);
  }
}

function closeHistoryDetail() {
  $("historyDetailOverlay").hidden = true;
  document.body.style.overflow = "";
}

async function copyHistoryItem(historyId) {
  try {
    const item = await fetchHistoryDetail(historyId);
    const text = historyTextFromItem(item);
    if (!text) return showToast("这次记录没有可复制的润色结果", "warn");
    copyTextToClipboard(text, "已复制这次润色结果");
  } catch (error) {
    showError(error);
  }
}

async function exportHistoryItem(historyId) {
  try {
    const item = await fetchHistoryDetail(historyId);
    const text = historyTextFromItem(item);
    if (!text) return showToast("这次记录没有可导出的润色结果", "warn");
    const safe = String(item.work_name || "作品").replace(/[<>:"/\\|?*]/g, "_");
    downloadText(`${safe}_润色记录_${String(item.id)}.txt`, text);
    showToast("已导出 TXT", "success");
  } catch (error) {
    showError(error);
  }
}

async function deleteHistoryItem(historyId) {
  const ok = await confirmAction("删除历史记录", "确认删除这条润色记录？删除后无法恢复，但不会影响已保存章节。", { danger: true, confirmText: "确认删除" });
  if (!ok) return;
  try {
    await api(`/api/history/${historyId}`, { method: "DELETE" });
    if (state.historyDetail && Number(state.historyDetail.id) === Number(historyId)) {
      state.historyDetail = null;
      closeHistoryDetail();
    }
    if (Number(state.chapterHistoryId) === Number(historyId)) state.chapterHistoryId = null;
    showToast("历史记录已删除", "success");
    await loadHistory();
  } catch (error) {
    showError(error);
  }
}

/* ---------------- 风格库左右布局 ---------------- */
async function loadStylesPage() {
  await loadStyles();
  renderStylesList();
  if (state.detailStyle && state.styleStats.some((item) => item.name === state.detailStyle)) {
    await openStyleDetail(state.detailStyle);
  } else if (state.detailStyle) {
    state.detailStyle = "";
    $("styleDetailCard").hidden = true;
    $("stylePlaceholder").hidden = false;
  } else if (state.styles.length && $("styleWizard").hidden && $("styleDetailCard").hidden) {
    await openStyleDetail(state.styles[0]);
  }
}

function renderStylesList() {
  const allStats = state.styleStats || [];
  const showHidden = Boolean($("showHiddenStyles")?.checked);
  const hiddenCount = allStats.filter((item) => item.hidden).length;
  const total = allStats.reduce((sum, item) => sum + Number(item.count || 0), 0);
  $("styleTotalBadge").textContent = `${allStats.length - hiddenCount} 个风格${hiddenCount ? `（${hiddenCount} 个已停用）` : ""} · ${total} 条文段`;
  const list = $("stylesList");
  const visibleStats = allStats.filter((item) => showHidden || !item.hidden);
  if (!visibleStats.length) {
    list.innerHTML = `<div class="empty-state small">${allStats.length ? "风格都已停用，勾选上方「显示已停用风格」可查看。" : "还没有风格，点击右上角「新建风格」创建。"}</div>`;
    return;
  }
  list.innerHTML = visibleStats.map((item) => {
    const style = item.name;
    return `
      <button type="button" class="style-list-item ${state.detailStyle === style ? "active" : ""}" data-style="${escapeHtml(style)}">
        <span class="style-name">${escapeHtml(style)}${item.hidden ? ' <span class="muted small">（已停用）</span>' : ""}</span>
        <span class="style-count">${Number(item.count || 0)} 条</span>
      </button>
    `;
  }).join("");
}

function showStyleRight(target) {
  $("stylePlaceholder").hidden = target !== "placeholder";
  $("styleWizard").hidden = target !== "wizard";
  $("styleDetailCard").hidden = target !== "detail";
}

function openStyleWizard(mode = "new", style = "") {
  stopAgentPolling();
  stopFullImportPolling();
  state.fullImportJobId = null;
  state.agentJobId = null;
  state.agentJob = null;
  state.candidates = [];
  state.screenMeta = null;
  state.screenMode = "reference";
  showStyleRight("wizard");
  $("styleWizard").hidden = false;
  document.querySelectorAll('input[name="styleMode"]').forEach((radio) => {
    radio.checked = radio.value === mode;
  });
  updateStyleModeFields();
  setWizardTab("reference");
  if (style) $("existingStyleSelect").value = style;
  $("screenResultsCard").hidden = true;
  $("agentProgressCard").hidden = true;
  $("fullImportProgressCard").hidden = true;
  $("fullImportStatus").textContent = "";
  $("fullImportFile").value = "";
  $("fullImportFileName").textContent = "选择整本小说 TXT（支持 5MB 以上，最大 50MB）";
  $("fullImportErrorBox").hidden = true;
  $("retryFullImportBtn").hidden = true;
  $("fullImportResumeBox").hidden = true;
  $("agentErrorBox").hidden = true;
  $("screenStatus").textContent = "";
  $("agentScreenStatus").textContent = "";
  $("styleWizard").scrollIntoView({ behavior: "smooth", block: "start" });
}

const WIZARD_MODE_HINTS = {
  reference: "适合：你手头有一段很喜欢的文字，想照着它的文风，从一本书里挑出相似片段。",
  agent: "适合：你说得出想要什么样的文段（比如诙谐日常对话），让 AI 从一本书里帮你挑。",
  full: "适合：想把整本小说都收进风格库，最省事；文件大时处理时间会更长，页面会显示进度。",
};

function setWizardTab(tab) {
  document.querySelectorAll(".wizard-tab").forEach((button) => {
    button.classList.toggle("active", button.dataset.wizardTab === tab);
  });
  $("wizardReferencePanel").hidden = tab !== "reference";
  $("wizardAgentPanel").hidden = tab !== "agent";
  $("wizardFullPanel").hidden = tab !== "full";
  if ($("wizardModeHint")) $("wizardModeHint").textContent = WIZARD_MODE_HINTS[tab] || "";
  if (tab === "full" && !state.fullImportJobId) resumeFullImportIfAny();
}

function updateStyleModeFields() {
  const mode = document.querySelector('input[name="styleMode"]:checked')?.value || "new";
  $("newStyleFields").hidden = mode !== "new";
  $("existingStyleFields").hidden = mode !== "existing";
  $("referenceTextField").hidden = mode !== "new";
  $("existingStyleSelect").innerHTML = state.styles.map((style) => `<option value="${escapeHtml(style)}">${escapeHtml(style)}</option>`).join("");
  if (state.detailStyle) $("existingStyleSelect").value = state.detailStyle;
}

async function startScreen() {
  const mode = document.querySelector('input[name="styleMode"]:checked')?.value || "new";
  const styleName = mode === "new" ? $("styleNameInput").value.trim() : $("existingStyleSelect").value;
  if (!styleName) return showToast("请填写或选择风格名称", "warn");
  const fileInput = $("styleSourceFile");
  if (!fileInput.files || !fileInput.files[0]) return showToast("请先选择要上传的 TXT 文件", "warn");
  const referenceText = mode === "new" ? $("referenceTextInput").value.trim() : "";
  if (mode === "new" && !referenceText) return showToast("创建新风格时，请粘贴一小段参考范文", "warn");

  stopAgentPolling();
  state.agentJobId = null;
  $("agentProgressCard").hidden = true;
  const form = new FormData();
  form.append("file", fileInput.files[0]);
  form.append("style_name", styleName);
  form.append("reference_text", referenceText);
  form.append("threshold", $("screenThreshold").value || "0.65");
  form.append("min_length", $("screenMinLength").value || "100");
  form.append("top_n", $("screenTopN").value || "200");
  const button = $("startScreenBtn");
  setLoading(button, true, "筛选片段中...");
  $("screenStatus").textContent = "正在读取文件并挑选风格相似的片段，请稍候...";
  try {
    const data = await api("/api/library/screen", { method: "POST", body: form });
    state.screenMode = "reference";
    state.candidates = (data.candidates || []).map((item) => ({ ...item, checked: true }));
    state.screenMeta = {
      styleName,
      source_file: data.source_file || fileInput.files[0].name,
      batch_id: data.batch_id,
      summary: null,
    };
    renderScreenResults();
    $("screenStatus").textContent = `筛选完成，找到 ${state.candidates.length} 条候选片段。`;
    if (!state.candidates.length) showToast("没有找到足够相似的片段，可以换一段参考范文或放宽筛选参数", "warn");
  } catch (error) {
    $("screenStatus").textContent = "筛选失败";
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

/* ---------------- 按需求智能筛选 ---------------- */
function stopAgentPolling() {
  if (state.agentPollTimer) {
    clearTimeout(state.agentPollTimer);
    state.agentPollTimer = null;
  }
  const button = $("startAgentScreenBtn");
  if (button && button.disabled) setLoading(button, false);
}

const AGENT_JOB_KEY = "novel_polisher_agent_job";

function saveAgentJob(jobId, styleName) {
  try {
    localStorage.setItem(AGENT_JOB_KEY, JSON.stringify({ job_id: jobId, style_name: styleName }));
  } catch (_) {
    // localStorage 不可用时不影响后台任务
  }
}

function clearAgentJob() {
  try {
    localStorage.removeItem(AGENT_JOB_KEY);
  } catch (_) {
    // 忽略
  }
}

async function resumeAgentJobIfAny() {
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem(AGENT_JOB_KEY) || "null");
  } catch (_) {
    saved = null;
  }
  if (!saved || !saved.job_id) return;
  try {
    const job = await api(`/api/library/agent-screen/${encodeURIComponent(saved.job_id)}`);
    if (!job || (job.status !== "queued" && job.status !== "running")) {
      clearAgentJob();
      if (job && job.status === "done") {
        await loadStyles();
        return;
      }
      switchTab("styles");
      openStyleWizard("new");
      $("styleNameInput").value = job?.style_name || saved.style_name || "";
      updateStyleModeFields();
      setWizardTab("agent");
      $("agentProgressCard").hidden = false;
      $("agentErrorBox").hidden = false;
      $("agentErrorBox").innerHTML = `<strong>上次智能筛选未完成：${escapeHtml(job?.error || "任务已中断。")}</strong><span>下一步：重新选择 TXT 文件并点「开始智能筛选」，已入库的数据不受影响。</span>`;
      return;
    }
    switchTab("styles");
    openStyleWizard("new");
    $("styleNameInput").value = job.style_name || saved.style_name || "";
    updateStyleModeFields();
    state.agentJobId = job.job_id;
    $("agentProgressCard").hidden = false;
    renderAgentProgress(job);
    setWizardTab("agent");
    pollAgentJob(job.job_id);
  } catch (_) {
    clearAgentJob();
    switchTab("styles");
    openStyleWizard("new");
    $("styleNameInput").value = saved.style_name || "";
    updateStyleModeFields();
    setWizardTab("agent");
    $("agentProgressCard").hidden = false;
    $("agentErrorBox").hidden = false;
    $("agentErrorBox").innerHTML = `<strong>上次智能筛选任务已找不到，可能服务重启过。</strong><span>下一步：重新选择 TXT 文件并点「开始智能筛选」。</span>`;
  }
}

function stepStatusLabel(status) {
  if (status === "running") return "进行中...";
  if (status === "pending") return "等待中";
  if (status === "skipped") return "已跳过";
  if (status === "error") return "失败";
  return "";
}

async function startAgentScreen() {
  const mode = document.querySelector('input[name="styleMode"]:checked')?.value || "new";
  const styleName = mode === "new" ? $("styleNameInput").value.trim() : $("existingStyleSelect").value;
  if (!styleName) return showToast("请填写或选择风格名称", "warn");
  const requirement = $("agentRequirementInput").value.trim();
  if (!requirement) return showToast("请用一句话说明想要什么样的文段", "warn");
  const fileInput = $("agentSourceFile");
  if (!fileInput.files || !fileInput.files[0]) return showToast("请先选择要上传的 TXT 文件", "warn");
  const targetCount = Number($("agentTargetCount").value || 100);
  if (!Number.isInteger(targetCount) || targetCount < 1 || targetCount > 300) {
    return showToast("目标条数应在 1 到 300 之间", "warn");
  }

  const form = new FormData();
  form.append("file", fileInput.files[0]);
  form.append("style_name", styleName);
  form.append("requirement", requirement);
  form.append("target_count", String(targetCount));

  stopAgentPolling();
  const button = $("startAgentScreenBtn");
  setLoading(button, true, "启动中...");
  $("agentScreenStatus").textContent = "正在上传并启动筛选任务...";
  $("screenResultsCard").hidden = true;
  $("agentProgressCard").hidden = false;
  state.candidates = [];
  state.screenMeta = null;
  state.screenMode = "agent";
  state.agentJob = null;
  state.agentJobId = null;
  $("agentStepsList").innerHTML = "";
  $("agentLogBox").innerHTML = "";
  $("agentCriteriaBox").hidden = true;
  $("agentErrorBox").hidden = true;
  $("agentProgressBar").style.width = "0%";
  $("agentProgressPercent").textContent = "0%";
  $("agentProgressMeta").textContent = "任务已提交，等待开始...";

  try {
    const data = await api("/api/library/agent-screen", { method: "POST", body: form });
    state.agentJobId = data.job_id;
    saveAgentJob(data.job_id, styleName);
    $("agentScreenStatus").textContent = "智能筛选进行中，可以留在本页查看进度...";
    state.agentPollTimer = setTimeout(() => pollAgentJob(data.job_id), 800);
  } catch (error) {
    $("agentScreenStatus").textContent = "启动失败";
    $("agentProgressCard").hidden = true;
    setLoading(button, false);
    const info = describeError(error);
    $("agentErrorBox").hidden = false;
    $("agentErrorBox").innerHTML = `<strong>启动失败：${escapeHtml(info.message)}</strong><span>下一步：检查 TXT 文件是否完整、换一本小一点的文件，或稍后再试。</span>`;
    showError(error);
  }
}

async function pollAgentJob(jobId) {
  if (state.agentJobId !== jobId) return;
  try {
    const job = await api(`/api/library/agent-screen/${encodeURIComponent(jobId)}`);
    if (state.agentJobId !== jobId) return;
    state.agentJob = job;
    renderAgentProgress(job);
    if (job.status === "done") {
      finishAgentJob(job);
      return;
    }
    if (job.status === "error" || job.status === "interrupted") {
      stopAgentPolling();
      clearAgentJob();
      state.agentJobId = null;
      const interrupted = job.status === "interrupted";
      $("agentScreenStatus").textContent = interrupted ? "智能筛选已中断" : "智能筛选失败";
      const reason = job.error || (interrupted ? "服务重启导致任务中断，请重新提交" : "智能筛选失败");
      $("agentErrorBox").hidden = false;
      $("agentErrorBox").innerHTML = `<strong>${interrupted ? "任务已中断" : "筛选失败"}：${escapeHtml(reason)}</strong><span>下一步：${interrupted ? "重新选择 TXT 文件并点「开始智能筛选」，已入库的数据不受影响。" : "检查文件内容是否完整、需求描述是否清楚，或换一本小一点的书重试。"}</span>`;
      showToast(reason, interrupted ? "warn" : "error");
      return;
    }
    state.agentPollTimer = setTimeout(() => pollAgentJob(jobId), 1000);
  } catch (error) {
    stopAgentPolling();
    clearAgentJob();
    state.agentJobId = null;
    $("agentScreenStatus").textContent = "查询进度失败";
    $("agentErrorBox").hidden = false;
    $("agentErrorBox").innerHTML = `<strong>查询进度失败：${escapeHtml(describeError(error).message)}</strong><span>下一步：刷新页面或重新打开本页，任务可能仍在后台运行；也可以重新上传再试。</span>`;
    showError(error);
  }
}

function renderAgentProgress(job) {
  const percent = Math.max(0, Math.min(100, Number(job.progress || 0)));
  $("agentProgressBar").style.width = `${percent}%`;
  $("agentProgressPercent").textContent = `${percent}%`;
  const statusText = job.status === "queued"
    ? "排队中，前面还有任务在执行..."
    : (job.status === "running" ? "智能筛选进行中..." : (job.status === "done" ? "筛选完成" : "筛选失败"));
  $("agentProgressMeta").textContent = `${job.style_name || ""} · 目标 ${job.target_count || ""} 条 · ${statusText}`;
  $("agentStepsList").innerHTML = (job.steps || []).map((step) => `
    <li class="agent-step ${escapeHtml(step.status || "pending")}">
      <span class="step-dot"></span>
      <div class="step-copy">
        <strong>${escapeHtml(step.label || step.key)}</strong>
        <span>${escapeHtml(step.detail || stepStatusLabel(step.status))}</span>
      </div>
    </li>
  `).join("");
  const criteria = job.criteria;
  if (criteria && (criteria.summary || (criteria.queries || []).length)) {
    $("agentCriteriaBox").hidden = false;
    $("agentCriteriaBox").innerHTML = `
      <strong>需求理解</strong>
      <p>${escapeHtml(criteria.summary || "")}</p>
      ${(criteria.queries || []).length ? `<p class="muted small">检索方向：${criteria.queries.map(escapeHtml).join(" / ")}</p>` : ""}
    `;
  } else {
    $("agentCriteriaBox").hidden = true;
  }
  const logs = job.logs || [];
  $("agentLogBox").innerHTML = logs.map((entry) => `<div class="agent-log-line">${escapeHtml(entry.time || "")} ${escapeHtml(entry.message || "")}</div>`).join("");
  $("agentLogBox").scrollTop = $("agentLogBox").scrollHeight;
}

function finishAgentJob(job) {
  stopAgentPolling();
  clearAgentJob();
  state.agentJobId = null;
  const count = (job.candidates || []).length;
  $("agentScreenStatus").textContent = `筛选完成，共选出 ${count} 条候选片段。`;
  state.screenMode = "agent";
  state.candidates = (job.candidates || []).map((item) => ({ ...item, checked: true }));
  state.screenMeta = {
    styleName: job.style_name,
    source_file: job.source_file,
    batch_id: job.batch_id,
    summary: job.summary || null,
  };
  renderScreenResults();
  if (!count) showToast("没有筛出符合条件的片段，可以放宽需求描述或换一本书试试", "warn");
  else showToast(`已选出 ${count} 条候选片段，确认后再入库`, "success");
}

function renderScreenResults() {
  const card = $("screenResultsCard");
  if (!state.screenMeta || !state.candidates.length) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  const isAgent = state.screenMode === "agent";
  $("screenResultsTitle").textContent = `${isAgent ? "智能筛选结果" : "筛选结果"}：${state.screenMeta.styleName}`;
  const checkedCount = state.candidates.filter((item) => item.checked).length;
  const summary = state.screenMeta.summary;
  let meta = `共 ${state.candidates.length} 条候选，已勾选 ${checkedCount} 条；勾选后点击右侧「入库选中片段」。`;
  if (isAgent && summary) {
    meta = `从 ${summary.after_rules ?? "-"} 段初筛中语义召回 ${summary.shortlisted ?? "-"} 段，最终选出 ${state.candidates.length} 条；已勾选 ${checkedCount} 条，确认后点击右侧「入库选中片段」。`;
  }
  $("screenResultsMeta").textContent = meta;
  $("candidateList").innerHTML = state.candidates.map((item, index) => `
    <label class="candidate-item">
      <input type="checkbox" data-role="candidate" data-index="${index}" ${item.checked ? "checked" : ""} />
      <div class="candidate-body">
        <div class="candidate-text">${escapeHtml(item.text)}</div>
        ${item.reason ? `<div class="candidate-reason">${escapeHtml(item.reason)}</div>` : ""}
      </div>
      <span class="score-badge">${Math.round(Number(item.score || 0) * 100)}%</span>
    </label>
  `).join("");
  $("commitCandidatesBtn").textContent = `入库选中片段（${checkedCount} 条）`;
  $("selectAllCandidatesBtn").textContent = state.candidates.every((item) => item.checked) ? "取消全选" : "全选";
}

async function commitCandidates() {
  if (!state.screenMeta) return;
  const selected = state.candidates.filter((item) => item.checked).map((item) => item.text);
  if (!selected.length) return showToast("请至少勾选一条片段", "warn");
  const button = $("commitCandidatesBtn");
  setLoading(button, true, "入库中...");
  try {
    const result = await api("/api/library/commit", {
      method: "POST",
      body: JSON.stringify({
        style_name: state.screenMeta.styleName,
        selected_texts: selected,
        source_file: state.screenMeta.source_file,
        batch_id: state.screenMeta.batch_id,
      }),
    });
    showToast(result.message || "入库完成", "success");
    const styleName = state.screenMeta.styleName;
    stopAgentPolling();
    state.agentJobId = null;
    state.agentJob = null;
    state.screenMode = "reference";
    state.screenMeta = null;
    state.candidates = [];
    $("screenResultsCard").hidden = true;
    $("agentProgressCard").hidden = true;
    $("styleSourceFile").value = "";
    $("styleSourceFileName").textContent = "选择 TXT 文件，系统会自动挑出风格相似的片段";
    $("agentSourceFile").value = "";
    $("agentSourceFileName").textContent = "选择 TXT 文件，最大 5MB";
    $("agentScreenStatus").textContent = "";
    await loadStylesPage();
    await openStyleDetail(styleName);
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

/* ---------------- 整本小说上传 ---------------- */
const FULL_IMPORT_JOB_KEY = "novel_polisher_full_import_job";

function stopFullImportPolling() {
  if (state.fullImportPollTimer) {
    clearTimeout(state.fullImportPollTimer);
    state.fullImportPollTimer = null;
  }
  const button = $("startFullImportBtn");
  if (button && button.disabled) setLoading(button, false);
}

function saveFullImportJob(jobId, styleName) {
  try {
    localStorage.setItem(FULL_IMPORT_JOB_KEY, JSON.stringify({ job_id: jobId, style_name: styleName }));
  } catch (_) {
    // localStorage 不可用时不影响后台任务
  }
}

function clearFullImportJob() {
  try {
    localStorage.removeItem(FULL_IMPORT_JOB_KEY);
  } catch (_) {
    // 忽略
  }
}

async function startFullImport() {
  const mode = document.querySelector('input[name="styleMode"]:checked')?.value || "new";
  const styleName = mode === "new" ? $("styleNameInput").value.trim() : $("existingStyleSelect").value;
  if (!styleName) return showToast("请填写或选择风格名称", "warn");
  const fileInput = $("fullImportFile");
  if (!fileInput.files || !fileInput.files[0]) return showToast("请先选择要上传的整本小说 TXT", "warn");
  const file = fileInput.files[0];
  if (!/\.txt$/i.test(file.name)) return showToast("请上传 TXT 格式文件", "warn");
  if (file.size > 50 * 1024 * 1024) return showToast("文件过大，整本导入上限为 50MB，请先拆分文件", "warn");
  state.lastFullImportFile = file;
  await startFullImportWithFile(file, styleName);
}

async function startFullImportWithFile(file, styleName) {
  if (!file) return showToast("请重新选择要上传的整本小说 TXT", "warn");
  stopFullImportPolling();
  const form = new FormData();
  form.append("file", file);
  form.append("style_name", styleName);
  const button = $("startFullImportBtn");
  setLoading(button, true, "上传中...");
  $("fullImportStatus").textContent = "正在上传整本小说...";
  $("fullImportProgressCard").hidden = false;
  $("fullImportErrorBox").hidden = true;
  $("retryFullImportBtn").hidden = true;
  $("fullImportResumeBox").hidden = true;
  $("fullImportMeta").textContent = `${styleName} · 准备中...`;
  $("fullImportStageHint").textContent = "正在上传文件，上传完成后会在后台清洗、切分并入库。";
  $("fullImportBar").style.width = "0%";
  $("fullImportPercent").textContent = "0%";
  $("fullImportLogBox").innerHTML = "";
  try {
    const data = await api("/api/library/full-import", { method: "POST", body: form });
    state.fullImportJobId = data.job_id;
    saveFullImportJob(data.job_id, styleName);
    $("fullImportStatus").textContent = "整本导入已在后台开始，可以留在本页查看进度。";
    setLoading(button, false);
    pollFullImportJob(data.job_id);
  } catch (error) {
    $("fullImportStatus").textContent = "上传失败";
    setLoading(button, false);
    const info = describeError(error);
    $("fullImportErrorBox").hidden = false;
    $("fullImportErrorBox").innerHTML = `<strong>上传失败：${escapeHtml(info.message)}</strong><span>下一步：确认文件是 TXT、大小不超过 50MB，然后点下面按钮重试。</span>`;
    $("retryFullImportBtn").hidden = false;
    showError(error);
  }
}

function showFullImportFailure(reason) {
  $("fullImportStatus").textContent = "整本导入失败";
  $("fullImportErrorBox").hidden = false;
  $("fullImportErrorBox").innerHTML = `<strong>导入失败：${escapeHtml(reason || "任务意外中断")}</strong><span>下一步：已入库的片段不会丢，可以点下面「重新上传并重试」，重复片段会自动跳过。</span>`;
  $("retryFullImportBtn").hidden = !state.lastFullImportFile;
  showToast(reason || "整本导入失败", "error");
}

async function pollFullImportJob(jobId) {
  if (state.fullImportJobId !== jobId) return;
  try {
    const job = await api(`/api/library/full-import/${encodeURIComponent(jobId)}`);
    if (state.fullImportJobId !== jobId) return;
    renderFullImportProgress(job);
    if (job.status === "done") {
      finishFullImport(job);
      return;
    }
    if (job.status === "error" || job.status === "interrupted") {
      stopFullImportPolling();
      clearFullImportJob();
      state.fullImportJobId = null;
      showFullImportFailure(job.error || (job.status === "interrupted" ? "服务重启导致导入中断，请重新上传（已入库文段会自动跳过）" : "整本导入失败"));
      return;
    }
    state.fullImportPollTimer = setTimeout(() => pollFullImportJob(jobId), 1500);
  } catch (error) {
    stopFullImportPolling();
    clearFullImportJob();
    state.fullImportJobId = null;
    showFullImportFailure(describeError(error).message);
  }
}

const FULL_IMPORT_STAGE_HINTS = {
  "排队中": "任务已提交，正在排队等待后台处理。",
  "解析与清洗": "正在识别文件编码、去掉广告和乱码，并把正文切成适合入库的片段。",
  "编码并入库": "正在把片段转成向量并写入风格库；这一步最花时间，已处理数量会持续增加。",
  "刷新缓存与风格卡": "正在刷新风格库缓存和文风卡，马上就好。",
  "完成": "整本导入完成，可以查看文风卡或文段库。",
  "失败": "导入没有完成，已入库的片段会保留。",
};

function renderFullImportProgress(job) {
  const percent = Math.max(0, Math.min(100, Number(job.progress || 0)));
  $("fullImportBar").style.width = `${percent}%`;
  $("fullImportPercent").textContent = `${percent}%`;
  const counts = job.total_chunks
    ? ` · 已处理 ${job.processed || 0}/${job.total_chunks} 段 · 已入库 ${job.imported || 0} 条`
      + (job.skipped ? ` · 跳过 ${job.skipped}` : "")
    : "";
  $("fullImportMeta").textContent = `${job.style_name || ""} · 当前阶段：${job.stage || "准备中"}${counts}`;
  $("fullImportStageHint").textContent = FULL_IMPORT_STAGE_HINTS[job.stage] || job.message || "";
  $("fullImportStatus").textContent = job.message || "";
  $("fullImportLogBox").innerHTML = (job.logs || [])
    .map((line) => `<div class="agent-log-line">${escapeHtml(line)}</div>`)
    .join("");
  $("fullImportLogBox").scrollTop = $("fullImportLogBox").scrollHeight;
}

async function finishFullImport(job) {
  stopFullImportPolling();
  clearFullImportJob();
  state.fullImportJobId = null;
  renderFullImportProgress(job);
  showToast(job.message || "整本导入完成", "success");
  const styleName = job.style_name;
  await loadStylesPage();
  await openStyleDetail(styleName);
}

function showFullImportResumeHint(styleName, reason) {
  const box = $("fullImportResumeBox");
  if (!box) return;
  box.hidden = false;
  box.innerHTML = `
    <strong>上次整本导入未完成${styleName ? `（风格：${escapeHtml(styleName)}）` : ""}</strong>
    <span>${escapeHtml(reason || "页面刷新或服务重启导致任务中断。")} 是否重新上传文件继续导入？已入库的片段会自动跳过。</span>
    <button type="button" class="btn ghost small-btn" id="resumeFullImportPickBtn">重新选择文件</button>
  `;
  const pick = $("resumeFullImportPickBtn");
  if (pick) pick.addEventListener("click", () => {
    setWizardTab("full");
    $("fullImportFile").focus();
    $("fullImportFile").click();
  });
}

async function resumeFullImportIfAny() {
  let saved = null;
  try {
    saved = JSON.parse(localStorage.getItem(FULL_IMPORT_JOB_KEY) || "null");
  } catch (_) {
    saved = null;
  }
  if (!saved || !saved.job_id) return;
  try {
    const job = await api(`/api/library/full-import/${encodeURIComponent(saved.job_id)}`);
    if (!job || (job.status !== "queued" && job.status !== "running")) {
      clearFullImportJob();
      if (job && job.status === "done") {
        await loadStyles();
        return;
      }
      switchTab("styles");
      openStyleWizard("new");
      $("styleNameInput").value = job?.style_name || saved.style_name || "";
      updateStyleModeFields();
      setWizardTab("full");
      showFullImportResumeHint(job?.style_name || saved.style_name || "", job?.error || "上次导入已中断。");
      return;
    }
    switchTab("styles");
    openStyleWizard("new");
    $("styleNameInput").value = job.style_name || saved.style_name || "";
    updateStyleModeFields();
    state.fullImportJobId = job.job_id;
    $("fullImportProgressCard").hidden = false;
    renderFullImportProgress(job);
    setWizardTab("full");
    pollFullImportJob(job.job_id);
  } catch (_) {
    clearFullImportJob();
    switchTab("styles");
    openStyleWizard("new");
    $("styleNameInput").value = saved.style_name || "";
    updateStyleModeFields();
    setWizardTab("full");
    showFullImportResumeHint(saved.style_name || "", "上次导入任务已找不到，可能服务重启过。");
  }
}

function setStyleDetailTab(tab) {
  const target = tab === "segments" ? "segments" : "card";
  state.styleDetailTab = target;
  document.querySelectorAll(".detail-tab[data-style-detail-tab]").forEach((button) => {
    const active = button.dataset.styleDetailTab === target;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", active ? "true" : "false");
  });
  if ($("styleDetailCardPanel")) $("styleDetailCardPanel").hidden = target !== "card";
  if ($("styleDetailSegmentsPanel")) $("styleDetailSegmentsPanel").hidden = target !== "segments";
}

async function openStyleDetail(style) {
  stopAgentPolling();
  state.agentJobId = null;
  const sameStyle = state.detailStyle === style;
  state.detailStyle = style;
  if (!sameStyle) {
    state.detailFilters = { q: "", source_file: "", batch_id: "", sort: "newest" };
    state.detailSelected = new Set();
    if ($("segmentSearchInput")) $("segmentSearchInput").value = "";
    state.styleDetailTab = "card";
  }
  renderStylesList();
  showStyleRight("detail");
  setStyleDetailTab(state.styleDetailTab);
  $("screenResultsCard").hidden = true;
  $("agentProgressCard").hidden = true;
  $("styleDetailTitle").textContent = style;
  $("styleDetailMeta").textContent = "正在加载文段...";
  $("styleDetailMoreBtn").hidden = true;
  if (!sameStyle) state.detailStyleCard = null;
  await loadStyleDetailData(true);
}

function styleDetailQuery(offset = 0, limit = 100) {
  const params = new URLSearchParams();
  params.set("style", state.detailStyle);
  params.set("limit", String(limit));
  params.set("offset", String(offset));
  params.set("sort", state.detailFilters.sort || "newest");
  if (state.detailFilters.q) params.set("q", state.detailFilters.q);
  if (state.detailFilters.source_file) params.set("source_file", state.detailFilters.source_file);
  if (state.detailFilters.batch_id) params.set("batch_id", state.detailFilters.batch_id);
  return params.toString();
}

async function loadStyleDetailData(reset = false) {
  const style = state.detailStyle;
  if (!style) return;
  try {
    const requests = [api(`/api/library/items?${styleDetailQuery(reset ? 0 : state.detailItems.length)}`)];
    if (reset || !state.detailStyleCard) {
      requests.push(api(`/api/library/style-card?style=${encodeURIComponent(style)}`).catch(() => null));
    }
    const [data, card] = await Promise.all(requests);
    if (state.detailStyle !== style) return;
    state.detailItems = reset ? (data.items || []) : state.detailItems.concat(data.items || []);
    state.detailTotal = Number(data.total ?? state.detailItems.length);
    state.detailStats = data.stats || null;
    if (card !== undefined) state.detailStyleCard = card && card.style === style ? card : null;
    renderStyleDetail();
  } catch (error) {
    showError(error);
  }
}

async function refreshStyleCardOnly() {
  if (!state.detailStyle) return;
  try {
    const card = await api(`/api/library/style-card?style=${encodeURIComponent(state.detailStyle)}`);
    if (card && card.style === state.detailStyle) {
      state.detailStyleCard = card;
      renderStyleCard();
    }
  } catch (error) {
    showError(error);
  }
}

function renderStyleCard() {
  const card = state.detailStyleCard;
  const box = $("styleCardBox");
  if (!box) return;
  if (!card) {
    $("styleCardMeta").textContent = "文风卡读取失败";
    $("styleCardContent").textContent = "";
    $("styleCardPendingBox").hidden = true;
    return;
  }
  const pending = card.pending_conflicts || [];
  const bits = [];
  if (card.exists) bits.push(`${card.content.length} 字`);
  if (card.updated_at) bits.push(`更新于 ${formatTime(card.updated_at)}`);
  if (!card.exists) bits.push("尚未生成");
  else if (pending.length) bits.push(`有 ${pending.length} 处修改待确认`);
  else if (card.stale) bits.push("风格库已变化，需要更新");
  else bits.push("当前有效");
  $("styleCardMeta").textContent = bits.join(" · ");
  const regenerateBtn = $("regenerateStyleCardBtn");
  regenerateBtn.textContent = (!card.exists || card.stale) ? "生成文风卡" : "重新生成";
  $("editStyleCardBtn").hidden = !card.exists;
  $("styleCardContent").textContent = card.exists
    ? card.content
    : "这个风格还没有文风卡。点击“生成文风卡”，系统会按当前风格库总结写法要求。";
  $("styleCardEditor").hidden = true;
  $("styleCardContent").hidden = false;
  const pendingBox = $("styleCardPendingBox");
  if (pending.length) {
    pendingBox.hidden = false;
    pendingBox.innerHTML = `<div class="pending-line">有 ${pending.length} 处修改和新版文风卡冲突，处理完才能继续用这个风格润色。</div><button type="button" id="openConflictBtn" class="btn danger small-btn">处理冲突</button>`;
    const openBtn = $("openConflictBtn");
    if (openBtn) {
      openBtn.addEventListener("click", async () => {
        const resolved = await openStyleConflictModal([{ style: card.style, conflicts: pending }]);
        if (resolved) await refreshStyleCardOnly();
      });
    }
  } else {
    pendingBox.hidden = true;
    pendingBox.innerHTML = "";
  }
}

function editStyleCard() {
  const card = state.detailStyleCard;
  if (!card || !card.exists) return;
  $("styleCardTextarea").value = card.content || "";
  $("styleCardContent").hidden = true;
  $("styleCardEditor").hidden = false;
  $("styleCardTextarea").focus();
}

function cancelStyleCardEdit() {
  $("styleCardEditor").hidden = true;
  $("styleCardContent").hidden = false;
}

async function saveStyleCard() {
  const style = state.detailStyle;
  const content = $("styleCardTextarea").value.trim();
  if (!content) return showToast("文风卡内容不能为空", "warn");
  const button = $("saveStyleCardBtn");
  setLoading(button, true, "保存中...");
  try {
    const card = await api("/api/library/style-card/save", {
      method: "POST",
      body: JSON.stringify({ style, content, source: "user" }),
    });
    state.detailStyleCard = card;
    renderStyleCard();
    showToast("文风卡已保存，修改记录已保留", "success");
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

async function regenerateStyleCard() {
  const style = state.detailStyle;
  if (!style) return;
  const button = $("regenerateStyleCardBtn");
  setLoading(button, true, "生成中...");
  try {
    const card = await api("/api/library/style-card/regenerate", {
      method: "POST",
      body: JSON.stringify({ style }),
    });
    state.detailStyleCard = card;
    renderStyleCard();
    const conflicts = card.conflicts || card.pending_conflicts || [];
    if (conflicts.length) {
      const resolved = await openStyleConflictModal([{ style, conflicts }]);
      if (resolved) await refreshStyleCardOnly();
    } else {
      showToast(card.message || "文风卡已更新", "success");
    }
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

let conflictModalPromise = null;

function openStyleConflictModal(styles) {
  if (conflictModalPromise) return conflictModalPromise;
  const groups = (styles || [])
    .map((entry) => ({ style: entry.style, conflicts: [...(entry.conflicts || [])] }))
    .filter((entry) => entry.conflicts.length);
  if (!groups.length) return Promise.resolve(true);
  conflictModalPromise = new Promise((resolve) => {
    const overlay = $("conflictModalOverlay");
    const list = $("conflictList");
    const finish = (result) => {
      overlay.hidden = true;
      document.body.style.overflow = "";
      conflictModalPromise = null;
      resolve(result);
    };
    const render = () => {
      const remaining = groups.reduce((sum, entry) => sum + entry.conflicts.length, 0);
      if (!remaining) {
        finish(true);
        return;
      }
      $("conflictModalDesc").textContent = `新生成的文风卡和你之前的修改有 ${remaining} 处冲突，处理完才能继续润色。`;
      list.innerHTML = groups.map((entry) => entry.conflicts.map((conflict) => `
        <div class="conflict-item" data-style="${escapeHtml(entry.style)}" data-conflict-id="${escapeHtml(conflict.conflict_id)}">
          <div class="conflict-head">
            <strong>${escapeHtml(entry.style)} · ${escapeHtml(conflict.section || "整体")}</strong>
            <span class="muted small">${escapeHtml(conflict.reason || "")}</span>
          </div>
          <div class="conflict-compare">
            <div><h5>新卡写法</h5><p>${escapeHtml(conflict.new_card_text || "（新卡没有这一项）")}</p></div>
            <div><h5>我的修改</h5><p>${escapeHtml((conflict.user_change && conflict.user_change.after) || "（无）")}</p></div>
          </div>
          <div class="conflict-actions">
            <button type="button" class="btn ghost small-btn" data-conflict-choice="new">用新卡</button>
            <button type="button" class="btn primary small-btn" data-conflict-choice="mine">保留我的</button>
            <button type="button" class="btn ghost small-btn" data-conflict-choice="both">两个都留</button>
          </div>
        </div>`).join("")).join("");
      list.querySelectorAll("[data-conflict-choice]").forEach((button) => {
        button.addEventListener("click", async () => {
          const item = button.closest(".conflict-item");
          const style = item.dataset.style;
          const conflictId = item.dataset.conflictId;
          const choice = button.dataset.conflictChoice;
          button.disabled = true;
          try {
            await api("/api/library/style-card/resolve", {
              method: "POST",
              body: JSON.stringify({ style, conflict_id: conflictId, choice }),
            });
            const group = groups.find((entry) => entry.style === style);
            if (group) group.conflicts = group.conflicts.filter((itemConflict) => itemConflict.conflict_id !== conflictId);
            if (state.detailStyle === style) await refreshStyleCardOnly();
            render();
          } catch (error) {
            showError(error);
            button.disabled = false;
          }
        });
      });
    };
    $("conflictResolveAllNewBtn").onclick = async () => {
      const button = $("conflictResolveAllNewBtn");
      button.disabled = true;
      try {
        for (const group of groups) {
          if (!group.conflicts.length) continue;
          await api("/api/library/style-card/resolve", {
            method: "POST",
            body: JSON.stringify({ style: group.style, choice: "new", resolve_all: true }),
          });
          group.conflicts = [];
        }
        if (state.detailStyle) await refreshStyleCardOnly();
        render();
      } catch (error) {
        showError(error);
      } finally {
        button.disabled = false;
      }
    };
    $("conflictCloseBtn").onclick = () => finish(false);
    overlay.hidden = false;
    document.body.style.overflow = "hidden";
    render();
  });
  return conflictModalPromise;
}

async function loadMoreStyleDetail() {
  if (!state.detailStyle || state.detailLoadingMore) return;
  if (state.detailItems.length >= state.detailTotal) return;
  state.detailLoadingMore = true;
  const button = $("styleDetailMoreBtn");
  button.disabled = true;
  button.textContent = "加载中...";
  try {
    await loadStyleDetailData(false);
  } finally {
    state.detailLoadingMore = false;
    button.disabled = false;
    button.textContent = "加载更多";
  }
}

async function toggleCurrentStyleHidden() {
  const style = state.detailStyle;
  if (!style) return;
  const hidden = !state.hiddenStyles.includes(style);
  try {
    await api("/api/library/styles/hidden", {
      method: "POST",
      body: JSON.stringify({ style, hidden }),
    });
    await loadStyles();
    renderStylesList();
    await openStyleDetail(style);
    showToast(hidden ? `已停用【${style}】，不会出现在润色下拉里` : `已恢复显示【${style}】`, "success");
  } catch (error) {
    showError(error);
  }
}

function renderStyleDetail() {
  const style = state.detailStyle;
  $("styleDetailTitle").textContent = style;
  const total = Math.max(Number(state.detailTotal || 0), state.detailItems.length);
  const stats = state.detailStats;
  const isHidden = state.hiddenStyles.includes(style);
  $("styleDetailMeta").textContent = `共 ${total} 条文段，已显示 ${state.detailItems.length} 条，可以修改、删除或继续添加${isHidden ? " · 已停用（不在润色下拉中出现，数据保留）" : ""}`;
  if ($("hideStyleBtn")) $("hideStyleBtn").textContent = isHidden ? "恢复显示" : "停用风格";
  if ($("styleSegmentCount")) $("styleSegmentCount").textContent = stats ? String(stats.total) : (total ? String(total) : "");
  if ($("segmentStats") && stats) {
    const sources = (stats.sources || []).slice(0, 4).map((item) => `${item.name} ${item.count} 条`).join("、");
    $("segmentStats").textContent = `文段总数 ${stats.total} 条 · 平均 ${stats.avg_length} 字${sources ? ` · 来源：${sources}` : ""}`;
  }
  const sourceSelect = $("segmentSourceFilter");
  if (sourceSelect && stats) {
    const current = state.detailFilters.source_file || "";
    sourceSelect.innerHTML = `<option value="">全部来源</option>` + (stats.sources || []).map((item) => (
      `<option value="${escapeHtml(item.name)}">${escapeHtml(item.name)}（${item.count}）</option>`
    )).join("");
    sourceSelect.value = current;
  }
  const batchSelect = $("segmentBatchFilter");
  if (batchSelect && stats) {
    const current = state.detailFilters.batch_id || "";
    batchSelect.innerHTML = `<option value="">全部批次</option>` + (stats.batches || []).map((item) => (
      `<option value="${escapeHtml(item.id)}">${escapeHtml(item.id)}（${item.count}）</option>`
    )).join("");
    batchSelect.value = current;
  }
  const moreButton = $("styleDetailMoreBtn");
  if (moreButton) {
    moreButton.hidden = state.detailItems.length >= total;
  }
  if (!state.detailItems.length) {
    const filtering = state.detailFilters.q || state.detailFilters.source_file || state.detailFilters.batch_id;
    $("styleDetailList").innerHTML = `<div class="empty-state small">${filtering ? "没有找到符合条件的文段，可以清空搜索或筛选再试。" : "这个风格还没有文段。"}</div>`;
    updateSegmentSelectionUi();
    renderStyleCard();
    return;
  }
  $("styleDetailList").innerHTML = state.detailItems.map((item) => {
    const checked = state.detailSelected.has(Number(item.id));
    return `
      <div class="segment-item ${checked ? "selected" : ""}" data-item-id="${item.id}">
        <input type="checkbox" class="segment-check" data-role="segment-select" data-item-id="${item.id}" ${checked ? "checked" : ""} aria-label="选择文段 ${item.id}" />
        <div class="segment-body">
          <div class="segment-text">${escapeHtml(item.excerpt)}</div>
          <div class="segment-meta muted small">${escapeHtml(item.source_file || item.source || "未知来源")} · ${escapeHtml(formatTime(item.upload_time))}${item.batch_id ? ` · 批次 ${escapeHtml(item.batch_id)}` : ""}</div>
        </div>
        <div class="segment-actions">
          <button type="button" class="btn ghost small-btn" data-action="edit-segment" data-item-id="${item.id}">编辑</button>
          <button type="button" class="btn ghost danger small-btn" data-action="delete-segment" data-item-id="${item.id}">删除</button>
        </div>
      </div>
    `;
  }).join("");
  updateSegmentSelectionUi();
  renderStyleCard();
}

function updateSegmentSelectionUi() {
  const count = state.detailSelected.size;
  const button = $("segmentBatchDeleteBtn");
  if (button) {
    button.disabled = count === 0;
    button.textContent = count ? `批量删除（${count}）` : "批量删除";
  }
  if ($("segmentSelectionInfo")) {
    $("segmentSelectionInfo").textContent = count ? `已选 ${count} 条` : `当前页 ${state.detailItems.length} 条`;
  }
  const selectAll = $("segmentSelectAllBtn");
  if (selectAll) {
    const allChecked = state.detailItems.length > 0 && state.detailItems.every((item) => state.detailSelected.has(Number(item.id)));
    selectAll.textContent = allChecked ? "取消全选" : "全选当前页";
  }
}

async function batchDeleteSegments() {
  const ids = Array.from(state.detailSelected);
  if (!ids.length) return showToast("请先勾选要删除的文段", "warn");
  const ok = await confirmAction("批量删除文段", `确认删除选中的 ${ids.length} 条文段？删除后它们不会再参与风格参考，无法恢复。`, { danger: true, confirmText: "确认删除" });
  if (!ok) return;
  try {
    const result = await api("/api/library/items/delete", {
      method: "POST",
      body: JSON.stringify({ style: state.detailStyle, lines: ids }),
    });
    state.detailSelected = new Set();
    await loadStyles();
    await loadStyleDetailData(true);
    showToast(`已删除 ${result.deleted || 0} 条文段`, "success");
  } catch (error) {
    showError(error);
  }
}

async function refreshStyleDetail() {
  if (!state.detailStyle) return;
  await loadStyles();
  renderStylesList();
  await openStyleDetail(state.detailStyle);
}

async function editSegment(itemId) {
  const item = state.detailItems.find((entry) => Number(entry.id) === Number(itemId));
  if (!item) return;
  const text = await promptAction("编辑文段", "文段内容", item.excerpt, { multiline: true });
  if (text === null) return;
  const trimmed = String(text).trim();
  if (!trimmed) return showToast("文段内容不能为空", "warn");
  try {
    await api("/api/library/items/update", {
      method: "POST",
      body: JSON.stringify({ style: state.detailStyle, id: Number(itemId), text: trimmed }),
    });
    await refreshStyleDetail();
    showToast("文段已更新", "success");
  } catch (error) {
    showError(error);
  }
}

async function deleteSegment(itemId) {
  const ok = await confirmAction("删除文段", "确认删除这条文段？删除后它不会再参与风格参考。", { danger: true, confirmText: "确认删除" });
  if (!ok) return;
  try {
    await api("/api/library/items/delete", {
      method: "POST",
      body: JSON.stringify({ style: state.detailStyle, lines: [Number(itemId)] }),
    });
    state.detailSelected.delete(Number(itemId));
    await refreshStyleDetail();
    showToast("文段已删除", "success");
  } catch (error) {
    showError(error);
  }
}

async function addSegment() {
  const text = $("newSegmentText").value.trim();
  if (!text) return showToast("请填写要添加的文段", "warn");
  try {
    const result = await api("/api/library/items/add", {
      method: "POST",
      body: JSON.stringify({ style_name: state.detailStyle, text }),
    });
    $("newSegmentText").value = "";
    await refreshStyleDetail();
    showToast(result.message || "已添加", "success");
  } catch (error) {
    showError(error);
  }
}

async function renameCurrentStyle() {
  const oldName = state.detailStyle;
  const newName = await promptAction("重命名风格", "新的风格名称", oldName);
  if (newName === null) return;
  const trimmed = String(newName).trim();
  if (!trimmed || trimmed === oldName) return showToast("请输入有效的新名称", "warn");
  try {
    await api("/api/library/styles/rename", {
      method: "POST",
      body: JSON.stringify({ old_name: oldName, new_name: trimmed }),
    });
    state.detailStyle = trimmed;
    if (state.chapterFallbackStyle === oldName) state.chapterFallbackStyle = trimmed;
    state.enabledStyles = state.enabledStyles.map((style) => (style === oldName ? trimmed : style));
    localStorage.setItem(ENABLED_STYLES_KEY, JSON.stringify(state.enabledStyles));
    await loadStylesPage();
    await openStyleDetail(trimmed);
    showToast("风格已重命名", "success");
  } catch (error) {
    showError(error);
  }
}

async function exportCurrentStyle() {
  const style = state.detailStyle;
  if (!style) return;
  const button = $("exportStyleBtn");
  setLoading(button, true, "导出中...");
  try {
    const data = await api(`/api/library/styles/export?style=${encodeURIComponent(style)}`);
    const safeName = style.replace(/[<>:"/\\|?*]/g, "_");
    downloadText(`${safeName}_风格库.json`, JSON.stringify(data, null, 2));
    showToast(`已导出风格「${style}」共 ${data.record_count} 条文段`, "success");
  } catch (error) {
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

async function importStyleFromFile(file) {
  if (!file) return;
  let data = null;
  try {
    const raw = await readTextFile(file);
    try {
      data = JSON.parse(raw);
    } catch (_) {
      throw new Error("JSON 格式不对：请选择本系统导出的风格 JSON 文件");
    }
    if (!data || typeof data !== "object" || !Array.isArray(data.records)) {
      throw new Error("JSON 内容不对：缺少 records 文段列表");
    }
    const styleName = String(data.style || "").trim();
    if (!styleName) throw new Error("JSON 里缺少风格名称（style）");
    const ok = await confirmAction(
      "导入风格 JSON",
      `确认把 ${data.records.length} 条文段导入到风格「${styleName}」？重复文段会自动跳过。`,
      { confirmText: "开始导入" },
    );
    if (!ok) return;
    await performStyleImport(data);
  } catch (error) {
    const info = describeError(error);
    const retryAction = data ? { label: "重试导入", onClick: () => performStyleImport(data) } : null;
    showToast(info.message, "error", retryAction || info.action);
  } finally {
    $("importStyleInput").value = "";
  }
}

async function performStyleImport(data) {
  const styleName = String(data.style || "").trim();
  showToast("正在导入风格，请稍候...");
  try {
    const result = await api("/api/library/styles/import", {
      method: "POST",
      body: JSON.stringify({ data }),
    });
    await loadStylesPage();
    await openStyleDetail(result.style || styleName);
    showToast(result.message || "风格导入完成", "success");
  } catch (error) {
    const info = describeError(error);
    showToast(`导入失败：${info.message}`, "error", { label: "重试导入", onClick: () => performStyleImport(data) });
  }
}

async function deleteCurrentStyle() {
  const style = state.detailStyle;
  const ok = await confirmAction(
    "删除整个风格",
    `确认删除风格「${style}」和它下面的全部文段？删除后无法恢复。建议先点「导出 JSON」，或运行 python scripts/backup.py 备份后再删除。`,
    { danger: true, confirmText: "确认删除" },
  );
  if (!ok) return;
  try {
    await api("/api/library/styles/delete", { method: "POST", body: JSON.stringify({ style }) });
    state.detailStyle = "";
    state.detailItems = [];
    state.enabledStyles = state.enabledStyles.filter((item) => item !== style);
    localStorage.setItem(ENABLED_STYLES_KEY, JSON.stringify(state.enabledStyles));
    await loadStylesPage();
    renderStylesList();
    showStyleRight("placeholder");
    showToast("风格已删除", "success");
  } catch (error) {
    showError(error);
  }
}

/* ---------------- 单句与训练 ---------------- */
async function submitSingle() {
  if (polishBlocked()) {
    showToast(polishBlockedMessage(), "warn");
    return;
  }
  const text = $("singleText").value.trim();
  if (!text) return showToast("请输入要润色的文字", "warn");
  const weights = getSingleFusionWeights();
  let style = $("singleStyleSelect").value;
  if (weights) {
    style = Object.entries(weights).sort((a, b) => b[1] - a[1])[0][0];
  }
  if (!style) return showToast("请先创建风格库", "warn");
  const memoryId = $("singleWorkSelect").value || null;
  const button = $("singleBtn");
  setLoading(button, true, "润色中...");
  $("singleMeta").textContent = "正在润色，请稍候...";
  $("singleUsage").hidden = true;
  $("singleUsage").textContent = "";
  try {
    const { draft, repairs, usage } = await runPolish({
      text,
      style,
      styleWeights: weights,
      polishMode: $("singleMode").value || "normal",
      memoryId,
      context: "",
    });
    const normalized = normalizeUsage(usage);
    state.singleLast = {
      original: text,
      polished: draft,
      style,
      styleWeights: weights,
      memoryId,
      repairs,
      usage: normalized,
    };
    state.singleView = state.singleView || "diff";
    renderSingleResult();
    const styleLabel = weights ? `多风格融合（${plainStyleWeightsLabel(weights)}）` : style;
    $("singleMeta").textContent = `风格：${styleLabel}${memoryId ? " · 已参考作品前文" : ""}${repairs > 0 ? ` · 已自动修复 ${repairs} 次` : ""}`;
    if (normalized.total_tokens > 0) {
      $("singleUsage").textContent = `本次用量：输入 ${normalized.prompt_tokens} Token · 输出 ${normalized.completion_tokens} Token · 合计 ${normalized.total_tokens} Token`;
      $("singleUsage").hidden = false;
    }
  } catch (error) {
    $("singleMeta").textContent = "润色失败";
    showToast(friendlyPolishError(error), "error");
  } finally {
    setLoading(button, false);
    applyConfigGate();
  }
}

function copySingleResult() {
  const text = $("singleResultTextarea")?.value || state.singleLast?.polished || "";
  if (!text.trim()) return showToast("还没有可复制的结果", "warn");
  copyTextToClipboard(text, "已复制润色结果");
}

async function trainClassifier() {
  const button = $("trainClassifierBtn");
  setLoading(button, true, "训练中，请稍候...");
  $("trainStatus").textContent = "正在重新训练风格识别模型，语料较多时可能需要几分钟...";
  try {
    const result = await api("/api/train_classifier", { method: "POST" });
    $("trainStatus").textContent = `训练完成：${result.total || ""} 条语料，${result.styles?.length || 0} 个风格`;
    showToast("风格识别模型已更新", "success");
  } catch (error) {
    $("trainStatus").textContent = "训练失败";
    showError(error);
  } finally {
    setLoading(button, false);
  }
}

/* ---------------- 创作助手 ---------------- */
const ASSISTANT_SESSIONS_KEY = "novel_assistant_sessions_v1";
const ASSISTANT_CURRENT_KEY = "novel_assistant_session";
let assistantSessions = [];
let assistantCurrentId = "";
let assistantBusy = false;
let assistantAbortController = null;
let assistantProgressTimer = null;

function assistantNewId() {
  return `asst_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function loadAssistantSessions() {
  try {
    const raw = JSON.parse(localStorage.getItem(ASSISTANT_SESSIONS_KEY) || "[]");
    assistantSessions = Array.isArray(raw) ? raw.filter((item) => item && item.id) : [];
  } catch (_) {
    assistantSessions = [];
  }
  assistantCurrentId = localStorage.getItem(ASSISTANT_CURRENT_KEY) || "";
  if (!assistantSessions.length) {
    const session = createAssistantSession(false);
    assistantSessions = [session];
    assistantCurrentId = session.id;
  }
  if (!assistantSessions.some((item) => item.id === assistantCurrentId)) {
    assistantCurrentId = assistantSessions[0].id;
  }
  localStorage.setItem(ASSISTANT_CURRENT_KEY, assistantCurrentId);
  saveAssistantSessions();
  renderAssistantSessionSelect();
  renderAssistantConversation();
}

function createAssistantSession(activate = true) {
  const session = {
    id: assistantNewId(),
    title: "新对话",
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    messages: [],
  };
  if (activate) {
    assistantSessions.unshift(session);
    assistantCurrentId = session.id;
    localStorage.setItem(ASSISTANT_CURRENT_KEY, assistantCurrentId);
    saveAssistantSessions();
    renderAssistantSessionSelect();
    renderAssistantConversation();
  }
  return session;
}

function saveAssistantSessions() {
  try {
    localStorage.setItem(ASSISTANT_SESSIONS_KEY, JSON.stringify(assistantSessions.slice(0, 30)));
  } catch (_) {
    // 本地存储满了也不影响当前对话
  }
}

function getCurrentAssistantSession() {
  let session = assistantSessions.find((item) => item.id === assistantCurrentId);
  if (!session) {
    session = createAssistantSession(true);
  }
  return session;
}

function getAssistantSessionId() {
  return getCurrentAssistantSession().id;
}

function renderAssistantSessionSelect() {
  const select = $("assistantSessionSelect");
  if (!select) return;
  select.innerHTML = assistantSessions.map((session) => {
    const title = session.title || "新对话";
    return `<option value="${escapeHtml(session.id)}">${escapeHtml(title)} · ${escapeHtml(formatTime(session.updatedAt))}</option>`;
  }).join("");
  select.value = assistantCurrentId;
}

function assistantTextHistory(session) {
  return (session.messages || [])
    .filter((item) => item.role === "user" || item.role === "assistant")
    .filter((item) => item.content)
    .slice(-10)
    .map((item) => ({ role: item.role, content: item.content }));
}

function renderAssistantConversation() {
  const box = $("assistantMessages");
  if (!box) return;
  const session = getCurrentAssistantSession();
  box.innerHTML = `<div class="assistant-welcome">你好，我是创作助手。可以帮你查看或修改文风卡、增删改文段，也能查看作品章节、发起单段或整章润色；修改和润色操作会先让你确认。</div>`;
  (session.messages || []).forEach((msg) => {
    if (msg.type === "pending" && msg.pending) {
      renderAssistantPendingCard(box, msg.pending, msg.handled, msg);
      return;
    }
    const bubble = document.createElement("div");
    bubble.className = `assistant-msg ${msg.role || "assistant"}`;
    bubble.textContent = msg.content || "";
    box.appendChild(bubble);
    if (msg.jobId) {
      const actions = document.createElement("div");
      actions.className = "assistant-job-actions";
      const button = document.createElement("button");
      button.type = "button";
      button.className = "btn primary small-btn";
      button.textContent = "查看润色结果";
      button.addEventListener("click", () => openAssistantJob(msg.jobId));
      actions.appendChild(button);
      box.appendChild(actions);
    }
  });
  box.scrollTop = box.scrollHeight;
}

function pushAssistantMessage(role, content, extra = {}) {
  const session = getCurrentAssistantSession();
  const msg = { role, content, at: new Date().toISOString(), ...extra };
  session.messages.push(msg);
  session.updatedAt = msg.at;
  if (role === "user" && (!session.title || session.title === "新对话")) {
    session.title = content.slice(0, 16) + (content.length > 16 ? "…" : "");
  }
  if (session.messages.length > 60) session.messages = session.messages.slice(-60);
  saveAssistantSessions();
  renderAssistantSessionSelect();
  renderAssistantConversation();
  return msg;
}

function appendAssistantMessage(role, text) {
  return pushAssistantMessage(role, text);
}

function currentAssistantContext() {
  const activeTab = document.querySelector(".tab.active")?.dataset.tab || "";
  let style = state.detailStyle || "";
  if (!style) {
    const visibleSelect = Array.from(document.querySelectorAll("select")).find(
      (select) => select.offsetParent !== null && select.value && state.styles.includes(select.value)
    );
    if (visibleSelect) style = visibleSelect.value;
  }
  const work = (state.works || []).find((item) => item.id === state.currentWorkId);
  return {
    page: activeTab,
    style,
    work_id: state.currentWorkId || "",
    work_name: work ? work.name : "",
    style_review: Boolean(state.settings.styleReview),
    chapter_context: state.settings.chapterContext !== false,
  };
}

function renderAssistantPendingCard(box, pending, handled = false, msg = null) {
  const card = document.createElement("div");
  card.className = "assistant-pending";
  card.innerHTML = `
    <strong>${handled ? "已处理的确认" : "待确认操作"}</strong>
    <div>${escapeHtml(pending.summary || "")}</div>
    ${pending.details ? `<div class="pending-details">${escapeHtml(pending.details)}</div>` : ""}
    <div class="assistant-pending-actions">
      <button type="button" class="btn ghost small-btn" data-confirm="0" ${handled ? "disabled" : ""}>取消</button>
      <button type="button" class="btn primary small-btn" data-confirm="1" ${handled ? "disabled" : ""}>${handled ? "已处理" : "确认执行"}</button>
    </div>
  `;
  card.querySelectorAll("[data-confirm]").forEach((button) => {
    button.addEventListener("click", async () => {
      const approve = button.dataset.confirm === "1";
      card.querySelectorAll("button").forEach((item) => { item.disabled = true; });
      const styleHint = currentAssistantContext().style;
      const runConfirm = async () => {
        const controller = new AbortController();
        assistantAbortController = controller;
        setAssistantBusy(true, ["正在提交你的确认...", "正在执行操作，请稍候..."]);
        let data;
        try {
          data = await api("/api/assistant/confirm", {
            method: "POST",
            signal: controller.signal,
            body: JSON.stringify({
              session_id: getAssistantSessionId(),
              action_id: pending.action_id,
              approve,
            }),
          });
        } finally {
          if (assistantAbortController === controller) assistantAbortController = null;
        }
        setAssistantBusy(false);
        if (msg) {
          msg.handled = true;
          saveAssistantSessions();
        }
        renderAssistantConversation();
        const reply = data.reply || (approve ? "已完成。" : "已取消。");
        pushAssistantMessage("assistant", reply);
        if (!approve) return;
        const conflicts = data.result && data.result.conflicts;
        if (conflicts && conflicts.length) {
          const style = (pending.arguments && pending.arguments.style) || styleHint || "";
          const resolved = await openStyleConflictModal([{ style, conflicts }]);
          if (resolved) {
            pushAssistantMessage("assistant", "冲突已处理，正在继续刚才的操作...");
            await runConfirm();
          }
          return;
        }
        if (data.result && data.result.job_id) {
          pushAssistantMessage("assistant", "润色任务已经开始，完成后可以点下面按钮把结果放回作品页查看。", { jobId: data.result.job_id });
        }
        await refreshAfterAssistantMutation();
      };
      try {
        await runConfirm();
      } catch (error) {
        setAssistantBusy(false);
        if (error?.name === "AbortError") {
          card.querySelectorAll("button").forEach((item) => { item.disabled = false; });
          showToast("已取消等待，操作可能仍在后台执行，可稍后刷新查看。", "warn");
        } else {
          pushAssistantMessage("error", error.message);
        }
      }
    });
  });
  box.appendChild(card);
}

function appendAssistantPending(pending, styleHint) {
  const box = $("assistantMessages");
  if (!box) return;
  pushAssistantMessage("assistant", "", { type: "pending", pending, handled: false });
}

function setAssistantBusy(busy, stages = null) {
  assistantBusy = busy;
  const progress = $("assistantProgress");
  const text = $("assistantProgressText");
  const button = $("assistantSendBtn");
  if (assistantProgressTimer) {
    clearInterval(assistantProgressTimer);
    assistantProgressTimer = null;
  }
  if (busy) {
    if (progress) progress.hidden = false;
    const list = stages && stages.length ? stages : ["正在理解你的需求...", "正在查看风格库和作品...", "正在生成回复..."];
    let index = 0;
    if (text) text.textContent = list[0];
    assistantProgressTimer = setInterval(() => {
      index = (index + 1) % list.length;
      if (text) text.textContent = list[index];
    }, 1800);
    if (button) setLoading(button, true, "处理中...");
  } else {
    if (progress) progress.hidden = true;
    if (button) setLoading(button, false);
  }
}

async function refreshAfterAssistantMutation() {
  try {
    await loadStylesPage();
  } catch (_) {
    // 助手操作后刷新失败不影响对话
  }
}

async function sendAssistantMessage() {
  if (assistantBusy) return;
  const input = $("assistantInput");
  const message = input.value.trim();
  if (!message) return;
  input.value = "";
  const session = getCurrentAssistantSession();
  const history = assistantTextHistory(session);
  pushAssistantMessage("user", message);
  assistantAbortController = new AbortController();
  setAssistantBusy(true, ["正在理解你的需求...", "正在查看风格库和作品...", "正在生成回复..."]);
  try {
    const data = await api("/api/assistant/chat", {
      method: "POST",
      signal: assistantAbortController.signal,
      body: JSON.stringify({
        session_id: getAssistantSessionId(),
        message,
        history,
        context: currentAssistantContext(),
      }),
    });
    if (data.reply) pushAssistantMessage("assistant", data.reply);
    if (data.pending_action) {
      appendAssistantPending(data.pending_action, currentAssistantContext().style);
    }
  } catch (error) {
    if (error?.name === "AbortError") {
      showToast("已取消本次等待", "warn");
    } else {
      pushAssistantMessage("error", error.message);
    }
  } finally {
    assistantAbortController = null;
    setAssistantBusy(false);
  }
}

function cancelAssistantWaiting() {
  if (assistantAbortController) {
    assistantAbortController.abort();
    assistantAbortController = null;
  }
  if (assistantBusy) {
    setAssistantBusy(false);
    showToast("已取消等待", "warn");
  }
}

async function openAssistantJob(jobId) {
  if (!jobId) return;
  setAssistantBusy(true, ["正在读取助手润色结果...", "正在把结果放回作品页..."]);
  try {
    const data = await api(`/api/assistant/jobs/${encodeURIComponent(jobId)}`);
    await backfillAssistantJob(data.job);
  } catch (error) {
    showError(error);
  } finally {
    setAssistantBusy(false);
  }
}

function normalizeJobStatus(status) {
  if (status === "succeeded" || status === "success") return "success";
  if (status === "skipped") return "skipped";
  if (status === "failed" || status === "cancelled" || status === "error") return "error";
  if (status === "running") return "running";
  if (status === "queued") return "queued";
  return "pending";
}

async function backfillAssistantJob(job) {
  if (!job) return showToast("助手任务不存在或已过期", "warn");
  const paragraphs = job.paragraphs || [];
  if (job.kind === "single") {
    const item = paragraphs[0] || {};
    state.singleLast = {
      original: item.original || "",
      polished: item.polished || item.original || "",
      style: job.style || "",
      styleWeights: null,
      memoryId: job.memory_id || null,
      repairs: item.repairs || 0,
      usage: normalizeUsage({ prompt_tokens: item.token_in, completion_tokens: item.token_out, total_tokens: item.total_tokens }),
    };
    $("singleText").value = state.singleLast.original;
    switchTab("works");
    setWorkTab("single");
    renderSingleResult();
    $("singleMeta").textContent = `来自创作助手 · 风格：${job.style || ""}`;
    $("singleUsage").textContent = `本次用量：输入 ${item.token_in || 0} Token · 输出 ${item.token_out || 0} Token · 合计 ${item.total_tokens || 0} Token`;
    $("singleUsage").hidden = false;
    toggleAssistantPanel(false);
    showToast("已把助手润色结果放回单句试改页", "success");
    return;
  }
  const workId = job.memory_id || state.currentWorkId;
  if (!workId) return showToast("这个任务没有关联作品，无法放回作品页", "warn");
  if (state.currentWorkId !== workId) {
    await openWork(workId);
  }
  switchTab("works");
  setWorkTab("polish");
  state.analysisResults = [];
  state.analysisOptions = [];
  $("analysisList").hidden = true;
  $("analysisList").innerHTML = "";
  $("analysisBatchBar").hidden = true;
  $("confirmBar").hidden = true;
  $("chapterWorkEmpty").hidden = true;
  state.chapterResults = paragraphs.map((item, index) => {
    const status = normalizeJobStatus(item.status);
    const usage = normalizeUsage({ prompt_tokens: item.token_in, completion_tokens: item.token_out, total_tokens: item.total_tokens });
    return {
      idx: item.idx ?? index,
      original: item.original || "",
      polished: item.polished || item.original || "",
      style: item.style || job.style || "",
      style_weights: null,
      confidence: 1,
      skipped: status === "skipped",
      status,
      error: item.error || "",
      repairs: item.repairs || 0,
      validation_passed: item.validation_passed,
      usage,
      memory_context: [],
    };
  });
  state.chapterUsage = normalizeUsage({
    prompt_tokens: job.token_in,
    completion_tokens: job.token_out,
    total_tokens: job.total_tokens,
  });
  state.chapterHistoryId = null;
  state.resultsFilter = { search: "", onlyFailed: false };
  $("resultsSearchInput").value = "";
  renderChapterResults();
  updateChapterRunBar();
  renderChapterUsageSummary();
  scheduleSaveDraft();
  persistChapterHistory(job.status === "completed_with_errors" ? "partial" : "success");
  toggleAssistantPanel(false);
  showToast("已把助手润色结果放回作品页，可继续查看和修改", "success");
}

function toggleAssistantPanel(open) {
  const panel = $("assistantPanel");
  if (!panel) return;
  const shouldOpen = open === undefined ? panel.hidden : Boolean(open);
  panel.hidden = !shouldOpen;
  if (shouldOpen) setTimeout(() => $("assistantInput").focus(), 30);
}

/* ---------------- 事件绑定 ---------------- */
function bindEvents() {
  // 全局异常兜底：避免页面静默失败
  window.addEventListener("unhandledrejection", (event) => {
    const error = event.reason;
    if (error && (error.code === "stopped" || error.code === "cancelled")) return;
    const info = describeError(error instanceof Error ? error : new Error(String(error || "未知错误")));
    showToast(info.message, "error", info.action);
  });
  window.addEventListener("error", (event) => {
    if (event.target && event.target !== window) return;
    const message = event.message || "页面运行出错";
    showToast(`页面出了点问题：${message}。可以刷新页面重试。`, "error", {
      label: "刷新页面",
      onClick: () => window.location.reload(),
    });
  });

  document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
  $("menuToggle").addEventListener("click", () => $("sidebar").classList.toggle("open"));
  $("themeToggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    state.settings.theme = next;
    localStorage.setItem(THEME_KEY, next);
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
    applyTheme(next);
    const select = $("settingTheme");
    if (select) select.value = next;
  });
  if (window.matchMedia) {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const onSchemeChange = () => {
      if ((localStorage.getItem(THEME_KEY) || "system") === "system") applyTheme("system");
    };
    if (media.addEventListener) media.addEventListener("change", onSchemeChange);
    else if (media.addListener) media.addListener(onSchemeChange);
  }

  // 教程
  $("tutorialSkipBtn").addEventListener("click", closeTutorialOverlay);
  $("tutorialStartBtn").addEventListener("click", closeTutorialOverlay);
  $("reopenTutorialBtn").addEventListener("click", openTutorialOverlay);
  $("settingTutorialDisabled").addEventListener("change", (event) => {
    if (event.target.checked) localStorage.setItem(TUTORIAL_DISABLED_KEY, "1");
    else localStorage.removeItem(TUTORIAL_DISABLED_KEY);
  });

  // 配置诊断与引导
  $("statusBadge").addEventListener("click", () => {
    const panel = $("healthPanel");
    panel.hidden = !panel.hidden;
  });
  $("statusBadge").addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      const panel = $("healthPanel");
      panel.hidden = !panel.hidden;
    }
  });
  $("healthRefreshBtn").addEventListener("click", () => loadHealth());
  document.addEventListener("click", (event) => {
    if (!event.target.closest("#healthPanel") && !event.target.closest("#statusBadge")) {
      $("healthPanel").hidden = true;
    }
  });
  $("configHelpBtn").addEventListener("click", openConfigHelp);
  $("configHelpCloseBtn").addEventListener("click", () => {
    $("configHelpOverlay").hidden = true;
    document.body.style.overflow = "";
  });
  $("configHelpOverlay").addEventListener("click", (event) => {
    if (event.target === $("configHelpOverlay")) {
      $("configHelpOverlay").hidden = true;
      document.body.style.overflow = "";
    }
  });
  $("onboardingStyleBtn").addEventListener("click", () => {
    switchTab("styles");
    openStyleWizard("new");
  });
  $("onboardingWorkBtn").addEventListener("click", () => {
    if (!state.styles.length) {
      showToast("建议先建一个风格，再创建作品", "warn");
      return;
    }
    $("createWorkCard").hidden = false;
    syncWorksView();
    $("newWorkName").focus();
  });

  // 创作助手
  $("assistantFab").addEventListener("click", () => toggleAssistantPanel());
  $("assistantCloseBtn").addEventListener("click", () => toggleAssistantPanel(false));
  $("assistantNewBtn").addEventListener("click", () => {
    createAssistantSession(true);
    $("assistantInput").focus();
  });
  $("assistantSessionSelect").addEventListener("change", (event) => {
    assistantCurrentId = event.target.value;
    localStorage.setItem(ASSISTANT_CURRENT_KEY, assistantCurrentId);
    renderAssistantConversation();
  });
  $("assistantClearBtn").addEventListener("click", () => {
    const session = getCurrentAssistantSession();
    session.messages = [];
    session.title = "新对话";
    session.updatedAt = new Date().toISOString();
    saveAssistantSessions();
    renderAssistantSessionSelect();
    renderAssistantConversation();
  });
  $("assistantCancelBtn").addEventListener("click", cancelAssistantWaiting);
  $("assistantForm").addEventListener("submit", (event) => {
    event.preventDefault();
    sendAssistantMessage();
  });
  $("assistantInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendAssistantMessage();
    }
  });

  // 通用弹窗
  $("appModalCancelBtn").addEventListener("click", () => closeModal(null));
  $("appModalConfirmBtn").addEventListener("click", () => closeModal(readModalValue()));
  $("appModalOverlay").addEventListener("click", (event) => {
    if (event.target === $("appModalOverlay")) closeModal(null);
  });

  // 作品
  $("worksDrawerHandle").addEventListener("click", () => {
    const open = !$("worksDrawer").classList.contains("open");
    setWorksDrawer(open);
  });
  $("worksDrawerHandle").addEventListener("mouseenter", () => scheduleWorksDrawer(true, 60));
  $("worksDrawerHandle").addEventListener("mouseleave", () => scheduleWorksDrawer(false, 240));
  $("worksDrawer").addEventListener("mouseenter", () => {
    if (worksDrawerTimer) {
      clearTimeout(worksDrawerTimer);
      worksDrawerTimer = null;
    }
  });
  $("worksDrawer").addEventListener("mouseleave", () => scheduleWorksDrawer(false, 240));
  document.addEventListener("click", (event) => {
    if (!event.target.closest("#worksDrawer") && !event.target.closest("#worksDrawerHandle")) {
      setWorksDrawer(false);
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      if (closeTopModalByEscape()) return;
      setWorksDrawer(false);
      $("healthPanel").hidden = true;
      return;
    }
    if (event.key === "Tab") trapFocus(event);
  });
  $("newWorkBtn").addEventListener("click", () => {
    setWorksDrawer(false);
    $("createWorkCard").hidden = false;
    syncWorksView();
    $("newWorkName").focus();
  });
  $("createWorkCancelBtn").addEventListener("click", () => {
    $("createWorkCard").hidden = true;
    syncWorksView();
  });
  $("newWorkFile").addEventListener("change", () => {
    const file = $("newWorkFile").files[0];
    $("newWorkFileName").textContent = file ? `已选择：${file.name}` : "选择已写正文 TXT 文件，系统会自动记住前文";
  });
  $("createWorkSubmitBtn").addEventListener("click", createWork);
  $("worksList").addEventListener("click", (event) => {
    const item = event.target.closest(".work-list-item");
    if (!item || item.dataset.workId === state.currentWorkId) return;
    openWork(item.dataset.workId);
  });
  $("renameWorkBtn").addEventListener("click", renameWork);
  $("deleteWorkBtn").addEventListener("click", () => deleteWorkById(state.currentWorkId));
  document.querySelectorAll(".work-tab[data-work-tab]").forEach((button) => {
    button.addEventListener("click", () => setWorkTab(button.dataset.workTab));
  });

  // 章节草稿自动保存与停止/重试
  $("chapterText").addEventListener("input", scheduleSaveDraft);
  $("chapterPolishMode").addEventListener("change", scheduleSaveDraft);
  $("stopPolishBtn").addEventListener("click", stopChapterPolish);
  $("retryFailedBtn").addEventListener("click", retryFailedChapter);
  $("continuePendingBtn").addEventListener("click", continuePendingChapter);
  window.addEventListener("beforeunload", () => {
    if (state.currentWorkId) saveChapterDraftNow(state.currentWorkId);
  });

  // 章节风格选择
  $("chapterStylePicker").addEventListener("change", (event) => {
    if (event.target.dataset.role !== "enabled-style") return;
    const style = event.target.value;
    if (event.target.checked) {
      if (!state.enabledStyles.includes(style)) state.enabledStyles.push(style);
    } else {
      state.enabledStyles = state.enabledStyles.filter((item) => item !== style);
    }
    if (!state.enabledStyles.length) {
      event.target.checked = true;
      state.enabledStyles = [style];
      showToast("至少保留一个参与分析的风格", "warn");
    }
    if (!state.enabledStyles.includes(state.chapterFallbackStyle)) state.chapterFallbackStyle = state.enabledStyles[0];
    localStorage.setItem(ENABLED_STYLES_KEY, JSON.stringify(state.enabledStyles));
    renderChapterStyleControls();
  });
  $("chapterStyle").addEventListener("change", (event) => { state.chapterFallbackStyle = event.target.value; });

  // 整章输入与工具
  $("chapterUploadInput").addEventListener("change", async () => {
    const file = $("chapterUploadInput").files[0];
    if (!file) return;
    try {
      $("chapterText").value = await readTextFile(file);
      scheduleSaveDraft();
      showToast(`已读取 ${file.name}`, "success");
    } catch (error) {
      showError(error);
    } finally {
      $("chapterUploadInput").value = "";
    }
  });
  $("analyzeBtn").addEventListener("click", analyzeChapter);
  $("confirmBtn").addEventListener("click", confirmChapter);
  $("rhythmBtn").addEventListener("click", analyzeRhythm);
  $("inspireBtn").addEventListener("click", generateInspirations);
  $("closeInspireBtn").addEventListener("click", closeInspirePanel);
  $("inspireScrim").addEventListener("click", (event) => {
    if (event.target === $("inspireScrim")) closeInspirePanel();
  });
  $("inspireCards").addEventListener("click", (event) => {
    const button = event.target.closest('[data-action="adopt-inspiration"]');
    if (button) adoptInspiration(button.dataset.key);
  });

  // 分析批量操作与搜索
  $("applyBatchStyleBtn").addEventListener("click", applyBatchStyle);
  $("skipAllBtn").addEventListener("click", () => setAllAnalysisSkip(true));
  $("unskipAllBtn").addEventListener("click", () => setAllAnalysisSkip(false));
  $("analysisSearchInput").addEventListener("input", (event) => {
    state.analysisFilter = event.target.value;
    applyAnalysisFilters();
  });

  // 结果工具栏与快速定位
  $("resultsSearchInput").addEventListener("input", (event) => {
    state.resultsFilter.search = event.target.value;
    applyResultsFilters();
  });
  $("onlyFailedToggle").addEventListener("change", (event) => {
    state.resultsFilter.onlyFailed = event.target.checked;
    applyResultsFilters();
  });
  $("resultJumpSelect").addEventListener("change", (event) => {
    const value = event.target.value;
    if (value === "") return;
    const article = $("chapterResults").querySelector(`.result-item[data-idx="${value}"]`);
    if (!article) return;
    if (article.hidden) {
      state.resultsFilter.onlyFailed = false;
      state.resultsFilter.search = "";
      $("resultsSearchInput").value = "";
      $("onlyFailedToggle").checked = false;
      applyResultsFilters();
    }
    article.scrollIntoView({ behavior: "smooth", block: "center" });
    article.classList.add("flash-highlight");
    setTimeout(() => article.classList.remove("flash-highlight"), 1600);
    event.target.value = "";
  });

  // 分析列表
  $("analysisList").addEventListener("change", (event) => {
    const target = event.target;
    const idx = Number(target.dataset.idx);
    const item = state.analysisResults.find((entry) => entry.idx === idx);
    if (!item) return;
    if (target.dataset.role === "analysis-style") {
      item.finalStyle = target.value;
      scheduleSaveDraft();
    } else if (target.dataset.role === "fusion-style") {
      const style = target.value;
      const set = new Set(item.fusionSelected || []);
      if (target.checked) set.add(style); else set.delete(style);
      item.fusionSelected = Array.from(set);
      if (item.fusionSelected.length >= 2) renderAnalysisFusionSliders(idx);
      else {
        item.fusionWeights = {};
        const panel = $("analysisList").querySelector(`[data-fusion-weights="${idx}"]`);
        if (panel) panel.hidden = true;
      }
      scheduleSaveDraft();
    } else if (target.dataset.role === "skip") {
      scheduleSaveDraft();
    }
  });
  $("analysisList").addEventListener("input", (event) => {
    const target = event.target;
    if (target.dataset.role !== "analysis-weight") return;
    const idx = Number(target.dataset.idx);
    const item = state.analysisResults.find((entry) => entry.idx === idx);
    if (!item) return;
    const options = state.analysisOptions.length ? state.analysisOptions : state.enabledStyles;
    const selected = (item.fusionSelected || []).filter((style) => options.includes(style));
    item.fusionWeights = adjustWeights(selected, item.fusionWeights || {}, target.dataset.style, target.value);
    selected.forEach((style) => {
      const slider = $("analysisList").querySelector(`input[data-role="analysis-weight"][data-idx="${idx}"][data-style="${CSS.escape(style)}"]`);
      const label = $("analysisList").querySelector(`[data-weight-label="${idx}:${CSS.escape(style)}"]`);
      if (slider) slider.value = item.fusionWeights[style];
      if (label) label.textContent = `${item.fusionWeights[style]}%`;
    });
  });

  // 结果列表
  $("chapterResults").addEventListener("input", (event) => {
    if (event.target.dataset.role === "chapter-polished") {
      const idx = Number(event.target.dataset.idx);
      const result = findChapterResult(idx);
      if (result) result.polished = event.target.value;
      updateResultComparisonDom(idx);
      scheduleSaveDraft();
    }
  });
  $("chapterResults").addEventListener("change", (event) => {
    if (event.target.dataset.role === "result-style") {
      const idx = Number(event.target.dataset.idx);
      const result = findChapterResult(idx);
      if (result) result.style = event.target.value;
      scheduleSaveDraft();
    }
  });
  $("chapterResults").addEventListener("click", (event) => {
    const button = event.target.closest("[data-action]");
    if (!button) return;
    const idx = Number(button.dataset.idx);
    if (button.dataset.action === "rewrite") rewriteParagraph(idx, button);
    if (button.dataset.action === "edit-fusion") openFusionEditor(idx);
    if (button.dataset.action === "clear-fusion") clearParagraphFusion(idx);
    if (button.dataset.action === "set-result-view") setResultView(idx, button.dataset.view);
    if (button.dataset.action === "copy-paragraph") copyParagraphResult(idx);
  });

  // 融合编辑器
  $("fusionEditorPicker").addEventListener("change", () => {
    renderFusionEditor();
  });
  $("fusionEditorSliders").addEventListener("input", (event) => {
    if (event.target.dataset.role !== "fusion-editor-weight") return;
    const selected = getSelectedFusionEditorStyles();
    if (selected.length < 2) return;
    state.fusionEditorWeights = adjustWeights(selected, state.fusionEditorWeights, event.target.dataset.style, event.target.value);
    selected.forEach((style) => {
      const slider = $("fusionEditorSliders").querySelector(`input[data-style="${CSS.escape(style)}"]`);
      const label = $("fusionEditorSliders").querySelector(`[data-fusion-value="${CSS.escape(style)}"]`);
      if (slider) slider.value = state.fusionEditorWeights[style];
      if (label) label.textContent = `${state.fusionEditorWeights[style]}%`;
    });
  });
  $("fusionEditorCancelBtn").addEventListener("click", closeFusionEditor);
  $("fusionEditorConfirmBtn").addEventListener("click", confirmFusionEditor);

  // 导出与保存
  $("copyResultBtn").addEventListener("click", copyChapterResult);
  $("downloadBtn").addEventListener("click", downloadChapterResult);
  $("saveChapterBtn").addEventListener("click", saveChapterToWork);
  $("importExistingInput").addEventListener("change", () => importExistingText($("importExistingInput").files[0]));
  $("chaptersList").addEventListener("click", (event) => {
    const item = event.target.closest(".chapter-item");
    if (!item) return;
    selectChapter(Number(item.dataset.chapterId));
  });
  $("chapterSearchInput").addEventListener("input", renderChapters);
  $("chapterMoveUpBtn").addEventListener("click", () => moveChapter(-1));
  $("chapterMoveDownBtn").addEventListener("click", () => moveChapter(1));
  $("exportWorkBtn").addEventListener("click", exportCurrentWork);
  $("chapterExportBtn").addEventListener("click", () => exportChapter(state.currentChapterId));
  $("chapterDeleteBtn").addEventListener("click", () => deleteChapter(state.currentChapterId));
  $("chapterEditBtn").addEventListener("click", startChapterEdit);
  $("chapterCancelEditBtn").addEventListener("click", cancelChapterEdit);
  $("chapterSaveEditBtn").addEventListener("click", saveChapterEdit);
  $("chapterRenameBtn").addEventListener("click", renameChapter);
  $("memoryRefreshBtn").addEventListener("click", () => loadWorkMemory(true));
  $("memoryEditBtn").addEventListener("click", openWorkMemoryEditor);
  $("workMemoryCancelBtn").addEventListener("click", () => { $("workMemoryEditArea").hidden = true; });
  $("workMemorySaveBtn").addEventListener("click", saveWorkMemoryEdits);

  // 保存章节弹窗
  document.querySelectorAll('input[name="saveChapterMode"]').forEach((radio) => {
    radio.addEventListener("change", () => {
      const mode = document.querySelector('input[name="saveChapterMode"]:checked')?.value || "new";
      const overwrite = mode === "overwrite";
      $("saveChapterTarget").hidden = !overwrite;
      $("saveChapterOverwriteHint").hidden = !overwrite;
      if (overwrite) {
        const selected = state.chapters.find((chapter) => Number(chapter.id) === Number($("saveChapterTarget").value));
        if (selected) $("saveChapterTitleInput").value = selected.title || "";
      } else {
        const work = state.works.find((item) => item.id === state.currentWorkId);
        $("saveChapterTitleInput").value = `第${Number(work?.chapter_count || 0) + 1}章`;
      }
    });
  });
  $("saveChapterTarget").addEventListener("change", () => {
    const selected = state.chapters.find((chapter) => Number(chapter.id) === Number($("saveChapterTarget").value));
    if (selected) $("saveChapterTitleInput").value = selected.title || "";
  });
  $("saveChapterCancelBtn").addEventListener("click", () => closeSaveChapterModal(null));
  $("saveChapterConfirmBtn").addEventListener("click", () => {
    const mode = document.querySelector('input[name="saveChapterMode"]:checked')?.value || "new";
    const title = $("saveChapterTitleInput").value.trim();
    const chapterId = Number($("saveChapterTarget").value || 0);
    closeSaveChapterModal({ mode, title, chapterId });
  });
  $("saveChapterOverlay").addEventListener("click", (event) => {
    if (event.target === $("saveChapterOverlay")) closeSaveChapterModal(null);
  });

  // 单句与设置
  $("usageRefreshBtn").addEventListener("click", loadUsageSummary);
  $("diagnosticsBtn").addEventListener("click", loadDiagnostics);
  $("singleBtn").addEventListener("click", submitSingle);
  $("singleCopyBtn").addEventListener("click", copySingleResult);
  $("singleRetryBtn").addEventListener("click", submitSingle);
  document.querySelectorAll("[data-single-view]").forEach((button) => {
    button.addEventListener("click", () => setSingleView(button.dataset.singleView));
  });
  $("singleResultTextarea").addEventListener("input", (event) => {
    if (state.singleLast) {
      state.singleLast.polished = event.target.value;
      $("singleWordCount").textContent = wordCountChangeLabel(state.singleLast.original, state.singleLast.polished);
      if (state.singleView === "diff") {
        $("singleDiffView").innerHTML = buildDiffPanesHtml(state.singleLast.original, state.singleLast.polished);
      }
    }
  });
  $("singleFusionPicker").addEventListener("change", (event) => {
    if (event.target.dataset.role !== "single-fusion-style") return;
    const style = event.target.value;
    const set = new Set(state.singleFusionSelected || []);
    if (event.target.checked) set.add(style); else set.delete(style);
    state.singleFusionSelected = Array.from(set);
    if (state.singleFusionSelected.length >= 2) {
      state.singleFusionWeights = normalizeWeights(state.singleFusionSelected, state.singleFusionWeights || {});
    } else {
      state.singleFusionWeights = {};
    }
    renderSingleFusionPicker();
  });
  $("singleFusionSliders").addEventListener("input", (event) => {
    if (event.target.dataset.role !== "single-fusion-weight") return;
    const selected = state.singleFusionSelected || [];
    if (selected.length < 2) return;
    state.singleFusionWeights = adjustWeights(selected, state.singleFusionWeights || {}, event.target.dataset.style, event.target.value);
    selected.forEach((style) => {
      const slider = $("singleFusionSliders").querySelector(`input[data-style="${CSS.escape(style)}"]`);
      const label = $("singleFusionSliders").querySelector(`[data-single-fusion-value="${CSS.escape(style)}"]`);
      if (slider) slider.value = state.singleFusionWeights[style];
      if (label) label.textContent = `${state.singleFusionWeights[style]}%`;
    });
  });
  $("saveSettingsBtn").addEventListener("click", saveSettings);
  $("resetSettingsBtn").addEventListener("click", resetSettings);
  $("settingTheme").addEventListener("change", (event) => {
    applyTheme(event.target.value);
  });
  $("settingTemp").addEventListener("input", () => { $("settingTempValue").textContent = $("settingTemp").value; });
  $("trainClassifierBtn").addEventListener("click", trainClassifier);

  // 最近润色历史
  $("historyRefreshBtn").addEventListener("click", loadHistory);
  $("historyWorkFilter").addEventListener("change", loadHistory);
  $("historyList").addEventListener("click", (event) => {
    const button = event.target.closest("[data-history-action]");
    if (!button) return;
    const id = Number(button.dataset.historyId);
    const action = button.dataset.historyAction;
    if (action === "view") openHistoryDetail(id);
    if (action === "copy") copyHistoryItem(id);
    if (action === "export") exportHistoryItem(id);
    if (action === "delete") deleteHistoryItem(id);
  });
  $("historyDetailCloseBtn").addEventListener("click", closeHistoryDetail);
  $("historyDetailOverlay").addEventListener("click", (event) => {
    if (event.target === $("historyDetailOverlay")) closeHistoryDetail();
  });
  $("historyDetailCopyBtn").addEventListener("click", () => {
    if (state.historyDetail) copyTextToClipboard(historyTextFromItem(state.historyDetail), "已复制这次润色结果");
  });
  $("historyDetailExportBtn").addEventListener("click", () => {
    if (state.historyDetail) exportHistoryItem(state.historyDetail.id);
  });
  $("historyDetailDeleteBtn").addEventListener("click", () => {
    if (state.historyDetail) deleteHistoryItem(state.historyDetail.id);
  });

  // 风格库
  $("newStyleBtn").addEventListener("click", () => openStyleWizard("new"));
  document.querySelectorAll(".detail-tab[data-style-detail-tab]").forEach((button) => {
    button.addEventListener("click", () => setStyleDetailTab(button.dataset.styleDetailTab));
  });
  $("styleWizardCloseBtn").addEventListener("click", () => {
    stopAgentPolling();
    stopFullImportPolling();
    state.agentJobId = null;
    state.fullImportJobId = null;
    $("agentProgressCard").hidden = true;
    $("fullImportProgressCard").hidden = true;
    $("screenResultsCard").hidden = true;
    if (state.detailStyle) openStyleDetail(state.detailStyle);
    else { showStyleRight("placeholder"); renderStylesList(); }
  });
  document.querySelectorAll('input[name="styleMode"]').forEach((radio) => radio.addEventListener("change", updateStyleModeFields));
  document.querySelectorAll(".wizard-tab").forEach((button) => {
    button.addEventListener("click", () => setWizardTab(button.dataset.wizardTab));
  });
  $("styleSourceFile").addEventListener("change", () => {
    const file = $("styleSourceFile").files[0];
    $("styleSourceFileName").textContent = file ? `已选择：${file.name}` : "选择 TXT 文件，系统会自动挑出和风格相似的片段";
  });
  $("agentSourceFile").addEventListener("change", () => {
    const file = $("agentSourceFile").files[0];
    $("agentSourceFileName").textContent = file ? `已选择：${file.name}` : "选择 TXT 文件，最大 5MB";
  });
  $("fullImportFile").addEventListener("change", () => {
    const file = $("fullImportFile").files[0];
    $("fullImportFileName").textContent = file
      ? `已选择：${file.name}（${(file.size / 1024 / 1024).toFixed(1)}MB）`
      : "选择整本小说 TXT（支持 5MB 以上，最大 50MB）";
  });
  $("startScreenBtn").addEventListener("click", startScreen);
  $("startAgentScreenBtn").addEventListener("click", startAgentScreen);
  $("startFullImportBtn").addEventListener("click", startFullImport);
  $("retryFullImportBtn").addEventListener("click", () => {
    if (state.lastFullImportFile) {
      const mode = document.querySelector('input[name="styleMode"]:checked')?.value || "new";
      const styleName = mode === "new" ? $("styleNameInput").value.trim() : $("existingStyleSelect").value;
      if (!styleName) return showToast("请填写或选择风格名称", "warn");
      startFullImportWithFile(state.lastFullImportFile, styleName);
    } else {
      showToast("请先重新选择要上传的 TXT 文件", "warn");
      $("fullImportFile").focus();
      $("fullImportFile").click();
    }
  });
  $("candidateList").addEventListener("change", (event) => {
    if (event.target.dataset.role === "candidate") {
      const index = Number(event.target.dataset.index);
      if (state.candidates[index]) state.candidates[index].checked = event.target.checked;
      renderScreenResults();
    }
  });
  $("selectAllCandidatesBtn").addEventListener("click", () => {
    const allChecked = state.candidates.every((item) => item.checked);
    state.candidates.forEach((item) => { item.checked = !allChecked; });
    renderScreenResults();
  });
  $("commitCandidatesBtn").addEventListener("click", commitCandidates);
  $("stylesList").addEventListener("click", (event) => {
    const button = event.target.closest(".style-list-item");
    if (button) openStyleDetail(button.dataset.style);
  });
  $("expandStyleBtn").addEventListener("click", () => openStyleWizard("existing", state.detailStyle));
  $("fullImportStyleBtn").addEventListener("click", () => {
    openStyleWizard("existing", state.detailStyle);
    setWizardTab("full");
  });
  $("renameStyleBtn").addEventListener("click", renameCurrentStyle);
  $("hideStyleBtn").addEventListener("click", toggleCurrentStyleHidden);
  $("showHiddenStyles").addEventListener("change", renderStylesList);
  $("deleteStyleBtn").addEventListener("click", deleteCurrentStyle);
  $("exportStyleBtn").addEventListener("click", exportCurrentStyle);
  $("importStyleInput").addEventListener("change", (event) => {
    const file = event.target.files && event.target.files[0];
    if (file) importStyleFromFile(file);
  });
  $("editStyleCardBtn").addEventListener("click", editStyleCard);
  $("saveStyleCardBtn").addEventListener("click", saveStyleCard);
  $("cancelStyleCardBtn").addEventListener("click", cancelStyleCardEdit);
  $("regenerateStyleCardBtn").addEventListener("click", regenerateStyleCard);
  $("addSegmentBtn").addEventListener("click", addSegment);
  $("styleDetailMoreBtn").addEventListener("click", loadMoreStyleDetail);
  $("styleDetailList").addEventListener("click", (event) => {
    const button = event.target.closest("[data-action]");
    if (!button) return;
    const id = Number(button.dataset.itemId);
    if (button.dataset.action === "edit-segment") editSegment(id);
    if (button.dataset.action === "delete-segment") deleteSegment(id);
  });
  $("styleDetailList").addEventListener("change", (event) => {
    if (event.target.dataset.role !== "segment-select") return;
    const id = Number(event.target.dataset.itemId);
    if (event.target.checked) state.detailSelected.add(id);
    else state.detailSelected.delete(id);
    const row = event.target.closest(".segment-item");
    if (row) row.classList.toggle("selected", event.target.checked);
    updateSegmentSelectionUi();
  });
  let segmentSearchTimer = null;
  $("segmentSearchInput").addEventListener("input", (event) => {
    state.detailFilters.q = event.target.value.trim();
    clearTimeout(segmentSearchTimer);
    segmentSearchTimer = setTimeout(() => loadStyleDetailData(true), 280);
  });
  $("segmentSourceFilter").addEventListener("change", (event) => {
    state.detailFilters.source_file = event.target.value;
    state.detailSelected = new Set();
    loadStyleDetailData(true);
  });
  $("segmentBatchFilter").addEventListener("change", (event) => {
    state.detailFilters.batch_id = event.target.value;
    state.detailSelected = new Set();
    loadStyleDetailData(true);
  });
  $("segmentSortSelect").addEventListener("change", (event) => {
    state.detailFilters.sort = event.target.value;
    loadStyleDetailData(true);
  });
  $("segmentSelectAllBtn").addEventListener("click", () => {
    const allChecked = state.detailItems.length > 0 && state.detailItems.every((item) => state.detailSelected.has(Number(item.id)));
    if (allChecked) {
      state.detailItems.forEach((item) => state.detailSelected.delete(Number(item.id)));
    } else {
      state.detailItems.forEach((item) => state.detailSelected.add(Number(item.id)));
    }
    renderStyleDetail();
  });
  $("segmentBatchDeleteBtn").addEventListener("click", batchDeleteSegments);
}

async function init() {
  loadSettings();
  renderSettingsForm();
  bindEvents();
  setupModalAccessibility();
  loadAssistantSessions();
  await Promise.all([loadHealth(), loadStyles(), loadWorks()]);
  renderOnboarding();
  applyConfigGate();
  maybeShowFirstTutorial();
  resumeFullImportIfAny();
  resumeAgentJobIfAny();
}

document.addEventListener("DOMContentLoaded", init);
