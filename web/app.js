const ENABLED_STYLES_KEY = "novel_polisher_enabled_styles";
const THEME_KEY = "novel_polisher_theme";
const SETTINGS_KEY = "novel_polisher_settings";

const DEFAULT_SETTINGS = {
  contextStrategy: "parallel",
  qualityGate: "medium",
  defaultMemoryId: "",
  temperature: 0.7,
  systemRole: "master_writer",
  skipShortParagraphs: true,
};

const TAB_META = {
  single: { eyebrow: "WORKSPACE 01", title: "单句润色", subtitle: "为短句与短段落精准匹配风格参考。" },
  chapter: { eyebrow: "WORKSPACE 02", title: "整章润色", subtitle: "段落路由、融合权重与 Agent 润色的一站式工作台。" },
  memory: { eyebrow: "WORKSPACE 03", title: "记忆库管理", subtitle: "按小说项目维护专属设定与前文上下文。" },
  library: { eyebrow: "WORKSPACE 04", title: "风格库扩充", subtitle: "ETL 清洗、语义筛选与人机协同入库。" },
  manage: { eyebrow: "WORKSPACE 05", title: "风格库管理", subtitle: "风格画像、片段管理与数据血缘追踪。" },
  settings: { eyebrow: "WORKSPACE 06", title: "系统设置", subtitle: "上下文策略、质量门禁与大模型行为配置。" },
  agent: { eyebrow: "WORKSPACE 07", title: "Agent 工作台", subtitle: "计划、工具调用、门禁修复与人工审批的一次运行。" },
};

const state = {
  styles: [],
  styleStats: [],
  selectedStyle: "",
  chapterResults: [],
  analysisResults: [],
  candidates: [],
  styleName: "",
  sourceFile: "",
  batchId: "",
  singleWeights: {},
  memories: [],
  chapterHealth: null,
  settings: { ...DEFAULT_SETTINGS },
};

const $ = (id) => document.getElementById(id);
let fusionEditorIdx = null;
let fusionEditorWeights = {};

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char]);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: options.body instanceof FormData
      ? options.headers
      : { "Content-Type": "application/json", ...(options.headers || {}) },
  });

  if (!response.ok) {
    let message = `请求失败（${response.status}）`;
    const rawText = await response.text();
    try {
      const payload = JSON.parse(rawText);
      if (payload.detail) message = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
      else if (rawText) message = rawText;
    } catch (_) {
      if (rawText) message = rawText;
    }
    throw new Error(message);
  }
  return response.json();
}

function showToast(message, type = "info") {
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  toast.textContent = message;
  toast.title = "点击关闭";
  toast.addEventListener("click", () => toast.remove());
  $("toastContainer").appendChild(toast);
  setTimeout(() => toast.remove(), 4200);
}

let appModalMode = "confirm";
let appModalCallback = null;

function closeAppModal() {
  $("appModalOverlay").hidden = true;
  appModalCallback = null;
  document.body.style.overflow = "";
}

function openAppModal({
  title,
  message = "",
  mode = "confirm",
  defaultValue = "",
  hint = "",
  confirmText = "确认",
  cancelText = "取消",
  danger = false,
  onConfirm = null,
}) {
  appModalMode = mode;
  appModalCallback = onConfirm;

  $("appModalEyebrow").textContent = mode === "prompt" ? "INPUT" : "CONFIRM";
  $("appModalTitle").textContent = title;

  const messageEl = $("appModalMessage");
  messageEl.textContent = message;
  messageEl.hidden = !message;

  const field = $("appModalField");
  const input = $("appModalInput");
  const hintEl = $("appModalHint");
  field.hidden = mode !== "prompt";
  input.value = defaultValue;
  hintEl.textContent = hint;
  hintEl.hidden = !hint;

  const confirmBtn = $("appModalConfirmBtn");
  confirmBtn.textContent = confirmText;
  confirmBtn.className = `btn ${danger ? "danger" : "primary"}`;
  $("appModalCancelBtn").textContent = cancelText;

  $("appModalOverlay").hidden = false;
  document.body.style.overflow = "hidden";

  if (mode === "prompt") {
    input.focus();
    input.select();
  } else {
    confirmBtn.focus();
  }
}

function openConfirm(title, message, callback, options = {}) {
  openAppModal({ title, message, mode: "confirm", onConfirm: callback, ...options });
}

function openPrompt(title, defaultValue, callback, options = {}) {
  openAppModal({ title, mode: "prompt", defaultValue, onConfirm: callback, ...options });
}

function confirmAppModal() {
  const callback = appModalCallback;
  const value = appModalMode === "prompt" ? $("appModalInput").value : true;
  closeAppModal();
  if (typeof callback === "function") callback(value);
}

function setLoading(button, loading, loadingText = "处理中...") {
  if (loading) {
    button.dataset.original = button.textContent;
    button.textContent = loadingText;
    button.disabled = true;
  } else {
    button.textContent = button.dataset.original || button.textContent;
    button.disabled = false;
    delete button.dataset.original;
  }
}

function applyTheme(theme) {
  const resolved = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = resolved;
  localStorage.setItem(THEME_KEY, resolved);
  const button = $("themeToggle");
  if (button) button.textContent = resolved === "dark" ? "☀" : "◐";
}

function toggleTheme() {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
}

function updateScrollProgress() {
  const scrollable = document.documentElement.scrollHeight - window.innerHeight;
  const percent = scrollable > 0 ? (window.scrollY / scrollable) * 100 : 0;
  $("scrollProgress").style.width = `${Math.min(100, Math.max(0, percent))}%`;
}

function handleGlobalShortcut(event) {
  const target = event.target;
  const isTyping = target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);

  if (event.key === "Escape" && !$("appModalOverlay").hidden) {
    event.preventDefault();
    closeAppModal();
    return;
  }

  if (event.altKey && /^[1-6]$/.test(event.key)) {
    const tabs = document.querySelectorAll(".tab");
    const selected = tabs[Number(event.key) - 1];
    if (selected) {
      event.preventDefault();
      activateTab(selected.dataset.tab);
    }
    return;
  }

  if (event.key === "\\" && !isTyping) {
    event.preventDefault();
    toggleTheme();
  }
}

function fillSelect(select, styles, preferred) {
  const current = preferred || select.value;
  select.innerHTML = styles.length
    ? styles.map((style) => `<option value="${escapeHtml(style)}">${escapeHtml(style)}</option>`).join("")
    : '<option value="">暂无风格</option>';
  if (styles.includes(current)) select.value = current;
}

function getEnabledStyles() {
  const raw = localStorage.getItem(ENABLED_STYLES_KEY);
  if (raw === null) return [...state.styles];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [...state.styles];
    const valid = new Set(state.styles.length ? state.styles : parsed);
    return parsed.filter((style) => valid.has(style));
  } catch (_) {
    return [...state.styles];
  }
}

function getEnabledStylesFromCheckboxes() {
  return Array.from($("styleDirectory").querySelectorAll('input[data-role="enabled"]:checked'))
    .map((input) => input.value);
}

function captureAnalysisState() {
  const container = $("analysisList");
  if (!container || !state.analysisResults.length) return;

  state.analysisResults.forEach((item, index) => {
    const idx = item.idx ?? index;
    const select = container.querySelector(`select[data-idx="${idx}"]`);
    if (select?.value) item.finalStyle = select.value;
    item.fusionSelected = Array.from(
      container.querySelectorAll(`input[data-role="fusion-style"][data-idx="${idx}"]:checked`)
    ).map((input) => input.value);
  });
}

function saveEnabledStyles(styles) {
  captureAnalysisState();
  localStorage.setItem(ENABLED_STYLES_KEY, JSON.stringify(styles));
  state.singleWeights = Object.fromEntries(
    Object.entries(state.singleWeights).filter(([style]) => styles.includes(style))
  );
  state.analysisResults.forEach((item) => {
    item.fusionWeights = Object.fromEntries(
      Object.entries(item.fusionWeights || {}).filter(([style]) => styles.includes(style))
    );
    item.fusionSelected = (item.fusionSelected || []).filter((style) => styles.includes(style));
  });
  if (state.analysisResults.length) {
    renderAnalysisResults({ paragraphs: state.analysisResults, enabled_styles: styles });
  }
  renderStyleDirectory();
  renderStyleControls();
}

function syncEnabledStyles() {
  const raw = localStorage.getItem(ENABLED_STYLES_KEY);
  if (raw === null) {
    localStorage.setItem(ENABLED_STYLES_KEY, JSON.stringify(state.styles));
    return;
  }
  const enabled = getEnabledStyles();
  localStorage.setItem(ENABLED_STYLES_KEY, JSON.stringify(enabled));
}

function setAllEnabledStyles(checked) {
  saveEnabledStyles(checked ? [...state.styles] : []);
}

function renderStyleControls() {
  const enabled = getEnabledStyles();

  state.singleWeights = Object.fromEntries(
    Object.entries(state.singleWeights || {}).filter(([style]) => enabled.includes(style))
  );
  if (!Object.keys(state.singleWeights).length && enabled.length) {
    state.singleWeights = { [enabled[0]]: 100 };
  }

  fillSelect($("chapterStyle"), enabled, $("chapterStyle").value);
  renderStylePicker("single", enabled);
  renderWeightSliders("single", state.singleWeights);

  const hasEnabled = enabled.length > 0;
  $("singleBtn").disabled = !hasEnabled;
  $("analyzeBtn").disabled = !hasEnabled;
  $("confirmBtn").disabled = !hasEnabled || !state.analysisResults.length;

  $("singleEnabledHint").textContent = hasEnabled
    ? `单句润色仅使用已启用风格：${enabled.join("、")}`
    : "未启用任何风格库，单句润色不可用。请到“风格库管理”中勾选。";

  $("enabledStylesHint").textContent = hasEnabled
    ? `当前启用 ${enabled.length}/${state.styles.length} 个风格库：${enabled.join("、")}`
    : "当前未启用任何风格库，所有润色入口均不可用。请在“风格库管理”中勾选。";
}

function getSelectedSingleStyles() {
  return Array.from($("singleStylePicker").querySelectorAll("input:checked"))
    .map((input) => input.value);
}

function renderStylePicker(scope, enabled) {
  const container = $(`${scope}StylePicker`);
  if (!container) return;

  if (!enabled.length) {
    container.innerHTML = '<div class="empty-state small">暂无可用风格库</div>';
    $("singleWeightsPanel").hidden = true;
    return;
  }

  container.innerHTML = enabled.map((style) => `
    <label class="style-picker-label">
      <input type="checkbox" value="${escapeHtml(style)}" ${state.singleWeights[style] !== undefined ? "checked" : ""} />
      <span>${escapeHtml(style)}</span>
    </label>
  `).join("");
}

function renderWeightSliders(scope, weights) {
  const panel = $("singleWeightsPanel");
  const container = $("singleWeightSliders");
  const styles = Object.keys(weights);

  if (styles.length < 2) {
    panel.hidden = true;
    container.innerHTML = "";
    $("singleWeightTotal").textContent = "100%";
    return;
  }

  panel.hidden = false;
  container.innerHTML = styles.map((style) => `
    <div class="weight-row">
      <span title="${escapeHtml(style)}">${escapeHtml(style)}</span>
      <input type="range" min="0" max="100" step="1" value="${weights[style]}" data-style="${escapeHtml(style)}" aria-label="${escapeHtml(style)} 权重" />
      <span class="weight-value" data-value-style="${escapeHtml(style)}">${weights[style]}%</span>
    </div>
  `).join("");
  updateSingleWeightTotal();
}

function updateSingleWeightTotal() {
  const total = Object.values(state.singleWeights).reduce((sum, value) => sum + Number(value), 0);
  $("singleWeightTotal").textContent = `${Math.round(total)}%`;
}

function syncSinglePickerWeights() {
  const selected = getSelectedSingleStyles();
  const next = {};
  const base = selected.length ? Math.floor(100 / selected.length) : 0;

  selected.forEach((style, index) => {
    next[style] = index === 0 ? 100 - base * (selected.length - 1) : base;
  });

  state.singleWeights = next;
  renderWeightSliders("single", next);
}

function getSingleStyleWeights() {
  const selected = getSelectedSingleStyles();
  if (selected.length < 2) return null;
  const total = selected.reduce((sum, style) => sum + Number(state.singleWeights[style] || 0), 0);
  if (total <= 0) return null;

  return Object.fromEntries(
    selected.map((style) => [style, Number(state.singleWeights[style] || 0) / total])
  );
}

function getPrimarySingleStyle() {
  const selected = getSelectedSingleStyles();

  if (selected.length === 1) {
    return selected[0];
  }

  const weights = getSingleStyleWeights();
  if (weights && Object.keys(weights).length) {
    return Object.entries(weights).sort((a, b) => b[1] - a[1])[0][0];
  }

  if (selected.length > 1) {
    return selected[0];
  }

  return Object.keys(state.singleWeights || {})[0] || "";
}

function findAnalysisItem(idx) {
  return state.analysisResults.find((item) => item.idx === idx)
    || state.analysisResults[idx]
    || null;
}

function getSelectedFusionStyles(idx) {
  return Array.from($("analysisList").querySelectorAll(`input[data-role="fusion-style"][data-idx="${idx}"]:checked`))
    .map((input) => input.value);
}

function equalFusionWeights(styles) {
  if (!styles.length) return {};
  const base = Math.floor(100 / styles.length);
  return Object.fromEntries(
    styles.map((style, index) => [style, index === 0 ? 100 - base * (styles.length - 1) : base])
  );
}

function renderFusionSliders(idx) {
  const item = findAnalysisItem(idx);
  if (!item) return;

  const selected = getSelectedFusionStyles(idx);
  const panel = $("analysisList").querySelector(`[data-fusion-weights="${idx}"]`);
  const container = $("analysisList").querySelector(`[data-fusion-sliders="${idx}"]`);
  const totalEl = $("analysisList").querySelector(`[data-fusion-total="${idx}"]`);
  if (!panel || !container || !totalEl) return;

  if (selected.length < 2) {
    item.fusionWeights = {};
    panel.hidden = true;
    container.innerHTML = "";
    totalEl.textContent = "0%";
    return;
  }

  const current = item.fusionWeights || {};
  const keysMatch = selected.every((style) => current[style] !== undefined)
    && Object.keys(current).length === selected.length;
  item.fusionWeights = keysMatch ? current : equalFusionWeights(selected);
  const weights = item.fusionWeights;

  panel.hidden = false;
  container.innerHTML = selected.map((style) => `
    <div class="weight-row">
      <span title="${escapeHtml(style)}">${escapeHtml(style)}</span>
      <input type="range" min="0" max="100" step="1" value="${weights[style]}" data-idx="${idx}" data-style="${escapeHtml(style)}" aria-label="第 ${idx + 1} 段 ${escapeHtml(style)} 权重" />
      <span class="weight-value" data-value-style="${escapeHtml(style)}">${weights[style]}%</span>
    </div>
  `).join("");
  totalEl.textContent = "100%";
}

function syncFusionSelection(idx) {
  renderFusionSliders(idx);
}

function applyFusionSliderChange(idx, changedStyle, rawValue) {
  const item = findAnalysisItem(idx);
  const selected = getSelectedFusionStyles(idx);
  if (!item || selected.length < 2) return;

  const value = Math.max(0, Math.min(100, Math.round(Number(rawValue) || 0)));
  const others = selected.filter((style) => style !== changedStyle);
  const previous = item.fusionWeights || equalFusionWeights(selected);
  const otherTotal = others.reduce((sum, style) => sum + Number(previous[style] || 0), 0);
  const remaining = 100 - value;

  const shares = others.map((style, order) => {
    const exact = otherTotal > 0
      ? remaining * Number(previous[style] || 0) / otherTotal
      : remaining / others.length;
    return {
      style,
      order,
      base: Math.floor(exact),
      fraction: exact - Math.floor(exact),
    };
  });

  let leftover = remaining - shares.reduce((sum, share) => sum + share.base, 0);
  shares.sort((a, b) => b.fraction - a.fraction || a.order - b.order);
  for (let i = 0; i < shares.length && leftover > 0; i += 1, leftover -= 1) {
    shares[i].base += 1;
  }

  const weights = { [changedStyle]: value };
  shares.forEach((share) => { weights[share.style] = share.base; });
  item.fusionWeights = weights;

  const container = $("analysisList").querySelector(`[data-fusion-sliders="${idx}"]`);
  Object.entries(weights).forEach(([style, weight]) => {
    const slider = container.querySelector(`input[data-style="${CSS.escape(style)}"]`);
    const label = container.querySelector(`[data-value-style="${CSS.escape(style)}"]`);
    if (slider) slider.value = weight;
    if (label) label.textContent = `${weight}%`;
  });
}

function getParagraphStyleWeights(idx) {
  const item = findAnalysisItem(idx);
  const selected = getSelectedFusionStyles(idx);
  if (!item || selected.length < 2) return null;

  const raw = item.fusionWeights || {};
  const total = selected.reduce((sum, style) => sum + Number(raw[style] || 0), 0);
  if (total <= 0) return null;

  return Object.fromEntries(
    selected.map((style) => [style, Number(raw[style] || 0) / total])
  );
}

function renderEnabledHint() {
  renderStyleControls();
}

function getSelectedMemoryId() {
  return $("chapterMemoryId")?.value || "";
}

function getPolishMode(selectId) {
  return $(selectId)?.value || "normal";
}

function loadSettings() {
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    state.settings = { ...DEFAULT_SETTINGS, ...saved };
  } catch (_) {
    state.settings = { ...DEFAULT_SETTINGS };
  }
  renderSettingsForm();
}

function persistSettings() {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(state.settings));
  renderSettingsPreview();
}

function renderSettingsForm() {
  const strategyInput = document.querySelector('input[name="context-strategy"][value="' + state.settings.contextStrategy + '"]');
  if (strategyInput) strategyInput.checked = true;
  $("setting-quality-gate").value = state.settings.qualityGate;
  $("setting-temperature").value = state.settings.temperature;
  $("temperatureValue").textContent = Number(state.settings.temperature).toFixed(1);
  $("setting-role").value = state.settings.systemRole;
  $("setting-skip-short").value = state.settings.skipShortParagraphs ? "1" : "0";
  renderSettingsPreview();
}

function renderSettingsPreview() {
  const target = $("settingsPreview");
  if (!target) return;
  target.textContent = JSON.stringify({
    context_strategy: state.settings.contextStrategy,
    quality_gate: state.settings.qualityGate,
    default_memory_id: state.settings.defaultMemoryId || null,
    temperature: Number(state.settings.temperature),
    system_role: state.settings.systemRole,
  }, null, 2);
}

function saveSettings(event) {
  event.preventDefault();
  state.settings.contextStrategy = document.querySelector('input[name="context-strategy"]:checked')?.value || "parallel";
  state.settings.qualityGate = $("setting-quality-gate").value;
  state.settings.temperature = Number($("setting-temperature").value);
  state.settings.systemRole = $("setting-role").value;
  state.settings.skipShortParagraphs = $("setting-skip-short").value === "1";
  persistSettings();
  showToast("系统设置已保存，后续润色请求将自动生效", "success");
}

function getRequestSettings() {
  return {
    context_strategy: state.settings.contextStrategy || "parallel",
    quality_gate: state.settings.qualityGate || "medium",
    temperature: Number(state.settings.temperature || 0.7),
    system_role: state.settings.systemRole || "master_writer",
  };
}

function renderRhythmReport(data) {
  const dialoguePercent = Math.round(Number(data.dialogue_ratio || 0) * 100);
  const feedbackHtml = (data.pacing_feedback || []).map((item) => `
    <div class="feedback-item ${escapeHtml(item.level || "info")}">${escapeHtml(item.message || "")}</div>
  `).join("");

  $("rhythmReport").hidden = false;
  $("rhythmReport").innerHTML = `
    <div class="rhythm-card">
      <div class="rhythm-head">
        <div>
          <div class="section-index">CHAPTER HEALTH</div>
          <h3>章节体检报告</h3>
        </div>
        <span class="badge">主导风格：${escapeHtml(data.dominant_style || "通用")}</span>
      </div>
      <div class="rhythm-grid">
        <div class="rhythm-metric">
          <span>平均句长</span>
          <strong>${Number(data.avg_sentence_length || 0).toFixed(1)} 字</strong>
        </div>
        <div class="rhythm-metric">
          <span>对话占比</span>
          <strong>${dialoguePercent}%</strong>
        </div>
        <div class="rhythm-metric">
          <span>短句占比</span>
          <strong>${Math.round(Number(data.short_sentence_ratio || 0) * 100)}%</strong>
        </div>
      </div>
      <div class="rhythm-bar" title="对话占比 ${dialoguePercent}%">
        <div class="rhythm-bar-fill" style="width:${Math.min(100, dialoguePercent)}%"></div>
      </div>
      <div class="rhythm-feedback">
        ${feedbackHtml || '<div class="feedback-item info">暂未生成节奏评语</div>'}
      </div>
      <p class="muted small">扫描 ${data.paragraphs || 0} 个自然段 · ${data.sentence_count || 0} 个完整句 / ${data.clause_count || 0} 个分句 · ${data.total_chars || 0} 字</p>
    </div>
  `;
}

async function analyzeRhythm() {
  const chapterText = $("chapterText").value.trim();
  if (!chapterText) return showToast("请输入整章文本", "warn");
  if (!getAgentApiKey()) {
    return showToast("章节体检已切换到 Agent，请先到 Agent 工作台填写访问密钥（API Key）", "warn");
  }

  const button = $("rhythmBtn");
  setLoading(button, true, "正在体检...");
  try {
    const data = await api("/api/v1/chapter/rhythm", {
      method: "POST",
      headers: agentAuthHeaders(),
      body: JSON.stringify({ chapter_text: chapterText }),
    });
    state.chapterHealth = data;
    renderRhythmReport(data);
    showToast("章节体检报告已生成，后续润色将自动继承宏观约束", "success");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    setLoading(button, false);
  }
}

const INSPIRATION_META = {
  A: { title: "突发变故与冲突", tone: "warning", icon: "⚡" },
  B: { title: "人物内心的情感反转", tone: "info", icon: "◐" },
  C: { title: "环境氛围烘托与过渡", tone: "success", icon: "❋" },
};

function openInspirePanel() {
  $("inspire-panel").hidden = false;
  $("inspireScrim").hidden = false;
  document.body.style.overflow = "hidden";
}

function closeInspirePanel() {
  $("inspire-panel").hidden = true;
  $("inspireScrim").hidden = true;
  document.body.style.overflow = "";
}

function renderInspirations(inspirations) {
  $("inspireCards").innerHTML = ["A", "B", "C"].map((key) => {
    const meta = INSPIRATION_META[key];
    const branch = inspirations?.[key];
    const isStructured = branch && typeof branch === "object";
    const ok = isStructured ? branch.ok !== false : Boolean(branch);
    const content = (isStructured ? branch.text : branch) || "暂未生成该方向灵感。";
    return `
      <article class="inspire-card ${meta.tone}${ok ? "" : " is-disabled"}">
        <div class="inspire-card-head">
          <span class="inspire-letter">${key}</span>
          <div>
            <h3>${meta.icon} ${meta.title}</h3>
          </div>
        </div>
        <p>${escapeHtml(content)}</p>
        <button type="button" class="btn ghost small-btn" data-action="adopt-inspiration" data-key="${key}" ${ok ? "" : "disabled"}>${ok ? "✨ 采用此灵感" : "⚠️ 生成失败，请重试"}</button>
      </article>
    `;
  }).join("");
}

async function generateInspirations() {
  const contextText = $("chapterText").value.trim();
  if (contextText.length < 20) return showToast("请先写一段前文（至少 20 字）", "warn");
  if (!getAgentApiKey()) {
    return showToast("剧情灵感已切换到 Agent，请先到 Agent 工作台填写访问密钥（API Key）", "warn");
  }

  const button = $("inspireBtn");
  setLoading(button, true, "正在构思...");
  try {
    const data = await api("/api/v1/chapter/inspire", {
      method: "POST",
      headers: agentAuthHeaders(),
      body: JSON.stringify({
        context_text: contextText,
        memory_id: getSelectedMemoryId() || null,
        style: $("chapterStyle").value || "通用",
      }),
    });
    renderInspirations(data.inspirations || {});
    openInspirePanel();
    showToast("三条剧情灵感已生成", "success");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    setLoading(button, false);
  }
}

function adoptInspiration(key) {
  const button = $("inspireCards").querySelector(`.inspire-card [data-key="${CSS.escape(key)}"]`);
  if (!button || button.disabled) {
    return showToast(`灵感 ${key} 生成失败，请重新生成后再采用`, "warn");
  }
  const content = button.closest(".inspire-card")?.querySelector("p")?.textContent || "";
  if (!content.trim()) return showToast(`灵感 ${key} 内容为空，无法采用`, "warn");
  const textarea = $("chapterText");
  const separator = textarea.value.trim() ? "\n\n" : "";

  textarea.value = `${textarea.value}${separator}${content}`;
  textarea.scrollTop = textarea.scrollHeight;
  textarea.focus();
  closeInspirePanel();
  showToast(`已采用灵感 ${key}，可继续润色`, "success");
}

async function loadMemoryList() {
  const data = await api("/api/memory/list");
  state.memories = data.memories || [];
  renderMemoryList();
  renderMemorySelect();
}

function renderMemorySelect() {
  const options = '<option value="">不使用记忆库</option>' +
    state.memories.map((item) => `
      <option value="${escapeHtml(item.id)}">${escapeHtml(item.name)}（${item.count} 条）</option>
    `).join("");

  const chapterSelect = $("chapterMemoryId");
  if (chapterSelect) {
    const current = chapterSelect.value;
    chapterSelect.innerHTML = options;
    if (state.memories.some((item) => item.id === current)) chapterSelect.value = current;
  }

  const settingsSelect = $("setting-default-memory");
  if (settingsSelect) {
    const current = state.settings.defaultMemoryId;
    settingsSelect.innerHTML = options;
    settingsSelect.value = state.memories.some((item) => item.id === current) ? current : "";
    state.settings.defaultMemoryId = settingsSelect.value;
    renderSettingsPreview();
  }

  const agentSelect = $("agentMemory");
  if (agentSelect) {
    const current = agentSelect.value;
    agentSelect.innerHTML = options;
    if (state.memories.some((item) => item.id === current)) agentSelect.value = current;
  }
}

function applyDefaultMemory() {
  const select = $("chapterMemoryId");
  if (!select) return;
  const defaultId = state.settings.defaultMemoryId;
  if (defaultId && state.memories.some((item) => item.id === defaultId)) {
    select.value = defaultId;
  }
}

function renderMemoryList() {
  const container = $("memoryList");
  $("memoryListMeta").textContent = `共 ${state.memories.length} 个记忆库`;
  if (!state.memories.length) {
    container.innerHTML = '<div class="empty-state">还没有记忆库，请先创建一个。</div>';
    return;
  }

  container.innerHTML = state.memories.map((item) => `
    <details class="memory-card" data-memory-id="${escapeHtml(item.id)}">
      <summary class="memory-summary">
        <div class="memory-summary-main">
          <h3>${escapeHtml(item.name)}</h3>
          <span class="badge">共 ${item.count} 条片段</span>
        </div>
        <div class="memory-summary-actions">
          <span class="memory-toggle" aria-hidden="true">
            <span class="memory-toggle-closed">展开详情 🔽</span>
            <span class="memory-toggle-open">收起详情 ⬆️</span>
          </span>
          <button type="button" class="btn ghost danger small-btn" data-action="delete-memory" data-id="${escapeHtml(item.id)}">删除 🗑️</button>
        </div>
      </summary>
      <div class="memory-details-body">
        <p class="memory-id">ID: ${escapeHtml(item.id)}</p>
        <div class="memory-context-box">
          <strong>最近设定（前情提要）</strong>
          <p>${item.last_context ? escapeHtml(item.last_context) : "暂无最近设定，上传语料后将自动记录最后一段作为前情提要。"}</p>
          <small>这是润色时自动继承的上下文。</small>
        </div>
        <div class="memory-upload-row">
          <input type="file" accept=".txt,text/plain" data-memory-file="${escapeHtml(item.id)}" />
          <button type="button" class="btn ghost small-btn" data-action="upload-memory" data-id="${escapeHtml(item.id)}">追加到此记忆库</button>
        </div>
      </div>
    </details>
  `).join("");
}

async function createMemory(event) {
  event.preventDefault();
  const name = $("memoryName").value.trim();
  if (!name) return showToast("请填写记忆库名称", "warn");

  const button = $("createMemoryBtn");
  setLoading(button, true, "创建中...");
  try {
    await api("/api/memory/create", {
      method: "POST",
      body: JSON.stringify({ name }),
    });
    $("memoryName").value = "";
    await loadMemoryList();
    showToast(`记忆库【${name}】已创建`, "success");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    setLoading(button, false);
  }
}

async function uploadMemory(memId, button) {
  const input = $("memoryList").querySelector(`input[data-memory-file="${CSS.escape(memId)}"]`);
  const file = input?.files[0];
  if (!file) return showToast("请先选择 TXT 文件", "warn");

  const formData = new FormData();
  formData.append("mem_id", memId);
  formData.append("file", file);

  setLoading(button, true, "构建中...");
  try {
    const data = await api("/api/memory/upload", { method: "POST", body: formData });
    if (input) input.value = "";
    await loadMemoryList();
    showToast(data.message || "记忆库追加完成", "success");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    setLoading(button, false);
  }
}

async function deleteMemory(memId) {
  const memory = state.memories.find((item) => item.id === memId);
  const label = memory ? memory.name : memId;

  openConfirm(
    "删除记忆库",
    `确认删除记忆库【${label}】？该库的全部记忆片段将一并删除，此操作不可撤销。`,
    async () => {
      try {
        await api("/api/memory/delete", {
          method: "DELETE",
          body: JSON.stringify({ mem_id: memId }),
        });
        if (getSelectedMemoryId() === memId) $("chapterMemoryId").value = "";
        await loadMemoryList();
        showToast("记忆库已删除", "success");
      } catch (error) {
        showToast(error.message, "error");
      }
    },
    { danger: true, confirmText: "确认删除" },
  );
}

function renderMemorySection(result) {
  const memoryItems = result.memory_context || [];
  const usedContext = result.used_context || "";
  if (!result.used_memory && !memoryItems.length && !usedContext) return "";

  const contextBlock = usedContext
    ? `<p class="muted small">AI 已自动继承前情提要：${escapeHtml(usedContext)}</p>`
    : "";
  const memoryBlock = memoryItems.length
    ? `<ol class="memory-list">${memoryItems.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ol>`
    : (result.used_memory ? '<p class="muted small">本次启用了记忆检索，但未命中相关前文设定。</p>' : "");

  return `
    <details class="advanced memory-detail">
      <summary>🔍 查看 AI 激活的前文记忆</summary>
      ${contextBlock}
      ${memoryBlock}
    </details>
  `;
}

function activateTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => {
    const active = tab.dataset.tab === name;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    const active = panel.id === `panel-${name}`;
    panel.classList.toggle("active", active);
    panel.hidden = !active;
  });

  const meta = TAB_META[name] || TAB_META.single;
  $("pageEyebrow").textContent = meta.eyebrow;
  $("pageTitle").textContent = meta.title;
  $("pageSubtitle").textContent = meta.subtitle;
  document.title = `${meta.title} · InkStudio`;
  document.body.classList.remove("nav-open");
  window.scrollTo({ top: 0, behavior: "smooth" });

  if (name === "chapter" || name === "memory" || name === "settings") {
    loadMemoryList().then(() => {
      if (name === "chapter") applyDefaultMemory();
    }).catch(() => {});
  }
  if (name === "agent") initAgentPanel();
}

async function loadStyles() {
  const data = await api("/api/styles");
  state.styles = data.styles || [];
  fillSelect($("existingStyle"), state.styles);
  if ($("agentStyle")) fillSelect($("agentStyle"), state.styles);
  syncEnabledStyles();
  renderStyleDirectory();
  renderStyleControls();
}

function getScreenMode() {
  return document.querySelector('input[name="screenMode"]:checked')?.value || "new";
}

function updateScreenMode() {
  const isNew = getScreenMode() === "new";
  $("newStyleFields").hidden = !isNew;
  $("existingStyleFields").hidden = isNew;
}

async function loadHealth() {
  try {
    const data = await api("/api/health");
    const badge = $("statusBadge");
    if (data.api_key_configured) {
      badge.className = "status";
      badge.textContent = `服务正常 · ${data.style_count} 种风格`;
    } else {
      badge.className = "status warn";
      badge.textContent = "服务正常 · 未配置 API Key";
    }
  } catch (error) {
    const badge = $("statusBadge");
    badge.className = "status error";
    badge.textContent = "后端服务不可用";
    showToast(`无法连接后端：${error.message}`, "error");
  }
}

function renderReferences(references) {
  $("singleRefs").innerHTML = references.length
    ? `<p class="muted">参考片段（${references.length} 条）</p>` +
      references.map((ref, index) =>
        `<div class="ref-item"><strong>${index + 1}.</strong> ${escapeHtml(ref)}</div>`
      ).join("")
    : "";
}

function renderQualityReport(report) {
  if (!report) return;
  $("qualityReport").hidden = false;
  $("qualityReport").innerHTML = `
    <strong>ETL 质量报告</strong>
    <div class="quality-grid">
      <div class="quality-item"><span>原始字符</span><b>${report.raw_chars || 0}</b></div>
      <div class="quality-item"><span>有效中文字符</span><b>${report.cjk_chars || 0}</b></div>
      <div class="quality-item"><span>中文占比</span><b>${((report.cjk_ratio || 0) * 100).toFixed(1)}%</b></div>
      <div class="quality-item"><span>剔除乱码行</span><b>${report.removed_garbled_lines || 0}</b></div>
      <div class="quality-item"><span>剔除广告行</span><b>${report.removed_ad_lines || 0}</b></div>
      <div class="quality-item"><span>最终有效字符</span><b>${report.final_chars || 0}</b></div>
    </div>
    <p class="quality-summary">本次上传共 ${report.raw_chars || 0} 字符，有效中文占比 ${((report.cjk_ratio || 0) * 100).toFixed(1)}%，剔除乱码 ${report.removed_garbled_lines || 0} 行、广告 ${report.removed_ad_lines || 0} 行，超长无标点段落强切 ${report.split_long_paragraphs || 0} 处，最终有效文本 ${report.final_chars || 0} 字符。</p>
  `;
}

function renderStylePortrait(data) {
  const container = $("stylePortrait");
  const tags = data.tags || [];
  const sourceLabel = data.source === "tfidf+textrank+llm"
    ? "TF-IDF + TextRank + DeepSeek"
    : "TF-IDF + TextRank（LLM 未参与）";

  container.innerHTML = `
    <div class="portrait-tags">
      ${tags.length
        ? tags.map((word) => `<span class="tag">${escapeHtml(word)}</span>`).join("")
        : '<span class="muted">暂无可用标签</span>'}
    </div>
    <div class="portrait-summary">
      <strong>风格总结</strong>
      <p>${escapeHtml(data.summary || "暂无风格总结")}</p>
    </div>
    <div class="portrait-source">
      <span class="badge">${escapeHtml(sourceLabel)}</span>
      <span class="muted small">语料 ${data.total_texts || 0} 条 · 候选词 ${(data.candidate_words || []).length} 个</span>
    </div>
    <details class="advanced">
      <summary>查看算法提取的候选词</summary>
      <p class="muted small">TF-IDF：${escapeHtml((data.tfidf_words || []).join("、"))}</p>
      <p class="muted small">TextRank：${escapeHtml((data.textrank_words || []).join("、"))}</p>
    </details>
  `;
}

async function loadStylePortrait() {
  const data = await api(`/api/library/style-portrait?style=${encodeURIComponent(state.selectedStyle)}&top_n=30`);
  renderStylePortrait(data);
}

const AGENT_TERMINAL_STATUSES = new Set(["succeeded", "failed", "cancelled", "approval_rejected"]);

function formatAgentEvidenceReferences(evidence) {
  const items = Array.isArray(evidence) ? evidence : [];
  const styleRefs = items
    .filter((item) => item && (item.source === "styles" || item.source === "style"))
    .map((item) => String(item.text || "").replace(/\s+/g, " ").trim())
    .filter(Boolean);
  if (styleRefs.length) return styleRefs.slice(0, 5);
  return items
    .map((item) => String((item && item.text) || "").replace(/\s+/g, " ").trim())
    .filter(Boolean)
    .slice(0, 5);
}

async function waitForAgentRun(runId, { onStatus, timeoutMs = 180000, intervalMs = 1500 } = {}) {
  const startedAt = Date.now();
  while (Date.now() - startedAt < timeoutMs) {
    const detail = await api(`/api/v1/runs/${encodeURIComponent(runId)}`, {
      headers: agentAuthHeaders(),
    });
    if (onStatus) onStatus(detail);
    if (detail.status === "waiting_human") {
      await api(`/api/v1/runs/${encodeURIComponent(runId)}/approve`, {
        method: "POST",
        body: JSON.stringify({ decision: "approve", feedback: "", decided_by: "web-single" }),
        headers: agentAuthHeaders(),
      });
      await new Promise((resolve) => setTimeout(resolve, intervalMs));
      continue;
    }
    if (AGENT_TERMINAL_STATUSES.has(detail.status)) return detail;
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error("Agent 运行超时，请稍后重试");
}

function plainStyleWeightsLabel(weights) {
  return Object.entries(weights || {})
    .map(([style, value]) => [style, Number(value)])
    .filter(([, value]) => Number.isFinite(value) && value > 0)
    .sort((a, b) => b[1] - a[1])
    .map(([style, value]) => `${Math.round(value * 100)}% ${style}`)
    .join(" + ");
}

async function runSingleWithAgent({ text, style, polishMode, styleWeights }) {
  const goal = styleWeights
    ? `把这一段润色为复合风格（${plainStyleWeightsLabel(styleWeights)}），主风格为【${style}】，保持剧情与人物不变`
    : `把这一段润色为【${style}】风格，保持剧情与人物不变`;
  const created = await api("/api/v1/runs", {
    method: "POST",
    headers: agentAuthHeaders(),
    body: JSON.stringify({
      source_text: text,
      style,
      style_weights: styleWeights || {},
      goal,
      polish_mode: polishMode,
      quality_gate: state.settings.qualityGate || "medium",
      options: {
        auto_approve: true,
        max_repairs: 2,
        top_k: 3,
        temperature: Number(state.settings.temperature || 0.7),
        system_role: state.settings.systemRole || "master_writer",
      },
    }),
  });
  if (!created || !created.run_id) throw new Error("Agent 未返回运行 ID");
  const detail = await waitForAgentRun(created.run_id, {
    onStatus: (item) => {
      if (item.status === "queued") $("singleMeta").textContent = "Agent 排队中...";
      else if (item.status === "running") $("singleMeta").textContent = "Agent 正在执行...";
    },
  });
  if (detail.status !== "succeeded") {
    throw new Error(detail.error_message || `Agent 运行未成功：${detail.status}`);
  }
  const artifacts = await api(`/api/v1/runs/${encodeURIComponent(created.run_id)}/artifacts`, {
    headers: agentAuthHeaders(),
  });
  return { detail, artifacts };
}

function buildChapterContext(previousContext = "", previousContextLabel = "上文衔接（上一段）") {
  const parts = [];
  if (previousContext) parts.push(`${previousContextLabel}：${previousContext}`);
  const health = state.chapterHealth;
  if (health && typeof health === "object") {
    const metrics = [];
    if (health.dominant_style) metrics.push(`主导风格：${health.dominant_style}`);
    if (Number.isFinite(Number(health.avg_sentence_length))) {
      metrics.push(`平均句长：${Number(health.avg_sentence_length).toFixed(1)} 字`);
    }
    if (Number.isFinite(Number(health.dialogue_ratio))) {
      metrics.push(`对话占比：${Math.round(Number(health.dialogue_ratio) * 100)}%`);
    }
    if (metrics.length) parts.push(`章节体检：${metrics.join("，")}`);
    const feedback = (health.pacing_feedback || [])
      .map((item) => String(item.message || "").trim())
      .filter(Boolean)
      .slice(0, 3);
    if (feedback.length) parts.push(`节奏提示：${feedback.join("；")}`);
  }
  if (!parts.length) return "";
  parts.push("衔接要求：承接上文的人物、场景、动作与称谓；保持与前文一致的叙述口吻和人物称谓，不要突然改用说书腔或旁白腔；不要过度省略主语与场景导致上下文断裂；不重复前文已交代的信息；不新增原文没有的人物、核心情节与设定。");
  return "【章节上下文】\n" + parts.join("\n");
}

async function runChapterParagraphWithAgent({ idx, original, style, styleWeights, polishMode, memoryId, previousContext, previousContextLabel }) {
  const constraints = {};
  const chapterContext = buildChapterContext(previousContext, previousContextLabel);
  if (chapterContext) constraints.chapter_context = chapterContext;
  const goal = styleWeights
    ? `把这一段润色为复合风格（${plainStyleWeightsLabel(styleWeights)}），主风格为【${style}】，保持剧情与人物不变`
    : `把这一段润色为【${style}】风格，保持剧情与人物不变`;
  const created = await api("/api/v1/runs", {
    method: "POST",
    headers: agentAuthHeaders(),
    body: JSON.stringify({
      source_text: original,
      style,
      style_weights: styleWeights || {},
      goal,
      polish_mode: polishMode,
      memory_id: memoryId || null,
      quality_gate: state.settings.qualityGate || "medium",
      constraints,
      options: {
        auto_approve: true,
        max_repairs: 2,
        top_k: 3,
        temperature: Number(state.settings.temperature || 0.7),
        system_role: state.settings.systemRole || "master_writer",
      },
    }),
  });
  if (!created || !created.run_id) throw new Error("Agent 未返回运行 ID");
  const detail = await waitForAgentRun(created.run_id);
  if (detail.status !== "succeeded") {
    throw new Error(detail.error_message || `第 ${idx + 1} 段 Agent 运行未成功：${detail.status}`);
  }
  const artifacts = await api(`/api/v1/runs/${encodeURIComponent(created.run_id)}/artifacts`, {
    headers: agentAuthHeaders(),
  });
  const polished = artifacts.draft || "";
  if (!polished) throw new Error(`第 ${idx + 1} 段 Agent 未返回润色结果`);
  const evidence = Array.isArray(artifacts.evidence) ? artifacts.evidence : [];
  const memoryItems = memoryId
    ? evidence
      .filter((item) => item && item.source === memoryId)
      .map((item) => String(item.text || "").trim())
      .filter(Boolean)
      .slice(0, 2)
    : [];
  const repairs = Number(detail.repairs || 0);
  return {
    idx,
    original,
    polished,
    style,
    routed_by: "agent",
    confidence: 1.0,
    style_weights: styleWeights || null,
    fusion_mode: Boolean(styleWeights),
    auto_retried: repairs > 0,
    retry_reasons: repairs > 0 ? [`Agent 定向修复 ${repairs} 次`] : [],
    used_memory: Boolean(memoryId),
    memory_context: memoryItems,
    used_context: "",
  };
}

async function submitSingle(event) {
  event.preventDefault();
  const text = $("singleText").value.trim();
  if (!text) return showToast("请输入要润色的文本", "warn");
  const enabled = getEnabledStyles();
  if (!enabled.length) return showToast("请先启用至少一个风格库", "warn");
  const style = getPrimarySingleStyle();
  const weights = getSingleStyleWeights();
  if (!style) return showToast("请勾选一个风格库作为主风格", "warn");
  if (!getAgentApiKey()) {
    return showToast("请先到 Agent 工作台填写访问密钥（API Key），再使用单句润色", "warn");
  }

  const button = $("singleBtn");
  const polishMode = getPolishMode("single-polish-mode");
  const styleLabel = weights
    ? `复合风格：${plainStyleWeightsLabel(weights)}`
    : `风格：${style}`;

  setLoading(button, true, "生成中...");
  try {
    $("singleMeta").textContent = "Agent 正在执行，请稍候...";
    const { detail, artifacts } = await runSingleWithAgent({
      text,
      style,
      polishMode,
      styleWeights: weights,
    });
    const polished = artifacts.draft || "";
    if (!polished) throw new Error("Agent 未返回润色结果");
    $("singleResult").innerHTML = `<div class="result-text">${escapeHtml(polished)}</div>`;
    const repairs = Number(detail.repairs || 0);
    const retryInfo = repairs > 0
      ? { auto_retried: true, retry_reasons: [`Agent 定向修复 ${repairs} 次`] }
      : null;
    $("singleMeta").innerHTML = `${escapeHtml(styleLabel)} · Agent ${renderRetryBadge(retryInfo)}`;
    renderReferences(formatAgentEvidenceReferences(artifacts.evidence));
  } catch (error) {
    $("singleMeta").textContent = "生成失败";
    showToast(error.message, "error");
  } finally {
    setLoading(button, false);
    renderStyleControls();
  }
}

function findChapterResult(idx) {
  return state.chapterResults.find((item) => item.idx === idx)
    || state.chapterResults[idx]
    || null;
}

function formatStyleWeightsLabel(weights) {
  const entries = Object.entries(weights || {})
    .map(([style, value]) => [style, Number(value)])
    .filter(([, value]) => Number.isFinite(value) && value > 0)
    .sort((a, b) => b[1] - a[1]);
  if (!entries.length) return "";
  return entries
    .map(([style, value]) => `${escapeHtml(style)} (${Math.round(value * 100)}%)`)
    .join(" + ");
}

function hasFusionWeights(result) {
  return Object.values(result?.style_weights || {})
    .some((value) => Number.isFinite(Number(value)) && Number(value) > 0);
}

function renderRetryBadge(result) {
  if (!result?.auto_retried) return "";
  const reasons = (result.retry_reasons || []).join("；");
  return `<span class="badge retry-badge" title="${escapeHtml(reasons)}">⚡ 已触发系统自动纠错</span>`;
}

function renderStyleControl(result, index) {
  const idx = result.idx ?? index;
  const fusionLabel = formatStyleWeightsLabel(result.style_weights);
  const hasFusion = Boolean(fusionLabel);
  const fusionButtonText = hasFusion
    ? `🔧 修改融合比例 (当前: ${fusionLabel})`
    : "🔧 添加多风格融合";

  return `
    <select data-idx="${idx}" data-original-style="${escapeHtml(result.style)}" aria-label="第 ${idx + 1} 段主风格" ${hasFusion ? "disabled" : ""}>
      ${getEnabledStyles().map((style) => `<option value="${escapeHtml(style)}" ${style === result.style ? "selected" : ""}>${escapeHtml(style)}</option>`).join("")}
    </select>
    <button type="button" class="fusion-edit-button" data-action="edit-fusion" data-idx="${idx}" title="编辑本段融合权重">
      ${escapeHtml(fusionButtonText)}
    </button>
    ${hasFusion ? `
      <button type="button" class="btn ghost small-btn" data-action="clear-fusion" data-idx="${idx}">清空多风格融合</button>
      <p class="muted small fusion-lock-hint">已启用融合，修改主风格请先清空融合。</p>
    ` : ""}
  `;
}

function clearParagraphFusion(idx) {
  const result = findChapterResult(idx);
  if (!result) return;

  result.style_weights = null;
  result.fusion_mode = false;
  renderChapterResults();
  showToast("已清空多风格融合，现在可以直接选择主风格", "success");
}

function renderChapterResults() {
  const container = $("chapterResults");
  if (!state.chapterResults.length) {
    container.innerHTML = '<div class="empty-state">润色完成后，可在此逐段查看并重新生成。</div>';
    $("downloadBtn").disabled = true;
    return;
  }

  container.innerHTML = state.chapterResults.map((result, index) => {
    const idx = result.idx ?? index;
    if (result.skipped) {
      return `
        <article class="result-item">
          <div class="result-item-head">
            <h3>第 ${idx + 1} 段</h3>
            <div class="head-badges"><span class="badge">保留原文 · 未改写</span></div>
          </div>
          <span class="result-label">原文</span>
          <div class="result-content original-content">${escapeHtml(result.original)}</div>
        </article>
      `;
    }
    const fusionLabel = formatStyleWeightsLabel(result.style_weights);
    return `
      <article class="result-item">
        <div class="result-item-head">
          <h3>第 ${idx + 1} 段</h3>
          <div class="head-badges">
            <span class="badge ${fusionLabel ? "fusion-badge" : ""}">${
              fusionLabel
                ? `融合 · ${fusionLabel}`
                : `${escapeHtml(result.style)} · ${Number(result.confidence).toFixed(2)}`
            }</span>
            ${renderRetryBadge(result)}
          </div>
        </div>
        <span class="result-label">原文</span>
        <div class="result-content original-content">${escapeHtml(result.original)}</div>
        <span class="result-label">润色结果</span>
        <div class="result-content">${escapeHtml(result.polished)}</div>
        ${renderMemorySection(result)}
        <div class="rewrite-row">
          ${renderStyleControl(result, index)}
          <button type="button" class="btn ghost" data-action="rewrite" data-idx="${idx}">重新生成</button>
        </div>
      </article>
    `;
  }).join("");

  $("downloadBtn").disabled = false;
  container.querySelectorAll('[data-action="rewrite"]').forEach((button) => {
    button.addEventListener("click", () => rewriteParagraph(Number(button.dataset.idx), button));
  });
  container.querySelectorAll('[data-action="edit-fusion"]').forEach((button) => {
    button.addEventListener("click", () => openFusionEditor(Number(button.dataset.idx)));
  });
  container.querySelectorAll('[data-action="clear-fusion"]').forEach((button) => {
    button.addEventListener("click", () => clearParagraphFusion(Number(button.dataset.idx)));
  });
}

function fusionWeightsToPercent(weights) {
  const entries = Object.entries(weights || {})
    .filter(([, value]) => Number.isFinite(Number(value)) && Number(value) > 0)
    .map(([style, value]) => [style, Number(value)])
    .sort((a, b) => b[1] - a[1]);
  if (!entries.length) return {};

  const total = entries.reduce((sum, [, value]) => sum + value, 0);
  const result = {};
  entries.forEach(([style, value]) => {
    result[style] = Math.round((value / total) * 100);
  });

  const diff = 100 - Object.values(result).reduce((sum, value) => sum + value, 0);
  if (diff !== 0) {
    const primary = entries[0][0];
    result[primary] = Math.max(0, result[primary] + diff);
  }
  return result;
}

function openFusionEditor(idx) {
  const result = findChapterResult(idx);
  if (!result) return;

  const enabled = getEnabledStyles();
  const existingWeights = Object.fromEntries(
    Object.entries(result.style_weights || {})
      .filter(([style]) => enabled.includes(style))
      .map(([style, weight]) => [style, Number(weight)])
      .filter(([, weight]) => Number.isFinite(weight) && weight > 0),
  );

  fusionEditorIdx = idx;
  if (Object.keys(existingWeights).length >= 2) {
    fusionEditorWeights = fusionWeightsToPercent(existingWeights);
  } else {
    const primary = enabled.includes(result.style) ? result.style : enabled[0];
    fusionEditorWeights = primary ? { [primary]: 100 } : {};
  }

  renderFusionEditorPicker();
  $("fusionEditorOverlay").hidden = false;
}

function getSelectedFusionEditorStyles() {
  return Array.from($("fusionEditorPicker").querySelectorAll("input:checked"))
    .map((input) => input.value);
}

function renderFusionEditorPicker() {
  const enabled = getEnabledStyles();
  $("fusionEditorPicker").innerHTML = enabled.map((style) => `
    <label class="style-picker-label">
      <input type="checkbox" value="${escapeHtml(style)}" ${fusionEditorWeights[style] !== undefined ? "checked" : ""} />
      <span>${escapeHtml(style)}</span>
    </label>
  `).join("");
  renderFusionEditorSliders();
}

function renderFusionEditorSliders() {
  const container = $("fusionEditorSliders");
  const selected = getSelectedFusionEditorStyles();
  const panel = $("fusionEditorWeights")

  if (selected.length < 2) {
    panel.hidden = true;
    container.innerHTML = "";
    $("fusionEditorTotal").textContent = "0%";
    return;
  }

  const base = Math.floor(100 / selected.length);
  selected.forEach((style, index) => {
    if (fusionEditorWeights[style] === undefined) {
      fusionEditorWeights[style] = index === 0 ? 100 - base * (selected.length - 1) : base;
    }
  });
  Object.keys(fusionEditorWeights).forEach((style) => {
    if (!selected.includes(style)) delete fusionEditorWeights[style];
  });

  panel.hidden = false;
  container.innerHTML = selected.map((style) => `
    <div class="weight-row">
      <span title="${escapeHtml(style)}">${escapeHtml(style)}</span>
      <input type="range" min="0" max="100" step="1" value="${fusionEditorWeights[style]}" data-style="${escapeHtml(style)}" aria-label="${escapeHtml(style)} 权重" />
      <span class="weight-value" data-value-style="${escapeHtml(style)}">${fusionEditorWeights[style]}%</span>
    </div>
  `).join("");
  $("fusionEditorTotal").textContent = "100%";
}

function syncFusionEditorSelection() {
  renderFusionEditorSliders();
}

function applyFusionEditorSliderChange(changedStyle, rawValue) {
  const selected = getSelectedFusionEditorStyles();
  if (selected.length < 2) return;

  const value = Math.max(0, Math.min(100, Math.round(Number(rawValue) || 0)));
  const others = selected.filter((style) => style !== changedStyle);
  const otherTotal = others.reduce((sum, style) => sum + Number(fusionEditorWeights[style] || 0), 0);
  const remaining = 100 - value;

  const shares = others.map((style, order) => {
    const exact = otherTotal > 0
      ? remaining * Number(fusionEditorWeights[style] || 0) / otherTotal
      : remaining / others.length;
    return {
      style,
      order,
      base: Math.floor(exact),
      fraction: exact - Math.floor(exact),
    };
  });

  let leftover = remaining - shares.reduce((sum, share) => sum + share.base, 0);
  shares.sort((a, b) => b.fraction - a.fraction || a.order - b.order);
  for (let i = 0; i < shares.length && leftover > 0; i += 1, leftover -= 1) {
    shares[i].base += 1;
  }

  const weights = { [changedStyle]: value };
  shares.forEach((share) => { weights[share.style] = share.base; });
  fusionEditorWeights = weights;

  Object.entries(weights).forEach(([style, weight]) => {
    const slider = $("fusionEditorSliders").querySelector(`input[data-style="${CSS.escape(style)}"]`);
    const label = $("fusionEditorSliders").querySelector(`[data-value-style="${CSS.escape(style)}"]`);
    if (slider) slider.value = weight;
    if (label) label.textContent = `${weight}%`;
  });
}

function closeFusionEditor() {
  $("fusionEditorOverlay").hidden = true;
  fusionEditorIdx = null;
  fusionEditorWeights = {};
}

function confirmFusionEditor() {
  const result = findChapterResult(fusionEditorIdx);
  if (!result) return closeFusionEditor();

  const selected = getSelectedFusionEditorStyles();
  if (selected.length < 2) {
    result.style_weights = null;
    result.fusion_mode = false;
    result.confidence = 1.0;
    closeFusionEditor();
    renderChapterResults();
    showToast("已清空融合权重，重新生成将使用单风格", "success");
    return;
  }

  const total = selected.reduce((sum, style) => sum + Number(fusionEditorWeights[style] || 0), 0);
  if (total <= 0) return showToast("权重总和必须大于 0", "warn");

  const normalized = Object.fromEntries(
    selected.map((style) => [style, Number(fusionEditorWeights[style] || 0) / total]),
  );
  const primary = Object.entries(normalized).sort((a, b) => b[1] - a[1])[0][0];

  result.style_weights = normalized;
  result.style = primary;
  result.confidence = 1.0;
  result.fusion_mode = true;

  closeFusionEditor();
  renderChapterResults();
  showToast(`融合比例已更新：${formatStyleWeightsLabel(normalized)}`, "success");
}

function getPreviousParagraphContext(idx) {
  const position = state.chapterResults.findIndex((item) => item.idx === idx);
  if (position <= 0) return "";

  const previous = state.chapterResults[position - 1];
  const isSerial = (state.settings.contextStrategy || "parallel") === "serial";
  return String((isSerial ? previous.polished : previous.original) || "");
}

async function rewriteParagraph(index, button) {
  const result = findChapterResult(index);
  const select = $("chapterResults").querySelector(`select[data-idx="${index}"]`);
  const enabled = getEnabledStyles();
  if (!result || !enabled.length) {
    return showToast("请先启用至少一个风格库", "warn");
  }

  if (!select?.value) {
    return showToast("请先选择主风格", "warn");
  }

  const forcedStyle = select.value;
  const preservedWeights = Object.fromEntries(
    Object.entries(result.style_weights || {})
      .filter(([style]) => enabled.includes(style))
      .map(([style, weight]) => [style, Number(weight)])
      .filter(([, weight]) => Number.isFinite(weight) && weight > 0),
  );
  const styleWeights = Object.keys(preservedWeights).length >= 2 ? preservedWeights : null;
  if (!getAgentApiKey()) {
    return showToast("请先到 Agent 工作台填写访问密钥（API Key），再重新生成段落", "warn");
  }

  button.disabled = true;
  button.textContent = "生成中...";
  try {
    const previousContext = getPreviousParagraphContext(index);
    const isSerial = (state.settings.contextStrategy || "parallel") === "serial";
    const previousContextLabel = isSerial
      ? "上文衔接（上一段润色稿）"
      : "上文衔接（上一段原文，仅供衔接人物、场景与称谓）";
    const data = await runChapterParagraphWithAgent({
      idx: index,
      original: result.original,
      style: forcedStyle,
      styleWeights,
      polishMode: getPolishMode("chapter-polish-mode"),
      memoryId: getSelectedMemoryId(),
      previousContext,
      previousContextLabel,
    });

    if (!data.original) data.original = result.original;
    if (data.idx == null) data.idx = index;

    const resultPosition = state.chapterResults.findIndex((item) => item.idx === index);
    if (resultPosition >= 0) state.chapterResults[resultPosition] = data;
    else state.chapterResults.push(data);

    renderChapterResults();
    showToast(
      styleWeights
        ? `本段已按主风格【${forcedStyle}】+ 融合权重通过 Agent 重新生成`
        : `本段已按【${forcedStyle}】通过 Agent 重新生成`,
      "success",
    );
  } catch (error) {
    button.disabled = false;
    button.textContent = "重新生成";
    showToast(error.message, "error");
  }
}

async function analyzeChapter() {
  const text = $("chapterText").value.trim();
  if (!text) return showToast("请输入整章文本", "warn");
  const enabled = getEnabledStyles();
  if (!enabled.length) return showToast("请先启用至少一个风格库", "warn");
  if (!getAgentApiKey()) {
    return showToast("段落路由已切换到 Agent，请先到 Agent 工作台填写访问密钥（API Key）", "warn");
  }

  const button = $("analyzeBtn");
  setLoading(button, true, "分析中...");
  $("chapterStatus").textContent = "正在切分段落并预测风格...";

  try {
    const data = await api("/api/v1/chapter/analyze", {
      method: "POST",
      headers: agentAuthHeaders(),
      body: JSON.stringify({
        text,
        enabled_styles: enabled,
        fallback_style: $("chapterStyle").value,
        memory_id: getSelectedMemoryId() || null,
      }),
    });
    state.analysisResults = (data.paragraphs || []).map((item) => ({
      ...item,
      finalStyle: item.suggested_style,
      fusionSelected: [],
      fusionWeights: {},
    }));
    renderAnalysisResults(data);
    $("analysisList").hidden = false;
    $("chapterResults").hidden = true;
    $("confirmBtn").disabled = false;
    $("downloadBtn").disabled = true;
    $("chapterMeta").textContent = `已识别 ${data.count} 个段落，请确认每段风格后再开始润色`;
    $("chapterStatus").textContent = `分析完成，共 ${data.count} 段。`;
    showToast(`路由分析完成，共 ${data.count} 段`, "success");
  } catch (error) {
    $("chapterStatus").textContent = "分析失败";
    showToast(error.message, "error");
  } finally {
    setLoading(button, false);
    renderStyleControls();
  }
}

function renderAnalysisResults(data) {
  const container = $("analysisList");
  const options = data.enabled_styles || getEnabledStyles();

  container.innerHTML = data.paragraphs.map((item) => {
    const routeLabel = item.routed_by === "fallback" ? "兜底降级" : "分类器路由";
    const routeClass = item.routed_by === "fallback" ? "route-fallback" : "route-classifier";
    const predictedNote = item.routed_by === "fallback"
      ? `，预测为 ${item.predicted_style}（未启用）`
      : "";
    const finalStyle = options.includes(item.finalStyle) ? item.finalStyle : item.suggested_style;
    const fusionSelected = (item.fusionSelected || []).filter((style) => options.includes(style));
    // 短段落按设置默认保留原文：只预勾选「本段不改」，用户仍可手动取消
    const compactLength = String(item.original || "").replace(/\s+/g, "").length;
    const skipByDefault = Boolean(state.settings?.skipShortParagraphs) && compactLength < 10;

    return `
      <article class="analysis-item">
        <div class="analysis-head">
          <h3>第 ${item.idx + 1} 段</h3>
          <span class="badge ${routeClass}">${routeLabel} · 置信度 ${Number(item.confidence).toFixed(2)}${escapeHtml(predictedNote)}</span>
        </div>
        <div class="analysis-text">${escapeHtml(item.original)}</div>
        <div class="analysis-select-row">
          <label for="analysisStyle_${item.idx}">最终风格</label>
          <select id="analysisStyle_${item.idx}" data-idx="${item.idx}">
            ${options.map((style) => `<option value="${escapeHtml(style)}" ${style === finalStyle ? "selected" : ""}>${escapeHtml(style)}</option>`).join("")}
          </select>
        </div>

        <label class="skip-row">
          <input type="checkbox" data-role="skip" data-idx="${item.idx}" ${skipByDefault ? "checked" : ""} />
          <span>本段不改（保留原文，跳过润色）</span>
        </label>

        <details class="advanced paragraph-fusion">
          <summary>🔧 多风格权重融合（可选）</summary>
          <p class="muted small">勾选至少两个风格后启用；每个段落独立配置，默认平分权重。</p>
          <div class="style-picker">
            ${options.map((style) => `
              <label class="style-picker-label">
                <input type="checkbox" data-role="fusion-style" data-idx="${item.idx}" value="${escapeHtml(style)}" ${fusionSelected.includes(style) ? "checked" : ""} />
                <span>${escapeHtml(style)}</span>
              </label>
            `).join("")}
          </div>
          <div class="weights-panel" data-fusion-weights="${item.idx}" hidden>
            <div class="card-head compact">
              <div>
                <h3>本段融合权重</h3>
                <p class="muted small">拖动任一滑块，其余风格自动补齐到 100%。</p>
              </div>
              <strong class="badge" data-fusion-total="${item.idx}">0%</strong>
            </div>
            <div class="weight-sliders" data-fusion-sliders="${item.idx}"></div>
          </div>
        </details>
      </article>
    `;
  }).join("");

  data.paragraphs.forEach((item) => {
    const fusionSelected = (item.fusionSelected || []).filter((style) => options.includes(style));
    if (fusionSelected.length >= 2) renderFusionSliders(item.idx);
  });
}

async function confirmChapter() {
  if (!state.analysisResults.length) return showToast("请先执行段落分析", "warn");
  const enabled = getEnabledStyles();
  if (!enabled.length) return showToast("请先启用至少一个风格库", "warn");

  const isSerial = (state.settings.contextStrategy || "parallel") === "serial";
  const paragraphs = state.analysisResults.map((item, index) => {
    const idx = item.idx ?? index;
    const select = $("analysisList").querySelector(`select[data-idx="${idx}"]`);
    const skipInput = $("analysisList").querySelector(`input[data-role="skip"][data-idx="${idx}"]`);
    return {
      idx,
      text: item.original,
      style: select ? select.value : item.suggested_style,
      style_weights: getParagraphStyleWeights(idx),
      skip: Boolean(skipInput && skipInput.checked),
    };
  });
  const targets = paragraphs.filter((paragraph) => !paragraph.skip);
  if (!targets.length) {
    return showToast("所有段落都勾选了「本段不改」，没有需要润色的段落", "warn");
  }

  if (!getAgentApiKey()) {
    return showToast("整章润色已切换到 Agent，请先到 Agent 工作台填写访问密钥（API Key）", "warn");
  }

  const button = $("confirmBtn");
  const progress = $("chapterProgress");
  const bar = $("chapterProgressBar");
  const status = $("chapterStatus");
  const polishMode = getPolishMode("chapter-polish-mode");
  const memoryId = getSelectedMemoryId();
  const concurrency = isSerial ? 1 : Math.min(3, targets.length);
  const skippedCount = paragraphs.length - targets.length;

  setLoading(button, true, isSerial ? "逐段润色中..." : "并发润色中...");
  $("analysisList").hidden = true;
  $("chapterResults").hidden = false;
  $("chapterResults").innerHTML = `<div class="empty-state">${
    isSerial ? "正在调用 Agent 逐段生成，请稍候..." : `正在并发调用 Agent（最多同时 ${concurrency} 段），请稍候...`
  }</div>`;
  progress.hidden = false;
  bar.style.width = "4%";
  status.textContent = skippedCount
    ? `已确认风格，润色 ${targets.length} 个段落，${skippedCount} 段保留原文...`
    : `已确认风格，准备润色 ${targets.length} 个段落...`;

  const results = new Array(paragraphs.length).fill(null);
  paragraphs.forEach((paragraph, position) => {
    if (!paragraph.skip) return;
    results[position] = {
      idx: paragraph.idx,
      original: paragraph.text,
      polished: paragraph.text,
      style: "保留原文",
      confidence: 1,
      skipped: true,
    };
  });
  state.chapterResults = results.filter(Boolean);
  if (state.chapterResults.length) renderChapterResults();
  let nextPosition = 0;
  let completed = state.chapterResults.length;
  let firstError = null;

  const consume = async () => {
    while (!firstError) {
      const position = nextPosition;
      nextPosition += 1;
      if (position >= paragraphs.length) return;
      const paragraph = paragraphs[position];
      if (paragraph.skip) continue;
      let previousContext = "";
      let previousContextLabel = "";
      if (position > 0) {
        if (isSerial) {
          previousContext = results[position - 1]?.polished || paragraphs[position - 1].text || "";
          previousContextLabel = "上文衔接（上一段润色稿）";
        } else {
          previousContext = paragraphs[position - 1].text || "";
          previousContextLabel = "上文衔接（上一段原文，仅供衔接人物、场景与称谓）";
        }
      }
      if (isSerial) {
        status.textContent = `正在润色第 ${position + 1}/${paragraphs.length} 段...`;
        $("chapterMeta").textContent = `已完成 ${completed}/${paragraphs.length} 段，正在处理第 ${position + 1} 段...`;
      } else {
        status.textContent = `并发润色中：正在处理第 ${position + 1} 段（已完成 ${completed}/${paragraphs.length} 段）`;
        $("chapterMeta").textContent = `并发处理中（最多同时 ${concurrency} 段），已完成 ${completed}/${paragraphs.length} 段...`;
      }

      try {
        const result = await runChapterParagraphWithAgent({
          idx: paragraph.idx,
          original: paragraph.text,
          style: paragraph.style,
          styleWeights: paragraph.style_weights,
          polishMode,
          memoryId,
          previousContext,
          previousContextLabel,
        });
        result.style_weights = result.style_weights || paragraph.style_weights || null;
        result.fusion_mode = Boolean(result.style_weights);
        if (!result.original) result.original = paragraph.text;
        if (result.idx == null) result.idx = paragraph.idx;
        results[position] = result;
        completed += 1;
        state.chapterResults = results.filter(Boolean);
        renderChapterResults();
        bar.style.width = `${Math.round((completed / paragraphs.length) * 100)}%`;
        if (isSerial) {
          status.textContent = `已完成 ${completed}/${paragraphs.length} 段`;
          $("chapterMeta").textContent = `已完成 ${completed}/${paragraphs.length} 段`;
        } else {
          status.textContent = `并发润色中：已完成 ${completed}/${paragraphs.length} 段`;
          $("chapterMeta").textContent = `并发处理中（最多同时 ${concurrency} 段），已完成 ${completed}/${paragraphs.length} 段`;
        }
      } catch (error) {
        if (!firstError) firstError = error;
        return;
      }
    }
  };

  try {
    await Promise.all(Array.from({ length: concurrency }, () => consume()));
    if (firstError) throw firstError;

    const retained = skippedCount ? `，其中 ${skippedCount} 段保留原文` : "";
    $("chapterMeta").textContent = `本次共生成 ${results.filter(Boolean).length} 个段落${retained}`;
    status.textContent = isSerial
      ? `生成完成，共 ${paragraphs.length} 段${retained}。`
      : `并发生成完成，共 ${paragraphs.length} 段${retained}。`;
    bar.style.width = "100%";
    showToast(
      isSerial ? "整章润色完成" : `整章并发润色完成（最多同时 ${concurrency} 段）`,
      "success",
    );
  } catch (error) {
    $("analysisList").hidden = false;
    $("chapterResults").hidden = true;
    status.textContent = "生成失败";
    $("chapterMeta").textContent = `生成失败：已完成 ${completed}/${paragraphs.length} 段`;
    showToast(error.message, "error");
  } finally {
    setLoading(button, false);
    renderStyleControls();
    setTimeout(() => { progress.hidden = true; }, 600);
  }
}

function downloadChapter() {
  const text = [...state.chapterResults]
    .sort((a, b) => (a.idx ?? 0) - (b.idx ?? 0))
    .map((result) => result.polished)
    .join("\n\n");
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "polished_chapter.txt";
  link.click();
  URL.revokeObjectURL(url);
}

function renderCandidates() {
  const container = $("candidateList");
  if (!state.candidates.length) {
    container.innerHTML = '<div class="empty-state">筛选后的候选片段会显示在这里，勾选后即可批量入库。</div>';
    $("candidateCount").textContent = "0 条";
    $("commitBtn").disabled = true;
    $("commitBtn").textContent = "确认入库（0 条）";
    return;
  }

  container.innerHTML = state.candidates.map((item, index) => `
    <label class="candidate-item">
      <input type="checkbox" value="${index}" checked />
      <div class="candidate-body">
        <div class="candidate-score">相似度 ${Number(item.score).toFixed(3)}</div>
        <div class="candidate-text">${escapeHtml(item.text)}</div>
      </div>
    </label>
  `).join("");

  container.querySelectorAll("input").forEach((input) => {
    input.addEventListener("change", updateCommitButton);
  });
  updateCommitButton();
}

function getCheckedTexts(limit = Infinity) {
  return Array.from($("candidateList").querySelectorAll("input:checked"))
    .slice(0, limit)
    .map((input) => state.candidates[Number(input.value)].text);
}

function setAllCandidates(checked) {
  $("candidateList").querySelectorAll('input[type="checkbox"]').forEach((input) => {
    input.checked = checked;
  });
  updateCommitButton();
}

function updateCommitButton() {
  const count = $("candidateList").querySelectorAll("input:checked").length;
  $("candidateCount").textContent = `${count} 条`;

  const commitBtn = $("commitBtn");
  commitBtn.disabled = count === 0;
  commitBtn.textContent = `全部已勾选入库（${count} 条）`;

  const limitInput = $("commitLimit");
  const limitedBtn = $("commitLimitedBtn");
  const downloadBtn = $("download-btn");
  limitInput.max = String(count);
  limitInput.disabled = count === 0;
  limitedBtn.disabled = count === 0;
  if (downloadBtn) downloadBtn.disabled = count === 0;

  if (count === 0) {
    limitInput.value = "1";
    return;
  }

  let limit = Number(limitInput.value);
  if (!Number.isFinite(limit) || limit < 1) limit = 1;
  if (limit > count) limit = count;
  limitInput.value = String(limit);
}

async function submitScreen(event) {
  event.preventDefault();
  const mode = getScreenMode();
  const file = $("libraryFile").files[0];
  const styleName = mode === "new" ? $("styleName").value.trim() : $("existingStyle").value;
  const referenceText = mode === "new" ? $("referenceText").value.trim() : "";

  if (!styleName || !file || (mode === "new" && !referenceText)) {
    const message = mode === "new"
      ? "请填写风格名称、参考范文并上传 TXT 文件"
      : "请选择已有风格并上传 TXT 文件";
    return showToast(message, "warn");
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("style_name", styleName);
  formData.append("reference_text", referenceText);
  formData.append("threshold", $("threshold").value);
  formData.append("min_length", $("minLength").value);
  formData.append("top_n", $("topN").value);

  const button = $("screenBtn");
  $("qualityReport").hidden = true;
  setLoading(button, true, "筛选中...");
  try {
    const data = await api("/api/library/screen", { method: "POST", body: formData });
    state.candidates = data.candidates || [];
    state.styleName = styleName;
    state.sourceFile = data.source_file || file.name;
    state.batchId = data.batch_id || "";
    renderQualityReport(data.quality_report);
    renderCandidates();
    $("candidateMeta").textContent = `共命中 ${data.total} 条，当前展示 ${state.candidates.length} 条`;
    showToast(`筛选完成，命中 ${data.total} 条候选`, "success");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    setLoading(button, false);
  }
}

async function commitTexts(selected, successMessage) {
  if (!selected.length) return showToast("请至少勾选一条候选片段", "warn");

  const allBtn = $("commitBtn");
  const limitedBtn = $("commitLimitedBtn");
  const allText = allBtn.textContent;
  const limitedText = limitedBtn.textContent;

  allBtn.disabled = true;
  limitedBtn.disabled = true;
  allBtn.textContent = "入库并重建索引中...";
  limitedBtn.textContent = "入库中...";

  try {
    const data = await api("/api/library/commit", {
      method: "POST",
      body: JSON.stringify({
        style_name: state.styleName,
        selected_texts: selected,
        source_file: state.sourceFile,
        batch_id: state.batchId,
      }),
    });
    state.candidates = [];
    renderCandidates();
    $("candidateMeta").textContent = "候选片段已清空";
    await loadStyles();
    const enabled = getEnabledStyles();
    if (state.styleName && !enabled.includes(state.styleName)) {
      saveEnabledStyles([...enabled, state.styleName]);
    }
    await loadHealth();
    showToast(`${successMessage}，当前总库容 ${data.total} 条`, "success");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    allBtn.textContent = allText;
    limitedBtn.textContent = limitedText;
    updateCommitButton();
  }
}

async function commitCandidates() {
  await commitTexts(getCheckedTexts(), "入库成功");
}

async function commitLimitedCandidates() {
  const checkedCount = $("candidateList").querySelectorAll("input:checked").length;
  let limit = Number($("commitLimit").value);
  if (!Number.isFinite(limit) || limit < 1) return showToast("请输入有效的入库条数", "warn");
  if (limit > checkedCount) limit = checkedCount;
  await commitTexts(getCheckedTexts(limit), `已按数量入库 ${limit} 条`);
}

function downloadLimitedCandidates() {
  const checkedCount = $("candidateList").querySelectorAll("input:checked").length;
  if (!checkedCount) return showToast("请先勾选候选片段", "warn");

  let limit = Number($("commitLimit").value);
  if (!Number.isFinite(limit) || limit < 1) {
    return showToast("请输入有效的下载条数", "warn");
  }
  if (limit > checkedCount) limit = checkedCount;

  const selected = getCheckedTexts(limit);
  if (!selected.length) return showToast("请先勾选候选片段", "warn");

  const text = selected.join("\n\n");
  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `导出片段_${new Date().getTime()}.txt`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);

  showToast(`已下载 ${selected.length} 条文段`, "success");
}

async function trainClassifier() {
  const button = $("trainBtn");
  const label = button.querySelector("strong");
  const original = label.textContent;
  button.disabled = true;
  label.textContent = "正在训练，约 30 秒...";
  try {
    const data = await api("/api/train_classifier", { method: "POST" });
    const accuracy = data.mean_accuracy == null
      ? ""
      : `，平均准确率 ${(data.mean_accuracy * 100).toFixed(2)}%`;
    showToast(`分类器训练完成${accuracy}`, "success");
  } catch (error) {
    showToast(error.message, "error");
  } finally {
    label.textContent = original;
    button.disabled = false;
  }
}

async function loadOverview() {
  const data = await api("/api/library/overview");
  state.styleStats = data.styles || [];
  renderStyleDirectory();
  $("directoryMeta").textContent = `共 ${data.total || 0} 条语料，${state.styleStats.length} 种风格`;
}

function renderStyleDirectory() {
  const container = $("styleDirectory");
  if (!state.styleStats.length) {
    container.innerHTML = '<div class="empty-state">暂无风格库</div>';
    return;
  }

  const enabled = getEnabledStyles();

  container.innerHTML = state.styleStats.map((item) => `
    <div class="style-item ${item.name === state.selectedStyle ? "active" : ""}">
      <label class="style-enable-check" title="启用该风格参与整章路由">
        <input type="checkbox" data-role="enabled" value="${escapeHtml(item.name)}" ${enabled.includes(item.name) ? "checked" : ""} />
      </label>
      <button type="button" class="style-select" data-action="select" data-style="${escapeHtml(item.name)}">
        <span class="style-name" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</span>
        <span class="style-count">${item.count} 条</span>
      </button>
      <div class="kebab-wrap">
        <button type="button" class="kebab-btn" data-action="toggle-kebab" aria-label="更多操作">⋮</button>
        <div class="kebab-dropdown">
          <button type="button" data-action="rename-style" data-style="${escapeHtml(item.name)}">✏️ 重命名</button>
          <button type="button" class="danger-text" data-action="delete-style" data-style="${escapeHtml(item.name)}">🗑️ 删除该风格库</button>
        </div>
      </div>
    </div>
  `).join("");
}

async function loadSegments() {
  if (!state.selectedStyle) return;
  const batchId = $("batchFilter").value.trim();
  const query = batchId
    ? `style=${encodeURIComponent(state.selectedStyle)}&batch_id=${encodeURIComponent(batchId)}`
    : `style=${encodeURIComponent(state.selectedStyle)}`;
  const data = await api(`/api/library/items?${query}`);
  renderSegments(data.items || []);
  $("manageTitle").textContent = `${state.selectedStyle} · 文段明细`;
  $("manageMeta").textContent = batchId
    ? `批次 ${batchId}：共 ${data.total || 0} 条文段`
    : `共 ${data.total || 0} 条文段`;
  $("addSegmentBtn").disabled = false;
  try {
    await loadStylePortrait();
  } catch (error) {
    $("stylePortrait").innerHTML = `<div class="empty-state">风格画像生成失败：${escapeHtml(error.message)}</div>`;
  }
}

function renderSegments(items) {
  const container = $("segmentList");
  if (!items.length) {
    container.innerHTML = '<div class="empty-state">该风格库暂无文段，或没有匹配该批次的记录</div>';
    $("deleteSelectedBtn").disabled = true;
    return;
  }

  container.innerHTML = items.map((item) => {
    const lineage = [
      item.upload_time ? `入库时间：${item.upload_time}` : "",
      item.source_file ? `来源文件：${item.source_file}` : "",
      item.batch_id ? `批次：${item.batch_id}` : "",
      item.added_by ? `操作者：${item.added_by}` : "",
    ].filter(Boolean).join(" · ");

    return `
      <label class="segment-item">
        <input type="checkbox" value="${item.line}" />
        <div class="segment-body">
          <div class="segment-head">
            <span>${escapeHtml(item.id)}</span>
            <span>${escapeHtml(item.source)}</span>
          </div>
          <div class="segment-text">${escapeHtml(item.excerpt)}</div>
          <div class="segment-meta">${escapeHtml(lineage || "历史语料：暂无血缘元数据")}</div>
        </div>
      </label>
    `;
  }).join("");

  container.querySelectorAll("input").forEach((input) => {
    input.addEventListener("change", updateDeleteSelectedButton);
  });
  updateDeleteSelectedButton();
}

function updateDeleteSelectedButton() {
  const count = $("segmentList").querySelectorAll("input:checked").length;
  $("deleteSelectedBtn").disabled = count === 0;
  $("deleteSelectedBtn").textContent = `🗑️ 批量删除选中文段（${count} 条）`;
}

function setManageLoading(loading) {
  $("manageLoading").hidden = !loading;
  $("addSegmentBtn").disabled = loading || !state.selectedStyle;
  $("deleteSelectedBtn").disabled = loading;
  $("styleDirectory").querySelectorAll("button").forEach((button) => {
    button.disabled = loading;
  });
}

async function withManageLoading(task) {
  setManageLoading(true);
  try {
    return await task();
  } finally {
    setManageLoading(false);
    updateDeleteSelectedButton();
  }
}

async function refreshManage() {
  await loadOverview();
  const stillExists = state.styleStats.some((item) => item.name === state.selectedStyle);
  if (stillExists) {
    await loadSegments();
  } else {
    state.selectedStyle = "";
    renderSegments([]);
    $("manageTitle").textContent = "文段明细管理";
    $("manageMeta").textContent = "请先从左侧选择风格库";
    $("addSegmentBtn").disabled = true;
  }
  await loadStyles();
  await loadHealth();
}

async function selectStyle(style) {
  state.selectedStyle = style;
  $("batchFilter").value = "";
  try {
    await loadOverview();
    await loadSegments();
  } catch (error) {
    showToast(error.message, "error");
  }
}

function deleteStyle(style) {
  openConfirm(
    "删除风格库",
    `确认删除整个风格库【${style}】？该风格下的全部语料都会被删除，此操作不可撤销。`,
    async () => {
      try {
        const result = await withManageLoading(async () => {
          const data = await api("/api/library/styles/delete", {
            method: "POST",
            body: JSON.stringify({ style }),
          });
          if (state.selectedStyle === style) state.selectedStyle = "";
          await refreshManage();
          return data;
        });
        showToast(`已删除风格库【${style}】，共 ${result.deleted} 条`, "success");
      } catch (error) {
        showToast(error.message, "error");
      }
    },
    { danger: true, confirmText: "确认删除" },
  );
}

function closeAllKebabMenus() {
  document.querySelectorAll(".kebab-dropdown.open").forEach((menu) => {
    menu.classList.remove("open");
  });
}

function renameStyle(style) {
  openPrompt(
    "重命名风格库",
    style,
    async (rawName) => {
      const trimmed = String(rawName ?? "").trim();
      if (!trimmed || trimmed === style) return showToast("请输入有效的新名称", "warn");

      try {
        await withManageLoading(async () => {
          await api("/api/library/styles/rename", {
            method: "POST",
            body: JSON.stringify({ old_name: style, new_name: trimmed }),
          });
          if (state.selectedStyle === style) state.selectedStyle = trimmed;
          const enabled = getEnabledStyles();
          if (enabled.includes(style)) {
            saveEnabledStyles(enabled.map((item) => (item === style ? trimmed : item)));
          }
          await refreshManage();
          await loadStyles();
        });
        showToast(`风格库已重命名为【${trimmed}】`, "success");
      } catch (error) {
        showToast(error.message, "error");
      }
    },
    {
      message: `请输入【${style}】的新名称。`,
      hint: "重命名后，该风格的启用状态会自动跟随新名称。",
      confirmText: "保存",
    },
  );
}

function deleteSelectedSegments() {
  const lines = Array.from($("segmentList").querySelectorAll("input:checked"))
    .map((input) => Number(input.value));
  if (!lines.length) return showToast("请先勾选要删除的文段", "warn");

  openConfirm(
    "批量删除文段",
    `确认删除选中的 ${lines.length} 条文段？此操作不可撤销。`,
    async () => {
      try {
        const result = await withManageLoading(async () => {
          const data = await api("/api/library/items/delete", {
            method: "POST",
            body: JSON.stringify({ style: state.selectedStyle, lines }),
          });
          await refreshManage();
          return data;
        });
        showToast(result.deleted ? `已删除 ${result.deleted} 条文段` : "没有可删除的文段", "success");
      } catch (error) {
        showToast(error.message, "error");
      }
    },
    { danger: true, confirmText: "确认删除" },
  );
}

async function addSegment() {
  const text = $("newSegmentText").value.trim();
  if (!state.selectedStyle) return showToast("请先选择一个风格库", "warn");
  if (!text) return showToast("请填写要添加的文段", "warn");

  try {
    await withManageLoading(async () => {
      await api("/api/library/items/add", {
        method: "POST",
        body: JSON.stringify({ style_name: state.selectedStyle, text }),
      });
      $("newSegmentText").value = "";
      await refreshManage();
    });
    showToast(`文段已添加到【${state.selectedStyle}】`, "success");
  } catch (error) {
    showToast(error.message, "error");
  }
}

/* ===================== Agent 工作台 ===================== */

const AGENT_EVENT_LABELS = {
  "run.started": "开始运行",
  "plan.created": "计划已生成",
  "tool.started": "工具调用开始",
  "tool.finished": "工具调用结束",
  "retrieval.empty": "无相关参考",
  "draft.created": "初稿生成",
  "critique.created": "自检完成",
  "validation.passed": "门禁通过",
  "validation.failed": "门禁未通过",
  "repair.finished": "定向修复完成",
  "approval.required": "等待人工审批",
  "approval.decided": "人工已决定",
  "budget.exhausted": "预算用尽",
  "run.finished": "运行结束",
  "run.failed": "运行失败",
};

const AGENT_STATUS_LABELS = {
  idle: "未运行",
  queued: "排队中",
  running: "运行中",
  waiting_human: "等待审批",
  succeeded: "已完成",
  failed: "失败",
  cancelled: "已取消",
};

const AGENT_MODE_LABELS = {
  normal: "默认润色",
  expand: "强力扩写",
  condense: "智能精简",
};

const agentState = {
  runId: "",
  timer: null,
  polling: false,
  failures: 0,
  lastEventCount: -1,
  artifacts: null,
};

function initAgentPanel() {
  if (state.styles.length && $("agentStyle")) fillSelect($("agentStyle"), state.styles);
  const gate = $("agentGate");
  if (gate && !gate.dataset.synced) {
    gate.value = state.settings.qualityGate || "medium";
    gate.dataset.synced = "1";
  }
  if ($("agentMemory") && state.memories.length) {
    const select = $("agentMemory");
    const current = select.value || state.settings.defaultMemoryId || "";
    select.innerHTML = '<option value="">不使用记忆库</option>' + state.memories.map((item) => `
      <option value="${escapeHtml(item.id)}">${escapeHtml(item.name)}（${item.count} 条）</option>
    `).join("");
    if (state.memories.some((item) => item.id === current)) select.value = current;
  }
}

function setAgentStatus(status, text) {
  const badge = $("agentStatusBadge");
  if (!badge) return;
  const resolved = status || "idle";
  badge.className = `status-pill ${resolved}`;
  badge.textContent = text || AGENT_STATUS_LABELS[resolved] || resolved;
}

function parseAgentList(value) {
  return String(value || "")
    .split(/[,，\n、]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function buildAgentPayload() {
  const constraints = {};
  const minRaw = $("agentMinRatio").value.trim();
  const maxRaw = $("agentMaxRatio").value.trim();
  if (minRaw) {
    constraints.min_ratio = Number(minRaw);
    if (!Number.isFinite(constraints.min_ratio)) {
      showToast("字数比下限必须是数字", "warn");
      return null;
    }
  }
  if (maxRaw) {
    constraints.max_ratio = Number(maxRaw);
    if (!Number.isFinite(constraints.max_ratio)) {
      showToast("字数比上限必须是数字", "warn");
      return null;
    }
  }
  if (constraints.min_ratio != null && constraints.max_ratio != null && constraints.min_ratio > constraints.max_ratio) {
    showToast("字数比下限不能大于上限", "warn");
    return null;
  }
  const entities = parseAgentList($("agentEntities").value);
  if (entities.length) constraints.preserve_entities = entities;
  const forbidden = parseAgentList($("agentForbidden").value);
  if (forbidden.length) constraints.forbidden_terms = forbidden;

  const settings = getRequestSettings();
  const maxRepairs = Number($("agentMaxRepairs").value);
  const topK = Number($("agentTopK").value);
  return {
    source_text: $("agentText").value.trim(),
    style: $("agentStyle").value,
    goal: $("agentGoal").value.trim(),
    polish_mode: $("agentMode").value,
    memory_id: $("agentMemory").value || null,
    quality_gate: $("agentGate").value || settings.quality_gate || "medium",
    constraints,
    options: {
      auto_approve: $("agentAutoApprove").checked,
      max_repairs: Number.isFinite(maxRepairs) ? maxRepairs : 2,
      top_k: Number.isFinite(topK) ? topK : 3,
      temperature: settings.temperature,
      system_role: settings.system_role,
    },
  };
}

const AGENT_KEY_STORAGE = "novel_polisher_agent_key";

function normalizeAgentApiKey(raw) {
  let key = String(raw || "").trim();
  key = key.replace(/^AGENT_API_KEYS\s*=\s*/i, "").trim();
  key = key.split(",")[0].trim();
  key = key.split(":")[0].trim();
  return key.replace(/^["']+|["']+$/g, "").trim();
}

function getAgentApiKey() {
  const input = $("agentApiKey");
  const raw = input && input.value ? input.value : localStorage.getItem(AGENT_KEY_STORAGE);
  return normalizeAgentApiKey(raw);
}

function agentAuthHeaders(extra = {}) {
  const key = getAgentApiKey();
  return key ? { ...extra, "X-API-Key": key } : { ...extra };
}

function stopAgentPolling() {
  if (agentState.timer) {
    clearTimeout(agentState.timer);
    agentState.timer = null;
  }
}

function scheduleAgentPoll(delay = 1500) {
  stopAgentPolling();
  agentState.timer = setTimeout(pollAgentRun, delay);
}

function resetAgentView() {
  agentState.artifacts = null;
  $("agentTimeline").innerHTML = '<div class="empty-state small">正在启动运行...</div>';
  $("agentValidationSection").hidden = true;
  $("agentEvidenceSection").hidden = true;
  $("agentDiffSection").hidden = true;
  $("agentApprovalBar").hidden = true;
  $("agentDownloadBtn").disabled = true;
  $("agentFeedback").value = "";
}

function formatAgentTime(value) {
  const match = String(value || "").match(/(\d{2}:\d{2}:\d{2})/);
  return match ? match[1] : "";
}

function agentMetricSummary(metrics) {
  if (!metrics) return "";
  const parts = [];
  if (metrics.length_ratio != null) parts.push(`字数比 ${metrics.length_ratio}`);
  if (metrics.content_similarity != null) parts.push(`语义相似度 ${metrics.content_similarity}`);
  if (metrics.rewrite_similarity != null) parts.push(`改写相似度 ${metrics.rewrite_similarity}`);
  return parts.length ? " · " + parts.join(" · ") : "";
}

function summarizeAgentEvent(event) {
  const payload = event.payload || {};
  switch (event.type) {
    case "run.started":
      return `目标风格：${payload.style || "-"} · 模式：${AGENT_MODE_LABELS[payload.polish_mode] || payload.polish_mode || "-"} · 原文 ${payload.source_chars ?? "-"} 字 · 最多修复 ${payload.max_repairs ?? "-"} 次`;
    case "plan.created": {
      const plan = payload.plan || [];
      return plan.length ? plan.map((item, index) => `${index + 1}. ${item}`).join("\n") : "计划为空";
    }
    case "tool.started":
      return `调用 ${payload.tool || "-"}${payload.style ? ` · 风格 ${payload.style}` : ""}`;
    case "tool.finished": {
      const parts = [payload.tool || "tool", payload.ok ? "成功" : "失败"];
      if (payload.latency_ms != null) parts.push(`${payload.latency_ms} ms`);
      if (payload.count != null) parts.push(`返回 ${payload.count} 条`);
      if (payload.data && payload.data.predicted_style) {
        parts.push(`预测风格：${payload.data.predicted_style}`);
      }
      if (payload.error) parts.push(`原因：${payload.error}`);
      return parts.join(" · ");
    }
    case "retrieval.empty":
      return payload.note || "没有足够相关的参考片段";
    case "draft.created":
      return `第 ${payload.attempt || 1} 稿 · ${payload.chars ?? "-"} 字 · ${payload.latency_ms ?? "-"} ms · ${payload.total_tokens ?? "-"} tokens`;
    case "critique.created": {
      const issues = (payload.issues || []).map((item) => item.message).filter(Boolean);
      return `篇幅比 ${payload.length_ratio ?? "-"}${issues.length ? " · " + issues.join("；") : " · 未发现明显问题"}`;
    }
    case "validation.passed":
      return `全部约束通过${agentMetricSummary(payload.metrics)}`;
    case "validation.failed":
      return `未通过：${(payload.failures || []).join("、") || "未知原因"}${agentMetricSummary(payload.metrics)}`;
    case "repair.finished":
      return `第 ${payload.repair_no ?? "-"} 次修复 · 针对 ${(payload.failures || []).join("、") || "-"} · 修复稿 ${payload.chars ?? "-"} 字 · ${payload.latency_ms ?? "-"} ms`;
    case "approval.required":
      return `门禁通过：${payload.validation_passed ? "是" : "否"} · 已修复 ${payload.repairs ?? 0} 次`;
    case "approval.decided":
      return `${payload.decision === "approve" ? "批准" : "退回"}（${payload.decided_by || "-"}）`;
    case "budget.exhausted":
      return `${payload.error_code || "预算用尽"} · 步数 ${payload.steps ?? "-"} · tokens ${payload.total_tokens ?? "-"}`;
    case "run.finished": {
      const status = AGENT_STATUS_LABELS[payload.status] || payload.status || "-";
      const parts = [`状态：${status}`, `生成 ${payload.attempts ?? "-"} 次`, `修复 ${payload.repairs ?? 0} 次`, `共 ${payload.steps ?? "-"} 步`];
      if (payload.validation_passed === false) parts.push("门禁未通过");
      if (payload.error_code) parts.push(`错误：${payload.error_code}`);
      return parts.join(" · ");
    }
    case "run.failed":
      return payload.error_message || payload.error_code || "运行失败";
    default:
      return JSON.stringify(payload);
  }
}

function agentEventClass(event) {
  const type = event.type || "";
  if (type === "validation.failed" || type === "run.failed" || type === "budget.exhausted") return "danger";
  if (type === "validation.passed") return "success";
  if (type === "run.finished") return (event.payload || {}).status === "failed" ? "danger" : "success";
  if (type.startsWith("approval")) return "warn";
  if (type.startsWith("tool")) return "tool";
  return "info";
}

function renderAgentTimeline(events) {
  const container = $("agentTimeline");
  if (!events.length) {
    container.innerHTML = '<div class="empty-state small">运行已创建，等待第一条事件...</div>';
    return;
  }
  container.innerHTML = events.map((event) => `
    <div class="agent-event ${agentEventClass(event)}">
      <div class="agent-event-head">
        <span class="agent-event-seq">#${event.seq}</span>
        <span class="agent-event-type">${escapeHtml(AGENT_EVENT_LABELS[event.type] || event.type)}</span>
        <span class="agent-event-time">${escapeHtml(formatAgentTime(event.created_at))}</span>
      </div>
      <div class="agent-event-body">${escapeHtml(summarizeAgentEvent(event))}</div>
    </div>
  `).join("");
  container.scrollTop = container.scrollHeight;
}

function renderAgentDetail(detail) {
  const status = detail.status || "queued";
  setAgentStatus(status);

  const parts = [];
  if (detail.steps != null) parts.push(`步数 ${detail.steps}`);
  if (detail.attempts != null) parts.push(`生成 ${detail.attempts} 次`);
  if (detail.repairs != null) parts.push(`修复 ${detail.repairs} 次`);
  if (detail.validation_passed != null) parts.push(`门禁 ${detail.validation_passed ? "通过" : "未通过"}`);
  if (detail.usage && detail.usage.total_tokens) parts.push(`${detail.usage.total_tokens} tokens`);
  if (detail.error_code) parts.push(`错误：${detail.error_code}`);
  let meta = `run_id：${detail.run_id}`;
  if (parts.length) meta += " · " + parts.join(" · ");
  $("agentMeta").textContent = meta;

  const waiting = status === "waiting_human";
  $("agentApprovalBar").hidden = !waiting;
  if (waiting) {
    let hint = "等待人工审批。";
    if (detail.validation_passed === true) hint = "门禁已通过，请查看润色稿与对比后决定是否定稿。";
    else if (detail.validation_passed === false) hint = "门禁未通过且修复次数已用尽，可人工覆盖批准，或退回并补充理由。";
    $("agentApprovalText").textContent = hint;
  }
}

function renderAgentValidation(validation) {
  const section = $("agentValidationSection");
  const container = $("agentValidation");
  if (!validation) {
    section.hidden = true;
    return;
  }
  section.hidden = false;
  const passed = Boolean(validation.passed);
  const failures = validation.failures || [];
  const metrics = validation.metrics || {};
  const thresholds = validation.thresholds || {};

  const failuresHtml = failures.length ? failures.map((item) => `
    <div class="validation-failure ${item.severity === "warning" ? "warning" : ""}">
      <strong>${escapeHtml(item.code || "未通过")}</strong>
      <span>${escapeHtml(item.message || "")}</span>
      ${item.fix ? `<span>修改要求：${escapeHtml(item.fix)}</span>` : ""}
    </div>
  `).join("") : "";

  const metricRows = [];
  if (metrics.length_ratio != null) {
    const hint = thresholds.min_ratio != null ? `${thresholds.min_ratio}~${thresholds.max_ratio}` : "";
    metricRows.push(["字数比", metrics.length_ratio, hint]);
  }
  if (metrics.content_similarity != null) {
    const hint = thresholds.similarity != null ? `≥ ${thresholds.similarity}` : "";
    metricRows.push(["语义相似度", metrics.content_similarity, hint]);
  }
  if (metrics.rewrite_similarity != null) {
    metricRows.push(["改写相似度（越低改动越大）", metrics.rewrite_similarity, ""]);
  }
  if (metrics.style_score != null) {
    metricRows.push(["目标风格概率（弱信号，不参与判定）", metrics.style_score, ""]);
  }
  const metricsHtml = metricRows.length ? `<div class="agent-metric-grid">${metricRows.map(([label, value, hint]) => `
    <div class="agent-metric">
      <span>${escapeHtml(label)}</span>
      <b>${escapeHtml(value)}${hint ? ` <small class="muted">(${escapeHtml(hint)})</small>` : ""}</b>
    </div>
  `).join("")}</div>` : "";

  container.innerHTML = `
    <div class="agent-validation-banner ${passed ? "passed" : "failed"}">${passed ? "门禁通过" : "门禁未通过，仍有未解决的问题"}</div>
    ${failuresHtml}
    ${metricsHtml}
  `;
}

function renderAgentEvidence(evidence) {
  const section = $("agentEvidenceSection");
  const container = $("agentEvidence");
  if (!evidence || !evidence.length) {
    section.hidden = true;
    return;
  }
  section.hidden = false;
  container.innerHTML = evidence.map((item) => `
    <div class="agent-evidence-item">
      <strong>${escapeHtml(item.chunk_id || "片段")} · 来源 ${escapeHtml(item.source || "-")} · 分数 ${escapeHtml(item.score ?? "-")}${item.style ? ` · ${escapeHtml(item.style)}` : ""}</strong>
      ${escapeHtml(item.text || "")}
    </div>
  `).join("");
}

function splitAgentDiff(text) {
  return String(text || "").match(/[^，,。！？!?；;…\n]+[，,。！？!?；;…\n]*/g) || [];
}

function buildSentenceDiff(original, revised) {
  const left = splitAgentDiff(original);
  const right = splitAgentDiff(revised);
  if (left.length > 600 || right.length > 600) return null;
  const n = left.length;
  const m = right.length;
  const dp = new Array(n + 1);
  for (let i = 0; i <= n; i++) dp[i] = new Int32Array(m + 1);
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = left[i].trim() === right[j].trim()
        ? dp[i + 1][j + 1] + 1
        : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const tokens = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (left[i].trim() === right[j].trim()) {
      tokens.push({ type: "same", text: left[i] });
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      tokens.push({ type: "removed", text: left[i] });
      i += 1;
    } else {
      tokens.push({ type: "added", text: right[j] });
      j += 1;
    }
  }
  while (i < n) tokens.push({ type: "removed", text: left[i++] });
  while (j < m) tokens.push({ type: "added", text: right[j++] });
  return tokens;
}

function renderAgentDiff(original, revised) {
  const section = $("agentDiffSection");
  const container = $("agentDiff");
  if (!original || !revised) {
    section.hidden = true;
    return;
  }
  section.hidden = false;
  const tokens = buildSentenceDiff(original, revised);
  if (!tokens) {
    container.innerHTML = `<div class="agent-fallback">
      <div><strong>原文</strong><div class="agent-fallback-text">${escapeHtml(original)}</div></div>
      <div><strong>润色稿</strong><div class="agent-fallback-text">${escapeHtml(revised)}</div></div>
    </div>`;
    return;
  }
  container.innerHTML = tokens.map((token) => `<span class="diff-token ${token.type}">${escapeHtml(token.text)}</span>`).join("");
}

async function loadAgentArtifacts(runId) {
  try {
    const data = await api(`/api/v1/runs/${encodeURIComponent(runId)}/artifacts`, {
      headers: agentAuthHeaders(),
    });
    if (agentState.runId !== runId) return;
    agentState.artifacts = data;
    renderAgentValidation(data.validation);
    renderAgentEvidence(data.evidence || []);
    renderAgentDiff(data.source_text || "", data.draft || "");
    $("agentDownloadBtn").disabled = !data.draft;
  } catch (_) {
    // 阶段 A 重启后会丢内存态，接口可能返回 404；这里不反复弹窗干扰
  }
}

async function pollAgentRun() {
  if (!agentState.runId || agentState.polling) return;
  const runId = agentState.runId;
  agentState.polling = true;
  try {
    const authHeaders = agentAuthHeaders();
    const [detail, eventsPayload] = await Promise.all([
      api(`/api/v1/runs/${encodeURIComponent(runId)}`, { headers: authHeaders }),
      api(`/api/v1/runs/${encodeURIComponent(runId)}/events`, { headers: authHeaders }),
    ]);
    if (agentState.runId !== runId) return;
    agentState.failures = 0;
    renderAgentDetail(detail);
    const events = eventsPayload.events || [];
    if (events.length !== agentState.lastEventCount) {
      agentState.lastEventCount = events.length;
      renderAgentTimeline(events);
    }

    const status = detail.status;
    if (["waiting_human", "succeeded", "failed", "cancelled"].includes(status)) {
      await loadAgentArtifacts(runId);
    }
    if (["running", "queued"].includes(status)) {
      scheduleAgentPoll(1500);
    }
  } catch (error) {
    if (agentState.runId !== runId) return;
    agentState.failures += 1;
    if (agentState.failures <= 5) {
      scheduleAgentPoll(3000);
    } else {
      setAgentStatus("failed", "查询失败");
      showToast(`查询运行状态失败：${error.message}`, "error");
    }
  } finally {
    agentState.polling = false;
  }
}

async function startAgentRun(event) {
  if (event) event.preventDefault();
  const text = $("agentText").value.trim();
  if (!text) return showToast("请先粘贴一章原文", "warn");
  if (!$("agentStyle").value) return showToast("请选择目标风格", "warn");
  if (!getAgentApiKey()) {
    return showToast("请先在“访问密钥”中填写 API Key（.env 里 AGENT_API_KEYS 冒号前的 key）", "warn");
  }
  const payload = buildAgentPayload();
  if (!payload) return;

  stopAgentPolling();
  agentState.runId = "";
  agentState.failures = 0;
  agentState.lastEventCount = -1;
  resetAgentView();

  const button = $("agentRunBtn");
  setLoading(button, true, "运行中...");
  try {
    const data = await api("/api/v1/runs", {
      method: "POST",
      body: JSON.stringify(payload),
      headers: agentAuthHeaders(),
    });
    agentState.runId = data.run_id;
    $("agentMeta").textContent = `run_id：${data.run_id}`;
    setAgentStatus(data.status || "queued");
    showToast("Agent 已启动，正在执行计划与检索...", "info");
    scheduleAgentPoll(0);
  } catch (error) {
    $("agentTimeline").innerHTML = '<div class="empty-state small">启动失败，请检查后端服务或稍后重试。</div>';
    showToast(`启动 Agent 失败：${error.message}`, "error");
    setAgentStatus("idle");
  } finally {
    setLoading(button, false);
  }
}

async function decideAgentRun(decision) {
  if (!agentState.runId) return;
  const feedback = $("agentFeedback").value.trim();
  const button = decision === "approve" ? $("agentApproveBtn") : $("agentRejectBtn");
  setLoading(button, true, "提交中...");
  try {
    await api(`/api/v1/runs/${encodeURIComponent(agentState.runId)}/approve`, {
      method: "POST",
      body: JSON.stringify({ decision, feedback, decided_by: "web" }),
      headers: agentAuthHeaders(),
    });
    $("agentFeedback").value = "";
    $("agentApprovalBar").hidden = true;
    setAgentStatus("running");
    showToast(decision === "approve" ? "已批准，Agent 正在定稿" : "已退回，Agent 会定向修复", "success");
    scheduleAgentPoll(800);
  } catch (error) {
    $("agentApprovalBar").hidden = false;
    showToast(`提交审批失败：${error.message}`, "error");
  } finally {
    setLoading(button, false);
  }
}

function downloadAgentDraft() {
  const draft = agentState.artifacts && agentState.artifacts.draft;
  if (!draft) return showToast("还没有可下载的润色稿", "warn");
  const blob = new Blob([draft], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `agent_${agentState.runId.slice(0, 8)}.txt`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

function bindEvents() {
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", async () => {
      activateTab(tab.dataset.tab);
      if (tab.dataset.tab === "manage") {
        try {
          await loadOverview();
          if (state.selectedStyle) await loadSegments();
        } catch (error) {
          showToast(error.message, "error");
        }
      }
    });
  });

  $("trainBtn").addEventListener("click", trainClassifier);
  $("themeToggle").addEventListener("click", toggleTheme);
  $("menuToggle").addEventListener("click", () => document.body.classList.toggle("nav-open"));
  window.addEventListener("scroll", updateScrollProgress, { passive: true });
  window.addEventListener("resize", updateScrollProgress);
  document.addEventListener("keydown", handleGlobalShortcut);

  $("batchFilterBtn").addEventListener("click", async () => {
    if (!state.selectedStyle) return showToast("请先选择一个风格库", "warn");
    try {
      await loadSegments();
    } catch (error) {
      showToast(error.message, "error");
    }
  });
  document.querySelectorAll('input[name="screenMode"]').forEach((input) => {
    input.addEventListener("change", updateScreenMode);
  });
  $("styleDirectory").addEventListener("click", async (event) => {
    const button = event.target.closest("button[data-action]");
    if (!button || button.disabled) return;
    event.stopPropagation();

    const action = button.dataset.action;
    if (action === "toggle-kebab") {
      event.preventDefault();
      const menu = button.closest(".style-item")?.querySelector(".kebab-dropdown");
      const wasOpen = menu?.classList.contains("open");
      closeAllKebabMenus();
      if (menu && !wasOpen) menu.classList.add("open");
      return;
    }

    closeAllKebabMenus();
    if (action === "select") await selectStyle(button.dataset.style);
    if (action === "rename-style") await renameStyle(button.dataset.style);
    if (action === "delete-style") await deleteStyle(button.dataset.style);
  });

  document.addEventListener("click", closeAllKebabMenus);
  $("deleteSelectedBtn").addEventListener("click", deleteSelectedSegments);
  $("addSegmentBtn").addEventListener("click", addSegment);
  $("styleDirectory").addEventListener("change", (event) => {
    if (event.target.matches('input[data-role="enabled"]')) {
      saveEnabledStyles(getEnabledStylesFromCheckboxes());
    }
  });
  $("selectAllStylesBtn").addEventListener("click", () => setAllEnabledStyles(true));
  $("clearStylesBtn").addEventListener("click", () => setAllEnabledStyles(false));

  $("singleStylePicker").addEventListener("change", (event) => {
    if (event.target.matches('input[type="checkbox"]')) syncSinglePickerWeights();
  });
  $("singleWeightSliders").addEventListener("input", (event) => {
    if (!event.target.matches('input[type="range"]')) return;
    const style = event.target.dataset.style;
    const value = Number(event.target.value);
    state.singleWeights[style] = value;
    $("singleWeightSliders").querySelector(`[data-value-style="${CSS.escape(style)}"]`).textContent = `${value}%`;
    updateSingleWeightTotal();
  });

  $("analysisList").addEventListener("change", (event) => {
    if (!event.target.matches('input[data-role="fusion-style"]')) return;
    syncFusionSelection(Number(event.target.dataset.idx));
  });
  $("analysisList").addEventListener("input", (event) => {
    if (!event.target.matches('input[type="range"][data-idx]')) return;
    applyFusionSliderChange(
      Number(event.target.dataset.idx),
      event.target.dataset.style,
      event.target.value,
    );
  });

  $("clearSingleStylesBtn").addEventListener("click", () => {
    const enabled = getEnabledStyles();
    state.singleWeights = enabled.length ? { [enabled[0]]: 100 } : {};
    renderStyleControls();
  });

  $("fusionEditorPicker").addEventListener("change", (event) => {
    if (event.target.matches('input[type="checkbox"]')) syncFusionEditorSelection();
  });
  $("fusionEditorSliders").addEventListener("input", (event) => {
    if (!event.target.matches('input[type="range"]')) return;
    applyFusionEditorSliderChange(event.target.dataset.style, event.target.value);
  });
  $("closeFusionEditorBtn").addEventListener("click", closeFusionEditor);
  $("confirmFusionEditorBtn").addEventListener("click", confirmFusionEditor);
  $("fusionEditorOverlay").addEventListener("click", (event) => {
    if (event.target === $("fusionEditorOverlay")) closeFusionEditor();
  });

  $("settingsForm").addEventListener("submit", saveSettings);
  $("setting-temperature").addEventListener("input", (event) => {
    $("temperatureValue").textContent = Number(event.target.value).toFixed(1);
  });
  $("setting-default-memory").addEventListener("change", (event) => {
    state.settings.defaultMemoryId = event.target.value;
    persistSettings();
  });

  $("memoryCreateForm").addEventListener("submit", createMemory);
  $("memoryList").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-action]");
    if (!button || button.disabled) return;

    if (button.dataset.action === "upload-memory") {
      uploadMemory(button.dataset.id, button);
      return;
    }

    if (button.dataset.action === "delete-memory") {
      event.preventDefault();
      event.stopPropagation();
      deleteMemory(button.dataset.id);
    }
  });

  $("singleForm").addEventListener("submit", submitSingle);
  $("chapterForm").addEventListener("submit", (event) => event.preventDefault());
  $("rhythmBtn").addEventListener("click", analyzeRhythm);
  $("inspireBtn").addEventListener("click", generateInspirations);
  $("inspireCloseBtn").addEventListener("click", closeInspirePanel);
  $("inspireScrim").addEventListener("click", closeInspirePanel);
  $("inspireCards").addEventListener("click", (event) => {
    const button = event.target.closest('button[data-action="adopt-inspiration"]');
    if (button) adoptInspiration(button.dataset.key);
  });
  $("chapterText").addEventListener("input", () => {
    state.chapterHealth = null;
    $("rhythmReport").hidden = true;
  });
  $("analyzeBtn").addEventListener("click", analyzeChapter);
  $("confirmBtn").addEventListener("click", confirmChapter);
  $("screenForm").addEventListener("submit", submitScreen);
  $("downloadBtn").addEventListener("click", downloadChapter);
  $("commitBtn").addEventListener("click", commitCandidates);
  $("commitLimitedBtn").addEventListener("click", commitLimitedCandidates);
  $("download-btn").addEventListener("click", downloadLimitedCandidates);
  $("selectAllBtn").addEventListener("click", () => setAllCandidates(true));
  $("clearSelectionBtn").addEventListener("click", () => setAllCandidates(false));
  $("commitLimit").addEventListener("input", updateCommitButton);

  $("libraryFile").addEventListener("change", (event) => {
    $("fileName").textContent = event.target.files[0]?.name || "选择 TXT 文件";
  });

  $("appModalConfirmBtn").addEventListener("click", confirmAppModal);
  $("appModalCancelBtn").addEventListener("click", closeAppModal);
  $("appModalOverlay").addEventListener("click", (event) => {
    if (event.target === $("appModalOverlay")) closeAppModal();
  });
  $("appModalInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      confirmAppModal();
    }
  });

  const agentKeyInput = $("agentApiKey");
  if (agentKeyInput) {
    agentKeyInput.addEventListener("input", () => {
      const key = normalizeAgentApiKey(agentKeyInput.value);
      if (key) localStorage.setItem(AGENT_KEY_STORAGE, key);
      else localStorage.removeItem(AGENT_KEY_STORAGE);
    });
  }
  $("agentForm").addEventListener("submit", startAgentRun);
  $("agentApproveBtn").addEventListener("click", () => decideAgentRun("approve"));
  $("agentRejectBtn").addEventListener("click", () => decideAgentRun("reject"));
  $("agentDownloadBtn").addEventListener("click", downloadAgentDraft);
}

async function init() {
  applyTheme(localStorage.getItem(THEME_KEY) || "light");
  const agentKeyInput = $("agentApiKey");
  if (agentKeyInput) agentKeyInput.value = normalizeAgentApiKey(localStorage.getItem(AGENT_KEY_STORAGE) || "");
  loadSettings();
  updateScrollProgress();
  bindEvents();
  updateScreenMode();
  await loadHealth();
  await loadMemoryList();
  try {
    await loadStyles();
  } catch (error) {
    showToast(`风格列表加载失败：${error.message}`, "error");
  }
}

document.addEventListener("DOMContentLoaded", init);
