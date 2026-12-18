// Tab 1: module_searcher control panel.

import {
  api,
  emptyState,
  esc,
  formatBytes,
  formatDateTime,
  formatNumber,
  openModal,
  toast,
} from "./api.js";
import { createFormController, mountPresetBar } from "./forms.js";
import { JobConsole } from "./jobs.js";

function parseThemes(text) {
  const result = [];
  const seen = new Set();
  for (const raw of String(text || "").split(/\r?\n/)) {
    const line = raw.trim();
    if (line && !line.startsWith("#") && !seen.has(line)) {
      seen.add(line);
      result.push(line);
    }
  }
  return result;
}

export async function initSearcherTab(root) {
  root.innerHTML = `
    <div class="tab-head">
      <div>
        <h1>Поиск PDF</h1>
        <p class="muted">module_searcher: DuckDuckGo → LLM-релевантность → скачивание → отсев сканов</p>
      </div>
      <div class="tab-head-actions">
        <button type="button" class="btn ghost" id="searcher-refresh">↻ Обновить</button>
      </div>
    </div>
    <div class="stats-strip" id="searcher-stats"></div>
    <div class="layout-2col">
      <div class="col-main">
        <section class="card">
          <header class="card-head">
            <div>
              <h2>Темы поиска</h2>
              <p class="card-sub" id="searcher-themes-path"></p>
            </div>
            <span class="badge" id="searcher-themes-count">0</span>
          </header>
          <div id="searcher-themes">
            <div class="theme-add-row">
              <input type="text" class="input" id="theme-input" placeholder="Новая тема, например: линейная алгебра" autocomplete="off">
              <button type="button" class="btn" id="theme-add">Добавить</button>
            </div>
            <div id="theme-chips" class="theme-chips"></div>
            <details class="themes-bulk">
              <summary>Редактировать списком / вставить несколько тем</summary>
              <textarea id="theme-textarea" class="input textarea" rows="6" spellcheck="false" placeholder="Одна тема на строку"></textarea>
            </details>
            <div class="themes-actions">
              <button type="button" class="btn small primary" id="theme-save">Сохранить темы</button>
              <span id="theme-status" class="muted small"></span>
            </div>
          </div>
        </section>
        <section class="card">
          <header class="card-head">
            <div>
              <h2>Основные настройки</h2>
              <p class="card-sub">Самое важное — остальное спрятано в «Дополнительных настройках»</p>
            </div>
          </header>
          <div id="searcher-presets"></div>
          <div id="searcher-form"><div class="loading">Загрузка настроек…</div></div>
        </section>
      </div>
      <aside class="col-side">
        <section class="card run-card">
          <header class="card-head"><h2>Запуск поиска</h2></header>
          <div id="searcher-model-status" class="model-status"><span class="muted">Проверка модели…</span></div>
          <button type="button" class="btn primary big w-full" id="searcher-run">▶ Запустить поиск</button>
          <p class="hint" id="searcher-run-hint">Темы сохранятся автоматически. Лог и остановка — в блоке ниже.</p>
        </section>
        <section class="card">
          <header class="card-head"><h2>Выполнение</h2></header>
          <div id="searcher-job"></div>
        </section>
        <section class="card">
          <header class="card-head"><h2>Скачанные PDF</h2><span class="badge" id="searcher-pdf-count">0</span></header>
          <div id="searcher-downloads"></div>
        </section>
        <details class="card collapsible-card" id="searcher-runs-card">
          <summary class="collapsible-summary">
            <span class="card-title-inline">История запусков</span>
            <span class="badge" id="searcher-runs-count">0</span>
          </summary>
          <div id="searcher-runs" class="collapsible-body"></div>
        </details>
      </aside>
    </div>`;

  const $ = (selector) => root.querySelector(selector);
  const formHost = $("#searcher-form");
  const presetHost = $("#searcher-presets");
  const themesPathEl = $("#searcher-themes-path");
  const themesCountEl = $("#searcher-themes-count");
  const themeInput = $("#theme-input");
  const themeChips = $("#theme-chips");
  const themeTextarea = $("#theme-textarea");
  const themeStatus = $("#theme-status");
  const statsEl = $("#searcher-stats");
  const downloadsEl = $("#searcher-downloads");
  const runsEl = $("#searcher-runs");
  const runsCountEl = $("#searcher-runs-count");
  const pdfCountEl = $("#searcher-pdf-count");
  const modelStatusEl = $("#searcher-model-status");
  const runBtn = $("#searcher-run");
  const refreshBtn = $("#searcher-refresh");

  let schema;
  let overview = null;
  let themes = [];
  let themesPath = "";
  let themesDirty = false;
  let controller = null;
  let lastProbe = null;
  let activeJob = false;
  let submitting = false;

  function updateRunButton() {
    const blocked = activeJob || submitting;
    runBtn.disabled = blocked;
    runBtn.textContent = activeJob
      ? "⏳ Выполняется…"
      : submitting
        ? "Запуск…"
        : "▶ Запустить поиск";
    runBtn.title = activeJob
      ? "Дождитесь завершения текущего задания или остановите его в блоке «Выполнение»"
      : "";
  }

  function markThemesDirty(dirty) {
    themesDirty = dirty;
    themeStatus.textContent = dirty ? "есть несохранённые изменения" : "сохранено";
    themeStatus.classList.toggle("text-warn", dirty);
  }

  function renderThemeChips() {
    themesCountEl.textContent = `${themes.length}`;
    if (!themes.length) {
      themeChips.innerHTML = `<div class="empty small-empty"><div class="empty-text">Список тем пуст — добавьте тему или вставьте список ниже.</div></div>`;
    } else {
      themeChips.innerHTML = themes.map((theme, index) => `
        <span class="theme-chip" title="${esc(theme)}">
          <span>${esc(theme)}</span>
          <button type="button" class="theme-remove" data-index="${index}" title="Удалить тему" aria-label="Удалить тему ${esc(theme)}">×</button>
        </span>`).join("");
    }
  }

  function syncTextarea() {
    themeTextarea.value = themes.join("\n");
  }

  function setThemes(next, { sync = true, dirty = true } = {}) {
    themes = parseThemes(next.join("\n"));
    renderThemeChips();
    if (sync) syncTextarea();
    markThemesDirty(dirty);
  }

  function renderThemesMeta() {
    themesPathEl.textContent = themesPath || "—";
    themesPathEl.title = themesPath || "";
    renderThemeChips();
  }

  async function saveThemes(silent = false) {
    try {
      const data = await api("PUT", "/api/searcher/themes", { file: themesPath, themes });
      themes = data.themes || [];
      themesPath = data.path || themesPath;
      renderThemesMeta();
      syncTextarea();
      markThemesDirty(false);
      if (!silent) toast(`Сохранено тем: ${themes.length}`, "success");
      return true;
    } catch (err) {
      toast(err.message, "error", 6000);
      return false;
    }
  }

  async function loadThemesFromFile(pathValue) {
    try {
      const data = await api("GET", `/api/searcher/themes?file=${encodeURIComponent(pathValue || "")}`);
      themesPath = data.path;
      themes = data.themes || [];
      renderThemesMeta();
      syncTextarea();
      markThemesDirty(false);
      themeStatus.textContent = data.exists ? "файл загружен" : "файл будет создан при сохранении";
    } catch (err) {
      console.warn("themes load failed", err);
    }
  }

  function renderStats() {
    const lastRun = overview && overview.runs && overview.runs.length ? overview.runs[0] : null;
    const downloads = overview ? overview.downloads : { count: 0, total_size: 0, by_theme: [] };
    const online = lastProbe && lastProbe.online;
    const llmText = lastProbe
      ? (online ? "online" : "offline")
      : "неизвестно";
    const cards = [
      {
        label: "Тем в списке",
        value: formatNumber(themes.length),
        sub: "module_searcher/themes.txt",
      },
      {
        label: "PDF в загрузках",
        value: formatNumber(downloads.count),
        sub: formatBytes(downloads.total_size),
      },
      {
        label: "Тем с файлами",
        value: formatNumber((downloads.by_theme || []).length),
        sub: "по префиксам имён PDF",
      },
      {
        label: "Последний запуск",
        value: lastRun ? lastRun.status : "—",
        sub: lastRun ? formatDateTime(lastRun.started) : "запусков ещё не было",
        tone: lastRun ? (lastRun.status === "завершён" ? "ok" : lastRun.status === "прерван" ? "error" : "warn") : "",
      },
    ];
    statsEl.innerHTML = cards.map((card) => `
      <div class="stat-card${card.tone ? ` tone-${card.tone}` : ""}">
        <div class="stat-label">${esc(card.label)}</div>
        <div class="stat-value">${esc(card.value)}</div>
        <div class="stat-sub">${esc(card.sub)}</div>
      </div>`).join("");
  }

  function renderDownloads() {
    if (!overview) return;
    const downloads = overview.downloads || {};
    pdfCountEl.textContent = formatNumber(downloads.count || 0);
    const items = downloads.by_theme || [];
    if (!downloads.count) {
      downloadsEl.innerHTML = emptyState("PDF пока нет", "Скачанные файлы появятся здесь после запуска поиска.");
      return;
    }
    const maxFiles = Math.max(1, ...items.map((item) => item.files));
    const themeRows = items.slice(0, 10).map((item) => `
      <div class="mini-bar-row" title="${esc(item.theme)}: ${item.files} файл(ов), ${formatBytes(item.size)}">
        <span class="mini-bar-label">${esc(item.theme)}</span>
        <span class="mini-bar-track"><span class="mini-bar-fill" style="width:${(item.files / maxFiles) * 100}%"></span></span>
        <span class="mini-bar-value">${item.files}</span>
      </div>`).join("");
    const recentRows = (downloads.recent || []).slice(0, 8).map((file) => `
      <div class="file-row" title="${esc(file.path)}">
        <span class="file-name">${esc(file.name)}</span>
        <span class="file-meta">${formatBytes(file.size)}</span>
      </div>`).join("");
    downloadsEl.innerHTML = `
      <div class="panel-summary">
        <span><strong>${formatNumber(downloads.count)}</strong> файл(ов)</span>
        <span>${formatBytes(downloads.total_size)}</span>
      </div>
      <div class="subsection-title">По темам</div>
      <div class="mini-bars">${themeRows}</div>
      ${items.length > 10 ? `<div class="muted small">…и ещё ${items.length - 10} тем(ы)</div>` : ""}
      <div class="subsection-title">Последние файлы</div>
      <div class="file-list">${recentRows}</div>
      <div class="muted small path-line" title="${esc(downloads.path)}">${esc(downloads.display_path || downloads.path || "")}</div>`;
  }

  function renderRuns() {
    const runs = (overview && overview.runs) || [];
    if (runsCountEl) runsCountEl.textContent = `${runs.length}`;
    if (!runs.length) {
      runsEl.innerHTML = `<div class="muted small">Запусков ещё не было — история появится после первого поиска.</div>`;
      return;
    }
    runsEl.innerHTML = `<div class="run-list">${runs.slice(0, 8).map((run) => {
      const s = run.summary || {};
      const statusClass = run.status === "завершён" ? "badge-ok" : run.status === "прерван" ? "badge-error" : "badge-warn";
      return `
        <div class="run-row">
          <div class="run-row-head">
            <span class="run-id">${esc(run.run_id)}</span>
            <span class="badge ${statusClass}">${esc(run.status)}</span>
            <button type="button" class="btn tiny ghost run-details-btn" data-run-id="${esc(run.run_id)}">Детали</button>
          </div>
          <div class="run-meta">${formatDateTime(run.started)}${run.finished ? ` → ${formatDateTime(run.finished)}` : ""}</div>
          ${run.status === "завершён" ? `
            <div class="run-counts">
              <span title="Скачано">↓ ${formatNumber(s.downloaded || 0)}</span>
              <span title="Релевантных">✓ ${formatNumber(s.relevant || 0)}</span>
              <span title="Просмотрено кандидатов">◦ ${formatNumber(s.pdf_candidates || 0)}</span>
              ${s.errors ? `<span class="text-error" title="Ошибки">! ${formatNumber(s.errors)}</span>` : ""}
            </div>` : run.abort_reason ? `<div class="run-meta text-error">${esc(run.abort_reason)}</div>` : ""}
        </div>`;
    }).join("")}</div>`;
  }

  function renderOverview() {
    if (!overview) return;
    renderStats();
    renderDownloads();
    renderRuns();
    // keep themes editor path in sync only when not dirty and file matches
    if (!themesDirty && overview.themes && overview.themes.path === themesPath) {
      themesCountEl.textContent = `${themes.length}`;
    }
    themesPathEl.textContent = themesPath || overview.themes?.display_path || "—";
    themesPathEl.title = themesPath || "";
  }

  async function refreshOverview() {
    const params = new URLSearchParams();
    const vals = controller ? controller.values : {};
    if (vals.themes_file) params.set("themes_file", vals.themes_file);
    if (vals.download_dir) params.set("download_dir", vals.download_dir);
    if (vals.log_dir) params.set("log_dir", vals.log_dir);
    try {
      overview = await api("GET", `/api/searcher/overview?${params.toString()}`);
      renderOverview();
    } catch (err) {
      toast(err.message, "error", 6000);
    }
  }

  function renderModelStatus(probe) {
    lastProbe = probe;
    const online = probe && probe.online;
    const modelName = online && probe.model ? probe.model.split(/[\\/]/).pop() : "";
    modelStatusEl.innerHTML = `
      <div class="model-status-row">
        <span class="status-dot ${online ? "online" : "offline"}"></span>
        <div class="model-status-text">
          <strong>${online ? esc(modelName || "модель доступна") : "LLM недоступна"}</strong>
          <span class="muted small">${online ? `${esc(probe.url)} · ${formatNumber(probe.latency_ms)} мс` : esc(probe?.error || probe?.url || "")}</span>
        </div>
        <button type="button" class="btn tiny ghost" id="searcher-probe">Проверить</button>
      </div>
      ${online && probe.models && probe.models.length > 1 ? `<div class="muted small">Модели: ${esc(probe.models.slice(0, 3).join(", "))}${probe.models.length > 3 ? "…" : ""}</div>` : ""}`;
    const probeBtn = modelStatusEl.querySelector("#searcher-probe");
    if (probeBtn) probeBtn.addEventListener("click", probeModel);
    renderStats();
  }

  async function probeModel() {
    modelStatusEl.innerHTML = `<span class="muted">Проверка модели…</span>`;
    try {
      const url = controller ? controller.values.llm_url : "";
      const query = url ? `?llm_url=${encodeURIComponent(url)}` : "";
      const status = await api("GET", `/api/status${query}`);
      renderModelStatus(status.llm);
    } catch (err) {
      renderModelStatus({ online: false, error: err.message, url: "", latency_ms: 0, models: [] });
    }
  }

  async function showRunDetails(runId) {
    try {
      const logDir = controller ? controller.values.log_dir : "";
      const query = logDir ? `?log_dir=${encodeURIComponent(logDir)}` : "";
      const data = await api("GET", `/api/searcher/runs/${encodeURIComponent(runId)}${query}`);
      const ev = data.events || {};
      const s = ev.summary || {};
      const counts = ev.event_counts || {};
      const summaryItems = [
        ["Тем", s.themes ?? "—"],
        ["Страниц поиска", s.search_pages ?? "—"],
        ["Результатов просмотрено", s.results_seen ?? "—"],
        ["PDF-кандидатов", s.pdf_candidates ?? "—"],
        ["Релевантных", s.relevant ?? "—"],
        ["Скачано", s.downloaded ?? "—"],
        ["Ошибок скачивания", s.download_failed ?? "—"],
        ["Пропущено", s.download_skipped ?? "—"],
        ["Найдено сканов", s.scans_found ?? "—"],
        ["Удалено сканов", s.scans_deleted ?? "—"],
        ["Оставлено PDF", s.kept ?? "—"],
        ["Ошибок", s.errors ?? "—"],
      ];
      const html = `
        <div class="modal-section">
          <div class="kv-grid">
            ${summaryItems.map(([key, value]) => `<div class="kv-item"><span class="kv-label">${esc(key)}</span><span class="kv-value">${esc(value)}</span></div>`).join("")}
          </div>
        </div>
        <div class="modal-section">
          <div class="modal-section-title">События</div>
          <div class="chip-row">
            ${Object.entries(counts).map(([key, value]) => `<span class="chip">${esc(key)}: ${formatNumber(value)}</span>`).join("") || `<span class="muted">нет данных</span>`}
          </div>
        </div>
        <div class="modal-section">
          <div class="modal-section-title">Лог запуска</div>
          <pre class="log-block">${esc(data.log_tail || "лог недоступен")}</pre>
        </div>`;
      openModal(`Запуск ${runId}`, html);
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // --- bind themes -------------------------------------------------------
  function addThemeFromInput() {
    const value = themeInput.value.trim();
    if (!value) return;
    if (themes.includes(value)) {
      toast("Такая тема уже есть", "info", 2000);
      themeInput.select();
      return;
    }
    themes.push(value);
    themeInput.value = "";
    renderThemeChips();
    syncTextarea();
    markThemesDirty(true);
    themeInput.focus();
  }

  themeInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      addThemeFromInput();
    }
  });
  $("#theme-add").addEventListener("click", addThemeFromInput);
  themeChips.addEventListener("click", (event) => {
    const btn = event.target.closest(".theme-remove");
    if (!btn) return;
    const index = Number(btn.dataset.index);
    if (Number.isInteger(index) && index >= 0 && index < themes.length) {
      themes.splice(index, 1);
      renderThemeChips();
      syncTextarea();
      markThemesDirty(true);
    }
  });
  themeTextarea.addEventListener("input", () => {
    themes = parseThemes(themeTextarea.value);
    renderThemeChips();
    markThemesDirty(true);
  });
  $("#theme-save").addEventListener("click", () => saveThemes(false));

  runsEl.addEventListener("click", (event) => {
    const btn = event.target.closest(".run-details-btn");
    if (btn) showRunDetails(btn.dataset.runId);
  });

  refreshBtn.addEventListener("click", async () => {
    await refreshOverview();
    toast("Данные обновлены", "info", 1600);
  });

  // --- bootstrap ---------------------------------------------------------
  try {
    const [schemaData, overviewData] = await Promise.all([
      api("GET", "/api/searcher/schema"),
      api("GET", "/api/searcher/overview"),
    ]);
    schema = schemaData;
    overview = overviewData;
    themesPath = overview.themes.path;
    themes = [...(overview.themes.themes || [])];
    renderThemesMeta();
    syncTextarea();
    markThemesDirty(!overview.themes.exists);

    controller = createFormController(formHost, schema, {
      ...schema.defaults,
      themes_file: themesPath,
    });
    mountPresetBar(presetHost, "searcher", schema, controller);

    // Path fields: reload themes / overview on change (not every keystroke).
    formHost.addEventListener("change", (event) => {
      const key = event.target?.dataset?.key;
      if (!key) return;
      if (key === "themes_file") {
        loadThemesFromFile(event.target.value);
      } else if (key === "download_dir" || key === "log_dir") {
        refreshOverview();
      } else if (key === "llm_url") {
        probeModel();
      }
    });

    renderOverview();
    probeModel();

    const jobConsole = new JobConsole({
      container: $("#searcher-job"),
      tab: "searcher",
      onActiveChange: (active) => {
        activeJob = active;
        updateRunButton();
      },
      onFinished: async (job) => {
        await refreshOverview();
        if (job.status === "succeeded") toast("Поиск завершён", "success");
        else if (job.status === "cancelled") toast("Поиск остановлен", "info");
        else toast("Поиск завершился с ошибкой — смотрите лог задания", "error", 6000);
      },
    });

    runBtn.addEventListener("click", async () => {
      if (!controller || activeJob || submitting) return;
      if (!themes.length) {
        toast("Добавьте хотя бы одну тему поиска", "error");
        themeInput.focus();
        return;
      }
      submitting = true;
      updateRunButton();
      try {
        if (themesDirty || !overview?.themes?.exists) {
          const saved = await saveThemes(true);
          if (!saved) return;
        }
        controller.setValue("themes_file", themesPath, { silent: true });
        const data = await api("POST", "/api/searcher/run", { settings: controller.snapshot() });
        jobConsole.track(data.job);
        toast("Задание поиска запущено", "success");
        $("#searcher-job").scrollIntoView({ behavior: "smooth", block: "nearest" });
      } catch (err) {
        toast(err.message, "error", 7000);
      } finally {
        submitting = false;
        updateRunButton();
      }
    });
    updateRunButton();
  } catch (err) {
    formHost.innerHTML = `<div class="alert alert-error">Не удалось загрузить настройки: ${esc(err.message)}</div>`;
    toast(`Ошибка загрузки module_searcher: ${err.message}`, "error", 7000);
  }
}
