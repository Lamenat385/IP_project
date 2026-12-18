// Tab 2: PDF cleanup (module_pdf2md) and journal creation (module_database_maker).

import {
  api,
  emptyState,
  esc,
  formatBytes,
  formatDateTime,
  formatNumber,
  formatPercent,
  labelBadge,
  labelColor,
  LABEL_ORDER,
  toast,
} from "./api.js";
import { createFormController, mountPresetBar } from "./forms.js";
import { JobConsole } from "./jobs.js";

export async function initJournalTab(root) {
  root.innerHTML = `
    <div class="tab-head">
      <div>
        <h1>Очистка и журнал</h1>
        <p class="muted">module_pdf2md (docling + очистка) → module_database_maker (блоки → атомарные записи)</p>
      </div>
      <div class="tab-head-actions">
        <button type="button" class="btn ghost" id="journal-refresh">↻ Обновить состояние</button>
      </div>
    </div>
    <div class="card action-card">
      <div class="pipeline-steps">
        <div class="pipeline-step">
          <span class="step-num">1</span>
          <div><strong>Очистка PDF</strong><span>PDF → очищенный .md/.txt (docconvert)</span></div>
        </div>
        <div class="pipeline-arrow">→</div>
        <div class="pipeline-step">
          <span class="step-num">2</span>
          <div><strong>Формирование журнала</strong><span>.md/.txt → blocks.json → journal.jsonl</span></div>
        </div>
      </div>
      <div class="action-buttons">
        <button type="button" class="btn primary" id="journal-run-both">▶ Очистить и сформировать журнал</button>
        <button type="button" class="btn" id="journal-run-cleanup">Только очистить PDF</button>
        <button type="button" class="btn" id="journal-run-journal">Только сформировать журнал</button>
      </div>
      <p class="muted small action-hint">
        В основном режиме выход очистки автоматически становится входом журнала — указывать текст вручную не нужно.
        Отдельные кнопки — если нужен только один шаг.
      </p>
    </div>
    <div class="stats-strip" id="journal-overview-stats"></div>
    <div id="journal-warnings"></div>
    <section class="card">
      <header class="card-head"><h2>Выполнение</h2></header>
      <div id="journal-job"></div>
    </section>
    <div class="layout-2col even">
      <section class="card">
        <header class="card-head">
          <div>
            <h2>1 · Очистка PDF → Markdown</h2>
            <p class="card-sub">module_pdf2md · docconvert · OCR, формулы, правила очистки</p>
          </div>
          <span class="badge badge-muted">module_pdf2md</span>
        </header>
        <div class="source-box" id="cleanup-source-hints"></div>
        <div id="cleanup-presets"></div>
        <div id="cleanup-form"><div class="loading">Загрузка настроек очистки…</div></div>
      </section>
      <section class="card">
        <header class="card-head">
          <div>
            <h2>2 · Формирование журнала</h2>
            <p class="card-sub">module_database_maker · run.py · блоки, LLM, grounding, resume/force</p>
          </div>
          <span class="badge badge-muted">module_database_maker</span>
        </header>
        <div class="source-box" id="journal-source-hints"></div>
        <div id="journal-presets"></div>
        <div id="journal-form"><div class="loading">Загрузка настроек журнала…</div></div>
      </section>
    </div>
    <details class="card collapsible-card">
      <summary class="collapsible-summary">
        <span class="card-title-inline">Подробности журнала</span>
        <span class="badge" id="journal-records-badge">0</span>
      </summary>
      <div id="journal-details" class="collapsible-body"></div>
    </details>`;

  const $ = (selector) => root.querySelector(selector);
  const cleanupFormHost = $("#cleanup-form");
  const journalFormHost = $("#journal-form");
  const cleanupPresetsHost = $("#cleanup-presets");
  const journalPresetsHost = $("#journal-presets");
  const cleanupHintsHost = $("#cleanup-source-hints");
  const journalHintsHost = $("#journal-source-hints");
  const statsEl = $("#journal-overview-stats");
  const warningsEl = $("#journal-warnings");
  const detailsEl = $("#journal-details");
  const recordsBadge = $("#journal-records-badge");
  const buttons = {
    cleanup: $("#journal-run-cleanup"),
    journal: $("#journal-run-journal"),
    both: $("#journal-run-both"),
  };

  let cleanupCtrl = null;
  let journalCtrl = null;
  let overview = null;
  let sources = null;
  let jobConsole = null;
  let busy = false;
  let activeJob = false;

  function updateActionButtons() {
    const blocked = busy || activeJob;
    Object.values(buttons).forEach((btn) => { btn.disabled = blocked; });
    buttons.both.textContent = activeJob ? "⏳ Выполняется…" : "▶ Очистить и сформировать журнал";
    buttons.both.title = activeJob
      ? "Дождитесь завершения текущего задания или остановите его в блоке «Выполнение»"
      : "";
  }

  function cleanupValues() { return cleanupCtrl ? cleanupCtrl.values : {}; }
  function journalValues() { return journalCtrl ? journalCtrl.values : {}; }

  function overviewQuery() {
    const vals = journalValues();
    const params = new URLSearchParams();
    for (const key of ["data_dir", "journal_file", "state_file", "blocks_file"]) {
      const value = vals[key];
      if (!value) continue;
      if (key === "journal_file") params.set("journal", value);
      else if (key === "state_file") params.set("state", value);
      else if (key === "blocks_file") params.set("blocks", value);
      else params.set("data_dir", value);
    }
    return params.toString();
  }

  async function refreshOverview() {
    try {
      const query = overviewQuery();
      overview = await api("GET", `/api/journal/overview${query ? `?${query}` : ""}`);
      renderOverview();
    } catch (err) {
      toast(err.message, "error", 6000);
    }
  }

  async function refreshSources() {
    try {
      sources = await api("GET", "/api/journal/sources");
      renderSourceHints();
    } catch (err) {
      console.warn("sources load failed", err);
    }
  }

  function renderSourceHints() {
    if (!sources) return;
    if (cleanupCtrl) {
      const pdfButtons = (sources.pdf_dirs || []).map((dir) => `
        <button type="button" class="chip-btn source-add" data-target="cleanup-inputs" data-path="${esc(dir.path)}"
          title="${esc(dir.path)}">+ PDF · ${esc(dir.display_path)} <span class="chip-count">${formatNumber(dir.count)}</span></button>`).join("");
      cleanupHintsHost.innerHTML = `
        <div class="source-hints-title">Добавить PDF из папки:</div>
        <div class="chip-row">${pdfButtons || `<span class="muted small">папки с PDF не найдены</span>`}</div>`;
    }
    if (journalCtrl) {
      const mdButtons = (sources.md_dirs || [])
        .filter((dir) => dir.exists)
        .map((dir) => `
          <button type="button" class="chip-btn source-add" data-target="journal-inputs" data-path="${esc(dir.path)}"
            title="${esc(dir.path)}">+ ${esc(dir.display_path)} <span class="chip-count">${formatNumber(dir.count)}</span></button>`).join("");
      const fileButtons = (sources.md_files || []).map((file) => `
        <button type="button" class="chip-btn source-add" data-target="journal-inputs" data-path="${esc(file.path)}"
          title="${esc(file.path)}">+ ${esc(file.display_path)}</button>`).join("");
      const outputPath = cleanupValues().output;
      const outputButton = outputPath ? `
        <button type="button" class="chip-btn source-add accent-chip" data-target="journal-inputs" data-path="${esc(outputPath)}"
          title="${esc(outputPath)}">+ Выход очистки: ${esc(outputPath.split(/[\\/]/).pop())}</button>` : "";
      const dataButtons = (sources.data_dirs || []).map((dir) => `
        <button type="button" class="chip-btn source-datadir" data-path="${esc(dir.path)}" title="${esc(dir.path)}">
          data-dir: ${esc(dir.display_path)}</button>`).join("");
      journalHintsHost.innerHTML = `
        <div class="source-hints-title">Добавить текст:</div>
        <div class="chip-row">${mdButtons}${fileButtons}${outputButton || `<span class="muted small">очистка ещё не настроена</span>`}</div>
        <div class="source-hints-title">Рабочая папка:</div>
        <div class="chip-row">${dataButtons || `<span class="muted small">нет папок данных</span>`}</div>`;
    }
  }

  function renderStats() {
    if (!overview) return;
    const j = overview.journal || {};
    const st = overview.state;
    const bl = overview.blocks;
    const labels = j.labels || {};
    const labelText = LABEL_ORDER.map((label) => `${label} ${formatNumber(labels[label] || 0)}`).join(" · ");
    const stateValue = st ? (st.finished ? "завершён" : "не завершён") : "нет state.json";
    const cards = [
      {
        label: "Записей в журнале",
        value: formatNumber(j.records || 0),
        sub: `${labelText} · дублей ${formatNumber(j.duplicates || 0)}`,
        tone: j.records ? "ok" : "",
      },
      {
        label: "Документы / блоки",
        value: `${formatNumber(j.docs || 0)} / ${formatNumber(j.blocks_used || 0)}`,
        sub: bl ? `blocks.json: ${formatNumber(bl.blocks || 0)} блоков, ${formatNumber(bl.documents || 0)} док.` : "blocks.json отсутствует",
      },
      {
        label: "Состояние запуска",
        value: stateValue,
        sub: st ? `обработано ${formatNumber(st.processed || 0)} блоков · ошибок ${formatNumber(st.failed_blocks || 0)}` : "state.json не найден",
        tone: st ? (st.finished ? (st.failed_blocks ? "warn" : "ok") : "warn") : "",
      },
      {
        label: "Файл журнала",
        value: formatBytes(j.size || 0),
        sub: j.mtime ? `изменён ${formatDateTime(j.mtime)}` : "файл ещё не создан",
      },
    ];
    statsEl.innerHTML = cards.map((card) => `
      <div class="stat-card${card.tone ? ` tone-${card.tone}` : ""}">
        <div class="stat-label">${esc(card.label)}</div>
        <div class="stat-value">${esc(card.value)}</div>
        <div class="stat-sub">${esc(card.sub)}</div>
      </div>`).join("");
  }

  function renderWarnings() {
    const warnings = (overview && overview.warnings) || [];
    if (!warnings.length) {
      warningsEl.innerHTML = "";
      return;
    }
    const vals = journalValues();
    const buttonsHtml = `
      <div class="alert-actions">
        <button type="button" class="btn small ${vals.resume ? "primary" : "ghost"}" data-quick-journal="resume">Включить --resume</button>
        <button type="button" class="btn small ${vals.force ? "danger" : "ghost"}" data-quick-journal="force">Включить --force</button>
        <button type="button" class="btn small ghost" data-quick-journal="clear">Сбросить resume/force</button>
      </div>`;
    warningsEl.innerHTML = `
      <div class="alert alert-warn">
        <div class="alert-content">
          <strong>Внимание по журналу</strong>
          <ul>${warnings.map((text) => `<li>${esc(text)}</li>`).join("")}</ul>
          ${buttonsHtml}
        </div>
      </div>`;
  }

  function renderDetails() {
    if (!overview) return;
    const j = overview.journal || {};
    const st = overview.state;
    const bl = overview.blocks;
    const paths = overview.paths || {};
    recordsBadge.textContent = formatNumber(j.records || 0);

    if (!j.exists && !st && !bl) {
      detailsEl.innerHTML = emptyState(
        "Данных журнала пока нет",
        `Журнал будет создан по пути ${paths.journal_display || paths.journal || "—"}. Запустите шаг 2 или «Очистить → Сформировать журнал».`
      );
      return;
    }

    const labels = j.labels || {};
    const total = j.records || 0;
    const maxLabel = Math.max(1, ...Object.values(labels));
    const labelRows = LABEL_ORDER.concat(Object.keys(labels).filter((key) => !LABEL_ORDER.includes(key))).map((label) => {
      const count = labels[label] || 0;
      return `
        <div class="hbar-row">
          <span class="hbar-label">${labelBadge(label)}</span>
          <span class="hbar-track"><span class="hbar-seg" style="width:${(count / maxLabel) * 100}%;background:${labelColor(label)}"></span></span>
          <span class="hbar-value">${formatNumber(count)}</span>
          <span class="hbar-share">${formatPercent(total ? (count / total) * 100 : 0)}</span>
        </div>`;
    }).join("");

    const byDoc = j.by_doc || [];
    const maxDoc = Math.max(1, ...byDoc.map((item) => item.records));
    const docRows = byDoc.slice(0, 12).map((item) => `
      <div class="mini-bar-row" title="${esc(item.doc)}">
        <span class="mini-bar-label doc-label">${esc(item.doc)}</span>
        <span class="mini-bar-track"><span class="mini-bar-fill" style="width:${(item.records / maxDoc) * 100}%"></span></span>
        <span class="mini-bar-value">${formatNumber(item.records)}</span>
      </div>`).join("");

    const stateHtml = st ? `
      <div class="kv-grid compact">
        <div class="kv-item"><span class="kv-label">run_id</span><span class="kv-value">${esc(st.run_id || "—")}</span></div>
        <div class="kv-item"><span class="kv-label">processed</span><span class="kv-value">${formatNumber(st.processed || 0)}</span></div>
        <div class="kv-item"><span class="kv-label">records</span><span class="kv-value">${formatNumber(st.records || 0)}</span></div>
        <div class="kv-item"><span class="kv-label">failed_blocks</span><span class="kv-value">${formatNumber(st.failed_blocks || 0)}</span></div>
        <div class="kv-item"><span class="kv-label">next_index</span><span class="kv-value">${esc(st.next_index ?? "—")}</span></div>
        <div class="kv-item"><span class="kv-label">last_block</span><span class="kv-value">${esc(st.last_block_id || "—")}</span></div>
        <div class="kv-item"><span class="kv-label">finished</span><span class="kv-value">${st.finished ? "true" : "false"}</span></div>
        <div class="kv-item"><span class="kv-label">prompt_version</span><span class="kv-value">${esc(st.prompt_version || "—")}</span></div>
      </div>
      <div class="muted small">Модель: ${esc(st.model || "—")}</div>
      <div class="muted small">Обновлён: ${formatDateTime(st.updated_at)} · начат: ${formatDateTime(st.started_at)}</div>`
      : `<div class="muted">state.json ещё не создан.</div>`;

    const blocksHtml = bl ? `
      <div class="kv-grid compact">
        <div class="kv-item"><span class="kv-label">Документов</span><span class="kv-value">${formatNumber(bl.documents || 0)}</span></div>
        <div class="kv-item"><span class="kv-label">Блоков</span><span class="kv-value">${formatNumber(bl.blocks || 0)}</span></div>
        <div class="kv-item"><span class="kv-label">Создан</span><span class="kv-value small">${formatDateTime(bl.created_at)}</span></div>
      </div>
      <div class="muted small">Документы: ${esc((bl.document_names || []).join(", ") || "—")}</div>`
      : `<div class="muted">blocks.json ещё не создан.</div>`;

    const recent = j.recent || [];
    const recentHtml = recent.length ? `
      <div class="table-wrap"><table class="data-table compact-table">
        <thead><tr><th>ID</th><th>Метка</th><th>Сводка</th><th>Документ</th></tr></thead>
        <tbody>
          ${recent.slice().reverse().map((item) => `
            <tr>
              <td class="mono">${esc(item.id)}</td>
              <td>${labelBadge(item.label)}</td>
              <td title="${esc(item.summary)}">${esc(item.summary)}</td>
              <td class="doc-cell" title="${esc(item.doc)}">${esc(item.doc || "—")}</td>
            </tr>`).join("")}
        </tbody>
      </table></div>` : `<div class="muted">Записей пока нет.</div>`;

    detailsEl.innerHTML = `
      <div class="detail-grid">
        <div class="detail-col">
          <div class="subsection-title">Метки записей</div>
          <div class="hbar-list">${labelRows}</div>
          <div class="subsection-title">Записи по документам</div>
          ${byDoc.length ? `<div class="mini-bars">${docRows}</div>${byDoc.length > 12 ? `<div class="muted small">…и ещё ${byDoc.length - 12} документ(ов)</div>` : ""}` : `<div class="muted">Нет данных о документах.</div>`}
          <div class="muted small path-line" title="${esc(paths.journal)}">Журнал: ${esc(paths.journal_display || paths.journal || "—")}</div>
        </div>
        <div class="detail-col">
          <div class="subsection-title">Состояние (state.json)</div>
          ${stateHtml}
          <div class="subsection-title">Блоки (blocks.json)</div>
          ${blocksHtml}
        </div>
      </div>
      <div class="subsection-title">Последние записи журнала</div>
      ${recentHtml}`;
  }

  function renderOverview() {
    if (!overview) return;
    renderStats();
    renderWarnings();
    renderDetails();
  }

  // --- quick actions / mutations ----------------------------------------
  function addInputPath(controller, path, label) {
    if (!controller || !path) return;
    const current = Array.isArray(controller.values.inputs) ? controller.values.inputs : [];
    if (current.includes(path)) {
      toast("Этот путь уже добавлен", "info", 2000);
      return;
    }
    controller.setValue("inputs", [...current, path]);
    toast(`${label || "Путь"} добавлен во вход`, "success", 2200);
  }

  root.addEventListener("click", (event) => {
    const addBtn = event.target.closest(".source-add");
    if (addBtn) {
      const target = addBtn.dataset.target;
      const path = addBtn.dataset.path;
      if (target === "cleanup-inputs") addInputPath(cleanupCtrl, path, "PDF-путь");
      else if (target === "journal-inputs") addInputPath(journalCtrl, path, "Текстовый путь");
      return;
    }
    const dataBtn = event.target.closest(".source-datadir");
    if (dataBtn && journalCtrl) {
      journalCtrl.setValue("data_dir", dataBtn.dataset.path);
      refreshOverview();
      toast("Рабочая папка изменена", "info", 2000);
      return;
    }
    const quick = event.target.closest("[data-quick-journal]");
    if (quick && journalCtrl) {
      const action = quick.dataset.quickJournal;
      if (action === "resume") {
        journalCtrl.setValue("resume", true);
        journalCtrl.setValue("force", false);
        toast("Включён --resume (force выключен)", "info", 2200);
      } else if (action === "force") {
        journalCtrl.setValue("force", true);
        journalCtrl.setValue("resume", false);
        toast("Включён --force (resume выключен)", "info", 2200);
      } else {
        journalCtrl.setValue("resume", false);
        journalCtrl.setValue("force", false);
        toast("resume и force выключены", "info", 2200);
      }
      renderWarnings();
    }
  });

  async function runPipeline(mode) {
    if (busy || activeJob || !cleanupCtrl || !journalCtrl) return;
    busy = true;
    updateActionButtons();
    try {
      let payload;
      if (mode === "cleanup") {
        payload = { mode, cleanup: cleanupCtrl.snapshot() };
      } else if (mode === "journal") {
        payload = { mode, journal: journalCtrl.snapshot() };
      } else {
        payload = { mode, cleanup: cleanupCtrl.snapshot(), journal: journalCtrl.snapshot() };
      }
      const data = await api("POST", "/api/pipeline/run", payload);
      jobConsole.track(data.job);
      toast(mode === "cleanup" ? "Очистка запущена" : mode === "journal" ? "Формирование журнала запущено" : "Конвейер «Очистка → Журнал» запущен", "success");
      $("#journal-job").closest("section").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      toast(err.message, "error", 7000);
    } finally {
      busy = false;
      updateActionButtons();
    }
  }

  $("#journal-refresh").addEventListener("click", async () => {
    await Promise.all([refreshOverview(), refreshSources()]);
    toast("Состояние обновлено", "info", 1600);
  });

  // --- bootstrap ---------------------------------------------------------
  try {
    const [cleanupSchema, journalSchema, overviewData, sourcesData] = await Promise.all([
      api("GET", "/api/cleanup/schema"),
      api("GET", "/api/journal/schema"),
      api("GET", "/api/journal/overview"),
      api("GET", "/api/journal/sources"),
    ]);
    overview = overviewData;
    sources = sourcesData;

    cleanupCtrl = createFormController(cleanupFormHost, cleanupSchema);
    journalCtrl = createFormController(journalFormHost, journalSchema);
    mountPresetBar(cleanupPresetsHost, "cleanup", cleanupSchema, cleanupCtrl);
    mountPresetBar(journalPresetsHost, "journal", journalSchema, journalCtrl);

    renderSourceHints();
    renderOverview();

    cleanupCtrl.onChange((key) => {
      if (key === "output") renderSourceHints();
      if (key === "format") {
        // if the output still points to the module default .md, keep its extension in sync
        const current = String(cleanupCtrl.values.output || "");
        if (/\bconverted\.md$/i.test(current) || /\bconverted\.txt$/i.test(current)) {
          cleanupCtrl.setValue("output", current.replace(/converted\.(md|txt)$/i, `converted.${cleanupCtrl.values.format}`));
        }
      }
    });

    cleanupFormHost.addEventListener("change", (event) => {
      const key = event.target?.dataset?.key;
      if (key === "output" || key === "cache_dir") renderSourceHints();
    });
    journalFormHost.addEventListener("change", (event) => {
      const key = event.target?.dataset?.key;
      if (["data_dir", "journal_file", "state_file", "blocks_file"].includes(key)) refreshOverview();
    });

    jobConsole = new JobConsole({
      container: $("#journal-job"),
      tab: "journal",
      onActiveChange: (active) => {
        activeJob = active;
        updateActionButtons();
      },
      onFinished: async (job) => {
        await Promise.all([refreshOverview(), refreshSources()]);
        if (job.status === "succeeded") toast("Задание выполнено успешно", "success");
        else if (job.status === "cancelled") toast("Задание остановлено", "info");
        else toast("Задание завершилось с ошибкой — смотрите лог", "error", 6000);
      },
    });

    buttons.cleanup.addEventListener("click", () => runPipeline("cleanup"));
    buttons.journal.addEventListener("click", () => runPipeline("journal"));
    buttons.both.addEventListener("click", () => runPipeline("both"));
    updateActionButtons();
  } catch (err) {
    cleanupFormHost.innerHTML = `<div class="alert alert-error">Не удалось загрузить настройки: ${esc(err.message)}</div>`;
    toast(`Ошибка загрузки очистки/журнала: ${err.message}`, "error", 7000);
  }
}
