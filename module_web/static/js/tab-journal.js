// Tab 2: unified workspace pipeline — clean PDFs from workspace/pdfs into
// workspace/cleaned/cleaned.md and create a NEW journal in workspace/journals/.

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
        <p class="muted">PDF из workspace/pdfs → очищенный текст → новый журнал; выбранные файлы и пути не нужны</p>
      </div>
      <div class="tab-head-actions">
        <button type="button" class="btn ghost" id="journal-refresh">↻ Обновить состояние</button>
      </div>
    </div>
    <div class="card action-card">
      <div class="pipeline-steps">
        <div class="pipeline-step">
          <span class="step-num">1</span>
          <div><strong>Очистка PDF</strong><span>workspace/pdfs → workspace/cleaned/cleaned.md</span></div>
        </div>
        <div class="pipeline-arrow">→</div>
        <div class="pipeline-step">
          <span class="step-num">2</span>
          <div><strong>Новый журнал</strong><span>cleaned.md → workspace/journals/&lt;новый id&gt;/</span></div>
        </div>
      </div>
      <div class="action-buttons">
        <button type="button" class="btn primary" id="journal-run-both">▶ Очистить и сформировать новый журнал</button>
        <button type="button" class="btn" id="journal-run-cleanup">Только очистить PDF</button>
        <button type="button" class="btn" id="journal-run-journal">Только сформировать журнал</button>
      </div>
      <p class="muted small action-hint">
        В основном режиме шаги выполняются подряд. Каждый запуск журнала создаёт отдельную папку
        <code>workspace/journals/&lt;id&gt;</code> — предыдущие журналы не перезаписываются.
        Выбрать журнал для сборки БД можно во вкладке «База знаний».
      </p>
    </div>
    <div class="stats-strip" id="journal-overview-stats"></div>
    <section class="card">
      <header class="card-head"><h2>Выполнение</h2></header>
      <div id="journal-job"></div>
    </section>
    <section class="card">
      <header class="card-head">
        <div>
          <h2>Журналы в workspace</h2>
          <p class="card-sub">Каждый новый запуск добавляет журнал; старые остаются на месте</p>
        </div>
        <span class="badge" id="journal-count-badge">0</span>
      </header>
      <div id="journal-list"></div>
    </section>
    <div class="layout-2col even">
      <section class="card">
        <header class="card-head">
          <div>
            <h2>1 · Очистка PDF → Markdown</h2>
            <p class="card-sub">workspace/pdfs → workspace/cleaned/cleaned.md · docling</p>
          </div>
          <span class="badge badge-muted">module_pdf2md</span>
        </header>
        <div id="cleanup-presets"></div>
        <div id="cleanup-form"><div class="loading">Загрузка настроек очистки…</div></div>
      </section>
      <section class="card">
        <header class="card-head">
          <div>
            <h2>2 · Новый журнал</h2>
            <p class="card-sub">cleaned.md → workspace/journals/&lt;новый id&gt;/ · module_database_maker</p>
          </div>
          <span class="badge badge-muted">module_database_maker</span>
        </header>
        <div id="journal-presets"></div>
        <div id="journal-form"><div class="loading">Загрузка настроек журнала…</div></div>
      </section>
    </div>
    <details class="card collapsible-card" id="journal-details-card">
      <summary class="collapsible-summary">
        <span class="card-title-inline">Подробности журнала <span id="journal-details-name" class="muted small"></span></span>
        <span class="badge" id="journal-records-badge">0</span>
      </summary>
      <div id="journal-details" class="collapsible-body"></div>
    </details>`;

  const $ = (selector) => root.querySelector(selector);
  const cleanupFormHost = $("#cleanup-form");
  const journalFormHost = $("#journal-form");
  const cleanupPresetsHost = $("#cleanup-presets");
  const journalPresetsHost = $("#journal-presets");
  const statsEl = $("#journal-overview-stats");
  const listEl = $("#journal-list");
  const listBadge = $("#journal-count-badge");
  const detailsEl = $("#journal-details");
  const detailsCard = $("#journal-details-card");
  const detailsName = $("#journal-details-name");
  const recordsBadge = $("#journal-records-badge");
  const buttons = {
    cleanup: $("#journal-run-cleanup"),
    journal: $("#journal-run-journal"),
    both: $("#journal-run-both"),
  };

  let cleanupCtrl = null;
  let journalCtrl = null;
  let workspaceData = null;
  let journalOverview = null;
  let currentJournalId = null;
  let jobConsole = null;
  let busy = false;
  let activeJob = false;

  function updateActionButtons() {
    const blocked = busy || activeJob;
    Object.values(buttons).forEach((btn) => { btn.disabled = blocked; });
    buttons.both.textContent = activeJob
      ? "⏳ Выполняется…"
      : "▶ Очистить и сформировать новый журнал";
    buttons.both.title = activeJob
      ? "Дождитесь завершения текущего задания или остановите его в блоке «Выполнение»"
      : "";
  }

  function latestJournalId() {
    const journals = workspaceData?.journals || [];
    return journals.length ? journals[0].id : null;
  }

  async function loadJournalOverview(journalId) {
    if (!journalId) {
      journalOverview = null;
      currentJournalId = null;
      renderDetails();
      return;
    }
    try {
      journalOverview = await api(
        "GET",
        `/api/journal/overview?journal=${encodeURIComponent(journalId)}`
      );
      currentJournalId = journalId;
    } catch (err) {
      journalOverview = null;
      if (!String(err.message).includes("не найден")) toast(err.message, "error");
    }
    renderDetails();
  }

  async function refreshWorkspace(preferredJournalId = null) {
    try {
      workspaceData = await api("GET", "/api/workspace");
    } catch (err) {
      toast(err.message, "error", 6000);
      return;
    }
    renderWorkspace();
    const journals = workspaceData.journals || [];
    let target = preferredJournalId;
    if (target && !journals.some((item) => item.id === target)) target = null;
    if (!target && currentJournalId && journals.some((item) => item.id === currentJournalId)) {
      target = currentJournalId;
    }
    if (!target) target = latestJournalId();
    await loadJournalOverview(target);
  }

  function renderStats() {
    if (!workspaceData) return;
    const pdfs = workspaceData.pdfs || {};
    const cleaned = workspaceData.cleaned || {};
    const journals = workspaceData.journals || [];
    const latest = journals[0] || null;
    const cards = [
      {
        label: "PDF в workspace",
        value: formatNumber(pdfs.count || 0),
        sub: `${formatBytes(pdfs.total_size || 0)} · ${pdfs.display_path || "workspace/pdfs"}`,
        tone: pdfs.count ? "ok" : "",
      },
      {
        label: "Очищенный текст",
        value: cleaned.exists ? formatBytes(cleaned.size || 0) : "нет",
        sub: cleaned.exists
          ? `${formatNumber(cleaned.chars || 0)} символов · ${formatDateTime(cleaned.mtime)}`
          : `${cleaned.display_path || "workspace/cleaned/cleaned.md"} ещё не создан`,
        tone: cleaned.exists ? "ok" : "",
      },
      {
        label: "Журналов",
        value: formatNumber(journals.length),
        sub: journals.length ? "каждый запуск — новый журнал" : "журналов ещё нет",
      },
      {
        label: "Последний журнал",
        value: latest ? `${formatNumber(latest.records || 0)} записей` : "—",
        sub: latest
          ? `${latest.id}${latest.state ? (latest.state.finished ? " · завершён" : " · не завершён") : ""}`
          : "нажмите «Очистить и сформировать новый журнал»",
        tone: latest ? (latest.state?.finished ? "ok" : "warn") : "",
      },
    ];
    statsEl.innerHTML = cards.map((card) => `
      <div class="stat-card${card.tone ? ` tone-${card.tone}` : ""}">
        <div class="stat-label">${esc(card.label)}</div>
        <div class="stat-value">${esc(card.value)}</div>
        <div class="stat-sub">${esc(card.sub)}</div>
      </div>`).join("");
  }

  function renderJournalList() {
    const journals = workspaceData?.journals || [];
    listBadge.textContent = `${journals.length}`;
    if (!journals.length) {
      listEl.innerHTML = `<div class="muted small">Журналов пока нет — нажмите «Очистить и сформировать новый журнал».</div>`;
      return;
    }
    listEl.innerHTML = `
      <div class="table-wrap">
        <table class="data-table compact-table">
          <thead>
            <tr>
              <th>Журнал</th><th>Создан</th><th>Записей</th><th>Метки</th><th>Документов</th><th>Состояние</th><th>Размер</th>
            </tr>
          </thead>
          <tbody>
            ${journals.map((item) => {
              const labels = item.labels || {};
              const state = item.state;
              const stateText = state ? (state.finished ? "завершён" : "не завершён") : "нет state";
              const stateClass = state ? (state.finished ? "badge-ok" : "badge-warn") : "badge-muted";
              return `
                <tr class="journal-row clickable-row${item.id === currentJournalId ? " selected-row" : ""}" data-journal-id="${esc(item.id)}" title="${esc(item.display_journal || item.journal_path || "")}">
                  <td class="mono">${esc(item.id)}</td>
                  <td class="tiny">${formatDateTime(item.created_at)}</td>
                  <td class="num">${formatNumber(item.records || 0)}</td>
                  <td class="tiny"><span class="num-fact">${formatNumber(labels["факт"] || 0)}</span> / <span class="num-law">${formatNumber(labels["закон"] || 0)}</span> / <span class="num-skill">${formatNumber(labels["умение"] || 0)}</span></td>
                  <td class="num">${formatNumber(item.docs || 0)}</td>
                  <td><span class="badge ${stateClass}">${esc(stateText)}</span></td>
                  <td class="num">${formatBytes(item.size || 0)}</td>
                </tr>`;
            }).join("")}
          </tbody>
        </table>
      </div>`;
  }

  function renderWorkspace() {
    if (!workspaceData) return;
    renderStats();
    renderJournalList();
  }

  function renderDetails() {
    const overview = journalOverview;
    const latest = Boolean(overview && overview.journal && (overview.journal.exists || overview.state || overview.blocks));
    if (!latest) {
      recordsBadge.textContent = "0";
      detailsName.textContent = "";
      detailsEl.innerHTML = emptyState(
        "Журналов пока нет",
        "После первого запуска здесь появится распределение меток, документы, состояние и последние записи."
      );
      return;
    }
    const j = overview.journal || {};
    const st = overview.state;
    const bl = overview.blocks;
    const paths = overview.paths || {};
    recordsBadge.textContent = formatNumber(j.records || 0);
    detailsName.textContent = overview.journal_id ? `· ${overview.journal_id}` : "";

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
      const journalId = data.job?.meta?.journal_id;
      toast(
        journalId
          ? `Запущено: новый журнал ${journalId}`
          : mode === "cleanup"
            ? "Очистка запущена"
            : "Задание запущено",
        "success"
      );
      $("#journal-job").closest("section").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      toast(err.message, "error", 7000);
    } finally {
      busy = false;
      updateActionButtons();
    }
  }

  $("#journal-refresh").addEventListener("click", async () => {
    await refreshWorkspace(currentJournalId);
    toast("Состояние обновлено", "info", 1600);
  });

  listEl.addEventListener("click", async (event) => {
    const row = event.target.closest(".journal-row");
    if (!row) return;
    const journalId = row.dataset.journalId;
    await loadJournalOverview(journalId);
    renderJournalList();
    detailsCard.open = true;
    detailsCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });

  // --- bootstrap ---------------------------------------------------------
  try {
    const [cleanupSchema, journalSchema] = await Promise.all([
      api("GET", "/api/cleanup/schema"),
      api("GET", "/api/journal/schema"),
    ]);

    cleanupCtrl = createFormController(cleanupFormHost, cleanupSchema);
    journalCtrl = createFormController(journalFormHost, journalSchema);
    mountPresetBar(cleanupPresetsHost, "cleanup", cleanupSchema, cleanupCtrl);
    mountPresetBar(journalPresetsHost, "journal", journalSchema, journalCtrl);

    await refreshWorkspace();

    jobConsole = new JobConsole({
      container: $("#journal-job"),
      tab: "journal",
      onActiveChange: (active) => {
        activeJob = active;
        updateActionButtons();
      },
      onFinished: async (job) => {
        const journalId = job.meta?.journal_id || null;
        await refreshWorkspace(journalId);
        if (job.status === "succeeded") {
          toast(
            journalId ? `Создан новый журнал ${journalId}` : "Очистка завершена",
            "success",
            5000
          );
        } else if (job.status === "cancelled") {
          toast("Задание остановлено", "info");
        } else {
          toast("Задание завершилось с ошибкой — смотрите лог", "error", 6000);
        }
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
