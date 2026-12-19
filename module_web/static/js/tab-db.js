// Tab 3: knowledge DB operations, analytics with charts and interactive tree.

import {
  api,
  COLORS,
  emptyState,
  esc,
  formatBytes,
  formatDateTime,
  formatNumber,
  formatPercent,
  labelBadge,
  labelColor,
  LABEL_ORDER,
  openModal,
  shortText,
  shortUid,
  toast,
} from "./api.js";
import {
  bindChartNodeClicks,
  renderColumns,
  renderDonut,
  renderLegend,
  renderStackedBars,
  renderTreemap,
} from "./charts.js";
import { createFormController, mountPresetBar } from "./forms.js";
import { JobConsole } from "./jobs.js";

function parseLines(text) {
  const result = [];
  const seen = new Set();
  for (const raw of String(text || "").split(/\r?\n/)) {
    const line = raw.trim();
    if (line && !seen.has(line)) {
      seen.add(line);
      result.push(line);
    }
  }
  return result;
}

function joinPath(dir, name) {
  if (!dir) return name;
  return /[\\/]$/.test(dir) ? `${dir}${name}` : `${dir}${dir.includes("\\") ? "\\" : "/"}${name}`;
}

function labelSeries(payload) {
  const labels = (payload.labels || []).map((item) => item.label);
  const ordered = [...LABEL_ORDER.filter((label) => labels.includes(label)), ...labels.filter((label) => !LABEL_ORDER.includes(label))];
  return ordered.map((label) => ({ key: label, label, color: labelColor(label) }));
}

export async function initDbTab(root) {
  root.innerHTML = `
    <div class="tab-head">
      <div>
        <h1>База знаний</h1>
        <p class="muted">Операции kb.py (build / add / merge / check) и подробная аналитика дерева тем</p>
      </div>
      <div class="tab-head-actions">
        <button type="button" class="btn ghost" id="db-refresh">↻ Обновить</button>
      </div>
    </div>
    <div class="card db-toolbar">
      <div class="db-toolbar-row">
        <div class="db-field grow">
          <label class="field-label" for="db-select">База знаний</label>
          <select id="db-select" class="input"></select>
        </div>
        <div class="db-toolbar-actions">
          <button type="button" class="btn ghost" id="db-check">Проверить</button>
          <span id="db-health" class="badge badge-muted">—</span>
        </div>
      </div>
      <div class="db-meta muted small" id="db-meta"></div>
    </div>
    <div class="subnav" id="db-subnav">
      <button type="button" class="subnav-btn active" data-sub="analytics">Аналитика</button>
      <button type="button" class="subnav-btn" data-sub="operations">Операции с БД</button>
      <button type="button" class="subnav-btn" data-sub="search">Поиск и просмотр</button>
    </div>
    <section id="db-panel-analytics" class="db-panel">
      <div class="loading">Загрузка аналитики…</div>
    </section>
    <section id="db-panel-operations" class="db-panel hidden"></section>
    <section id="db-panel-search" class="db-panel hidden"></section>`;

  const $ = (selector) => root.querySelector(selector);
  const analyticsPanel = $("#db-panel-analytics");
  const operationsPanel = $("#db-panel-operations");
  const searchPanel = $("#db-panel-search");
  const dbSelect = $("#db-select");
  const dbMeta = $("#db-meta");
  const healthBadge = $("#db-health");

  let kbSchema = null;
  let kbCtrl = null;
  let dbData = { databases: [], journals: [], default_db: "", data_dir: "" };
  let currentDbPath = "";
  let analyticsData = null;
  let activeSub = "analytics";
  let jobConsole = null;
  let treeState = { expanded: new Set(), selected: null, built: false };
  let busyOps = false;
  let activeDbJob = false;

  function updateOperationButtons() {
    const blocked = busyOps || activeDbJob;
    for (const selector of ["#op-build-run", "#op-add-run", "#op-merge-run"]) {
      const button = root.querySelector(selector);
      if (!button) continue;
      button.disabled = blocked;
      button.title = activeDbJob
        ? "Дождитесь завершения текущего задания или остановите его в блоке «Выполнение»"
        : "";
    }
  }

  // ------------------------------------------------------------------ helpers
  async function refreshDatabases() {
    const data = await api("GET", "/api/kb/databases");
    dbData = data;
    populateDbSelect();
    populateOperationSelects();
  }

  function populateDbSelect() {
    const databases = dbData.databases || [];
    if (!databases.length) {
      dbSelect.innerHTML = `<option value="">Базы пока не созданы</option>`;
      dbSelect.disabled = true;
      return;
    }
    dbSelect.disabled = false;
    dbSelect.innerHTML = databases.map((item) => {
      const summary = item.summary;
      const detail = summary
        ? `${formatNumber(summary.records)} зап. · ${formatNumber(summary.nodes)} узл.`
        : (item.error || "не читается");
      return `<option value="${esc(item.path)}">${esc(item.name)} — ${esc(detail)}</option>`;
    }).join("");
    if (currentDbPath && databases.some((item) => item.path === currentDbPath)) {
      dbSelect.value = currentDbPath;
    } else {
      dbSelect.value = databases[0].path;
    }
  }

  function updateHealthBadge(ok, issues = null) {
    if (ok) {
      healthBadge.className = "badge badge-ok";
      healthBadge.textContent = "инварианты OK";
    } else {
      healthBadge.className = "badge badge-error";
      const count = issues ? issues.length : 0;
      healthBadge.textContent = count ? `проблем: ${count}` : "есть проблемы";
    }
  }

  function setMetaLine(data) {
    if (!data) {
      dbMeta.textContent = currentDbPath ? `Текущая БД: ${currentDbPath}` : "БД не выбрана";
      return;
    }
    const info = data.db || {};
    const meta = info.meta || {};
    const parts = [
      info.display_path || info.path || "",
      formatBytes(info.size || 0),
      info.mtime ? `изменена ${formatDateTime(info.mtime)}` : "",
      `schema ${info.schema_version || "—"}`,
    ];
    if (meta.leaf_cap) parts.push(`leaf_cap ${meta.leaf_cap}`);
    if (meta.max_depth) parts.push(`max_depth ${meta.max_depth}`);
    if (meta.kb_prompt_version) parts.push(`prompt v${meta.kb_prompt_version}`);
    dbMeta.textContent = parts.filter(Boolean).join(" · ");
    dbMeta.title = info.path || "";
  }

  // --------------------------------------------------------------- analytics
  async function loadAnalytics(path) {
    const target = String(path || "").trim();
    if (!target) {
      analyticsData = null;
      analyticsPanel.innerHTML = `<div class="card">${emptyState("База знаний не выбрана", "Соберите БД во вкладке «Операции с БД».")}</div>`;
      return;
    }
    currentDbPath = target;
    if ([...dbSelect.options].some((option) => option.value === target)) dbSelect.value = target;
    try {
      localStorage.setItem("ipdb.currentDb", target);
    } catch { /* ignore */ }
    analyticsPanel.innerHTML = `<div class="loading">Загрузка аналитики ${esc(target)}…</div>`;
    try {
      const data = await api("GET", `/api/kb/analytics?db=${encodeURIComponent(target)}`);
      analyticsData = data;
      setMetaLine(data);
      updateHealthBadge(Boolean(data.check && data.check.ok), data.check?.issues || []);
      document.title = `${data.db.display_path || data.db.path} · IP Dashboard`;
      renderAnalytics();
    } catch (err) {
      analyticsData = null;
      analyticsPanel.innerHTML = `
        <div class="card">${emptyState("Не удалось загрузить БД", err.message)}
        <div class="empty-actions"><button type="button" class="btn" data-open-ops="1">Перейти к операциям с БД</button></div></div>`;
      setMetaLine(null);
      healthBadge.className = "badge badge-error";
      healthBadge.textContent = "ошибка";
      toast(err.message, "error", 6000);
    }
  }

  function kpiCard(label, value, sub, tone = "") {
    return `
      <div class="stat-card${tone ? ` tone-${tone}` : ""}">
        <div class="stat-label">${esc(label)}</div>
        <div class="stat-value">${esc(value)}</div>
        <div class="stat-sub">${sub}</div>
      </div>`;
  }

  function renderAnalytics() {
    const data = analyticsData;
    if (!data) return;
    const o = data.overview;
    const labelItems = data.labels.map((item) => ({
      label: item.label,
      count: item.count,
      share: item.share,
      color: labelColor(item.label),
    }));
    const series = labelSeries(data);
    const c = o.concentration || {};
    const healthTone = data.check && data.check.ok ? "ok" : "error";

    const kpis = [
      kpiCard(
        "Записей",
        formatNumber(o.records),
        `вхождений ${formatNumber(o.occurrences)} · дублей ${formatNumber(o.duplicate_records)}`
      ),
      kpiCard(
        "Узлов дерева",
        formatNumber(o.nodes),
        `листьев ${formatNumber(o.leaves)} · внутренних ${formatNumber(o.internal_nodes)}`
      ),
      kpiCard(
        "Тем верхнего уровня",
        formatNumber(o.top_topics),
        `мульти-документных: ${formatNumber(o.multi_doc_topics)}`
      ),
      kpiCard(
        "Глубина дерева",
        formatNumber(o.max_depth),
        `средний лист ${o.avg_leaf_size} · медиана ${o.median_leaf_size}`
      ),
      kpiCard(
        "Документов",
        formatNumber(o.docs),
        `журналов ${formatNumber(o.journals)} · текста ${formatBytes(o.total_text_chars)}`
      ),
      kpiCard(
        "Проверка БД",
        data.check && data.check.ok ? "OK" : "Есть проблемы",
        data.check && data.check.ok
          ? `не размещено: ${formatNumber(o.unplaced)} · dirty: ${formatNumber(o.dirty_nodes)} · пустых узлов: ${formatNumber(o.empty_nodes)}`
          : `${(data.check?.issues || []).length} замечан. — подробности ниже`,
        healthTone
      ),
    ].join("");

    const topicsRows = data.top_topics.map((topic, index) => `
      <tr class="topic-row" data-node-id="${topic.node_id}" title="${esc(topic.summary || "")}">
        <td class="num">${index + 1}</td>
        <td class="topic-title-cell">
          <span class="topic-title">${esc(topic.title)}</span>
          ${topic.multi_doc ? `<span class="badge badge-info tiny-badge" title="${esc((topic.docs || []).join(', '))}">${topic.docs_count} док.</span>` : ""}
        </td>
        <td class="num">${formatNumber(topic.subtree_total)}</td>
        <td class="num">${formatPercent(topic.share)}</td>
        <td class="num num-fact">${formatNumber(topic.labels["факт"] || 0)}</td>
        <td class="num num-law">${formatNumber(topic.labels["закон"] || 0)}</td>
        <td class="num num-skill">${formatNumber(topic.labels["умение"] || 0)}</td>
        <td class="num">${formatNumber(topic.children_count)}</td>
        <td class="num">${formatNumber(topic.leaves)}</td>
        <td class="num">${formatNumber(topic.docs_count)}</td>
      </tr>`).join("");

    const journalRows = data.journals.map((journal) => `
      <tr>
        <td class="num">${journal.journal_id}</td>
        <td title="${esc(journal.path)}"><span class="mono">${esc(shortText(journal.path || "—", 34))}</span><div class="muted tiny">sha ${esc(journal.sha256_short)}</div></td>
        <td class="num" title="всего / новых / дублей">${formatNumber(journal.records_total)}<span class="muted tiny"> / ${formatNumber(journal.records_new)} / ${formatNumber(journal.records_dup)}</span></td>
        <td class="num">${formatNumber(journal.occurrences)}</td>
        <td class="num">${formatNumber(journal.docs)}</td>
        <td class="tiny">${formatDateTime(journal.imported_at)}</td>
      </tr>`).join("");

    const docRows = data.documents.map((doc) => `
      <tr>
        <td title="${esc(doc.doc)}">${esc(shortText(doc.doc || "—", 42))}</td>
        <td class="num">${formatNumber(doc.records)}</td>
        <td class="num">${formatNumber(doc.occurrences)}</td>
        <td class="tiny"><span class="num-fact">${formatNumber(doc.labels["факт"] || 0)}</span> / <span class="num-law">${formatNumber(doc.labels["закон"] || 0)}</span> / <span class="num-skill">${formatNumber(doc.labels["умение"] || 0)}</span></td>
      </tr>`).join("");

    const duplicatesHtml = data.duplicates.length
      ? `<div class="table-wrap"><table class="data-table compact-table">
          <thead><tr><th>UID</th><th>Метка</th><th>Сводка</th><th>Вхожд.</th><th>Документы</th></tr></thead>
          <tbody>
            ${data.duplicates.slice(0, 50).map((item) => `
              <tr class="dup-row clickable-row" data-uid="${esc(item.uid)}" title="${esc(item.uid)}">
                <td class="mono">${esc(shortUid(item.uid))}</td>
                <td>${labelBadge(item.label)}</td>
                <td title="${esc(item.summary)}">${esc(shortText(item.summary, 90))}</td>
                <td class="num">${formatNumber(item.occurrences)}</td>
                <td class="tiny" title="${esc((item.docs || []).join('\n'))}">${formatNumber((item.docs || []).length)}</td>
              </tr>`).join("")}
          </tbody>
        </table></div>${data.duplicates.length > 50 ? `<div class="muted small">Показано 50 из ${data.duplicates.length}; полный список — в kb.py find/record.</div>` : ""}`
      : emptyState("Дублей нет", "Все записи встречаются в источниках по одному разу.");

    const issues = data.check?.issues || [];
    const dirty = data.dirty_nodes || [];
    const empty = data.empty_nodes || [];
    const healthHtml = `
      <div class="health-status ${data.check?.ok ? "ok" : "error"}">
        <span class="status-dot ${data.check?.ok ? "online" : "offline"}"></span>
        <strong>${data.check?.ok ? "Структурные инварианты соблюдены" : `Найдено замечаний: ${issues.length}`}</strong>
        <button type="button" class="btn tiny ghost health-check-btn">Полная проверка (FTS, ссылки)</button>
      </div>
      ${issues.length ? `<ul class="issue-list">${issues.slice(0, 20).map((item) => `<li>${esc(item)}</li>`).join("")}</ul>${issues.length > 20 ? `<div class="muted small">…и ещё ${issues.length - 20}</div>` : ""}` : ""}
      <div class="health-block">
        <div class="subsection-title">Узлы с dirty=1 <span class="badge badge-muted">${formatNumber(dirty.length)}</span></div>
        ${dirty.length ? `<div class="chip-row">${dirty.slice(0, 20).map((node) => `<button type="button" class="chip-btn node-child-link" data-node-id="${node.node_id}" title="${esc(node.summary || "")}">${esc(shortText(node.title, 34))}</button>`).join("")}${dirty.length > 20 ? `<span class="muted small">+${dirty.length - 20}</span>` : ""}</div>` : `<div class="muted small">нет</div>`}
      </div>
      <div class="health-block">
        <div class="subsection-title">Пустые узлы <span class="badge badge-muted">${formatNumber(o.empty_nodes)}</span></div>
        ${empty.length ? `<div class="chip-row">${empty.slice(0, 20).map((node) => `<button type="button" class="chip-btn node-child-link" data-node-id="${node.node_id}">${esc(shortText(node.title, 34))}</button>`).join("")}${o.empty_nodes > 20 ? `<span class="muted small">+${o.empty_nodes - 20}</span>` : ""}</div>` : `<div class="muted small">нет</div>`}
      </div>`;

    const hhi = Number(c.hhi || 0);
    const hhiText = hhi < 1500 ? "низкая концентрация" : hhi < 2500 ? "умеренная концентрация" : "высокая концентрация";
    const balanceHtml = `
      <div class="balance-list">
        <div class="balance-row">
          <span>Топ-1 тема</span>
          <span class="balance-track"><span class="balance-fill" style="width:${Math.min(100, c.top1 || 0)}%"></span></span>
          <strong>${formatPercent(c.top1 || 0)}</strong>
        </div>
        <div class="balance-row">
          <span>Топ-3 темы</span>
          <span class="balance-track"><span class="balance-fill" style="width:${Math.min(100, c.top3 || 0)}%"></span></span>
          <strong>${formatPercent(c.top3 || 0)}</strong>
        </div>
        <div class="balance-row">
          <span>Топ-5 тем</span>
          <span class="balance-track"><span class="balance-fill" style="width:${Math.min(100, c.top5 || 0)}%"></span></span>
          <strong>${formatPercent(c.top5 || 0)}</strong>
        </div>
      </div>
      <div class="balance-facts">
        <div class="fact-tile"><span class="fact-value">${formatNumber(hhi)}</span><span class="fact-label">HHI · ${esc(hhiText)}</span></div>
        <div class="fact-tile"><span class="fact-value">${formatNumber(o.multi_doc_topics)}</span><span class="fact-label">тем объединяют &gt;1 документ</span></div>
        <div class="fact-tile"><span class="fact-value">${formatNumber(o.unplaced)}</span><span class="fact-label">записей вне дерева</span></div>
        <div class="fact-tile"><span class="fact-value">${formatNumber(o.leaves)}</span><span class="fact-label">листьев · ${o.avg_leaf_size} зап. в среднем</span></div>
      </div>`;

    analyticsPanel.innerHTML = `
      <div class="kpi-grid">${kpis}</div>
      <div class="charts-grid">
        <section class="card chart-card">
          <header class="card-head"><div><h2>Метки записей</h2><p class="card-sub">факт / закон / умение</p></div></header>
          <div id="chart-labels" class="chart-box"></div>
          <div id="labels-legend"></div>
        </section>
        <section class="card chart-card wide">
          <header class="card-head"><div><h2>Записи по темам</h2><p class="card-sub">топ-темы и распределение меток · клик — открыть узел</p></div></header>
          <div id="chart-topics"></div>
        </section>
        <section class="card chart-card">
          <header class="card-head"><div><h2>Структура тем</h2><p class="card-sub">treemap: площадь ∝ числу записей</p></div></header>
          <div id="chart-treemap"></div>
        </section>
        <section class="card chart-card">
          <header class="card-head"><div><h2>Записи по уровням дерева</h2><p class="card-sub">прямые записи узлов каждого уровня</p></div></header>
          <div id="chart-depth"></div>
        </section>
        <section class="card chart-card">
          <header class="card-head"><div><h2>Размер листьев</h2><p class="card-sub">сколько записей в листовых узлах</p></div></header>
          <div id="chart-leaves"></div>
          <div id="leaf-stats" class="mini-stats"></div>
        </section>
        <section class="card chart-card">
          <header class="card-head"><div><h2>Баланс и концентрация</h2><p class="card-sub">насколько равномерно записи распределены по темам</p></div></header>
          <div id="balance-panel">${balanceHtml}</div>
        </section>
      </div>
      <div class="analytics-grid">
        <section class="card span-2">
          <header class="card-head"><div><h2>Темы верхнего уровня</h2><p class="card-sub">${data.top_topics.length} тем · клик по строке открывает узел в дереве</p></div></header>
          <div class="table-wrap scroll-table">
            <table class="data-table sortable-table">
              <thead><tr>
                <th>#</th><th>Тема</th><th>Записей</th><th>Доля</th>
                <th title="факт">Ф</th><th title="закон">З</th><th title="умение">У</th>
                <th>Детей</th><th>Листьев</th><th>Док.</th>
              </tr></thead>
              <tbody>${topicsRows || `<tr><td colspan="10" class="muted">Тем нет</td></tr>`}</tbody>
            </table>
          </div>
        </section>
        <section class="card">
          <header class="card-head"><div><h2>Журналы</h2><p class="card-sub">импортированные источники</p></div></header>
          <div class="table-wrap">
            <table class="data-table compact-table">
              <thead><tr><th>ID</th><th>Путь</th><th>Записей</th><th>Вхожд.</th><th>Док.</th><th>Импорт</th></tr></thead>
              <tbody>${journalRows || `<tr><td colspan="6" class="muted">Журналов нет</td></tr>`}</tbody>
            </table>
          </div>
          <div class="card-divider"></div>
          <header class="card-head"><div><h2>Документы</h2><p class="card-sub">по вхождениям записей</p></div></header>
          <div class="table-wrap scroll-table-sm">
            <table class="data-table compact-table">
              <thead><tr><th>Документ</th><th>Записей</th><th>Вхожд.</th><th>Ф / З / У</th></tr></thead>
              <tbody>${docRows || `<tr><td colspan="4" class="muted">Документов нет</td></tr>`}</tbody>
            </table>
          </div>
        </section>
      </div>
      <div class="analytics-grid tree-grid">
        <section class="card tree-card">
          <header class="card-head"><div><h2>Интерактивное дерево</h2><p class="card-sub">▸/▾ — раскрыть · клик по узлу — подробности</p></div><span class="badge badge-muted">${formatNumber(o.nodes)} узлов</span></header>
          <div id="kb-tree" class="tree-view"></div>
        </section>
        <section class="card detail-card">
          <header class="card-head"><h2>Детали узла</h2></header>
          <div id="node-detail" class="detail-view">${emptyState("Выберите узел", "Кликните по теме в таблице, treemap, дереве или найдите запись во вкладке «Поиск и просмотр».")}</div>
        </section>
      </div>
      <div class="analytics-grid">
        <section class="card">
          <header class="card-head"><div><h2>Дубли записей</h2><p class="card-sub">записи, встречающиеся в нескольких местах · клик — карточка</p></div><span class="badge badge-muted">${formatNumber(data.duplicates.length)}</span></header>
          <div id="duplicates-panel">${duplicatesHtml}</div>
        </section>
        <section class="card">
          <header class="card-head"><div><h2>Проверка и аномалии</h2><p class="card-sub">структурные инварианты и узлы, требующие внимания</p></div></header>
          <div id="health-panel">${healthHtml}</div>
        </section>
      </div>`;

    // --- charts ----------------------------------------------------------
    renderDonut($("#chart-labels"), labelItems, {
      centerValue: o.records,
      centerLabel: "записей",
      size: 220,
    });
    renderLegend($("#labels-legend"), labelItems);

    const topicBars = data.top_topics.map((topic) => ({
      nodeId: topic.node_id,
      label: topic.title,
      total: topic.subtree_total,
      values: topic.labels,
      share: topic.share,
    }));
    renderStackedBars($("#chart-topics"), topicBars, series, {
      emptyText: "В дереве нет тем",
      totalFormatter: (value) => formatNumber(value),
    });
    bindChartNodeClicks($("#chart-topics"), (nodeId) => selectNode(nodeId));

    const treemapTree = data.top_topics.map((topic) => ({
      nodeId: topic.node_id,
      title: topic.title,
      value: topic.subtree_total,
      children: (topic.children || []).map((child) => ({
        nodeId: child.node_id,
        title: child.title,
        value: child.total,
      })),
    }));
    renderTreemap($("#chart-treemap"), treemapTree, { height: 330 });
    bindChartNodeClicks($("#chart-treemap"), (nodeId) => selectNode(nodeId));

    renderColumns(
      $("#chart-depth"),
      data.depth_distribution.map((level) => ({
        label: `Ур. ${level.depth}`,
        values: level.labels,
        note: `узлов ${level.nodes}, листьев ${level.leaves}, записей ${level.direct_records}`,
      })),
      { series, height: 240, ariaLabel: "Записи по уровням дерева" }
    );

    renderColumns(
      $("#chart-leaves"),
      data.leaf_histogram.map((bucket) => ({ label: bucket.bucket, value: bucket.count })),
      { height: 220, color: COLORS.accent, seriesLabel: "листьев", ariaLabel: "Размер листьев" }
    );
    const ls = data.leaf_stats;
    $("#leaf-stats").innerHTML = `
      <span class="mini-stat"><strong>${formatNumber(ls.count)}</strong> листьев</span>
      <span class="mini-stat">мин <strong>${ls.min}</strong></span>
      <span class="mini-stat">медиана <strong>${ls.median}</strong></span>
      <span class="mini-stat">среднее <strong>${ls.avg}</strong></span>
      <span class="mini-stat">p90 <strong>${ls.p90}</strong></span>
      <span class="mini-stat">макс <strong>${ls.max}</strong></span>
      <span class="mini-stat text-warn">пустых <strong>${ls.empty}</strong></span>`;

    // --- tree ------------------------------------------------------------
    treeState.built = false;
    treeState.selected = null;
    buildTreeNodeMaps();
    renderTree();
  }

  // -------------------------------------------------------------------- tree
  let nodeMap = new Map();
  let childrenMap = new Map();
  let rootIds = [];

  function buildTreeNodeMaps() {
    nodeMap = new Map();
    childrenMap = new Map();
    rootIds = [];
    for (const node of analyticsData?.nodes || []) {
      nodeMap.set(node.node_id, node);
      const parent = node.parent_id;
      if (parent === null || parent === undefined) {
        rootIds.push(node.node_id);
      } else {
        if (!childrenMap.has(parent)) childrenMap.set(parent, []);
        childrenMap.get(parent).push(node.node_id);
      }
    }
    if (!treeState.built) {
      treeState.expanded = new Set(rootIds);
      for (const rootId of rootIds) {
        for (const childId of childrenMap.get(rootId) || []) treeState.expanded.add(childId);
      }
      treeState.built = true;
    }
  }

  function treeNodeHtml(nodeId, level) {
    const node = nodeMap.get(nodeId);
    if (!node) return "";
    const childIds = childrenMap.get(nodeId) || [];
    const hasChildren = childIds.length > 0;
    const expanded = treeState.expanded.has(nodeId);
    const selected = treeState.selected === nodeId;
    const sub = node.subtree || { total: 0 };
    const directDiff = node.direct && node.direct.total !== sub.total;
    const labelBreakdown = LABEL_ORDER.map((label) => `${label}: ${sub[label] || 0}`).join(", ");
    const mini = LABEL_ORDER.filter((label) => (sub[label] || 0) > 0).map((label) =>
      `<span class="tree-mini" style="color:${labelColor(label)}" title="${esc(label)}: ${sub[label]}">${sub[label]}</span>`
    ).join("");
    const row = `
      <div class="tree-row${selected ? " selected" : ""}${node.dirty ? " dirty" : ""}" data-node-id="${nodeId}" style="padding-left:${8 + level * 20}px" title="${esc(labelBreakdown)}">
        <button type="button" class="tree-toggle${hasChildren ? "" : " leaf"}" data-toggle="${nodeId}" aria-label="${expanded ? "Свернуть" : "Развернуть"}">${hasChildren ? (expanded ? "▾" : "▸") : "·"}</button>
        <span class="tree-title">${esc(node.title)}</span>
        <span class="tree-counts">
          ${mini ? `<span class="tree-minis">${mini}</span>` : ""}
          <span class="tree-total">${formatNumber(sub.total || 0)}</span>
          ${directDiff ? `<span class="tree-direct" title="прямых записей: ${node.direct?.total ?? 0}">+${formatNumber(node.direct?.total ?? 0)}</span>` : ""}
          ${node.dirty ? `<span class="tree-dirty" title="dirty=1 (сводка требует обновления)">dirty</span>` : ""}
        </span>
      </div>`;
    const childrenHtml = expanded && hasChildren
      ? childIds.map((childId) => treeNodeHtml(childId, level + 1)).join("")
      : "";
    return row + childrenHtml;
  }

  function renderTree() {
    const treeEl = $("#kb-tree");
    if (!treeEl) return;
    if (!rootIds.length) {
      treeEl.innerHTML = emptyState("Дерево пусто", "В БД нет узлов.");
      return;
    }
    const scrollTop = treeEl.scrollTop;
    treeEl.innerHTML = `<div class="tree-inner">${rootIds.map((id) => treeNodeHtml(id, 0)).join("")}</div>`;
    treeEl.scrollTop = scrollTop;
  }

  function expandAncestors(nodeId) {
    let current = nodeMap.get(nodeId);
    const seen = new Set();
    while (current && current.parent_id !== null && current.parent_id !== undefined && !seen.has(current.node_id)) {
      seen.add(current.node_id);
      treeState.expanded.add(current.parent_id);
      current = nodeMap.get(current.parent_id);
    }
  }

  async function selectNode(nodeId) {
    if (!analyticsData) return;
    const id = Number(nodeId);
    if (!nodeMap.has(id)) {
      toast(`Узел ${nodeId} не найден в текущей БД`, "error");
      return;
    }
    switchSubtab("analytics");
    treeState.selected = id;
    expandAncestors(id);
    renderTree();
    const row = root.querySelector(`.tree-row[data-node-id="${id}"]`);
    if (row) row.scrollIntoView({ behavior: "smooth", block: "nearest" });
    const detail = $("#node-detail");
    if (detail) await loadNodeDetailInto(detail, id);
  }

  function renderNodeDetailHtml(data, { forSearch = false } = {}) {
    const node = data.node;
    const counts = node.counts || {};
    const path = data.path || [];
    const children = data.children || [];
    const records = data.records || [];
    const pathHtml = path.map((item, index) => `
      ${index > 0 ? `<span class="crumb-sep">›</span>` : ""}
      <button type="button" class="crumb-btn node-crumb" data-node-id="${item.node_id}" title="Открыть ${esc(item.title)}">${esc(item.title)}</button>`).join("");
    const keywords = (node.keywords || []).length
      ? `<div class="keyword-row">${node.keywords.map((kw) => `<span class="chip tiny-chip">${esc(kw)}</span>`).join("")}</div>`
      : "";
    const childrenHtml = children.length ? `
      <div class="subsection-title">Подтемы <span class="badge badge-muted">${children.length}</span></div>
      <div class="node-children">${children.map((child) => `
        <button type="button" class="node-child-card node-child-link" data-node-id="${child.node_id}" title="${esc(child.summary || "")}">
          <span class="node-child-title">${esc(child.title)}</span>
          <span class="node-child-counts">
            ${LABEL_ORDER.filter((label) => (child.counts?.[label] || 0) > 0).map((label) => `<span style="color:${labelColor(label)}">${esc(label[0].toUpperCase())} ${child.counts[label]}</span>`).join(" ")}
            <strong>${formatNumber(child.counts?.total || 0)}</strong>
          </span>
        </button>`).join("")}</div>` : "";
    const recordsHtml = records.length ? `
      <div class="subsection-title">Прямые записи <span class="badge badge-muted">${formatNumber(data.direct_records_total)}</span></div>
      <div class="record-list">
        ${records.map((record) => `
          <div class="record-item">
            <div class="record-head">
              ${labelBadge(record.label)}
              <span class="record-summary" title="${esc(record.summary)}">${esc(record.summary)}</span>
              <button type="button" class="btn tiny ghost record-open" data-uid="${esc(record.uid)}" title="Полная карточка записи, источники">Карточка</button>
            </div>
            <details class="record-text-details">
              <summary>текст записи</summary>
              <div class="record-text">${esc(record.text)}</div>
            </details>
          </div>`).join("")}
      </div>
      ${data.direct_records_total > records.length ? `<div class="muted small">Показано ${records.length} из ${data.direct_records_total} записей.</div>` : ""}`
      : `<div class="muted">Прямых записей в узле нет${children.length ? " — записи лежат в подтемах." : "."}</div>`;
    return `
      <div class="node-detail">
        <div class="crumbs">${pathHtml || esc(node.title)}</div>
        <div class="node-detail-head">
          <h3>${esc(node.title)}</h3>
          <div class="node-detail-badges">
            ${node.dirty ? `<span class="badge badge-warn">dirty=1</span>` : ""}
            ${node.depth !== undefined ? `<span class="badge badge-muted">уровень ${node.depth}</span>` : ""}
            <span class="badge badge-info">записей: ${formatNumber(counts.total || 0)}</span>
          </div>
        </div>
        ${node.summary ? `<p class="node-summary">${esc(node.summary)}</p>` : `<p class="muted">Сводка отсутствует.</p>`}
        ${keywords}
        <div class="count-row">
          ${LABEL_ORDER.map((label) => `<span class="count-chip" style="border-color:${labelColor(label)}55"><span class="dot" style="background:${labelColor(label)}"></span>${esc(label)} <strong>${formatNumber(counts[label] || 0)}</strong></span>`).join("")}
        </div>
        ${childrenHtml}
        ${recordsHtml}
      </div>`;
  }

  async function loadNodeDetailInto(panel, nodeId) {
    if (!panel) return;
    panel.innerHTML = `<div class="loading">Загрузка узла…</div>`;
    try {
      const data = await api("GET", `/api/kb/node?db=${encodeURIComponent(currentDbPath)}&id=${encodeURIComponent(nodeId)}`);
      panel.innerHTML = renderNodeDetailHtml(data);
      panel.dataset.nodeId = String(nodeId);
    } catch (err) {
      panel.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
    }
  }

  async function openRecordModal(uid) {
    try {
      const data = await api("GET", `/api/kb/record?db=${encodeURIComponent(currentDbPath)}&uid=${encodeURIComponent(uid)}`);
      const rec = data.record;
      const node = data.node;
      const path = data.path || [];
      const occurrences = data.occurrences || [];
      const pathHtml = path.length
        ? path.map((item) => `<span class="crumb-static">${esc(item.title)}</span>`).join(`<span class="crumb-sep">›</span>`)
        : `<span class="muted">запись не привязана к узлу</span>`;
      const occurrencesHtml = occurrences.length ? `
        <div class="table-wrap"><table class="data-table compact-table">
          <thead><tr><th>Журнал</th><th>ID</th><th>Документ</th><th>Блок</th><th>Символы / строки</th><th>Заголовки</th></tr></thead>
          <tbody>${occurrences.map((occ, index) => `
            <tr>
              <td class="num">${esc(occ.journal_id)}</td>
              <td class="mono">${esc(occ.source_id)}</td>
              <td title="${esc(occ.doc)}">${esc(shortText(occ.doc || "—", 30))}</td>
              <td class="mono">${esc(occ.block_id || "—")}</td>
              <td class="tiny">${esc(occ.char_start)}–${esc(occ.char_end)} / ${esc(occ.line_start)}–${esc(occ.line_end)}</td>
              <td class="tiny" title="${esc((occ.heading_path || []).join(' > '))}">${esc(shortText((occ.heading_path || []).join(" > ") || "—", 36))}</td>
            </tr>`).join("")}</tbody>
        </table></div>` : `<div class="muted">Источников нет.</div>`;
      const html = `
        <div class="modal-section">
          <div class="record-modal-head">
            ${labelBadge(rec.label)}
            <span class="mono muted" title="${esc(rec.uid)}">${esc(rec.uid)}</span>
          </div>
          <h4 class="record-modal-summary">${esc(rec.summary)}</h4>
          <div class="record-text"><pre class="record-text-block">${esc(rec.text)}</pre></div>
        </div>
        <div class="modal-section">
          <div class="modal-section-title">Путь в дереве</div>
          <div class="crumbs">${pathHtml}</div>
          ${node ? `<button type="button" class="btn small ghost open-node-from-record" data-node-id="${node.node_id}">Открыть узел «${esc(node.title)}»</button>` : ""}
        </div>
        <div class="modal-section">
          <div class="modal-section-title">Источники (${occurrences.length})</div>
          ${occurrencesHtml}
        </div>`;
      openModal(`Запись ${shortUid(rec.uid)}`, html, {
        onMount: (body, close) => {
          const btn = body.querySelector(".open-node-from-record");
          if (btn) {
            btn.addEventListener("click", () => {
              close();
              selectNode(Number(btn.dataset.nodeId));
            });
          }
        },
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // -------------------------------------------------------------- operations
  function journalOptionLabel(journal) {
    const parts = [`${formatNumber(journal.records || 0)} записей`];
    if (journal.docs) parts.push(`${formatNumber(journal.docs)} док.`);
    if (journal.state && !journal.state.finished) parts.push("не завершён");
    return `${journal.id} — ${parts.join(", ")}`;
  }

  function dbOptionLabel(db) {
    const summary = db.summary;
    if (!summary) return `${db.name} — ${db.error || "не читается"}`;
    return `${db.name} — ${formatNumber(summary.records)} зап. · ${formatNumber(summary.nodes)} узл.`;
  }

  function populateOperationSelects() {
    if (!operationsPanel || !operationsPanel.querySelector("#op-build-journal")) return;
    const journals = dbData.journals || [];
    const journalOptions = journals.length
      ? journals.map((journal) => `<option value="${esc(journal.id)}">${esc(journalOptionLabel(journal))}</option>`).join("")
      : `<option value="">Журналов пока нет</option>`;
    for (const selector of ["#op-build-journal", "#op-add-journal"]) {
      const select = operationsPanel.querySelector(selector);
      if (!select) continue;
      const previous = select.value;
      select.innerHTML = journalOptions;
      if (previous && journals.some((journal) => journal.id === previous)) select.value = previous;
      select.disabled = !journals.length;
    }

    const databases = dbData.databases || [];
    const dbOptions = databases.length
      ? databases.map((db) => `<option value="${esc(db.path)}">${esc(dbOptionLabel(db))}</option>`).join("")
      : `<option value="">Баз пока нет</option>`;
    for (const selector of ["#op-add-db", "#op-merge-a", "#op-merge-b"]) {
      const select = operationsPanel.querySelector(selector);
      if (!select) continue;
      const previous = select.value;
      select.innerHTML = dbOptions;
      select.disabled = !databases.length;
      if (previous && databases.some((db) => db.path === previous)) {
        select.value = previous;
      } else if (selector === "#op-add-db" || selector === "#op-merge-a") {
        if (currentDbPath && databases.some((db) => db.path === currentDbPath)) select.value = currentDbPath;
        else if (databases.length) select.value = databases[0].path;
      } else if (selector === "#op-merge-b") {
        const alt = databases.find((db) => db.path !== operationsPanel.querySelector("#op-merge-a")?.value) || databases[0];
        if (alt) select.value = alt.path;
      }
    }
    const buildNote = operationsPanel.querySelector("#op-build-db-note");
    if (buildNote) definePathNote(buildNote, dbData.default_db_display || dbData.default_db || "workspace/databases/knowledge.db");
    const mergeNote = operationsPanel.querySelector("#op-merge-out-note");
    if (mergeNote) definePathNote(mergeNote, dbData.default_combined_display || dbData.default_combined || "workspace/databases/combined.db");
    updateOperationButtons();
  }

  function definePathNote(element, text) {
    element.textContent = text;
    element.title = text;
  }

  function buildOperationsPanel() {
    const dataDirDisplay = dbData.data_dir_display || "workspace/databases";
    operationsPanel.innerHTML = `
      <section class="card">
        <header class="card-head">
          <div>
            <h2>Параметры LLM и дерева</h2>
            <p class="card-sub">Общие для build / add / merge; пресеты параметров</p>
          </div>
        </header>
        <div id="kb-common-presets"></div>
        <div id="kb-common-form"></div>
      </section>
      <div class="ops-grid">
        <section class="card op-card">
          <header class="card-head">
            <div><h2>build · новая БД</h2><p class="card-sub">Выберите журнал — из него будет построена БД</p></div>
            <span class="badge badge-muted">build</span>
          </header>
          <div class="op-field">
            <label class="field-label" for="op-build-journal">Какой журнал использовать</label>
            <select id="op-build-journal" class="input"></select>
            <div class="field-help">Журналы создаются во вкладке «Очистка и журнал».</div>
          </div>
          <div class="op-field">
            <span class="field-label">Куда сохранить</span>
            <div class="path-note" id="op-build-db-note">${esc(dbData.default_db_display || "workspace/databases/knowledge.db")}</div>
          </div>
          <label class="check-row"><input type="checkbox" id="op-build-overwrite"> Перезаписать существующую БД (--overwrite)</label>
          <button type="button" class="btn primary" id="op-build-run">Собрать БД</button>
        </section>
        <section class="card op-card">
          <header class="card-head">
            <div><h2>add · добавить журнал</h2><p class="card-sub">Добавить записи выбранного журнала в существующую БД</p></div>
            <span class="badge badge-muted">add</span>
          </header>
          <div class="op-field">
            <label class="field-label" for="op-add-db">Целевая БД</label>
            <select id="op-add-db" class="input"></select>
          </div>
          <div class="op-field">
            <label class="field-label" for="op-add-journal">Какой журнал использовать</label>
            <select id="op-add-journal" class="input"></select>
          </div>
          <button type="button" class="btn primary" id="op-add-run">Добавить журнал в БД</button>
        </section>
        <section class="card op-card">
          <header class="card-head">
            <div><h2>merge · слить две БД</h2><p class="card-sub">Результат сохраняется в новую БД, входы не изменяются</p></div>
            <span class="badge badge-muted">merge</span>
          </header>
          <div class="op-field">
            <label class="field-label" for="op-merge-a">БД A</label>
            <select id="op-merge-a" class="input"></select>
          </div>
          <div class="op-field">
            <label class="field-label" for="op-merge-b">БД B</label>
            <select id="op-merge-b" class="input"></select>
          </div>
          <div class="op-field">
            <span class="field-label">Результат</span>
            <div class="path-note" id="op-merge-out-note">${esc(dbData.default_combined_display || "workspace/databases/combined.db")}</div>
          </div>
          <label class="check-row"><input type="checkbox" id="op-merge-overwrite"> Перезаписать выходную БД (--overwrite)</label>
          <button type="button" class="btn primary" id="op-merge-run">Слить БД</button>
        </section>
      </div>
      <section class="card">
        <header class="card-head"><div><h2>Выполнение</h2><p class="card-sub">Прогресс и лог выбранной операции</p></div></header>
        <div id="db-job"></div>
      </section>`;

    const formHost = operationsPanel.querySelector("#kb-common-form");
    kbCtrl = createFormController(formHost, kbSchema);
    mountPresetBar(
      operationsPanel.querySelector("#kb-common-presets"),
      "kb",
      kbSchema,
      kbCtrl
    );

    populateOperationSelects();

    const buildBtn = operationsPanel.querySelector("#op-build-run");
    const addBtn = operationsPanel.querySelector("#op-add-run");
    const mergeBtn = operationsPanel.querySelector("#op-merge-run");
    buildBtn.addEventListener("click", () => runOperation("build"));
    addBtn.addEventListener("click", () => runOperation("add"));
    mergeBtn.addEventListener("click", () => runOperation("merge"));

    jobConsole = new JobConsole({
      container: operationsPanel.querySelector("#db-job"),
      tab: "db",
      onActiveChange: (active) => {
        activeDbJob = active;
        updateOperationButtons();
      },
      onFinished: async (job) => {
        try {
          await refreshDatabases();
        } catch (err) {
          console.warn("databases refresh failed", err);
        }
        const resultPath = job.meta?.out || job.meta?.db || "";
        if (job.status === "succeeded") {
          toast("Операция над БД завершена успешно", "success");
          if (resultPath) await loadAnalytics(resultPath);
        } else if (job.status === "cancelled") {
          toast("Операция остановлена", "info");
        } else {
          toast("Операция завершилась с ошибкой — смотрите лог", "error", 6000);
        }
      },
    });
  }

  async function runOperation(operation) {
    if (busyOps || activeDbJob || !kbCtrl) return;
    const common = kbCtrl.snapshot();
    let params;
    if (operation === "build") {
      const journalId = operationsPanel.querySelector("#op-build-journal")?.value || "";
      if (!journalId) {
        toast("Сначала создайте журнал во вкладке «Очистка и журнал»", "error", 5000);
        return;
      }
      params = {
        ...common,
        db: dbData.default_db,
        journals: [journalId],
        overwrite: operationsPanel.querySelector("#op-build-overwrite").checked,
      };
    } else if (operation === "add") {
      const db = operationsPanel.querySelector("#op-add-db")?.value || "";
      const journalId = operationsPanel.querySelector("#op-add-journal")?.value || "";
      if (!db) {
        toast("Сначала соберите БД (build)", "error", 5000);
        return;
      }
      if (!journalId) {
        toast("Сначала создайте журнал во вкладке «Очистка и журнал»", "error", 5000);
        return;
      }
      params = { ...common, db, journals: [journalId], overwrite: false };
    } else {
      const a = operationsPanel.querySelector("#op-merge-a")?.value || "";
      const b = operationsPanel.querySelector("#op-merge-b")?.value || "";
      if (!a || !b) {
        toast("Нужны две существующие БД", "error", 5000);
        return;
      }
      params = {
        ...common,
        a,
        b,
        out: dbData.default_combined,
        overwrite: operationsPanel.querySelector("#op-merge-overwrite").checked,
      };
    }
    busyOps = true;
    updateOperationButtons();
    try {
      const data = await api("POST", "/api/kb/run", { operation, params });
      jobConsole.track(data.job);
      toast(
        operation === "build"
          ? "Сборка БД запущена"
          : operation === "add"
            ? "Добавление журнала запущено"
            : "Слияние БД запущено",
        "success"
      );
      operationsPanel.querySelector("#db-job").closest("section").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      toast(err.message, "error", 7000);
    } finally {
      busyOps = false;
      updateOperationButtons();
    }
  }

  async function runFullCheck() {
    if (!currentDbPath) return;
    try {
      const data = await api("GET", `/api/kb/check?db=${encodeURIComponent(currentDbPath)}`);
      updateHealthBadge(Boolean(data.ok), data.issues || []);
      const body = data.ok
        ? `<div class="alert alert-ok"><strong>Проверка пройдена.</strong> Нарушений инвариантов (корень, пути, ссылки, FTS) не найдено.</div>`
        : `<div class="alert alert-error"><strong>Найдено нарушений: ${data.issues.length}</strong></div>
           <ul class="issue-list">${data.issues.map((item) => `<li>${esc(item)}</li>`).join("")}</ul>`;
      openModal("Проверка БД", body);
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // ------------------------------------------------------------------ search
  function buildSearchPanel() {
    searchPanel.innerHTML = `
      <section class="card">
        <header class="card-head">
          <div><h2>Полнотекстовый поиск (FTS5)</h2><p class="card-sub">по названиям/сводкам/ключам узлов и summary/text записей</p></div>
        </header>
        <form id="db-search-form" class="search-row">
          <input type="text" id="db-search-input" class="input grow-2" placeholder="Например: обратная матрица, правила де Моргана…" autocomplete="off">
          <select id="db-search-label" class="input input-sm">
            <option value="">любая метка</option>
            <option value="факт">факт</option>
            <option value="закон">закон</option>
            <option value="умение">умение</option>
          </select>
          <select id="db-search-limit" class="input input-sm">
            <option value="10">10</option>
            <option value="20" selected>20</option>
            <option value="50">50</option>
          </select>
          <button type="submit" class="btn primary">Найти</button>
        </form>
      </section>
      <div class="layout-2col even">
        <section class="card">
          <header class="card-head"><h2>Результаты</h2><span class="badge badge-muted" id="db-search-count">—</span></header>
          <div id="db-search-results">${emptyState("Введите запрос", "Поиск выполняется по текущей выбранной БД (FTS5, без эмбеддингов).")}</div>
        </section>
        <section class="card">
          <header class="card-head"><h2>Детали</h2></header>
          <div id="db-search-detail" class="detail-view">${emptyState("Выберите результат", "Кликните по узлу или записи слева.")}</div>
        </section>
      </div>`;

    const form = searchPanel.querySelector("#db-search-form");
    const input = searchPanel.querySelector("#db-search-input");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const query = input.value.trim();
      if (!query) {
        toast("Введите поисковый запрос", "error");
        input.focus();
        return;
      }
      const limit = searchPanel.querySelector("#db-search-limit").value;
      const label = searchPanel.querySelector("#db-search-label").value;
      const resultsEl = searchPanel.querySelector("#db-search-results");
      const detailEl = searchPanel.querySelector("#db-search-detail");
      resultsEl.innerHTML = `<div class="loading">Поиск…</div>`;
      try {
        const params = new URLSearchParams({ db: currentDbPath, query, limit });
        if (label) params.set("label", label);
        const data = await api("GET", `/api/kb/search?${params.toString()}`);
        const nodes = data.nodes || [];
        const records = data.records || [];
        searchPanel.querySelector("#db-search-count").textContent = `${nodes.length + records.length} результатов`;
        if (!nodes.length && !records.length) {
          resultsEl.innerHTML = emptyState("Ничего не найдено", "Попробуйте другие слова или уберите фильтр метки.");
          detailEl.innerHTML = emptyState("Нет выбранного результата", "Измените запрос.");
          return;
        }
        resultsEl.innerHTML = `
          <div class="subsection-title">Узлы <span class="badge badge-muted">${nodes.length}</span></div>
          <div class="search-list">
            ${nodes.map((node) => `
              <button type="button" class="search-item search-node-item" data-node-id="${node.node_id}">
                <span class="search-item-title">${esc(node.title)}</span>
                <span class="search-item-meta">${esc(node.path || "")}${node.summary ? ` · ${esc(shortText(node.summary, 100))}` : ""}</span>
              </button>`).join("") || `<div class="muted small">узлы не найдены</div>`}
          </div>
          <div class="subsection-title">Записи <span class="badge badge-muted">${records.length}</span></div>
          <div class="search-list">
            ${records.map((record) => `
              <button type="button" class="search-item search-record-item" data-uid="${esc(record.uid)}">
                <span class="search-item-head">${labelBadge(record.label)}<span class="search-item-title">${esc(record.summary)}</span></span>
                <span class="search-item-meta">${esc(record.node_title || "без узла")}${record.node_path ? ` · ${esc(record.node_path)}` : ""}</span>
              </button>`).join("") || `<div class="muted small">записи не найдены</div>`}
          </div>`;
        detailEl.innerHTML = emptyState("Выберите результат", "Кликните по узлу или записи слева.");
      } catch (err) {
        resultsEl.innerHTML = `<div class="alert alert-error">${esc(err.message)}</div>`;
        toast(err.message, "error", 6000);
      }
    });
  }

  // --------------------------------------------------------------- subtabs
  function switchSubtab(name) {
    activeSub = name;
    root.querySelectorAll("#db-subnav .subnav-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.sub === name);
    });
    root.querySelectorAll(".db-panel").forEach((panel) => {
      panel.classList.toggle("hidden", panel.id !== `db-panel-${name}`);
    });
    if (name === "operations") {
      refreshDatabases().catch((err) => console.warn("operations refresh failed", err));
    }
    if (name === "search") {
      const input = root.querySelector("#db-search-input");
      if (input && !input.value) input.focus();
    }
  }

  // ---------------------------------------------------------- event wiring
  $("#db-subnav").addEventListener("click", (event) => {
    const btn = event.target.closest(".subnav-btn");
    if (btn) switchSubtab(btn.dataset.sub);
  });

  dbSelect.addEventListener("change", () => {
    if (dbSelect.value) loadAnalytics(dbSelect.value);
  });

  $("#db-check").addEventListener("click", () => {
    if (!currentDbPath) {
      toast("Сначала выберите БД", "error");
      return;
    }
    runFullCheck();
  });
  $("#db-refresh").addEventListener("click", async () => {
    try {
      await refreshDatabases();
      if (currentDbPath) await loadAnalytics(currentDbPath);
      toast("Данные обновлены", "info", 1600);
    } catch (err) {
      toast(err.message, "error", 6000);
    }
  });

  root.addEventListener("click", (event) => {
    const toggleBtn = event.target.closest(".tree-toggle");
    if (toggleBtn) {
      event.stopPropagation();
      const id = Number(toggleBtn.dataset.toggle);
      if (treeState.expanded.has(id)) treeState.expanded.delete(id);
      else treeState.expanded.add(id);
      renderTree();
      return;
    }
    const treeRow = event.target.closest(".tree-row");
    if (treeRow) {
      selectNode(Number(treeRow.dataset.nodeId));
      return;
    }
    const topicRow = event.target.closest(".topic-row");
    if (topicRow) {
      selectNode(Number(topicRow.dataset.nodeId));
      return;
    }
    const openOps = event.target.closest("[data-open-ops]");
    if (openOps) {
      switchSubtab("operations");
      return;
    }
    const healthBtn = event.target.closest(".health-check-btn");
    if (healthBtn) {
      runFullCheck();
      return;
    }
    const dupRow = event.target.closest(".dup-row");
    if (dupRow) {
      openRecordModal(dupRow.dataset.uid);
      return;
    }
    const searchRecord = event.target.closest(".search-record-item");
    if (searchRecord) {
      openRecordModal(searchRecord.dataset.uid);
      return;
    }
    const searchNode = event.target.closest(".search-node-item");
    if (searchNode) {
      const panel = searchPanel.querySelector("#db-search-detail");
      loadNodeDetailInto(panel, Number(searchNode.dataset.nodeId));
      return;
    }
    const recordOpen = event.target.closest(".record-open");
    if (recordOpen) {
      event.preventDefault();
      openRecordModal(recordOpen.dataset.uid);
      return;
    }
    const nodeLink = event.target.closest(".node-child-link, .node-crumb");
    if (nodeLink) {
      const id = Number(nodeLink.dataset.nodeId);
      if (nodeLink.closest("#db-panel-search")) {
        const panel = searchPanel.querySelector("#db-search-detail");
        loadNodeDetailInto(panel, id);
      } else {
        selectNode(id);
      }
    }
  });

  // -------------------------------------------------------------- bootstrap
  try {
    const [schemaData, databaseData] = await Promise.all([
      api("GET", "/api/kb/schema"),
      api("GET", "/api/kb/databases"),
    ]);
    kbSchema = schemaData;
    dbData = databaseData;

    populateDbSelect();
    buildOperationsPanel();
    buildSearchPanel();

    let stored = "";
    try { stored = localStorage.getItem("ipdb.currentDb") || ""; } catch { stored = ""; }
    const databases = dbData.databases || [];
    let candidate = "";
    if (stored && databases.some((item) => item.path === stored)) candidate = stored;
    else if (dbData.default_db && databases.some((item) => item.path === dbData.default_db)) candidate = dbData.default_db;
    else if (databases.length) candidate = databases[0].path;
    if (candidate) {
      dbSelect.value = candidate;
      await loadAnalytics(candidate);
    } else {
      analyticsPanel.innerHTML = `<div class="card">${emptyState("Баз пока нет", "Создайте журнал во вкладке «Очистка и журнал», затем соберите БД во вкладке «Операции с БД».")}
        <div class="empty-actions"><button type="button" class="btn primary" data-open-ops="1">Перейти к операциям с БД</button></div></div>`;
      setMetaLine(null);
      updateHealthBadge(true, []);
    }
  } catch (err) {
    analyticsPanel.innerHTML = `<div class="card"><div class="alert alert-error">Не удалось загрузить модуль БД: ${esc(err.message)}</div></div>`;
    toast(`Ошибка загрузки раздела БД: ${err.message}`, "error", 7000);
  }
}
