// Dashboard shell: tab navigation, lazy tab init, global LLM status, theme.

import { api, esc, formatNumber, toast } from "./api.js";
import { initSearcherTab } from "./tab-searcher.js";
import { initJournalTab } from "./tab-journal.js";
import { initDbTab } from "./tab-db.js";

const TABS = {
  searcher: { title: "Поиск PDF", init: initSearcherTab },
  journal: { title: "Очистка и журнал", init: initJournalTab },
  db: { title: "База знаний", init: initDbTab },
};

const initialized = new Set();
let initializing = new Map();
let activeTab = null;

const tabButtons = document.querySelectorAll("#main-tabs .tab-btn");
const panels = document.querySelectorAll(".tab-panel");

async function ensureTab(name) {
  if (initialized.has(name)) return;
  if (initializing.has(name)) return initializing.get(name);
  const panel = document.getElementById(`tab-${name}`);
  if (!panel) return;
  panel.innerHTML = `<div class="loading">Загрузка раздела «${esc(TABS[name].title)}»…</div>`;
  const promise = (async () => {
    try {
      await TABS[name].init(panel);
      initialized.add(name);
    } catch (err) {
      console.error(`tab init failed: ${name}`, err);
      panel.innerHTML = `<div class="card"><div class="alert alert-error">Не удалось открыть раздел: ${esc(err.message)}</div></div>`;
      toast(`Ошибка раздела «${TABS[name].title}»: ${err.message}`, "error", 7000);
    } finally {
      initializing.delete(name);
    }
  })();
  initializing.set(name, promise);
  return promise;
}

async function activateTab(name, { updateHash = true } = {}) {
  if (!TABS[name]) name = "searcher";
  activeTab = name;
  tabButtons.forEach((btn) => {
    const active = btn.dataset.tab === name;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  panels.forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${name}`);
  });
  if (updateHash) {
    try {
      history.replaceState(null, "", `#${name}`);
    } catch { /* ignore */ }
  }
  await ensureTab(name);
}

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});

// ------------------------------------------------------------------- theme
const themeBtn = document.getElementById("theme-toggle");
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  if (themeBtn) {
    themeBtn.textContent = theme === "light" ? "☾" : "☀";
    themeBtn.title = theme === "light" ? "Тёмная тема" : "Светлая тема";
  }
  try { localStorage.setItem("ipdb.theme", theme); } catch { /* ignore */ }
}
let theme = "dark";
try { theme = localStorage.getItem("ipdb.theme") || "dark"; } catch { theme = "dark"; }
applyTheme(theme === "light" ? "light" : "dark");
if (themeBtn) {
  themeBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
    applyTheme(current === "light" ? "dark" : "light");
  });
}

// ------------------------------------------------------------------ status
const statusPill = document.getElementById("llm-status");
const statusText = document.getElementById("llm-status-text");
let statusBusy = false;

function renderStatus(status) {
  if (!statusPill || !statusText) return;
  const llm = status.llm || {};
  const dot = statusPill.querySelector(".status-dot");
  if (dot) dot.className = `status-dot ${llm.online ? "online" : "offline"}`;
  if (llm.online) {
    const model = llm.model ? llm.model.split(/[\\/]/).pop() : "LLM";
    statusText.textContent = model.length > 28 ? `${model.slice(0, 27)}…` : model;
  } else {
    statusText.textContent = "LLM offline";
  }
  const lines = [
    `LLM: ${llm.online ? "доступна" : "недоступна"} (${llm.url || "?"})`,
    llm.error ? `Ошибка: ${llm.error}` : "",
    llm.model ? `Модель: ${llm.model}` : "",
    llm.latency_ms !== undefined ? `Латентность: ${formatNumber(llm.latency_ms)} мс` : "",
    status.modules ? Object.entries(status.modules).map(([name, info]) => `${name}: ${info.has_venv ? "venv" : "system python"}`).join(" · ") : "",
  ].filter(Boolean);
  statusPill.title = lines.join("\n");
}

async function refreshStatus() {
  if (statusBusy) return;
  statusBusy = true;
  try {
    const status = await api("GET", "/api/status");
    renderStatus(status);
  } catch (err) {
    if (statusText) statusText.textContent = "сервер offline";
    const dot = statusPill?.querySelector(".status-dot");
    if (dot) dot.className = "status-dot offline";
  } finally {
    statusBusy = false;
  }
}

if (statusPill) {
  statusPill.addEventListener("click", () => refreshStatus());
  refreshStatus();
  setInterval(refreshStatus, 30000);
}

// --------------------------------------------------------------- bootstrap
const initial = (location.hash || "").replace(/^#/, "");
activateTab(TABS[initial] ? initial : "searcher", { updateHash: false });
