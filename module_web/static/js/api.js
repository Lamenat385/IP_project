// Small API/UI helpers shared by all dashboard tabs.

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export async function api(method, path, body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch (err) {
    throw new ApiError(`Сервер недоступен: ${err.message}`, 0);
  }
  const raw = await response.text();
  let data = null;
  if (raw) {
    try {
      data = JSON.parse(raw);
    } catch {
      data = { error: raw.slice(0, 500) };
    }
  }
  if (!response.ok) {
    const message = (data && data.error) || `HTTP ${response.status} ${response.statusText}`;
    throw new ApiError(message, response.status);
  }
  return data;
}

export function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function qs(selector, root = document) {
  const node = root.querySelector(selector);
  if (!node) throw new Error(`Element not found: ${selector}`);
  return node;
}

export function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === false || value === null || value === undefined) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "html") node.innerHTML = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of Array.isArray(children) ? children : [children]) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

export function toast(message, type = "info", timeout = 4200) {
  const root = document.getElementById("toast-root");
  if (!root) return;
  const item = document.createElement("div");
  item.className = `toast toast-${type}`;
  const icon = type === "success" ? "✓" : type === "error" ? "!" : "i";
  item.innerHTML = `<span class="toast-icon">${icon}</span><span class="toast-text">${esc(message)}</span>`;
  root.appendChild(item);
  requestAnimationFrame(() => item.classList.add("show"));
  const remove = () => {
    item.classList.remove("show");
    setTimeout(() => item.remove(), 220);
  };
  item.addEventListener("click", remove);
  setTimeout(remove, timeout);
}

export function formatNumber(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return "0";
  return num.toLocaleString("ru-RU");
}

export function formatBytes(bytes) {
  const num = Number(bytes) || 0;
  if (num < 1024) return `${num} Б`;
  const units = ["КБ", "МБ", "ГБ", "ТБ"];
  let value = num;
  let index = -1;
  do {
    value /= 1024;
    index += 1;
  } while (value >= 1024 && index < units.length - 1);
  const digits = value >= 100 ? 0 : value >= 10 ? 1 : 2;
  return `${value.toFixed(digits)} ${units[index]}`;
}

export function formatPercent(value, digits = 1) {
  const num = Number(value);
  if (!Number.isFinite(num)) return "0%";
  return `${num.toFixed(digits).replace(".", ",")}%`;
}

export function formatDateTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) return "—";
  const total = Number(seconds);
  if (total < 1) return `${Math.round(total * 1000)} мс`;
  if (total < 60) return `${total.toFixed(1)} с`;
  const minutes = Math.floor(total / 60);
  const rest = Math.round(total - minutes * 60);
  if (minutes < 60) return `${minutes} мин ${rest} с`;
  const hours = Math.floor(minutes / 60);
  return `${hours} ч ${minutes % 60} мин`;
}

export function shortText(text, max = 80) {
  const value = String(text ?? "").replace(/\s+/g, " ").trim();
  return value.length > max ? `${value.slice(0, max - 1)}…` : value;
}

export function shortUid(uid) {
  return String(uid || "").slice(0, 10);
}

export const LABEL_ORDER = ["факт", "закон", "умение"];
export const LABEL_COLORS = {
  "факт": "#38bdf8",
  "закон": "#a78bfa",
  "умение": "#34d399",
};
export const EXTRA_COLORS = ["#f59e0b", "#f472b6", "#22d3ee", "#84cc16", "#fb7185", "#60a5fa"];
export const COLORS = {
  accent: "#6ea8fe",
  accent2: "#22d3ee",
  green: "#34d399",
  amber: "#fbbf24",
  red: "#f87171",
  purple: "#a78bfa",
  muted: "#64748b",
};

export function labelColor(label) {
  if (LABEL_COLORS[label]) return LABEL_COLORS[label];
  const idx = Math.max(0, LABEL_ORDER.indexOf(label));
  return EXTRA_COLORS[idx % EXTRA_COLORS.length];
}

export function labelBadge(label) {
  const cls = label === "факт" ? "badge-fact" : label === "закон" ? "badge-law" : label === "умение" ? "badge-skill" : "badge-muted";
  return `<span class="badge label-badge ${cls}"><span class="dot" style="background:${labelColor(label)}"></span>${esc(label || "—")}</span>`;
}

export function statusBadge(status, labels = {}) {
  const map = {
    queued: ["badge-muted", "в очереди"],
    running: ["badge-info", "выполняется"],
    succeeded: ["badge-ok", "успешно"],
    failed: ["badge-error", "ошибка"],
    cancelled: ["badge-warn", "остановлено"],
    interrupted: ["badge-warn", "прервано"],
    skipped: ["badge-muted", "пропущен"],
  };
  if (labels[status]) {
    const pair = labels[status];
    const cls = Array.isArray(pair) ? pair[0] : pair;
    const text = Array.isArray(pair) ? pair[1] : status;
    return `<span class="badge ${cls}">${esc(text)}</span>`;
  }
  const [cls, text] = map[status] || ["badge-muted", status || "—"];
  return `<span class="badge ${cls}">${esc(text)}</span>`;
}

export function debounce(fn, wait = 300) {
  let timer = null;
  const wrapped = (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
  wrapped.cancel = () => clearTimeout(timer);
  return wrapped;
}

export function openModal(title, bodyHtml, options = {}) {
  const root = document.getElementById("modal-root");
  if (!root) return;
  root.innerHTML = `
    <div class="modal-backdrop" data-modal-close="1"></div>
    <div class="modal-dialog" role="dialog" aria-modal="true" aria-label="${esc(title)}">
      <header class="modal-head">
        <h3>${esc(title)}</h3>
        <button class="icon-btn modal-close" data-modal-close="1" title="Закрыть">✕</button>
      </header>
      <div class="modal-body">${bodyHtml}</div>
    </div>`;
  root.classList.remove("hidden");
  document.body.classList.add("modal-open");
  const close = () => {
    root.classList.add("hidden");
    root.innerHTML = "";
    document.body.classList.remove("modal-open");
    document.removeEventListener("keydown", onKey);
  };
  const onKey = (event) => {
    if (event.key === "Escape") close();
  };
  document.addEventListener("keydown", onKey);
  root.querySelectorAll("[data-modal-close]").forEach((node) => node.addEventListener("click", close));
  if (typeof options.onMount === "function") options.onMount(root.querySelector(".modal-body"), close);
  return close;
}

export function emptyState(title, text = "") {
  return `<div class="empty"><div class="empty-title">${esc(title)}</div>${text ? `<div class="empty-text">${esc(text)}</div>` : ""}</div>`;
}

export function bytesShort(size) {
  return formatBytes(size);
}
