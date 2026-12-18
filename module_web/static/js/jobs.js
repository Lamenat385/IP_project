// Job console: recent jobs, live log tail, cancel button, finish callbacks.

import {
  api,
  esc,
  formatDateTime,
  formatDuration,
  statusBadge,
  toast,
} from "./api.js";

const ACTIVE = new Set(["queued", "running"]);
const JOB_STATUS_TEXT = {
  queued: "в очереди",
  running: "выполняется",
  succeeded: "успешно",
  failed: "ошибка",
  cancelled: "остановлено",
  interrupted: "прервано",
};
const STEP_STATUS_LABELS = {
  queued: ["badge-muted", "ожидает"],
  running: ["badge-info", "выполняется"],
  succeeded: ["badge-ok", "готово"],
  failed: ["badge-error", "ошибка"],
  cancelled: ["badge-warn", "отменён"],
  skipped: ["badge-muted", "пропущен"],
  interrupted: ["badge-warn", "прерван"],
};

function jobStatusBadge(status) {
  return statusBadge(status);
}

function stepStatusBadge(status) {
  const pair = STEP_STATUS_LABELS[status] || ["badge-muted", status || "—"];
  return `<span class="badge ${pair[0]}">${esc(pair[1])}</span>`;
}

function elapsedSeconds(job) {
  if (job.duration_s !== null && job.duration_s !== undefined) return Number(job.duration_s);
  if (!job.started_at) return null;
  const start = new Date(job.started_at).getTime();
  if (Number.isNaN(start)) return null;
  const end = job.finished_at ? new Date(job.finished_at).getTime() : Date.now();
  return Math.max(0, (end - start) / 1000);
}

export class JobConsole {
  constructor({ container, tab, onFinished = null, onStarted = null, onActiveChange = null }) {
    this.container = container;
    this.tab = tab;
    this.onFinished = onFinished;
    this.onStarted = onStarted;
    this.onActiveChange = onActiveChange;
    this.activeReported = false;
    this.currentId = null;
    this.job = null;
    this.timer = null;
    this.pollToken = 0;
    this.trackedActiveId = null;
    this.history = [];
    this.renderShell();
    this.refreshHistory({ autoSelect: true });
  }

  setActive(active) {
    const value = Boolean(active);
    const changed = this.activeReported !== value;
    this.activeReported = value;
    this.historySelect.disabled = value;
    if (changed && typeof this.onActiveChange === "function") {
      try {
        this.onActiveChange(value);
      } catch (err) {
        console.error("job active callback failed", err);
      }
    }
  }

  renderShell() {
    this.container.innerHTML = `
      <div class="job-console job-empty">
        <div class="job-placeholder">Заданий пока не было — запустите действие, и здесь появится лог.</div>
        <div class="job-head">
          <div class="job-head-main">
            <span class="job-title">Задание</span>
            <span class="job-label"></span>
          </div>
          <div class="job-head-meta">
            <span class="job-status-slot"></span>
            <span class="job-elapsed"></span>
          </div>
        </div>
        <div class="job-controls">
          <select class="input input-sm job-history" aria-label="История заданий">
            <option value="">Нет заданий</option>
          </select>
          <button type="button" class="btn small ghost job-cancel hidden">Остановить</button>
        </div>
        <div class="job-steps"></div>
        <details class="job-command hidden">
          <summary>Команда запуска</summary>
          <pre class="job-command-text"></pre>
        </details>
        <pre class="job-log" aria-live="polite"></pre>
        <div class="job-foot"></div>
      </div>`;

    this.rootEl = this.container.querySelector(".job-console");
    this.labelEl = this.container.querySelector(".job-label");
    this.statusSlot = this.container.querySelector(".job-status-slot");
    this.elapsedEl = this.container.querySelector(".job-elapsed");
    this.historySelect = this.container.querySelector(".job-history");
    this.cancelBtn = this.container.querySelector(".job-cancel");
    this.stepsEl = this.container.querySelector(".job-steps");
    this.commandDetails = this.container.querySelector(".job-command");
    this.commandText = this.container.querySelector(".job-command-text");
    this.logEl = this.container.querySelector(".job-log");
    this.footEl = this.container.querySelector(".job-foot");

    this.historySelect.addEventListener("change", () => {
      const id = this.historySelect.value;
      if (id) this.selectJob(id, { trackActive: true });
    });
    this.cancelBtn.addEventListener("click", () => this.cancelCurrent());
  }

  async refreshHistory({ autoSelect = false } = {}) {
    try {
      const data = await api("GET", `/api/jobs?tab=${encodeURIComponent(this.tab)}&limit=25`);
      this.history = data.jobs || [];
    } catch (err) {
      this.history = [];
      console.warn("jobs history failed", err);
    }
    const current = this.currentId || "";
    this.historySelect.innerHTML = this.history.length
      ? this.history.map((job) => {
          const when = formatDateTime(job.created_at);
          const statusText = JOB_STATUS_TEXT[job.status] || job.status;
          return `<option value="${esc(job.id)}">${esc(when)} · ${esc(job.label)} · ${esc(statusText)}</option>`;
        }).join("")
      : `<option value="">Заданий пока не было</option>`;
    if (current && this.history.some((job) => job.id === current)) {
      this.historySelect.value = current;
    } else if (this.history.length) {
      this.historySelect.value = this.history[0].id;
    }
    if (this.history.length) {
      this.rootEl.classList.remove("job-empty");
    } else if (!this.currentId) {
      this.rootEl.classList.add("job-empty");
    }
    if (autoSelect && !this.currentId && this.history.length) {
      const latest = this.history[0];
      this.selectJob(latest.id, { trackActive: ACTIVE.has(latest.status) });
    } else if (!this.currentId) {
      this.setActive(false);
    }
  }

  track(job) {
    if (!job || !job.id) return;
    this.currentId = job.id;
    this.job = job;
    this.rootEl.classList.remove("job-empty");
    this.renderJob({ ...job, log_tail: "" });
    this.pollToken += 1;
    const token = this.pollToken;
    if (ACTIVE.has(job.status)) {
      this.trackedActiveId = job.id;
      this.setActive(true);
      this.startPolling(job.id, token);
    } else {
      this.setActive(false);
      this.fetchOnce(job.id, token);
    }
    this.refreshHistory();
  }

  selectJob(id, { trackActive = false } = {}) {
    this.currentId = id;
    this.job = null;
    this.pollToken += 1;
    const token = this.pollToken;
    const summary = this.history.find((item) => item.id === id);
    if (summary) this.renderJob({ ...summary, log_tail: "" });
    if (trackActive && summary && ACTIVE.has(summary.status)) {
      this.trackedActiveId = id;
      this.setActive(true);
    } else if (summary && !ACTIVE.has(summary.status) && !this.trackedActiveId) {
      this.setActive(false);
    }
    if (summary && ACTIVE.has(summary.status)) {
      this.startPolling(id, token);
    } else {
      this.fetchOnce(id, token);
    }
  }

  async fetchOnce(id, token) {
    try {
      const data = await api("GET", `/api/jobs/${encodeURIComponent(id)}?tail=600`);
      if (token !== this.pollToken) return null;
      this.job = data.job;
      this.renderJob(data.job);
      return data.job;
    } catch (err) {
      if (token !== this.pollToken) return null;
      this.renderError(err.message);
      return null;
    }
  }

  startPolling(id, token) {
    if (this.timer) clearTimeout(this.timer);
    const tick = async () => {
      if (token !== this.pollToken) return;
      const job = await this.fetchOnce(id, token);
      if (!job || token !== this.pollToken) return;
      if (ACTIVE.has(job.status)) {
        this.timer = setTimeout(tick, 700);
        return;
      }
      this.timer = null;
      if (this.trackedActiveId === job.id) {
        await this.handleActiveFinished(job);
      } else {
        this.refreshHistory();
      }
    };
    this.timer = setTimeout(tick, 60);
  }

  async handleActiveFinished(job) {
    if (!job || this.trackedActiveId !== job.id) return;
    this.trackedActiveId = null;
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    this.pollToken += 1;
    this.setActive(false);
    this.refreshHistory();
    if (typeof this.onFinished === "function") {
      try {
        await this.onFinished(job);
      } catch (err) {
        console.error("job finish callback failed", err);
      }
    }
  }

  async cancelCurrent() {
    if (!this.currentId) return;
    this.cancelBtn.disabled = true;
    try {
      const data = await api("POST", `/api/jobs/${encodeURIComponent(this.currentId)}/cancel`);
      toast("Запрошена остановка задания", "info");
      if (data && data.job) {
        this.renderJob({ ...this.job, ...data.job, log_tail: this.job?.log_tail || "" });
        if (!ACTIVE.has(data.job.status)) {
          await this.handleActiveFinished({ ...this.job, ...data.job });
        }
      }
    } catch (err) {
      toast(err.message, "error");
    } finally {
      this.cancelBtn.disabled = false;
    }
  }

  renderError(message) {
    this.rootEl.classList.remove("job-empty");
    this.setActive(false);
    this.labelEl.textContent = "—";
    this.statusSlot.innerHTML = `<span class="badge badge-error">ошибка</span>`;
    this.elapsedEl.textContent = "";
    this.cancelBtn.classList.add("hidden");
    this.logEl.textContent = `Не удалось получить состояние задания: ${message}`;
    this.footEl.textContent = "";
  }

  renderJob(job) {
    if (!job) return;
    this.job = job;
    this.rootEl.classList.remove("job-empty");
    const active = ACTIVE.has(job.status);
    this.labelEl.textContent = job.label || job.id;
    this.labelEl.title = `${job.id}${job.created_at ? ` · создано ${formatDateTime(job.created_at)}` : ""}`;
    this.statusSlot.innerHTML = jobStatusBadge(job.status);
    const elapsed = elapsedSeconds(job);
    this.elapsedEl.textContent = elapsed === null ? "" : formatDuration(elapsed);
    this.cancelBtn.classList.toggle("hidden", !active);
    this.cancelBtn.disabled = false;

    // history select sync
    if (job.id && [...this.historySelect.options].some((option) => option.value === job.id)) {
      this.historySelect.value = job.id;
    }

    const steps = job.steps || [];
    if (steps.length) {
      this.stepsEl.innerHTML = steps.map((step, index) => `
        <div class="job-step ${esc(step.status || "")}">
          <span class="job-step-index">${index + 1}</span>
          <span class="job-step-name" title="${esc(step.display || step.name)}">${esc(step.name || "")}</span>
          ${stepStatusBadge(step.status)}
          ${step.returncode !== null && step.returncode !== undefined && step.returncode !== 0 ? `<span class="job-step-rc">код ${esc(step.returncode)}</span>` : ""}
        </div>`).join("");
    } else {
      this.stepsEl.innerHTML = "";
    }

    const commands = steps.map((step) => step.display).filter(Boolean);
    if (commands.length) {
      this.commandDetails.classList.remove("hidden");
      this.commandText.textContent = commands.join("\n\n");
    } else {
      this.commandDetails.classList.add("hidden");
    }

    const logText = job.log_tail || "";
    const nearBottom = this.logEl.scrollHeight - this.logEl.scrollTop - this.logEl.clientHeight < 90;
    const nextText = logText || (active ? "Задание запущено, ожидание вывода…" : "Вывод пуст.");
    if (this.logEl.textContent !== nextText) {
      this.logEl.textContent = nextText;
      if (nearBottom || active) this.logEl.scrollTop = this.logEl.scrollHeight;
    }

    let foot = "";
    if (job.finished_at) foot += `создано ${formatDateTime(job.created_at)} · завершено ${formatDateTime(job.finished_at)}`;
    else if (job.created_at) foot += `создано ${formatDateTime(job.created_at)}`;
    if (job.returncode !== null && job.returncode !== undefined && job.returncode !== 0) {
      foot += ` · код выхода ${job.returncode}`;
    }
    if (job.error) foot += ` · ${job.error}`;
    this.footEl.textContent = foot;
  }
}
