// Schema-driven settings forms and preset controls.

import { api, esc, toast } from "./api.js";

function clone(value) {
  return JSON.parse(JSON.stringify(value ?? null));
}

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

export function createFormController(container, schema, initialValues = null) {
  const values = { ...clone(schema.defaults), ...clone(initialValues || {}) };
  const openGroups = new Set();
  const changeListeners = [];
  let controls = new Map();

  function replaceValues(next) {
    const source = { ...clone(schema.defaults), ...clone(next || {}) };
    for (const key of Object.keys(values)) {
      if (!(key in source)) delete values[key];
    }
    for (const [key, value] of Object.entries(source)) {
      values[key] = value;
    }
  }

  function emit(key, oldValue) {
    for (const listener of [...changeListeners]) {
      try {
        listener(key, values[key], oldValue);
      } catch (err) {
        console.error("form change listener failed", err);
      }
    }
  }

  function syncControls() {
    for (const [key, sync] of controls.entries()) sync(values[key]);
  }

  function setValue(key, value, options = {}) {
    const old = values[key];
    values[key] = value;
    const sync = controls.get(key);
    if (sync) sync(value);
    if (!options.silent) emit(key, old);
  }

  function makeField(field) {
    const wrap = document.createElement("div");
    wrap.className = `field field-${field.type}${field.type === "list" ? " field-wide" : ""}`;
    const id = `${schema.scope}-${field.key}`;
    let input;
    let sync;

    if (field.type === "bool") {
      wrap.classList.add("field-bool");
      wrap.innerHTML = `
        <label class="switch-field" for="${esc(id)}">
          <input type="checkbox" id="${esc(id)}" data-key="${esc(field.key)}" class="switch-input">
          <span class="switch-track"><span class="switch-thumb"></span></span>
          <span class="switch-text">${esc(field.label)}</span>
        </label>
        ${field.help ? `<div class="field-help">${esc(field.help)}</div>` : ""}`;
      input = wrap.querySelector("input");
      sync = (value) => { input.checked = Boolean(value); };
      input.addEventListener("change", () => {
        setValue(field.key, input.checked);
      });
    } else if (field.type === "select") {
      wrap.innerHTML = `
        <label class="field-label" for="${esc(id)}">${esc(field.label)}</label>
        <select id="${esc(id)}" data-key="${esc(field.key)}" class="input">
          ${(field.options || []).map((option) => `<option value="${esc(option.value)}">${esc(option.label)}</option>`).join("")}
        </select>
        ${field.help ? `<div class="field-help">${esc(field.help)}</div>` : ""}`;
      input = wrap.querySelector("select");
      sync = (value) => { input.value = value === null || value === undefined ? "" : String(value); };
      input.addEventListener("change", () => setValue(field.key, input.value));
    } else if (field.type === "list") {
      wrap.innerHTML = `
        <label class="field-label" for="${esc(id)}">${esc(field.label)}</label>
        <textarea id="${esc(id)}" data-key="${esc(field.key)}" class="input textarea" rows="${field.rows || 3}" placeholder="${esc(field.placeholder || "")}" spellcheck="false"></textarea>
        ${field.help ? `<div class="field-help">${esc(field.help)}</div>` : ""}`;
      input = wrap.querySelector("textarea");
      sync = (value) => {
        const text = Array.isArray(value) ? value.join("\n") : String(value || "");
        input.value = text;
      };
      input.addEventListener("input", () => setValue(field.key, parseLines(input.value)));
    } else if (field.type === "int" || field.type === "float") {
      const step = field.step !== undefined ? field.step : (field.type === "int" ? 1 : 0.1);
      const attrs = [
        `type="number"`,
        `id="${esc(id)}"`,
        `data-key="${esc(field.key)}"`,
        `class="input"`,
        `step="${esc(step)}"`,
        field.min !== undefined ? `min="${esc(field.min)}"` : "",
        field.max !== undefined ? `max="${esc(field.max)}"` : "",
        field.placeholder ? `placeholder="${esc(field.placeholder)}"` : "",
      ].filter(Boolean).join(" ");
      wrap.innerHTML = `
        <label class="field-label" for="${esc(id)}">${esc(field.label)}</label>
        <div class="input-wrap">
          <input ${attrs}>
          ${field.unit ? `<span class="input-unit">${esc(field.unit)}</span>` : ""}
        </div>
        ${field.help ? `<div class="field-help">${esc(field.help)}</div>` : ""}`;
      input = wrap.querySelector("input");
      sync = (value) => {
        input.value = value === null || value === undefined ? "" : String(value);
      };
      input.addEventListener("input", () => {
        const raw = input.value.trim();
        if (raw === "") {
          setValue(field.key, field.nullable ? null : "");
          return;
        }
        const num = Number(raw);
        setValue(field.key, Number.isFinite(num) ? num : raw);
      });
    } else {
      const optional = field.nullable ? " (необязательно)" : "";
      wrap.innerHTML = `
        <label class="field-label" for="${esc(id)}">${esc(field.label)}${esc(optional)}</label>
        <input type="text" id="${esc(id)}" data-key="${esc(field.key)}" class="input" placeholder="${esc(field.placeholder || "")}" spellcheck="false" autocomplete="off">
        ${field.help ? `<div class="field-help">${esc(field.help)}</div>` : ""}`;
      input = wrap.querySelector("input");
      sync = (value) => { input.value = value === null || value === undefined ? "" : String(value); };
      input.addEventListener("input", () => setValue(field.key, input.value));
    }
    return { wrap, input, sync };
  }

  function render() {
    container.innerHTML = "";
    controls = new Map();
    for (const group of schema.groups || []) {
      const groupNode = document.createElement(group.advanced ? "details" : "section");
      groupNode.className = `form-group${group.advanced ? " form-group-advanced" : ""}`;
      groupNode.dataset.group = group.id || "";
      if (group.advanced) {
        if (openGroups.has(group.id)) groupNode.open = true;
        groupNode.addEventListener("toggle", () => {
          if (groupNode.open) openGroups.add(group.id);
          else openGroups.delete(group.id);
        });
        const summary = document.createElement("summary");
        summary.className = "form-group-summary";
        summary.innerHTML = `<span>${esc(group.title)}</span><span class="summary-hint">развернуть</span>`;
        groupNode.appendChild(summary);
      } else {
        const head = document.createElement("div");
        head.className = "form-group-head";
        head.innerHTML = `<h4>${esc(group.title)}</h4>`;
        groupNode.appendChild(head);
      }
      const grid = document.createElement("div");
      grid.className = "fields-grid";
      for (const field of group.fields || []) {
        const built = makeField(field);
        controls.set(field.key, built.sync);
        built.sync(values[field.key]);
        grid.appendChild(built.wrap);
      }
      groupNode.appendChild(grid);
      container.appendChild(groupNode);
    }
  }

  render();

  return {
    schema,
    get values() { return values; },
    get container() { return container; },
    render,
    setValue,
    replaceValues(next) {
      replaceValues(next);
      render();
    },
    applyPreset(presetValues) {
      const merged = { ...clone(schema.defaults), ...clone(presetValues || {}) };
      replaceValues(merged);
      render();
    },
    reset() {
      replaceValues(clone(schema.defaults));
      render();
    },
    setValues(partial) {
      for (const [key, value] of Object.entries(partial || {})) {
        if (key in values) values[key] = clone(value);
      }
      syncControls();
    },
    onChange(listener) {
      changeListeners.push(listener);
      return () => {
        const index = changeListeners.indexOf(listener);
        if (index >= 0) changeListeners.splice(index, 1);
      };
    },
    snapshot() {
      return clone(values);
    },
  };
}

export function mountPresetBar(container, scope, schema, controller) {
  container.innerHTML = `
    <div class="preset-panel">
      <div class="preset-row">
        <span class="preset-label">Пресеты</span>
        ${(schema.presets || []).map((preset) => `
          <button type="button" class="chip-btn" data-builtin="${esc(preset.id)}" title="${esc(preset.description || "")}">${esc(preset.label)}</button>
        `).join("")}
        <button type="button" class="chip-btn ghost-chip" data-reset="1" title="Вернуть значения по умолчанию">Сбросить</button>
      </div>
      <div class="preset-row preset-saved-row">
        <select class="input input-sm preset-select" aria-label="Сохранённые пресеты">
          <option value="">Сохранённые пресеты…</option>
        </select>
        <button type="button" class="btn small ghost preset-apply" disabled>Применить</button>
        <span class="preset-sep"></span>
        <input type="text" class="input input-sm preset-name" placeholder="Имя своего пресета" maxlength="80" aria-label="Имя пресета">
        <button type="button" class="btn small ghost preset-save">Сохранить</button>
        <button type="button" class="btn small ghost danger-text preset-delete hidden">Удалить</button>
      </div>
    </div>`;

  const select = container.querySelector(".preset-select");
  const applyBtn = container.querySelector(".preset-apply");
  const deleteBtn = container.querySelector(".preset-delete");
  const nameInput = container.querySelector(".preset-name");
  const saveBtn = container.querySelector(".preset-save");
  let saved = {};

  function updateSavedControls() {
    const current = select.value;
    select.innerHTML = `<option value="">Сохранённые пресеты…</option>` +
      Object.keys(saved).sort((a, b) => a.localeCompare(b, "ru")).map((name) =>
        `<option value="${esc(name)}">${esc(name)}</option>`
      ).join("");
    if (current && current in saved) select.value = current;
    const hasSelection = Boolean(select.value);
    applyBtn.disabled = !hasSelection;
    deleteBtn.classList.toggle("hidden", !hasSelection);
  }

  async function loadSaved() {
    try {
      const data = await api("GET", `/api/presets?scope=${encodeURIComponent(scope)}`);
      saved = data.presets || {};
    } catch (err) {
      saved = {};
      console.warn("preset load failed", err);
    }
    updateSavedControls();
  }

  container.addEventListener("click", async (event) => {
    const builtinBtn = event.target.closest("[data-builtin]");
    if (builtinBtn) {
      const preset = (schema.presets || []).find((item) => item.id === builtinBtn.dataset.builtin);
      if (preset) {
        controller.applyPreset(preset.values || {});
        toast(`Применён пресет «${preset.label}»`, "info", 2200);
      }
      return;
    }
    if (event.target.closest("[data-reset]")) {
      controller.reset();
      toast("Настройки сброшены к значениям по умолчанию", "info", 2200);
      return;
    }
    if (event.target.closest(".preset-save")) {
      const name = nameInput.value.trim();
      if (!name) {
        toast("Укажите имя пресета", "error");
        nameInput.focus();
        return;
      }
      try {
        const data = await api("POST", "/api/presets", {
          scope,
          name,
          values: controller.snapshot(),
        });
        saved = data.presets || {};
        select.value = name;
        updateSavedControls();
        toast(`Пресет «${name}» сохранён`, "success");
      } catch (err) {
        toast(err.message, "error");
      }
      return;
    }
    if (event.target.closest(".preset-apply")) {
      const name = select.value;
      if (name && saved[name]) {
        controller.applyPreset(saved[name]);
        toast(`Применён пресет «${name}»`, "info", 2200);
      }
      return;
    }
    if (event.target.closest(".preset-delete")) {
      const name = select.value;
      if (!name) return;
      if (!window.confirm(`Удалить сохранённый пресет «${name}»?`)) return;
      try {
        const data = await api(
          "DELETE",
          `/api/presets?scope=${encodeURIComponent(scope)}&name=${encodeURIComponent(name)}`
        );
        saved = data.presets || {};
        select.value = "";
        updateSavedControls();
        toast(`Пресет «${name}» удалён`, "info");
      } catch (err) {
        toast(err.message, "error");
      }
    }
  });

  select.addEventListener("change", updateSavedControls);
  loadSaved();
  return { reload: loadSaved };
}
