// Schema-driven settings forms (essential fields + one collapsed "advanced"
// section) and compact preset controls.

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
  const changeListeners = [];
  let controls = new Map();
  let advancedOpen = false;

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

  function buildGroup(group) {
    const section = document.createElement("section");
    section.className = "form-group";
    section.dataset.group = group.id || "";
    const head = document.createElement("div");
    head.className = "form-group-head";
    head.innerHTML = `<h4>${esc(group.title)}</h4>`;
    section.appendChild(head);
    const grid = document.createElement("div");
    grid.className = "fields-grid";
    for (const field of group.fields || []) {
      const built = makeField(field);
      controls.set(field.key, built.sync);
      built.sync(values[field.key]);
      grid.appendChild(built.wrap);
    }
    section.appendChild(grid);
    return section;
  }

  function render() {
    container.innerHTML = "";
    controls = new Map();
    const basicGroups = [];
    const advancedGroups = [];
    for (const group of schema.groups || []) {
      const basicFields = [];
      const advancedFields = [];
      for (const field of group.fields || []) {
        if (group.advanced || field.advanced) advancedFields.push(field);
        else basicFields.push(field);
      }
      if (basicFields.length) basicGroups.push({ ...group, fields: basicFields });
      if (advancedFields.length) advancedGroups.push({ ...group, fields: advancedFields });
    }

    for (const group of basicGroups) {
      container.appendChild(buildGroup(group));
    }

    if (advancedGroups.length) {
      const count = advancedGroups.reduce((sum, group) => sum + group.fields.length, 0);
      const details = document.createElement("details");
      details.className = "form-advanced-panel";
      details.open = advancedOpen;
      details.addEventListener("toggle", () => { advancedOpen = details.open; });
      const summary = document.createElement("summary");
      summary.className = "advanced-summary";
      summary.innerHTML = `<span>Дополнительные настройки</span><span class="summary-hint">${count} параметров</span>`;
      details.appendChild(summary);
      const content = document.createElement("div");
      content.className = "form-advanced-content";
      for (const group of advancedGroups) content.appendChild(buildGroup(group));
      details.appendChild(content);
      container.appendChild(details);
    }
  }

  function syncAll() {
    for (const [key, sync] of controls.entries()) sync(values[key]);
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
      syncAll();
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
  const selectId = `preset-select-${scope}`;
  container.innerHTML = `
    <div class="preset-panel">
      <div class="preset-row">
        <label class="preset-label" for="${esc(selectId)}">Пресет</label>
        <select id="${esc(selectId)}" class="input input-sm preset-select">
          <option value="">Выберите готовый набор…</option>
        </select>
        <button type="button" class="btn small ghost preset-save-toggle" title="Сохранить текущие настройки под своим именем">Сохранить свой</button>
        <button type="button" class="btn small ghost danger-text preset-delete hidden">Удалить</button>
        <span class="spacer"></span>
        <button type="button" class="btn small ghost preset-reset" title="Вернуть значения по умолчанию">Сбросить</button>
      </div>
      <div class="preset-save-row hidden">
        <input type="text" class="input input-sm preset-name" placeholder="Название пресета" maxlength="80" aria-label="Название пресета">
        <button type="button" class="btn small primary preset-save-confirm">Сохранить</button>
        <button type="button" class="btn small ghost preset-save-cancel">Отмена</button>
      </div>
    </div>`;

  const select = container.querySelector(".preset-select");
  const deleteBtn = container.querySelector(".preset-delete");
  const saveToggle = container.querySelector(".preset-save-toggle");
  const saveRow = container.querySelector(".preset-save-row");
  const nameInput = container.querySelector(".preset-name");
  const saveConfirm = container.querySelector(".preset-save-confirm");
  const saveCancel = container.querySelector(".preset-save-cancel");
  let saved = {};

  function renderOptions(selected = "") {
    const builtinOptions = (schema.presets || []).map((preset) =>
      `<option value="builtin:${esc(preset.id)}">${esc(preset.label)}</option>`
    ).join("");
    const savedNames = Object.keys(saved).sort((a, b) => a.localeCompare(b, "ru"));
    const savedOptions = savedNames.map((name) =>
      `<option value="saved:${esc(name)}">${esc(name)}</option>`
    ).join("");
    select.innerHTML = `
      <option value="">Выберите готовый набор…</option>
      <optgroup label="Встроенные">${builtinOptions}</optgroup>
      ${savedNames.length ? `<optgroup label="Мои пресеты">${savedOptions}</optgroup>` : ""}`;
    if (selected && [...select.options].some((option) => option.value === selected)) {
      select.value = selected;
    } else {
      select.value = selected || "";
    }
    updateDelete();
  }

  function updateDelete() {
    deleteBtn.classList.toggle("hidden", !select.value.startsWith("saved:"));
  }

  async function loadSaved() {
    try {
      const data = await api("GET", `/api/presets?scope=${encodeURIComponent(scope)}`);
      saved = data.presets || {};
    } catch (err) {
      saved = {};
      console.warn("preset load failed", err);
    }
    renderOptions("");
  }

  function openSaveRow() {
    saveRow.classList.remove("hidden");
    saveToggle.classList.add("hidden");
    nameInput.value = "";
    nameInput.focus();
  }

  function closeSaveRow() {
    saveRow.classList.add("hidden");
    saveToggle.classList.remove("hidden");
  }

  select.addEventListener("change", () => {
    const value = select.value;
    updateDelete();
    if (value.startsWith("builtin:")) {
      const id = value.slice("builtin:".length);
      const preset = (schema.presets || []).find((item) => item.id === id);
      if (preset) {
        controller.applyPreset(preset.values || {});
        toast(`Применён пресет «${preset.label}»`, "info", 2000);
      }
    } else if (value.startsWith("saved:")) {
      const name = value.slice("saved:".length);
      if (saved[name]) {
        controller.applyPreset(saved[name]);
        toast(`Применён пресет «${name}»`, "info", 2000);
      }
    }
  });

  saveToggle.addEventListener("click", openSaveRow);
  saveCancel.addEventListener("click", closeSaveRow);
  nameInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      saveConfirm.click();
    } else if (event.key === "Escape") {
      closeSaveRow();
    }
  });
  saveConfirm.addEventListener("click", async () => {
    const name = nameInput.value.trim();
    if (!name) {
      toast("Укажите название пресета", "error");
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
      renderOptions(`saved:${name}`);
      closeSaveRow();
      toast(`Пресет «${name}» сохранён`, "success");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  deleteBtn.addEventListener("click", async () => {
    if (!select.value.startsWith("saved:")) return;
    const name = select.value.slice("saved:".length);
    if (!window.confirm(`Удалить сохранённый пресет «${name}»?`)) return;
    try {
      const data = await api(
        "DELETE",
        `/api/presets?scope=${encodeURIComponent(scope)}&name=${encodeURIComponent(name)}`
      );
      saved = data.presets || {};
      renderOptions("");
      toast(`Пресет «${name}» удалён`, "info");
    } catch (err) {
      toast(err.message, "error");
    }
  });

  container.querySelector(".preset-reset").addEventListener("click", () => {
    controller.reset();
    select.value = "";
    updateDelete();
    toast("Настройки сброшены к значениям по умолчанию", "info", 2000);
  });

  // Editing any field manually means the selected preset no longer matches.
  controller.onChange(() => {
    if (select.value) {
      select.value = "";
      updateDelete();
    }
  });

  loadSaved();
  return { reload: loadSaved };
}
