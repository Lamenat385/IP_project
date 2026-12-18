// Dependency-free SVG/HTML charts for the analytics tab.

import { esc, formatNumber, labelColor } from "./api.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined) continue;
    node.setAttribute(key, String(value));
  }
  return node;
}

function clear(node) {
  if (node) node.innerHTML = "";
  return node;
}

function truncateLabel(text, maxChars) {
  const value = String(text ?? "");
  if (value.length <= maxChars) return value;
  return `${value.slice(0, Math.max(1, maxChars - 1))}…`;
}

// --------------------------------------------------------------------------- //
// Donut
// --------------------------------------------------------------------------- //
export function renderDonut(container, items, options = {}) {
  if (!container) return;
  clear(container);
  const total = items.reduce((sum, item) => sum + Number(item.count || 0), 0);
  const size = options.size || 220;
  const stroke = options.stroke || 24;
  const radius = (size - stroke) / 2 - 4;
  const cx = size / 2;
  const cy = size / 2;
  const circumference = 2 * Math.PI * radius;
  const svg = svgEl("svg", {
    viewBox: `0 0 ${size} ${size}`,
    class: "donut-svg",
    role: "img",
    "aria-label": options.ariaLabel || "Круговая диаграмма",
  });

  if (total <= 0) {
    svg.appendChild(
      svgEl("circle", {
        cx, cy, r: radius, fill: "none",
        stroke: "rgba(148,163,184,0.18)", "stroke-width": stroke,
      })
    );
  } else {
    let offset = 0;
    for (const item of items) {
      const value = Number(item.count || 0);
      if (value <= 0) continue;
      const fraction = value / total;
      const length = fraction * circumference;
      const color = item.color || labelColor(item.label);
      const circle = svgEl("circle", {
        cx, cy, r: radius, fill: "none",
        stroke: color,
        "stroke-width": stroke,
        "stroke-dasharray": `${Math.max(0, length - 1.5)} ${circumference - Math.max(0, length - 1.5)}`,
        "stroke-dashoffset": -offset,
        transform: `rotate(-90 ${cx} ${cy})`,
        class: "donut-seg",
      });
      const title = svgEl("title");
      title.textContent = `${item.label}: ${formatNumber(value)} (${(fraction * 100).toFixed(1)}%)`;
      circle.appendChild(title);
      svg.appendChild(circle);
      offset += length;
    }
  }

  const valueText = svgEl("text", {
    x: cx, y: cy + 2, "text-anchor": "middle", class: "donut-value",
  });
  valueText.textContent = formatNumber(options.centerValue ?? total);
  svg.appendChild(valueText);
  const labelText = svgEl("text", {
    x: cx, y: cy + 22, "text-anchor": "middle", class: "donut-label",
  });
  labelText.textContent = options.centerLabel || "всего";
  svg.appendChild(labelText);
  container.appendChild(svg);
}

export function renderLegend(container, items, options = {}) {
  if (!container) return;
  clear(container);
  const total = items.reduce((sum, item) => sum + Number(item.count || item.value || 0), 0) || 1;
  const wrapper = document.createElement("div");
  wrapper.className = "legend";
  for (const item of items) {
    const value = Number(item.count ?? item.value ?? 0);
    const row = document.createElement("div");
    row.className = "legend-row";
    const color = item.color || labelColor(item.label);
    const share = options.share === false ? "" : `<span class="legend-share">${((value / total) * 100).toFixed(1)}%</span>`;
    row.innerHTML = `
      <span class="legend-dot" style="background:${color}"></span>
      <span class="legend-name">${esc(item.label)}</span>
      <span class="legend-value">${formatNumber(value)}</span>
      ${share}`;
    wrapper.appendChild(row);
  }
  container.appendChild(wrapper);
}

// --------------------------------------------------------------------------- //
// Vertical stacked columns
// --------------------------------------------------------------------------- //
export function renderColumns(container, items, options = {}) {
  if (!container) return;
  clear(container);
  const series = options.series && options.series.length
    ? options.series
    : [{ key: "value", label: options.seriesLabel || "", color: options.color || "#6ea8fe" }];
  const height = options.height || 230;
  const width = 640;
  const margin = { top: 18, right: 14, bottom: 36, left: 44 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;

  const normalized = items.map((item) => {
    const values = item.values || { value: item.value ?? 0 };
    const total = series.reduce((sum, s) => sum + Number(values[s.key] || 0), 0);
    return { ...item, values, total };
  });
  const maxTotal = Math.max(1, ...normalized.map((item) => item.total));
  const yMax = niceMax(maxTotal);
  const ticks = options.ticks || 4;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    class: "chart-svg",
    role: "img",
    "aria-label": options.ariaLabel || "Столбчатая диаграмма",
  });

  // Grid lines and y labels
  for (let i = 0; i <= ticks; i += 1) {
    const value = (yMax / ticks) * i;
    const y = margin.top + plotH - (value / yMax) * plotH;
    svg.appendChild(svgEl("line", {
      x1: margin.left, x2: width - margin.right, y1: y, y2: y,
      class: "chart-grid",
    }));
    const label = svgEl("text", {
      x: margin.left - 8, y: y + 4, "text-anchor": "end", class: "chart-axis-label",
    });
    label.textContent = compactNumber(value);
    svg.appendChild(label);
  }

  const count = Math.max(1, normalized.length);
  const slot = plotW / count;
  const barW = Math.max(10, Math.min(64, slot * 0.58));

  normalized.forEach((item, index) => {
    const xCenter = margin.left + slot * index + slot / 2;
    const x = xCenter - barW / 2;
    let currentY = margin.top + plotH;
    const group = svgEl("g", { class: "chart-bar-group" });
    series.forEach((s) => {
      const value = Number(item.values[s.key] || 0);
      if (value <= 0) return;
      const h = (value / yMax) * plotH;
      currentY -= h;
      const rect = svgEl("rect", {
        x, y: currentY, width: barW, height: Math.max(h, 0.5),
        fill: s.color || labelColor(s.key), class: "chart-bar",
        rx: Math.min(4, barW / 3),
      });
      const title = svgEl("title");
      const detail = series.length > 1
        ? series.map((ser) => `${ser.label}: ${formatNumber(item.values[ser.key] || 0)}`).join("; ")
        : formatNumber(value);
      title.textContent = `${item.label} — ${detail}${item.note ? ` (${item.note})` : ""}`;
      rect.appendChild(title);
      group.appendChild(rect);
    });
    if (item.total <= 0) {
      const rect = svgEl("rect", {
        x, y: margin.top + plotH - 2, width: barW, height: 2,
        fill: "rgba(148,163,184,0.25)", rx: 1,
      });
      const title = svgEl("title");
      title.textContent = `${item.label} — 0${item.note ? ` (${item.note})` : ""}`;
      rect.appendChild(title);
      group.appendChild(rect);
    }
    svg.appendChild(group);

    const label = svgEl("text", {
      x: xCenter, y: height - 12, "text-anchor": "middle", class: "chart-axis-label",
    });
    label.textContent = truncateLabel(item.label, Math.max(6, Math.floor(slot / 7)));
    const title = svgEl("title");
    title.textContent = item.note || item.label;
    label.appendChild(title);
    svg.appendChild(label);
  });

  container.appendChild(svg);
}

function niceMax(value) {
  if (value <= 4) return Math.max(1, Math.ceil(value));
  const magnitude = Math.pow(10, Math.floor(Math.log10(value)));
  const normalized = value / magnitude;
  const step = normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 2.5 ? 2.5 : normalized <= 5 ? 5 : 10;
  return step * magnitude;
}

function compactNumber(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return "0";
  if (Math.abs(num) >= 1_000_000) return `${(num / 1_000_000).toFixed(1).replace(".0", "")}М`;
  if (Math.abs(num) >= 1000) return `${(num / 1000).toFixed(1).replace(".0", "")}к`;
  return String(Math.round(num * 10) / 10);
}

// --------------------------------------------------------------------------- //
// Horizontal stacked bars (HTML)
// --------------------------------------------------------------------------- //
export function renderStackedBars(container, items, series, options = {}) {
  if (!container) return;
  clear(container);
  if (!items.length) {
    container.innerHTML = `<div class="empty"><div class="empty-text">${esc(options.emptyText || "Нет данных")}</div></div>`;
    return;
  }
  const maxTotal = Math.max(1, ...items.map((item) => Number(item.total || item.value || 0)));
  const wrapper = document.createElement("div");
  wrapper.className = "hbar-list";
  for (const item of items) {
    const total = Number(item.total ?? item.value ?? 0);
    const values = item.values || {};
    const row = document.createElement("div");
    row.className = `hbar-row${item.nodeId ? " clickable" : ""}`;
    if (item.nodeId) row.dataset.nodeId = String(item.nodeId);
    const labelHtml = `<span class="hbar-label" title="${esc(item.label)}">${esc(item.label)}</span>`;
    const segments = series.map((s) => {
      const value = Number(values[s.key] ?? 0);
      if (value <= 0) return "";
      const width = (value / maxTotal) * 100;
      const title = `${item.label} · ${s.label || s.key}: ${formatNumber(value)}`;
      return `<span class="hbar-seg" style="width:${width}%;background:${s.color || labelColor(s.key)}" title="${esc(title)}"></span>`;
    }).join("");
    const empty = total <= 0 ? `<span class="hbar-empty"></span>` : "";
    const totalText = options.totalFormatter ? options.totalFormatter(total) : formatNumber(total);
    const shareText = options.share !== false && item.share !== undefined
      ? `<span class="hbar-share">${Number(item.share).toFixed(1)}%</span>` : "";
    row.innerHTML = `
      ${labelHtml}
      <span class="hbar-track">${segments}${empty}</span>
      <span class="hbar-value">${esc(totalText)}</span>
      ${shareText}`;
    wrapper.appendChild(row);
  }
  container.appendChild(wrapper);
}

// --------------------------------------------------------------------------- //
// Treemap (SVG, two-level slice-and-dice)
// --------------------------------------------------------------------------- //
export function renderTreemap(container, tree, options = {}) {
  if (!container) return;
  clear(container);
  const items = (tree || []).filter((item) => item && item.value >= 0);
  if (!items.length) {
    container.innerHTML = `<div class="empty"><div class="empty-text">${esc(options.emptyText || "Нет тем для отображения")}</div></div>`;
    return;
  }
  const width = options.width || 640;
  const height = options.height || 330;
  const padding = 3;
  const svg = svgEl("svg", {
    viewBox: `0 0 ${width} ${height}`,
    class: "treemap-svg",
    role: "img",
    "aria-label": "Диаграмма структуры тем",
  });

  const sorted = [...items].sort((a, b) => b.value - a.value);
  const total = sorted.reduce((sum, item) => sum + Math.max(item.value, 0), 0) || 1;
  const weighted = sorted.map((item) => ({ ...item, weight: Math.max(item.value, total * 0.004) }));
  const rects = layoutTreemap(weighted, 0, 0, width, height);

  const palette = ["#3b82f6", "#8b5cf6", "#0ea5e9", "#14b8a6", "#f59e0b", "#ec4899", "#22c55e", "#6366f1", "#e11d48", "#06b6d4"];
  rects.forEach((rect, index) => {
    const item = rect.item;
    const baseColor = palette[index % palette.length];
    const group = svgEl("g", { class: "treemap-top", "data-node-id": item.nodeId || "" });
    if (item.nodeId) {
      group.style.cursor = "pointer";
      const title = svgEl("title");
      title.textContent = `${item.title}: ${formatNumber(item.value)} записей (${((item.value / total) * 100).toFixed(1)}%)`;
      group.appendChild(title);
    }
    group.appendChild(svgEl("rect", {
      x: rect.x + padding / 2,
      y: rect.y + padding / 2,
      width: Math.max(0, rect.w - padding),
      height: Math.max(0, rect.h - padding),
      rx: 7,
      fill: baseColor,
      "fill-opacity": 0.82,
      class: "treemap-rect",
    }));

    const children = (item.children || []).filter((child) => child && Number(child.total ?? child.value ?? 0) > 0);
    const childTotal = children.reduce((sum, child) => sum + Number(child.total ?? child.value ?? 0), 0);
    if (children.length > 1 && rect.w > 74 && rect.h > 58 && childTotal > 0) {
      const childWeighted = children.map((child) => ({
        ...child,
        value: Number(child.total ?? child.value ?? 0),
        weight: Math.max(Number(child.total ?? child.value ?? 0), childTotal * 0.015),
      }));
      const childRects = layoutTreemap(
        [...childWeighted].sort((a, b) => b.value - a.value),
        rect.x + 3, rect.y + 3, Math.max(0, rect.w - 6), Math.max(0, rect.h - 6)
      );
      childRects.forEach((childRect, childIndex) => {
        const child = childRect.item;
        const childG = svgEl("g", {
          class: "treemap-child",
          "data-node-id": child.nodeId || "",
        });
        if (child.nodeId) childG.style.cursor = "pointer";
        const title = svgEl("title");
        title.textContent = `${child.title || child.name}: ${formatNumber(child.value)} записей`;
        childG.appendChild(title);
        childG.appendChild(svgEl("rect", {
          x: childRect.x + 1,
          y: childRect.y + 1,
          width: Math.max(0, childRect.w - 2),
          height: Math.max(0, childRect.h - 2),
          rx: 4,
          fill: childIndex % 2 === 0 ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.26)",
          stroke: "rgba(255,255,255,0.18)",
          "stroke-width": 0.7,
        }));
        if (childRect.w > 48 && childRect.h > 26) {
          const childText = svgEl("text", {
            x: childRect.x + 6,
            y: childRect.y + 15,
            class: "treemap-subtitle",
          });
          const maxChars = Math.max(3, Math.floor((childRect.w - 10) / 6.2));
          childText.textContent = truncateLabel(child.title || child.name, maxChars);
          const ctitle = svgEl("title");
          ctitle.textContent = `${child.title || child.name}: ${formatNumber(child.value)}`;
          childText.appendChild(ctitle);
          childG.appendChild(childText);
        }
        group.appendChild(childG);
      });
    }

    if (rect.w > 54 && rect.h > 30) {
      const maxChars = Math.max(3, Math.floor((rect.w - 14) / 6.8));
      const text = svgEl("text", {
        x: rect.x + 9,
        y: rect.y + 20,
        class: "treemap-title",
      });
      text.textContent = truncateLabel(item.title, maxChars);
      group.appendChild(text);
      if (rect.h > 48) {
        const sub = svgEl("text", {
          x: rect.x + 9,
          y: rect.y + 36,
          class: "treemap-value",
        });
        sub.textContent = `${formatNumber(item.value)} · ${((item.value / total) * 100).toFixed(1)}%`;
        group.appendChild(sub);
      }
    }
    svg.appendChild(group);
  });
  container.appendChild(svg);
}

function layoutTreemap(items, x, y, w, h) {
  if (!items.length) return [];
  if (items.length === 1) return [{ item: items[0], x, y, w, h }];
  const total = items.reduce((sum, item) => sum + item.weight, 0);
  if (total <= 0) {
    const slice = w / items.length;
    return items.map((item, index) => ({ item, x: x + slice * index, y, w: slice, h }));
  }
  let acc = 0;
  let split = 1;
  let bestDiff = Infinity;
  for (let i = 1; i < items.length; i += 1) {
    acc += items[i - 1].weight;
    const diff = Math.abs(acc / total - 0.5);
    if (diff < bestDiff) {
      bestDiff = diff;
      split = i;
    }
  }
  const left = items.slice(0, split);
  const right = items.slice(split);
  const leftWeight = left.reduce((sum, item) => sum + item.weight, 0);
  const ratio = leftWeight / total;
  if (w >= h) {
    const leftW = w * ratio;
    return [
      ...layoutTreemap(left, x, y, leftW, h),
      ...layoutTreemap(right, x + leftW, y, w - leftW, h),
    ];
  }
  const topH = h * ratio;
  return [
    ...layoutTreemap(left, x, y, w, topH),
    ...layoutTreemap(right, x, y + topH, w, h - topH),
  ];
}

export function bindChartNodeClicks(container, handler) {
  if (!container) return;
  container.addEventListener("click", (event) => {
    const target = event.target.closest("[data-node-id]");
    if (!target) return;
    const id = target.getAttribute("data-node-id");
    if (id) handler(Number(id), event);
  });
}
