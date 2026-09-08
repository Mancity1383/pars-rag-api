"use strict";

const state = {
  config: null,
  tasks: [],
  filteredTasks: [],
  currentIndex: -1,
  row: null,
  dirty: false,
  saving: false,
  drawTarget: null,
  drawStart: null,
  preview: null,
  selected: null,
  zoom: 1,
  naturalWidth: 1,
  naturalHeight: 1,
  autosaveTimer: null,
};

const $ = (selector) => document.querySelector(selector);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

const labels = {
  unannotated: "شروع‌نشده",
  in_progress: "در حال انجام",
  complete: "تکمیل‌شده",
  adjudicated: "داوری‌شده",
  unknown: "نامشخص",
  persian: "فارسی",
  english: "انگلیسی",
  mixed: "ترکیبی فارسی–انگلیسی",
  other: "سایر",
  native: "متن native",
  scan: "اسکن",
  hybrid: "ترکیبی native/scan",
  clear: "واضح",
  partially_degraded: "تاحدی مخدوش",
  severely_degraded: "شدیداً مخدوش",
  single_column: "تک‌ستونه",
  multi_column: "چندستونه",
  table_heavy: "جدول‌محور",
  form: "فرم",
  figure_or_chart: "شکل یا نمودار",
  mixed_rtl_ltr: "ترکیب راست‌به‌چپ/چپ‌به‌راست",
  landscape: "افقی",
  rotated_or_skewed: "چرخیده یا کج",
  handwritten: "دست‌نویس",
  title: "عنوان اصلی",
  heading: "تیتر",
  paragraph: "پاراگراف",
  list_item: "آیتم فهرست",
  form_label: "برچسب فرم",
  form_value: "مقدار فرم",
  caption: "Caption",
  header: "Header",
  footer: "Footer",
  footnote: "پاورقی",
};

function translated(value) {
  return labels[value] || value;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  let payload = null;
  try {
    payload = await response.json();
  } catch (_error) {
    payload = { error: `پاسخ نامعتبر از سرور (${response.status})` };
  }
  if (!response.ok) throw new Error(payload.error || `خطای HTTP ${response.status}`);
  return payload;
}

function showMessage(kind, message) {
  const box = kind === "error" ? $("#error-box") : $("#success-box");
  const other = kind === "error" ? $("#success-box") : $("#error-box");
  other.classList.add("hidden");
  box.textContent = message;
  box.classList.remove("hidden");
  if (kind === "success") setTimeout(() => box.classList.add("hidden"), 4000);
}

function hideMessages() {
  $("#error-box").classList.add("hidden");
  $("#success-box").classList.add("hidden");
}

function setDirty(dirty = true) {
  state.dirty = dirty;
  const badge = $("#save-state");
  badge.textContent = dirty ? "ذخیره‌نشده" : "ذخیره‌شده";
  badge.classList.toggle("dirty", dirty);
  if (dirty && state.row?.gold?.status === "unannotated") {
    state.row.gold.status = "in_progress";
    $("#gold-status").value = "in_progress";
    updateTaskStatus("in_progress");
  }
  clearTimeout(state.autosaveTimer);
  if (dirty) {
    state.autosaveTimer = setTimeout(() => saveTask({ silent: true }), 30000);
  }
}

function updateTaskStatus(status) {
  if (!state.row) return;
  const task = state.tasks.find((item) => item.annotation_id === state.row.annotation_id);
  if (task) task.status = status;
  renderTaskList();
  updateProgress();
}

function populateSelect(select, values) {
  select.replaceChildren();
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = translated(value);
    select.append(option);
  }
}

function initializeEnums() {
  populateSelect($("#page-language"), state.config.enums.languages);
  populateSelect($("#page-acquisition"), state.config.enums.acquisitions);
  populateSelect($("#page-legibility"), state.config.enums.legibility);
  const layout = $("#layout-flags");
  layout.replaceChildren();
  for (const value of state.config.enums.layout_flags) {
    const label = el("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = value;
    input.addEventListener("change", () => {
      state.row.gold.page_attributes.layout = [...layout.querySelectorAll("input:checked")].map((item) => item.value);
      setDirty();
    });
    label.append(input, document.createTextNode(translated(value)));
    layout.append(label);
  }
}

function filterTasks() {
  const query = $("#task-search").value.trim().toLocaleLowerCase("fa");
  const status = $("#status-filter").value;
  state.filteredTasks = state.tasks.filter((task) => {
    const haystack = `${task.annotation_id} ${task.source_file} ${task.source_page_number} ${(task.selection_tags || []).join(" ")}`.toLocaleLowerCase("fa");
    return (!query || haystack.includes(query)) && (status === "all" || task.status === status);
  });
  renderTaskList();
}

function renderTaskList() {
  const list = $("#task-list");
  list.replaceChildren();
  for (const task of state.filteredTasks) {
    const item = el("button", "task-item");
    item.type = "button";
    item.classList.toggle("active", task.annotation_id === state.row?.annotation_id);
    const dot = el("span", `status-dot ${task.status || "unannotated"}`);
    const content = el("span");
    content.append(
      el("strong", "", task.source_file),
      el("span", "task-meta", `صفحه ${task.source_page_number} · ${translated(task.status)}`),
    );
    item.append(dot, content);
    item.addEventListener("click", () => loadTaskById(task.annotation_id));
    list.append(item);
  }
}

function updateProgress() {
  const complete = state.tasks.filter((task) => task.status === "complete" || task.status === "adjudicated").length;
  $("#progress-text").textContent = `${complete} از ${state.tasks.length}`;
  $("#progress-fill").style.width = `${state.tasks.length ? (complete / state.tasks.length) * 100 : 0}%`;
}

function normalizeReadingOrder() {
  const blocks = state.row.gold.text_blocks || [];
  const existing = new Map(blocks.map((block) => [block.block_id, block]));
  const ordered = [];
  for (const blockId of state.row.gold.reading_order || []) {
    if (existing.has(blockId)) {
      ordered.push(existing.get(blockId));
      existing.delete(blockId);
    }
  }
  ordered.push(...existing.values());
  state.row.gold.text_blocks = ordered;
  state.row.gold.reading_order = ordered.map((block) => block.block_id);
}

async function loadTaskById(annotationId, force = false) {
  if (state.dirty && !force && !window.confirm("تغییرات این صفحه ذخیره نشده است. بدون ذخیره صفحه را عوض می‌کنید؟")) return;
  hideMessages();
  clearTimeout(state.autosaveTimer);
  try {
    state.row = await api(`/api/tasks/${encodeURIComponent(annotationId)}`);
    state.currentIndex = state.tasks.findIndex((task) => task.annotation_id === annotationId);
    state.dirty = false;
    state.selected = null;
    state.drawTarget = null;
    normalizeReadingOrder();
    bindRowToForm();
    renderTaskList();
    updateNavigation();
    $("#save-state").textContent = "ذخیره‌شده";
    $("#save-state").classList.remove("dirty");
  } catch (error) {
    showMessage("error", error.message);
  }
}

function bindRowToForm() {
  const row = state.row;
  const gold = row.gold;
  $("#page-title").textContent = row.source_file.split(/[\\/]/).pop();
  $("#page-subtitle").textContent = `صفحه ${row.source_page_number} · ${row.annotation_id}`;
  $("#gold-status").value = gold.status;
  $("#annotator-id").value = row.annotation_provenance.annotator_id || "";
  $("#page-language").value = gold.page_attributes.language;
  $("#page-acquisition").value = gold.page_attributes.acquisition;
  $("#page-legibility").value = gold.page_attributes.legibility;
  for (const input of $("#layout-flags").querySelectorAll("input")) {
    input.checked = (gold.page_attributes.layout || []).includes(input.value);
  }
  $("#reference-text").value = gold.reference_text || "";
  $("#reference-count").textContent = (gold.reference_text || "").length.toLocaleString("fa-IR");
  $("#quality-flags").value = (gold.quality_flags || []).join(", ");
  $("#annotation-notes").value = gold.notes || "";
  const image = $("#page-image");
  image.src = row.page_image_url;
  image.onload = () => {
    state.naturalWidth = image.naturalWidth;
    state.naturalHeight = image.naturalHeight;
    fitImage();
    renderOverlay();
  };
  renderBlocks();
  renderTables();
  renderFigures();
}

function updateNavigation() {
  $("#previous-task").disabled = state.currentIndex <= 0;
  $("#next-task").disabled = state.currentIndex < 0 || state.currentIndex >= state.tasks.length - 1;
}

function navigate(offset) {
  const next = state.currentIndex + offset;
  if (next >= 0 && next < state.tasks.length) loadTaskById(state.tasks[next].annotation_id);
}

function fitImage() {
  if (!state.row) return;
  state.zoom = 1;
  applyZoom();
}

function applyZoom() {
  const scroll = $("#image-scroll");
  const baseWidth = Math.min(state.naturalWidth, Math.max(320, scroll.clientWidth - 52));
  const width = baseWidth * state.zoom;
  $("#image-stage").style.width = `${width}px`;
  $("#page-image").style.width = `${width}px`;
  $("#zoom-label").textContent = `${Math.round(state.zoom * 100)}%`;
}

function changeZoom(delta) {
  state.zoom = Math.max(0.5, Math.min(3, state.zoom + delta));
  applyZoom();
}

function rectNode(bbox, kind, label, selected, onSelect) {
  const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  rect.setAttribute("x", bbox[0]);
  rect.setAttribute("y", bbox[1]);
  rect.setAttribute("width", Math.max(0, bbox[2] - bbox[0]));
  rect.setAttribute("height", Math.max(0, bbox[3] - bbox[1]));
  rect.classList.add(kind);
  if (selected) rect.classList.add("selected");
  rect.addEventListener("pointerdown", (event) => {
    if (state.drawTarget) return;
    event.stopPropagation();
    onSelect();
  });
  const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
  text.setAttribute("x", Math.min(0.97, bbox[0] + 0.006));
  text.setAttribute("y", Math.max(0.018, bbox[1] + 0.018));
  text.textContent = label;
  group.append(rect, text);
  return group;
}

function renderOverlay() {
  const overlay = $("#bbox-overlay");
  overlay.replaceChildren();
  if (!state.row) return;
  (state.row.gold.text_blocks || []).forEach((block, index) => {
    overlay.append(rectNode(block.bbox, "block", `${index + 1}`, state.selected?.kind === "block" && state.selected.index === index, () => {
      state.selected = { kind: "block", index };
      renderBlocks();
      renderOverlay();
    }));
  });
  (state.row.gold.tables || []).forEach((table, index) => {
    overlay.append(rectNode(table.bbox, "table", table.table_id, state.selected?.kind === "table" && state.selected.index === index, () => {
      state.selected = { kind: "table", index };
      renderTables();
      renderOverlay();
    }));
  });
  (state.row.gold.figures || []).forEach((figure, index) => {
    overlay.append(rectNode(figure.bbox, "figure", figure.figure_id, state.selected?.kind === "figure" && state.selected.index === index, () => {
      state.selected = { kind: "figure", index };
      renderFigures();
      renderOverlay();
    }));
  });
  if (state.preview) overlay.append(rectNode(state.preview, "preview", "", false, () => {}));
}

function pointerPosition(event) {
  const rect = $("#bbox-overlay").getBoundingClientRect();
  return [
    Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)),
    Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)),
  ];
}

function startDrawing(target) {
  state.drawTarget = target;
  state.drawStart = null;
  state.preview = null;
  $("#draw-banner").classList.remove("hidden");
  $("#bbox-overlay").focus();
}

function cancelDrawing() {
  state.drawTarget = null;
  state.drawStart = null;
  state.preview = null;
  $("#draw-banner").classList.add("hidden");
  renderOverlay();
}

function nextId(prefix, items, key) {
  const used = new Set(items.map((item) => item[key]));
  let index = 1;
  while (used.has(`${prefix}${index}`)) index += 1;
  return `${prefix}${index}`;
}

function finishDrawing(bbox) {
  const target = state.drawTarget;
  if (!target) return;
  if (target.kind === "new-block") {
    const blocks = state.row.gold.text_blocks;
    blocks.push({
      block_id: nextId("b", blocks, "block_id"),
      bbox,
      type: "paragraph",
      text: "",
    });
    state.row.gold.reading_order = blocks.map((block) => block.block_id);
    state.selected = { kind: "block", index: blocks.length - 1 };
    renderBlocks();
  } else if (target.kind === "table") {
    state.row.gold.tables[target.index].bbox = bbox;
    state.selected = target;
    renderTables();
  } else if (target.kind === "figure") {
    state.row.gold.figures[target.index].bbox = bbox;
    state.selected = target;
    renderFigures();
  } else if (target.kind === "block") {
    state.row.gold.text_blocks[target.index].bbox = bbox;
    state.selected = target;
    renderBlocks();
  }
  setDirty();
  cancelDrawing();
  renderOverlay();
}

function inputField(value, onInput, options = {}) {
  const input = document.createElement(options.multiline ? "textarea" : "input");
  if (!options.multiline) input.type = options.type || "text";
  input.value = value ?? "";
  if (options.className) input.className = options.className;
  if (options.step) input.step = options.step;
  if (options.min !== undefined) input.min = options.min;
  if (options.max !== undefined) input.max = options.max;
  input.addEventListener(options.event || "input", () => onInput(input.value));
  return input;
}

function selectField(value, values, onChange) {
  const select = document.createElement("select");
  populateSelect(select, values);
  select.value = value;
  select.addEventListener("change", () => onChange(select.value));
  return select;
}

function bboxEditor(item, onChange) {
  const box = el("div", "bbox-grid");
  item.bbox.forEach((value, index) => {
    const input = inputField(Number(value).toFixed(4), (raw) => {
      item.bbox[index] = Number(raw);
      onChange();
    }, { type: "number", step: "0.0001", min: 0, max: 1 });
    input.title = ["x0", "y0", "x1", "y1"][index];
    box.append(input);
  });
  return box;
}

function renderBlocks() {
  const list = $("#block-list");
  list.replaceChildren();
  const blocks = state.row?.gold?.text_blocks || [];
  $("#block-count").textContent = blocks.length.toLocaleString("fa-IR");
  blocks.forEach((block, index) => {
    const card = el("article", "structure-card");
    card.classList.toggle("selected", state.selected?.kind === "block" && state.selected.index === index);
    card.addEventListener("click", () => {
      state.selected = { kind: "block", index };
      renderBlocks();
      renderOverlay();
    });
    const header = el("div", "card-header");
    header.append(el("strong", "", `${index + 1}. ${block.block_id}`));
    const actions = el("div", "card-actions");
    const redraw = el("button", "mini-button", "⌖");
    redraw.title = "رسم دوباره bbox";
    redraw.addEventListener("click", (event) => { event.stopPropagation(); startDrawing({ kind: "block", index }); });
    const up = el("button", "mini-button", "↑");
    up.disabled = index === 0;
    up.addEventListener("click", (event) => { event.stopPropagation(); moveBlock(index, -1); });
    const down = el("button", "mini-button", "↓");
    down.disabled = index === blocks.length - 1;
    down.addEventListener("click", (event) => { event.stopPropagation(); moveBlock(index, 1); });
    const remove = el("button", "mini-button danger", "×");
    remove.addEventListener("click", (event) => {
      event.stopPropagation();
      if (!window.confirm("این block حذف شود؟")) return;
      blocks.splice(index, 1);
      state.row.gold.reading_order = blocks.map((item) => item.block_id);
      state.selected = null;
      setDirty();
      renderBlocks();
      renderOverlay();
    });
    actions.append(redraw, up, down, remove);
    header.append(actions);
    const grid = el("div", "card-grid");
    const idLabel = el("label", "", "شناسه");
    idLabel.append(inputField(block.block_id, (value) => {
      block.block_id = value.trim();
      state.row.gold.reading_order = blocks.map((item) => item.block_id);
      setDirty();
    }));
    const typeLabel = el("label", "", "نوع");
    typeLabel.append(selectField(block.type, state.config.enums.block_types, (value) => { block.type = value; setDirty(); renderOverlay(); }));
    const text = inputField(block.text, (value) => { block.text = value; setDirty(); }, { multiline: true, className: "block-text" });
    text.dir = "auto";
    text.placeholder = "متن دقیق این block";
    grid.append(idLabel, typeLabel, bboxEditor(block, () => { setDirty(); renderOverlay(); }), text);
    card.append(header, grid);
    list.append(card);
  });
}

function moveBlock(index, delta) {
  const blocks = state.row.gold.text_blocks;
  const target = index + delta;
  if (target < 0 || target >= blocks.length) return;
  [blocks[index], blocks[target]] = [blocks[target], blocks[index]];
  state.row.gold.reading_order = blocks.map((block) => block.block_id);
  state.selected = { kind: "block", index: target };
  setDirty();
  renderBlocks();
  renderOverlay();
}

function ensureTableCells(table) {
  const old = new Map((table.cells || []).map((cell) => [`${cell.row}:${cell.column}`, cell]));
  const cells = [];
  for (let row = 0; row < table.row_count; row += 1) {
    for (let column = 0; column < table.column_count; column += 1) {
      cells.push(old.get(`${row}:${column}`) || { row, column, row_span: 1, column_span: 1, text: "" });
    }
  }
  table.cells = cells;
}

function renderTables() {
  const list = $("#table-list");
  list.replaceChildren();
  const tables = state.row?.gold?.tables || [];
  $("#table-count").textContent = tables.length.toLocaleString("fa-IR");
  tables.forEach((table, index) => {
    ensureTableCells(table);
    const card = el("article", "structure-card");
    card.classList.toggle("selected", state.selected?.kind === "table" && state.selected.index === index);
    const header = el("div", "card-header");
    header.append(el("strong", "", table.table_id));
    const actions = el("div", "card-actions");
    const redraw = el("button", "mini-button", "⌖");
    redraw.title = "رسم bbox جدول";
    redraw.addEventListener("click", () => startDrawing({ kind: "table", index }));
    const remove = el("button", "mini-button danger", "×");
    remove.addEventListener("click", () => {
      if (!window.confirm("این جدول حذف شود؟")) return;
      tables.splice(index, 1);
      state.selected = null;
      setDirty();
      renderTables();
      renderOverlay();
    });
    actions.append(redraw, remove);
    header.append(actions);
    const controls = el("div", "table-controls");
    const rowLabel = el("label", "", "سطر");
    rowLabel.append(inputField(table.row_count, (value) => { table.row_count = Math.max(1, Number(value) || 1); ensureTableCells(table); setDirty(); renderTables(); }, { type: "number", min: 1, max: 100, event: "change" }));
    const colLabel = el("label", "", "ستون");
    colLabel.append(inputField(table.column_count, (value) => { table.column_count = Math.max(1, Number(value) || 1); ensureTableCells(table); setDirty(); renderTables(); }, { type: "number", min: 1, max: 50, event: "change" }));
    const idLabel = el("label", "", "شناسه");
    idLabel.append(inputField(table.table_id, (value) => { table.table_id = value.trim(); setDirty(); renderOverlay(); }));
    controls.append(idLabel, rowLabel, colLabel);
    const grid = el("div", "cell-grid");
    grid.style.gridTemplateColumns = `repeat(${table.column_count}, minmax(112px, 1fr))`;
    for (const cell of table.cells) {
      const editor = el("div", "cell-editor");
      editor.title = `row=${cell.row}, column=${cell.column}`;
      const text = inputField(cell.text, (value) => { cell.text = value; setDirty(); }, { multiline: true });
      const span = el("div", "span-row");
      const rowSpan = inputField(cell.row_span, (value) => { cell.row_span = Math.max(1, Number(value) || 1); setDirty(); }, { type: "number", min: 1 });
      rowSpan.title = "row span";
      const columnSpan = inputField(cell.column_span, (value) => { cell.column_span = Math.max(1, Number(value) || 1); setDirty(); }, { type: "number", min: 1 });
      columnSpan.title = "column span";
      span.append(rowSpan, columnSpan);
      editor.append(el("small", "", `r${cell.row + 1} c${cell.column + 1}`), text, span);
      grid.append(editor);
    }
    card.append(header, bboxEditor(table, () => { setDirty(); renderOverlay(); }), controls, grid);
    list.append(card);
  });
}

function renderFigures() {
  const list = $("#figure-list");
  list.replaceChildren();
  const figures = state.row?.gold?.figures || [];
  $("#figure-count").textContent = figures.length.toLocaleString("fa-IR");
  figures.forEach((figure, index) => {
    const card = el("article", "structure-card");
    card.classList.toggle("selected", state.selected?.kind === "figure" && state.selected.index === index);
    const header = el("div", "card-header");
    header.append(el("strong", "", figure.figure_id));
    const actions = el("div", "card-actions");
    const redraw = el("button", "mini-button", "⌖");
    redraw.addEventListener("click", () => startDrawing({ kind: "figure", index }));
    const remove = el("button", "mini-button danger", "×");
    remove.addEventListener("click", () => {
      if (!window.confirm("این figure حذف شود؟")) return;
      figures.splice(index, 1);
      state.selected = null;
      setDirty();
      renderFigures();
      renderOverlay();
    });
    actions.append(redraw, remove);
    header.append(actions);
    const idLabel = el("label", "", "شناسه");
    idLabel.append(inputField(figure.figure_id, (value) => { figure.figure_id = value.trim(); setDirty(); renderOverlay(); }));
    const captionLabel = el("label", "", "Caption");
    captionLabel.append(inputField(figure.caption, (value) => { figure.caption = value; setDirty(); }, { multiline: true }));
    card.append(header, idLabel, bboxEditor(figure, () => { setDirty(); renderOverlay(); }), captionLabel);
    list.append(card);
  });
}

function addTable() {
  const tables = state.row.gold.tables;
  const table = {
    table_id: nextId("t", tables, "table_id"),
    bbox: [0.1, 0.1, 0.9, 0.5],
    row_count: 2,
    column_count: 2,
    cells: [],
  };
  ensureTableCells(table);
  tables.push(table);
  state.selected = { kind: "table", index: tables.length - 1 };
  setDirty();
  renderTables();
  renderOverlay();
  startDrawing(state.selected);
}

function addFigure() {
  const figures = state.row.gold.figures;
  figures.push({
    figure_id: nextId("f", figures, "figure_id"),
    bbox: [0.1, 0.1, 0.9, 0.5],
    caption: "",
  });
  state.selected = { kind: "figure", index: figures.length - 1 };
  setDirty();
  renderFigures();
  renderOverlay();
  startDrawing(state.selected);
}

function syncSimpleFields() {
  const gold = state.row.gold;
  gold.status = $("#gold-status").value;
  gold.page_attributes.language = $("#page-language").value;
  gold.page_attributes.acquisition = $("#page-acquisition").value;
  gold.page_attributes.legibility = $("#page-legibility").value;
  gold.reference_text = $("#reference-text").value;
  gold.quality_flags = $("#quality-flags").value.split(",").map((value) => value.trim()).filter(Boolean);
  gold.notes = $("#annotation-notes").value;
  gold.reading_order = gold.text_blocks.map((block) => block.block_id);
  state.row.annotation_provenance.annotator_id = $("#annotator-id").value.trim();
  if (gold.status === "complete" && !state.row.annotation_provenance.completed_at) {
    state.row.annotation_provenance.completed_at = new Date().toISOString();
  }
}

async function saveTask({ silent = false, goNext = false } = {}) {
  if (!state.row || state.saving) return false;
  clearTimeout(state.autosaveTimer);
  syncSimpleFields();
  state.saving = true;
  $("#save-state").textContent = "در حال ذخیره…";
  try {
    const result = await api(`/api/tasks/${encodeURIComponent(state.row.annotation_id)}`, {
      method: "PUT",
      body: JSON.stringify({ gold: state.row.gold, annotation_provenance: state.row.annotation_provenance }),
    });
    state.row = result.row;
    state.dirty = false;
    updateTaskStatus(state.row.gold.status);
    $("#save-state").textContent = "ذخیره‌شده";
    $("#save-state").classList.remove("dirty");
    if (!silent) showMessage("success", `ذخیره شد. Backup: ${result.backup}`);
    if (goNext && state.currentIndex < state.tasks.length - 1) {
      await loadTaskById(state.tasks[state.currentIndex + 1].annotation_id, true);
    }
    return true;
  } catch (error) {
    $("#save-state").textContent = "خطای ذخیره";
    showMessage("error", error.message);
    return false;
  } finally {
    state.saving = false;
  }
}

async function validateAll() {
  try {
    const result = await api("/api/validate-all", { method: "POST", body: "{}" });
    if (result.ready) {
      showMessage("success", `تمام ${result.pages} صفحه معتبر و complete هستند.`);
    } else {
      const details = result.errors.map((item) => `• ${item.annotation_id}: ${item.error}`).join("\n");
      showMessage("error", `Complete: ${result.complete}/${result.pages}\n${details || "صفحات باقی‌مانده هنوز complete نیستند."}`);
    }
  } catch (error) {
    showMessage("error", error.message);
  }
}

function bindStaticEvents() {
  $("#task-search").addEventListener("input", filterTasks);
  $("#status-filter").addEventListener("change", filterTasks);
  $("#previous-task").addEventListener("click", () => navigate(-1));
  $("#next-task").addEventListener("click", () => navigate(1));
  $("#zoom-in").addEventListener("click", () => changeZoom(0.15));
  $("#zoom-out").addEventListener("click", () => changeZoom(-0.15));
  $("#fit-image").addEventListener("click", fitImage);
  $("#save").addEventListener("click", () => saveTask());
  $("#save-bottom").addEventListener("click", () => saveTask());
  $("#save-next").addEventListener("click", () => saveTask({ goNext: true }));
  $("#validate-all").addEventListener("click", validateAll);
  $("#draw-block").addEventListener("click", () => startDrawing({ kind: "new-block" }));
  $("#add-table").addEventListener("click", addTable);
  $("#add-figure").addEventListener("click", addFigure);
  $("#open-help").addEventListener("click", () => $("#help-dialog").showModal());
  $("#close-help").addEventListener("click", () => $("#help-dialog").close());

  for (const selector of ["#gold-status", "#page-language", "#page-acquisition", "#page-legibility", "#annotator-id", "#quality-flags", "#annotation-notes"]) {
    $(selector).addEventListener("input", () => {
      if (selector === "#gold-status") updateTaskStatus($(selector).value);
      setDirty();
    });
  }
  $("#reference-text").addEventListener("input", () => {
    $("#reference-count").textContent = $("#reference-text").value.length.toLocaleString("fa-IR");
    setDirty();
  });

  const overlay = $("#bbox-overlay");
  overlay.addEventListener("pointerdown", (event) => {
    if (!state.drawTarget) return;
    event.preventDefault();
    state.drawStart = pointerPosition(event);
    state.preview = [state.drawStart[0], state.drawStart[1], state.drawStart[0], state.drawStart[1]];
    overlay.setPointerCapture(event.pointerId);
    renderOverlay();
  });
  overlay.addEventListener("pointermove", (event) => {
    if (!state.drawTarget || !state.drawStart) return;
    const point = pointerPosition(event);
    state.preview = [
      Math.min(state.drawStart[0], point[0]),
      Math.min(state.drawStart[1], point[1]),
      Math.max(state.drawStart[0], point[0]),
      Math.max(state.drawStart[1], point[1]),
    ];
    renderOverlay();
  });
  overlay.addEventListener("pointerup", (event) => {
    if (!state.drawTarget || !state.drawStart) return;
    const bbox = state.preview;
    state.drawStart = null;
    if (!bbox || bbox[2] - bbox[0] < 0.005 || bbox[3] - bbox[1] < 0.005) {
      showMessage("error", "کادر بسیار کوچک است؛ دوباره رسم کنید.");
      state.preview = null;
      renderOverlay();
      return;
    }
    finishDrawing(bbox.map((value) => Number(value.toFixed(6))));
  });

  window.addEventListener("keydown", (event) => {
    const key = event.key.toLocaleLowerCase();
    const isSaveShortcut = (event.ctrlKey || event.metaKey)
      && (event.code === "KeyS" || key === "s" || key === "س");
    if (isSaveShortcut) {
      event.preventDefault();
      event.stopPropagation();
      saveTask();
    } else if (event.key === "Escape") {
      cancelDrawing();
    } else if ((event.code === "KeyD" || key === "d" || key === "ی") && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) {
      startDrawing({ kind: "new-block" });
    }
  }, true);
  window.addEventListener("beforeunload", (event) => {
    if (!state.dirty) return;
    event.preventDefault();
    event.returnValue = "";
  });
  window.addEventListener("resize", () => { if (state.zoom === 1) applyZoom(); });
}

async function initialize() {
  try {
    [state.config, state.tasks] = await Promise.all([api("/api/config"), api("/api/tasks")]);
    state.filteredTasks = [...state.tasks];
    $("#slot-badge").textContent = `Annotator ${state.config.slot}`;
    initializeEnums();
    bindStaticEvents();
    renderTaskList();
    updateProgress();
    if (state.tasks.length) await loadTaskById(state.tasks[0].annotation_id, true);
    if (!sessionStorage.getItem("pars-ingest-help-seen")) {
      $("#help-dialog").showModal();
      sessionStorage.setItem("pars-ingest-help-seen", "1");
    }
  } catch (error) {
    showMessage("error", `راه‌اندازی رابط ناموفق بود: ${error.message}`);
  }
}

initialize();
