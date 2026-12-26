"use strict";

const excerptStorageKey = "tcm.workbench.excerpts.v1";
let excerptTopicId = new URLSearchParams(location.search).get("topic");
let excerptCaptureSource;
let excerptEditAction;

const EXCERPT_KINDS = {
  ocr: "识别原文", quote: "问答引文", page: "古籍散页", answer: "问答记录",
  graph: "知识图谱", layout: "断句稿", translation: "原文与今译", formula: "方剂条目"
};
let excerptKindFilter = "";
let excerptSearchTimer;
const excerptKind = item => Object.hasOwn(EXCERPT_KINDS, item.kind) ? item.kind : item.captureMode === "quote" ? "quote" : "ocr";
const isOriginalExcerpt = item => ["ocr", "quote"].includes(excerptKind(item));

function excerptStarKeys() {
  try { return new Set(readExcerptTopics().flatMap(topic => topic.items.map(item => item.starKey).filter(Boolean))); }
  catch { return new Set(); }
}

function excerptStarButton(key, label, saved, marker) {
  return '<button type="button" class="excerpt-star" data-excerpt-star="' + esc(key) + '" ' + marker +
    ' aria-pressed="' + saved + '" aria-label="收藏' + esc(label) + '" title="收藏' + esc(label) +
    '"><span aria-hidden="true">' + (saved ? "★" : "☆") + "</span></button>";
}

function syncExcerptStars() {
  const saved = excerptStarKeys();
  document.querySelectorAll("[data-excerpt-star]").forEach(button => {
    const active = saved.has(button.dataset.excerptStar);
    button.setAttribute("aria-pressed", String(active));
    button.firstElementChild.textContent = active ? "★" : "☆";
  });
}

function toggleExcerptStar(source) {
  let removed = false;
  editExcerpts(topics => {
    const owner = topics.find(topic => topic.items.some(item => item.starKey === source.starKey));
    if (owner) {
      owner.items.splice(owner.items.findIndex(item => item.starKey === source.starKey), 1);
      removed = true;
      return;
    }
    const topic = topics.find(item => item.id === "default") || topics[0] || makeExcerptTopic(topics, "默认收藏");
    topic.items.push({ page: "", refs: [], lines: [], ...source, id: crypto.randomUUID(), note: "" });
  }, { message: () => removed ? "已取消收藏" : "已加入资料收藏" });
}

function excerptDetails(item) {
  if (item.kind === "translation") return ["古籍原文", item.text, "白话译文", item.translation].join("\n\n");
  return [item.question, item.text].filter(Boolean).join("\n\n");
}

function excerptLinkLabel(item) {
  return {
    page: "打开整页", graph: "查看图谱", layout: "打开断句工作台",
    answer: item.room ? "进入聊天室" : "打开智能问答"
  }[item.kind] || "查看原文";
}

function captureQaAnswer(question, answer, key, room = "") {
  if (!answer?.text?.trim()) return;
  const usedNumbers = new Set([...answer.text.matchAll(/\[(\d+)\]/g)].map(match => Number(match[1])));
  const citations = answerSources(answer).flatMap((source, i) => {
    if (!source.page_id || !String(source.quote ?? "").trim()) return [];
    const sourceIndex = Number(source.index);
    const index = Number.isSafeInteger(sourceIndex) && sourceIndex > 0 ? sourceIndex : i + 1;
    return [{
      index, cited: typeof source.cited === "boolean" ? source.cited : usedNumbers.has(index),
      page: source.page_id, label: String(source.label || excerptPageLabel(source.page_id)),
      line: String(source.line_span || source.line_id || ""), quote: String(source.quote),
      refs: [...new Set([...(Array.isArray(source.line_ids) ? source.line_ids : []), source.line_id, source.block_ref].filter(Boolean))]
    }];
  });
  toggleExcerptStar({ kind: "answer", label: room ? "古籍问答助手" : "智能问答",
    text: answer.text, question: question || "", room, citations, starKey: key });
}

function formulaExcerptText(formula) {
  const head = [formula.name, formula.nameStatus, formula.continuation].filter(Boolean).join(" · ");
  const rows = formula.rows.map(row => [
    ...row.cells.map((cell, index) => {
      const value = cell.text || "—";
      const status = cell.status && cell.status !== value ? "（" + cell.status + "）" : "";
      return formula.headers[index] + " " + value + status;
    }),
    row.processing ? "炮制 " + row.processing : ""
  ].filter(Boolean).join(" · "));
  return [head, ...rows].join("\n");
}

function renderFormulaExcerpt(item) {
  const formula = item.formula;
  const processing = formula.rows.some(row => row.processing);
  const columns = formula.headers.map(label => '<th scope="col">' + esc(label) + '</th>').join("") +
    (processing ? '<th scope="col">炮制</th>' : "");
  const rows = formula.rows.map(row => '<tr>' + row.cells.map(cell => {
    const status = cell.status && cell.status !== cell.text ? '<small>' + esc(cell.status) + '</small>' : "";
    const source = cell.refs.length ? '<a href="' + esc(excerptSourceUrl({page: item.page, refs: cell.refs})) +
      '">' + esc(cell.scope === "配伍上下文" ? "核对配伍上下文" : "核对原图") + '</a>' : "";
    const pending = cell.status === "待核" || cell.text === "待核";
    return '<td>' + (pending ? '<span class="excerpt-formula-pending">' + esc(cell.text || "—") + '</span>' : esc(cell.text || "—")) + status + source + '</td>';
  }).join("") + (processing ? '<td>' + esc(row.processing || "—") + '</td>' : "") + '</tr>').join("");
  const details = [item.label, item.sourceVersion ? "正文 v" + item.sourceVersion : "",
    formula.nameStatus ? "方名 " + formula.nameStatus : "", formula.continuation]
    .filter(Boolean).join(" · ");
  return '<p class="excerpt-formula-meta">' + esc(details) + '</p>' +
    '<div class="excerpt-formula-scroll"><table class="excerpt-formula"><thead><tr>' + columns +
    '</tr></thead><tbody>' + rows + '</tbody></table></div>';
}

function excerptCitationGroups(citations = []) {
  return [
    { label: "正文已引用", items: citations.filter(cite => cite.cited === true), open: true },
    { label: "相关原文", items: citations.filter(cite => cite.cited === false) },
    { label: "原文出处（旧收藏）", items: citations.filter(cite => cite.cited === undefined) }
  ].filter(group => group.items.length);
}

function excerptCitationLabel(cite) {
  const place = [cite.label, cite.line].filter(Boolean).join(" · ");
  return cite.index ? "[" + cite.index + "] " + place : place;
}

function renderExcerptCitations(item) {
  return excerptCitationGroups(item.citations).map(group => {
    const list = "<ul>" + group.items.map(cite =>
      '<li><a href="' + esc(excerptSourceUrl({ page: cite.page, refs: cite.refs })) + '">' +
      esc(excerptCitationLabel(cite)) + '</a><p>' + esc(cite.quote) + '</p></li>').join("") + "</ul>";
    return group.open ? '<section class="excerpt-citations cited"><h4>' + group.label + "</h4>" + list + "</section>"
      : '<details class="excerpt-citations"><summary>' + group.label + " <small>" + group.items.length +
        " 条</small></summary>" + list + "</details>";
  }).join("");
}

function renderExcerptCard(item, index, count) {
  const kind = excerptKind(item);
  const title = item.formula?.name || item.question || item.label;
  const lines = kind === "formula" ? "" : excerptSourceLines(item);
  const link = excerptSourceUrl(item);
  const quote = '<blockquote>' + esc(item.text) + '</blockquote>';
  const body = kind === "formula" ? renderFormulaExcerpt(item) : kind === "translation"
    ? '<div class="excerpt-translation"><section><h4>古籍原文</h4>' + quote + '</section>' +
      '<section><h4>白话译文</h4><blockquote>' + esc(item.translation) + '</blockquote></section></div>'
    : ["page", "layout"].includes(kind) ? '<details class="excerpt-long-text"><summary>' +
      (kind === "page" ? "查看收藏的识别文字" : "查看收藏的断句正文") + '</summary>' + quote + '</details>' : quote;
  const button = (action, label, disabled = false, css = "") => '<button type="button" class="btn xs ' + css +
    '" data-action="' + action + '"' + (disabled ? " disabled" : "") + '>' + label + '</button>';
  const original = isOriginalExcerpt(item);
  const tableUrl = item.formula?.tableId ? link + "&formula=" + encodeURIComponent(item.formula.tableId) : "";
  const sourceLabel = kind === "formula" ? (excerptRefs(item).length ? "核对原图" : "打开古籍页") : excerptLinkLabel(item);
  return '<article class="excerpt-card" data-item="' + esc(item.id) + '"><div class="excerpt-card-head">' +
    '<div class="excerpt-card-source"><span class="excerpt-kind-badge">' + EXCERPT_KINDS[kind] +
    '</span><h3>' + esc(title) + '</h3>' +
    (lines ? '<span class="excerpt-source-lines">' + esc(lines) + '</span>' : '') +
    '</div><div class="excerpt-actions"><button type="button" class="btn xs excerpt-change" data-action="review" hidden></button>' +
    (tableUrl ? '<a class="btn xs" href="' + esc(tableUrl) + '">查看方剂表</a>' : "") +
    '<a class="btn xs excerpt-open-source" href="' + esc(link) + '">' + sourceLabel +
    '</a></div></div>' + body +
    renderExcerptCitations(item) +
    (item.note ? '<div class="excerpt-note"><b>个人笔记</b><p>' + esc(item.note) + '</p></div>' : '') +
    '<footer class="excerpt-card-actions"><div class="excerpt-actions" role="group" aria-label="内容和笔记">' +
    button("copy", original ? "复制引文" : "复制内容") +
    (original ? button("image", "导出原图局部", !excerptRefs(item).length) : '') +
    (item.graph ? button("graph-json", "下载图谱快照") : '') +
    button("note", item.note ? "编辑笔记" : "添加笔记") +
    '</div><div class="excerpt-actions excerpt-order-actions" role="group" aria-label="整理收藏">' +
    button("up", "上移", index === 0) + button("down", "下移", index === count - 1) +
    button("move", "移动到专题") +
    button("remove", "移出专题", false, "excerpt-danger") + '</div></footer></article>';
}

function readExcerptTopics() {
  const stored = localStorage.getItem(excerptStorageKey);
  return stored ? normalizeDefaultCollectionName(JSON.parse(stored)) :
    [{ id: "default", name: "默认收藏", items: [] }];
}

function normalizeDefaultCollectionName(topics) {
  return topics.map(topic => topic.id === "default" && topic.name === "默认摘录"
    ? { ...topic, name: "默认收藏" } : topic);
}

function saveExcerptTopics(topics) {
  localStorage.setItem(excerptStorageKey, JSON.stringify(topics));
}

function excerptSourceLabel(item) {
  return [item.label, excerptSourceLines(item)].filter(Boolean).join(" · ");
}

const excerptSourceLines = item => (item.lines || [item.line]).filter(Boolean).join("、");
const excerptRefs = item => item.refs || (item.ref ? [item.ref] : []);

function excerptSourceUrl(item) {
  const params = new URLSearchParams();
  if (item.page) params.set("page", item.page);
  if (item.kind === "graph") {
    params.set("view", "graph");
    params.set("graphScope", item.graphScope);
    if (item.graphItem) params.set("graphItem", item.graphItem);
  } else if (item.kind === "layout") {
    params.set("view", "layout");
    params.set("layoutPage", item.page);
  } else if (item.kind === "answer") {
    params.set("view", item.room ? "chat" : "smartqa");
    if (item.room) params.set("room", item.room);
  } else {
    excerptRefs(item).forEach(ref => params.append("excerpt", ref));
  }
  return "/?" + params;
}

function excerptPageLabel(id) {
  const bookPage = /^(.*)__p(\d+)$/u.exec(id);
  return bookPage ? "《" + bookPage[1] + "》p" + bookPage[2] : id;
}

function openExcerptCapture(source) {
  excerptCaptureSource = { page: "", refs: [], lines: [], ...source };
  try {
    $("excerptCaptureTitle").textContent = source.kind === "formula" ? "收藏方剂条目" : "加入资料收藏";
    const topics = readExcerptTopics();
    const select = $("excerptDestination");
    select.replaceChildren(...topics.map(t => new Option(t.name, t.id)), new Option("＋ 新建专题", ""));
    select.value = topics.find(t => t.id === excerptTopicId)?.id ?? topics[0]?.id ?? "";
    $("excerptCaptureSource").textContent = source.kind === "formula" ? source.label : excerptSourceLabel(excerptCaptureSource);
    $("excerptCaptureQuote").textContent = excerptDetails(source);
    $("excerptCaptureName").value = "";
    $("excerptCaptureNote").value = "";
    select.onchange();
    openExcerptDialog("excerptCapture");
  } catch {
    toast("无法读取当前浏览器的收藏");
  }
}

function openExcerptDialog(id) {
  const dialog = $(id);
  dialog.querySelector(".excerpt-error").textContent = "";
  dialog.showModal();
}

$("btnAddExcerpt").onclick = () => {
  const page = curPage();
  const selected = new Set(S.selectedLines);
  const blocks = page.blocks.filter(b => selected.has(b.line_id));
  if (!blocks.some(b => b.text.trim())) return;
  const lines = blocks.map(b => b.line_id);
  const selection = window.ColumnEvidence?.excerpt(page);
  if (selection) {
    openExcerptCapture({
      kind: "ocr", page: page.id, refs: lines, lines, label: excerptPageLabel(page.id),
      text: selection.text, captureMode: "quote", sourceVersion: excerptPageVersion(page),
      columnRanges: selection.ranges
    });
    return;
  }
  openExcerptCapture({
    kind: "ocr", page: page.id, refs: lines, lines, label: excerptPageLabel(page.id),
    text: blocks.map(b => b.text).join("\n"), captureMode: "lines",
    sourceVersion: excerptPageVersion(page)
  });
};

async function captureAnswerSource(source) {
  if (!source?.page_id || !source.quote?.trim()) return;
  const pageId = source.page_id;
  let lines = [];
  let provenance = { captureMode: "quote" };
  try {
    const page = await readPage(pageId);
    lines = sourceLines(page, source);
    provenance = quoteExcerptProvenance(page, lines, source.quote);
  } catch {
    // The snapshot is still useful when the source page is temporarily unavailable.
  }
  const refs = lines.length ? lines : [...new Set([...(source.line_ids || []), source.line_id, source.block_ref].filter(Boolean))];
  const labels = lines.length ? lines : [source.line_span || source.line_id || source.line || ""].filter(Boolean);
  openExcerptCapture({ kind: "quote", page: pageId, refs, lines: labels, label: excerptPageLabel(pageId), text: source.quote, ...provenance });
}
$("excerptDestination").onchange = () => {
  const newTopic = !$("excerptDestination").value;
  $("excerptCaptureNew").hidden = !newTopic;
  $("excerptCaptureName").required = newTopic;
};
document.querySelectorAll("[data-excerpt-close]").forEach(button => {
  button.onclick = () => button.closest("dialog").close();
});

function makeExcerptTopic(topics, name) {
  if (!name) throw new Error("请输入专题名称");
  if (topics.some(topic => topic.name === name)) throw new Error("已有同名专题");
  const topic = { id: crypto.randomUUID(), name, items: [] };
  topics.push(topic);
  return topic;
}

function editExcerpts(action, { dialog, message } = {}) {
  try {
    const topics = readExcerptTopics();
    const id = action(topics);
    saveExcerptTopics(topics);
    syncExcerptStars();
    if (id !== undefined) excerptTopicId = id;
    if (dialog) $(dialog).close();
    if (S.view === "excerpts") renderExcerpts();
    if (message) toast(typeof message === "function" ? message() : message);
  } catch (error) {
    const message = error.name === "QuotaExceededError" ? "浏览器存储已满，收藏未保存" : error.message;
    if (dialog) $(dialog).querySelector(".excerpt-error").textContent = message;
    else toast(message);
  }
}

function sameExcerpt(item, source) {
  if (item.starKey && item.starKey === source.starKey) return true;
  return excerptKind(item) === excerptKind(source) && item.page === source.page &&
    (item.question || "") === (source.question || "") && (item.room || "") === (source.room || "") &&
    item.translation === source.translation && item.graph === source.graph &&
    item.formula?.tableId === source.formula?.tableId &&
    (!item.columnRanges || !source.columnRanges || JSON.stringify(item.columnRanges) === JSON.stringify(source.columnRanges)) &&
    (item.text === source.text || item.text.replace(/\s/g, "") === source.text.replace(/\s/g, "")) &&
    (JSON.stringify(excerptRefs(item)) === JSON.stringify(excerptRefs(source)) ||
     (item.line && source.lines?.length === 1 && item.line === source.lines[0]));
}

$("excerptCaptureForm").onsubmit = event => {
  event.preventDefault();
  editExcerpts(topics => {
    const id = $("excerptDestination").value;
    const topic = id ? topics.find(t => t.id === id) : makeExcerptTopic(topics, $("excerptCaptureName").value.trim());
    if (!topic) throw new Error("该专题已删除，请重新打开收藏窗口");
    const source = excerptCaptureSource;
    if (topic.items.some(item => sameExcerpt(item, source))) {
      throw new Error("这条资料已在该专题中");
    }
    topic.items.push({ ...source, id: crypto.randomUUID(), note: $("excerptCaptureNote").value.trim() });
    return topic.id;
  }, { dialog: "excerptCapture", message: "已加入资料收藏" });
};

function excerptSearchTerms() {
  return $("excerptSearch").value.normalize("NFKC").toLowerCase().trim().split(/\s+/u).filter(Boolean);
}

function matchesExcerptSearch(item, terms) {
  if (!terms.length) return true;
  const fields = [item.label, item.page, excerptSourceLines(item), item.question, item.text, item.note,
    item.translation, item.formula?.name, EXCERPT_KINDS[excerptKind(item)],
    ...(item.citations || []).flatMap(cite => [cite.page, cite.label, cite.line, cite.quote])];
  const searchable = fields.join("\n").normalize("NFKC").toLowerCase();
  return terms.every(term => searchable.includes(term));
}

function renderExcerpts() {
  clearTimeout(excerptSearchTimer);
  let topics;
  let loadError = false;
  try { topics = readExcerptTopics(); }
  catch { topics = []; loadError = true; }
  const topic = topics.find(t => t.id === excerptTopicId) || topics[0];
  excerptTopicId = topic?.id ?? null;
  const url = new URL(location.href);
  if (topic) url.searchParams.set("topic", topic.id);
  else url.searchParams.delete("topic");
  history.replaceState(history.state, "", url);
  window.WorkbenchHistory?.changed();
  const terms = excerptSearchTerms();
  const matches = new Map(topics.map(t => [t.id, t.items.filter(item => matchesExcerptSearch(item, terms))]));
  const countsForSearch = [...matches.values()].filter(items => items.length);
  const totalMatches = countsForSearch.reduce((sum, items) => sum + items.length, 0);
  $("excerptSearchStatus").textContent = terms.length
    ? totalMatches + " 条匹配 · " + countsForSearch.length + " 个专题" : "";
  $("excerptTopicList").innerHTML = topics.map(t => `
    <button type="button" class="excerpt-topic" data-topic="${esc(t.id)}" aria-pressed="${t === topic}">
      <span>${esc(t.name)}</span><span class="excerpt-topic-count">${terms.length ? matches.get(t.id).length + " / " : ""}${t.items.length}</span>
    </button>`).join("");
  $("excerptNewTopic").disabled = loadError;
  $("excerptTopicTitle").textContent = topic?.name ?? "我的收藏";
  const allItems = topic?.items ?? [];
  const matchingItems = matches.get(topic?.id) ?? [];
  const counts = new Map();
  for (const item of matchingItems) counts.set(excerptKind(item), (counts.get(excerptKind(item)) || 0) + 1);
  const items = excerptKindFilter ? matchingItems.filter(item => excerptKind(item) === excerptKindFilter) : matchingItems;
  $("excerptCount").textContent = topic ? items.length + " 条资料" : "";
  $("excerptKinds").innerHTML = [["", "全部"], ...Object.entries(EXCERPT_KINDS)].map(([key, label]) =>
    '<button type="button" class="btn xs" data-excerpt-kind="' + key + '" aria-pressed="' + (key === excerptKindFilter) +
    '">' + label + " " + (key ? counts.get(key) || 0 : matchingItems.length) + "</button>").join("");
  $("excerptRenameTopic").disabled = !topic;
  $("excerptDeleteTopic").disabled = !topic;
  $("excerptExport").disabled = !allItems.length;
  $("excerptBackup").disabled = loadError || !topics.length;
  $("excerptCards").innerHTML = items.map((item, index) => renderExcerptCard(item, index, items.length)).join("") ||
    '<p class="excerpt-empty">' + (loadError ? "无法读取当前浏览器的收藏。" :
      !topic ? "新建一个专题，开始整理资料。" : terms.length ? "当前专题和类别没有匹配项。" :
      excerptKindFilter ? "当前专题还没有此类收藏。" :
      "在识别、问答或其他工作台加入资料，随后可在这里整理。") + "</p>";
  refreshExcerptSources(topic);
}

function getExcerptTopic(topics, topicId = excerptTopicId) {
  const topic = topics.find(t => t.id === topicId);
  if (!topic) throw new Error("该专题已删除");
  return topic;
}

function openExcerptEditor(action, value = "", itemId = "") {
  const note = action === "note";
  const move = action === "move";
  excerptEditAction = { action, itemId, topicId: excerptTopicId };
  $("excerptEditTitle").textContent = {
    note: "编辑个人笔记", new: "新建专题", rename: "重命名专题", move: "移动到专题"
  }[action];
  $("excerptEditSubmit").textContent = move ? "移动收藏" : "保存";
  $("excerptMoveField").hidden = !move;
  $("excerptNoteField").hidden = !note;
  $("excerptNameField").hidden = note;
  $("excerptName").required = !note;
  const field = $(move ? "excerptMoveDestination" : note ? "excerptNote" : "excerptName");
  if (move) {
    const destinations = readExcerptTopics().filter(topic => topic.id !== excerptTopicId);
    field.replaceChildren(...destinations.map(topic => new Option(topic.name, topic.id)), new Option("＋ 新建专题", ""));
    field.value = destinations[0]?.id ?? "";
    $("excerptName").value = "";
    field.onchange();
  } else {
    field.value = value;
  }
  openExcerptDialog("excerptEdit");
  field.focus();
}

$("excerptMoveDestination").onchange = () => {
  const creating = !$("excerptMoveDestination").value;
  $("excerptNameField").hidden = !creating;
  $("excerptName").required = creating;
};

$("excerptEditForm").onsubmit = event => {
  event.preventDefault();
  let movedTo;
  editExcerpts(topics => {
    const { action, itemId, topicId } = excerptEditAction;
    const name = $("excerptName").value.trim();
    if (action === "new") return makeExcerptTopic(topics, name).id;
    const topic = getExcerptTopic(topics, topicId);
    if (action === "rename") {
      if (!name) throw new Error("请输入专题名称");
      if (topics.some(t => t.id !== topic.id && t.name === name)) throw new Error("已有同名专题");
      topic.name = name;
      return;
    }
    const index = topic.items.findIndex(item => item.id === itemId);
    if (index < 0) throw new Error("这条收藏已移出专题");
    const item = topic.items[index];
    if (action === "note") {
      item.note = $("excerptNote").value.trim();
      return;
    }
    const destinationId = $("excerptMoveDestination").value;
    const destination = destinationId ? getExcerptTopic(topics, destinationId) : makeExcerptTopic(topics, name);
    if (destination.id === topic.id) throw new Error("请选择其他专题");
    if (destination.items.some(other => sameExcerpt(other, item))) throw new Error("目标专题已有相同资料，请选择其他专题。");
    const moved = destination.items.some(other => other.id === item.id) ? { ...item, id: crypto.randomUUID() } : item;
    destination.items.push(moved);
    topic.items.splice(index, 1);
    movedTo = destination.name;
  }, { dialog: "excerptEdit", message: () => movedTo ? "已移动到「" + movedTo + "」" : "已保存" });
};

$("excerptBrowse").onclick = () => {
  switchView("recognize");
  switchStructTab("text");
};
$("excerptNewTopic").onclick = () => openExcerptEditor("new");
$("excerptRenameTopic").onclick = () => openExcerptEditor("rename", $("excerptTopicTitle").textContent);
$("excerptDeleteTopic").onclick = () => {
  if (!confirm("删除专题「" + $("excerptTopicTitle").textContent + "」及其中的所有收藏？")) return;
  editExcerpts(topics => {
    const topic = getExcerptTopic(topics);
    topics.splice(topics.indexOf(topic), 1);
    return null;
  }, { message: "已删除专题" });
};
$("excerptTopicList").onclick = event => {
  const button = event.target.closest("[data-topic]");
  if (!button) return;
  excerptTopicId = button.dataset.topic;
  renderExcerpts();
  $("excerptTopicList").querySelector('[aria-pressed="true"]')?.focus();
};
$("excerptSearch").oninput = () => {
  clearTimeout(excerptSearchTimer);
  excerptSearchTimer = setTimeout(() => {
    if (S.view === "excerpts") renderExcerpts();
  }, 180);
};

$("excerptKinds").onclick = event => {
  const button = event.target.closest("[data-excerpt-kind]");
  if (!button) return;
  excerptKindFilter = button.dataset.excerptKind;
  renderExcerpts();
  $("excerptKinds").querySelector('[aria-pressed="true"]')?.focus();
};
$("excerptCards").onclick = event => {
  const button = event.target.closest("[data-action]");
  if (!button) return;
  const action = button.dataset.action;
  const card = button.closest("[data-item]");
  const id = card.dataset.item;
  if (["copy", "image", "review", "graph-json"].includes(action)) {
    handleExcerptSourceAction(action, button, id);
    return;
  }
  if (action === "note" || action === "move") {
    openExcerptEditor(action, card.querySelector(".excerpt-note p")?.textContent || "", id);
    return;
  }
  if (action === "remove" && !confirm("将这条收藏移出当前专题？")) return;
  editExcerpts(topics => {
    const items = getExcerptTopic(topics).items;
    const index = items.findIndex(item => item.id === id);
    if (index < 0) throw new Error("这条收藏已移出专题");
    if (action === "remove") items.splice(index, 1);
    else {
      const terms = excerptSearchTerms();
      const visible = items.flatMap((item, position) => matchesExcerptSearch(item, terms) &&
        (!excerptKindFilter || excerptKind(item) === excerptKindFilter) ? [position] : []);
      const target = visible[visible.indexOf(index) + (action === "up" ? -1 : 1)];
      if (target !== undefined) [items[target], items[index]] = [items[index], items[target]];
    }
  });
  const current = [...$("excerptCards").children].find(el => el.dataset.item === id);
  if (current) {
    (current.querySelector(`[data-action="${action}"]:enabled`) || current.querySelector('[data-action="note"]'))?.focus();
  }
};

function excerptMarkdown(topic) {
  const literal = text => text.replace(/[\\`*_{}\[\]()#+.!|<>~-]/g, "\\$&");
  const parts = ["# " + literal(topic.name)];
  topic.items.forEach((item, i) => {
    const source = excerptSourceLabel(item);
    const link = new URL(excerptSourceUrl(item), location.origin).href;
    const quote = excerptDetails(item).split(/\r?\n/).map(line => "> " + literal(line)).join("\n");
    parts.push("## " + (i + 1) + ". " + literal(source) + "\n\n" + quote + "\n\n[" + excerptLinkLabel(item) + "](<" + link + ">)");
    excerptCitationGroups(item.citations).forEach(group => {
      parts.push("**" + group.label + "**\n\n" + group.items.map(cite => {
        const source = new URL(excerptSourceUrl({ page: cite.page, refs: cite.refs }), location.origin).href;
        return "- [" + literal(excerptCitationLabel(cite)) + "](<" + source + ">) " +
          literal(cite.quote.replace(/\r?\n/g, " "));
      }).join("\n"));
    });
    if (item.note) parts.push("**个人笔记**\n\n" + item.note.split(/\r?\n/).map(literal).join("  \n"));
  });
  return parts.join("\n\n") + "\n";
}

$("excerptExport").onclick = () => {
  try {
    const topic = getExcerptTopic(readExcerptTopics());
    if (!topic.items.length) return;
    const filename = topic.name.replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_") + ".md";
    downloadFile(filename, excerptMarkdown(topic), "text/markdown;charset=utf-8");
  } catch (error) {
    toast("导出失败：" + error.message);
  }
};

const excerptBackupFormat = "tcm-excerpts";
$("excerptBackup").onclick = () => {
  try {
    const data = { format: excerptBackupFormat, version: 2, topics: readExcerptTopics() };
    downloadFile("资料收藏备份.json", JSON.stringify(data, null, 2), "application/json;charset=utf-8");
  } catch (error) {
    toast("备份失败：" + error.message);
  }
};
$("excerptRestore").onclick = () => $("excerptBackupInput").click();
$("excerptBackupInput").onchange = async event => {
  const input = event.target;
  const file = input.files[0];
  input.value = "";
  if (!file) return;
  try {
    if (file.size > 5 * 1024 * 1024) throw new Error("备份文件超过 5 MB");
    const topics = parseExcerptBackup(await file.text());
    let added = 0;
    editExcerpts(localTopics => {
      if (!localStorage.getItem(excerptStorageKey)) localTopics.length = 0;
      let first = null;
      for (const topic of topics) {
        const same = t => t.name === topic.name && JSON.stringify(t.items) === JSON.stringify(topic.items);
        if (localTopics.some(same)) continue;
        const name = topic.name;
        for (let i = 1; localTopics.some(t => t.name === topic.name); i++) {
          const suffix = i === 1 ? "（导入）" : "（导入 " + i + "）";
          topic.name = name.slice(0, 80 - suffix.length) + suffix;
          if (localTopics.some(same)) break;
        }
        if (localTopics.some(same)) continue;
        if (localTopics.some(t => t.id === topic.id)) topic.id = crypto.randomUUID();
        localTopics.push(topic);
        first ??= topic.id;
        added++;
      }
      return first ?? undefined;
    }, { message: () => added ? "已导入 " + added + " 个专题" : "没有需要导入的新专题" });
  } catch (error) {
    toast("导入失败：" + error.message);
  }
};

function parseExcerptBackup(text) {
  const data = JSON.parse(text);
  const string = (value, min, max) =>
    typeof value === "string" && value.length <= max && value.trim().length >= min;
  const strings = value =>
    Array.isArray(value) && value.every(field => string(field, 1, 500));
  const citationValid = cite => cite && string(cite.page, 1, 500) && string(cite.label, 1, 500) &&
    string(cite.quote, 1, 500000) && string(cite.line, 0, 500) && strings(cite.refs) &&
    (cite.cited === undefined || typeof cite.cited === "boolean") &&
    (cite.index === undefined || Number.isSafeInteger(cite.index) && cite.index > 0);
  const formulaValid = record => record && string(record.name, 1, 500) && string(record.tableId, 0, 700) &&
    string(record.nameStatus, 0, 500) && string(record.continuation, 0, 500) && strings(record.headers) &&
    record.headers.length > 0 && Array.isArray(record.rows) && record.rows.length > 0 &&
    record.rows.every(row => row && string(row.processing, 0, 500000) && Array.isArray(row.cells) &&
      row.cells.length === record.headers.length && row.cells.every(cell => cell &&
        string(cell.text, 0, 500000) && string(cell.status, 0, 500) && string(cell.scope, 0, 500) && strings(cell.refs)));
  const itemValid = item => item && string(item.id, 1, 100) && string(item.page, isOriginalExcerpt(item) || item.kind === "formula" ? 1 : 0, 500) &&
    (item.kind !== "formula" || formulaValid(item.formula)) &&
    (item.kind === undefined || Object.hasOwn(EXCERPT_KINDS, item.kind)) &&
    (item.kind !== "translation" || string(item.translation, 1, 500000)) &&
    (item.kind !== "graph" || (string(item.graph, 1, 4500000) && ["cur", "book", "all"].includes(item.graphScope) &&
      string(item.graphItem, 0, 500))) &&
    (item.starKey === undefined || string(item.starKey, 1, 1200)) &&
    (item.question === undefined || string(item.question, 0, 4000)) &&
    (item.room === undefined || string(item.room, 0, 500)) &&
    (item.citations === undefined || Array.isArray(item.citations) && item.citations.every(citationValid)) &&
    string(item.label, 1, 500) && string(item.text, 1, 500000) && string(item.note, 0, 4000) &&
    (item.refs !== undefined ? strings(item.refs) : string(item.ref, 1, 500)) &&
    (item.lines !== undefined ? strings(item.lines) : string(item.line, 0, 500)) &&
    (item.captureMode === undefined || ["lines", "quote"].includes(item.captureMode)) &&
    (item.sourceVersion === undefined || Number.isSafeInteger(item.sourceVersion) && item.sourceVersion > 0) &&
    (item.sourceText === undefined || string(item.sourceText, 0, 500000)) &&
    (item.keptSourceText === undefined || string(item.keptSourceText, 0, 500000));
  const topicValid = topic => topic && string(topic.name, 1, 80) && string(topic.id, 1, 100) &&
    Array.isArray(topic.items) && topic.items.every(itemValid) &&
    new Set(topic.items.map(item => item.id)).size === topic.items.length;
  if (data?.format !== excerptBackupFormat || ![1, 2].includes(data.version) ||
      !Array.isArray(data.topics) || !data.topics.every(topicValid)) {
    throw new Error("请选择本系统导出的有效收藏备份");
  }
  return normalizeDefaultCollectionName(data.topics);
}

window.addEventListener("pageshow", event => {
  if (event.persisted && S.view === "excerpts") renderExcerpts();
});
window.addEventListener("storage", event => {
  if (event.key !== excerptStorageKey && event.key !== null) return;
  syncExcerptStars();
  if (S.view === "excerpts") renderExcerpts();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && S.view === "excerpts") refreshExcerptSources(readExcerptTopics().find(t => t.id === excerptTopicId));
});
