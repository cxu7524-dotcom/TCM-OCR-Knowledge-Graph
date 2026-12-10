"use strict";

const _AUDIT_REVIEW_LOG_REASONS = new Set([
  "llm_rejected_rule_item",
  "unknown_endpoint_or_anchor",
  "relation_object_evidence_mismatch",
  "entity_only_in_failed_relation",
  "entity_name_not_in_evidence",
  "ambiguous_entity_name",
  "subject_anchor_mismatch",
  "composition_anchor_mismatch",
  "dose_anchor_mismatch",
  "invalid_relation_direction",
  "invalid_entry_anchor",
  "relation_entry_scope_mismatch",
  "rejected_rule_occurrence",
  "unknown_candidate_subject",
  "quote_not_found",
  "invalid_quote_position",
  "ambiguous_quote",
  "outside_target",
  "relation_rejected",
  "subject_not_in_evidence",
  "missing_evidence",
  "invalid_evidence",
]);

const _AUDIT_REASON_ZH = {
  llm_rejected_rule_item: "大模型复核剔除规则误识",
  llm_uncertain_rule_item: "大模型复核存疑（待人工核查）",
  unknown_endpoint_or_anchor: "候选关系的实体或条目锚点未定位",
  relation_object_evidence_mismatch: "候选关系证据未覆盖客体原文位置",
  entity_only_in_failed_relation: "候选实体仅出现在未通过校验的关系中",
  entity_name_not_in_evidence: "候选实体名未在引用原文中定位",
  ambiguous_entity_name: "候选实体名在引用原文中多次出现且未指定位置",
  subject_anchor_mismatch: "关系主体与条目锚点不一致",
  composition_anchor_mismatch: "组成关系主体与方剂锚点不一致",
  dose_anchor_mismatch: "剂量关系主体与药材锚点不一致",
  relation_entry_scope_mismatch: "关系证据与条目锚点分属不同条目范围",
  rejected_rule_occurrence: "与已剔除的规则误识重复",
  unknown_candidate_subject: "候选主体 ID 未定位",
  outside_target: "证据超出目标块范围",
  continuation_entry_conflict: "页首续文与后续新方范围冲突",
  condition_missing: "条件加味缺少完整限定条件",
  addition_role_uncertain: "「加」字作用角色待核",
  negated_addition: "原文为否定/禁加，不能转为肯定配伍",
  composition_after_preparation_uncertain: "位于制法之后，缺少独立配伍证据",
  uncertain_ocr_herb: "药名 OCR 识读存疑",
};

function fieldSources(page, table, r, c) {
  const detail = table.field_details?.[r]?.[c];
  const scope = table.cell_ref_scopes?.[r]?.[c] || "无";
  const evidence = detail?.source || detail?.evidence_context;
  const expectedRefs = table.cell_refs_multi?.[r]?.[c] || [];
  if (!evidence || !Array.isArray(evidence.sources) || !expectedRefs.length) return { indices: [], scope };
  const indices = [];
  for (const src of evidence.sources) {
    const ref = String(src.block_ref || "");
    if (!ref || !expectedRefs.includes(ref)) return { indices: [], scope };
    const idx = page.blocks.findIndex(b => b.block_ref === ref && b.page_id === page.id);
    const b = page.blocks[idx], range = src.block_raw_range;
    if (!b || blockIndexOfRef(page, ref) !== idx || !Array.isArray(range) || range.length !== 2 ||
        !Number.isInteger(range[0]) || !Number.isInteger(range[1]) || range[0] < 0 ||
        range[1] < range[0] || range[1] > Array.from(String(b.text || "")).length ||
        Array.from(String(b.text || "")).slice(range[0], range[1]).join("") !== String(src.text || "")) return { indices: [], scope };
    indices.push(idx);
  }
  if (new Set(evidence.sources.map(s => s.block_ref)).size !== new Set(expectedRefs).size) return { indices: [], scope };
  return { indices: [...new Set(indices)], scope };
}

const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const VIEW_IDS = { recognize: "viewRecognize", smartqa: "viewSmartQA", graph: "viewGraph", chat: "viewChat", excerpts: "viewExcerpts", reading: "viewPlainReading", layout: "viewPageLayout" };
const VIEW_NAMES = { recognize: "古籍识别", smartqa: "智能问答", graph: "知识图谱", chat: "聊天室", excerpts: "资料收藏", reading: "古文今译", layout: "古籍断句排版" };
const viewButtons = document.querySelectorAll(".topbar button[data-view]");
const EMPTY_PAGE = { id: "", blocks: [], tables: [], entities: [], triples: [], unresolved: [] };
const S = {
  healthData: null,
  view: "recognize", page: EMPTY_PAGE, pages: [], pageId: "", cachedPages: new Map(),
  bookId: "", books: [], bookDetail: null, catalogTicket: 0, booksTicket: 0, catalogLoading: true,
  selection: 0, pageStatus: "", structTab: "text", entFilter: "", selectedLines: [],
  rangeMode: false, lineAnchor: "",
  pendingReviews: [], handledAuditKeys: new Set(), pendingReviewError: "",
  zoom: 100, qaOpen: true, returnOrigin: null, showBoxes: true, showTags: true,
  kgScope: "cur", kgPageId: null, kgBookId: null, graphPages: new Map()
};
const UPLOAD_HINT = "拖拽或点击上传（PNG / JPG / BMP / WebP / TIFF）";
const rerunningPages = new Set();

async function api(path, options) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail || data?.error?.message || data?.message;
    const error = new Error(typeof detail === "string" ? detail : "请求失败（HTTP " + response.status + "）");
    error.status = response.status;
    error.code = data?.code;
    throw error;
  }
  if (!data) throw new Error("服务返回了无法读取的数据");
  return data;
}
const post = (path, body) => api(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
});
const query = (path, params) => path + "?" + new URLSearchParams(params);
const ocrPath = id => "/api/pages/" + encodeURIComponent(id) + "/ocr";
const curPage = () => S.page;

let toastTimer;
function toast(message) {
  const el = $("toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 3500);
}

function switchView(view, updateUrl = true) {
  if (S.view !== view) stopReadingSpeech();
  S.view = view;
  viewButtons.forEach(btn => {
    const active = btn.dataset.view === view;
    btn.classList.toggle("active", active);
    if (active) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });
  document.querySelectorAll(".view-page").forEach(pane => {
    pane.classList.toggle("active", pane.id === VIEW_IDS[view]);
  });
  closeLibrary();
  if (view === "graph") requestAnimationFrame(() => { if (S.view === "graph") loadGraph(); });
  if (view === "smartqa") {
    renderSmartQA();
    refreshSmartQaPages();
  }
  if (view === "chat") refreshChat();
  if (view === "excerpts") renderExcerpts();
  if (view === "reading") showPlainReading(curPage(), { refresh: true });
  if (view === "layout") showPageLayout();
  else renderLibraryTitle();
  if (updateUrl) syncAddress();
}

function syncAddress() {
  const url = new URL(location.href);
  if (S.pageId) url.searchParams.set("page", S.pageId);
  else url.searchParams.delete("page");
  if (S.view === "recognize") url.searchParams.delete("view");
  else url.searchParams.set("view", S.view);
  if (S.view !== "excerpts") url.searchParams.delete("topic");
  if (S.view === "graph") {
    url.searchParams.set("graphScope", S.kgScope);
    const graphId = graphSelection();
    if (graphId) url.searchParams.set("graphItem", graphId);
    else url.searchParams.delete("graphItem");
  } else {
    url.searchParams.delete("graphScope");
    url.searchParams.delete("graphItem");
  }
  if (S.view !== "layout") url.searchParams.delete("layoutPage");
  if (S.view === "chat" && CR.room) url.searchParams.set("room", CR.room);
  else url.searchParams.delete("room");
  url.searchParams.delete("step");
  history.replaceState(null, "", url);
}

function closeLibrary() {
  $("libPop").classList.remove("open");
  $("btnLib").setAttribute("aria-expanded", "false");
}
$("btnLib").onclick = () => {
  const open = $("libPop").classList.toggle("open");
  $("btnLib").setAttribute("aria-expanded", String(open));
  if (open) $("librarySearch").focus();
};
document.addEventListener("click", e => {
  if (!$("libWrap").contains(e.target)) closeLibrary();
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && $("libPop").classList.contains("open")) {
    closeLibrary();
    $("btnLib").focus();
  }
});
viewButtons.forEach(btn => {
  btn.onclick = () => switchView(btn.dataset.view);
});

const displayName = page => page.is_demo ? page.page_id + " · 示例" : page.page_id;
const pageLabel = p => S.bookId && p.page_no ? "第 " + p.page_no + " 页" : "散页";

function renderLibraryTitle(bookTitle) {
  const layout = S.view === "layout";
  const label = layout ? $("pageLayoutBook").textContent
    : bookTitle || S.books.find(b => b.book_id === S.bookId)?.title ||
      S.bookDetail?.book?.title || (S.bookId ? "当前书籍" : "未归属散页");
  $("curPageShort").textContent = label;
  $("btnLib").title = label;
  $("btnLib").toggleAttribute("data-layout-context", layout);
}

function renderLibrary() {
  const listedBook = S.books.find(b => b.book_id === S.bookId);
  const title = listedBook?.title || S.bookDetail?.book?.title || (S.bookId ? "当前书籍" : "未归属散页");
  renderLibraryTitle(title);
  const books = S.bookId && !listedBook ? [...S.books, {book_id: S.bookId, title}] : S.books;
  const options = '<option value="">未归属散页</option>' + books.map(b =>
    '<option value="' + esc(b.book_id) + '">' + esc(b.title) + '</option>').join("");
  for (const id of ["topBookSelect", "scanBookSelect"]) { $(id).innerHTML = options; $(id).value = S.bookId; }
  $("editBook").disabled = !S.bookId;
  $("libraryCount").textContent = S.catalogLoading ? "正在读取书页…" : "共 " + S.pages.length + " 页";
  const emptyMessage = S.catalogLoading ? "正在读取已入库书页…" : "古籍库暂无入库页面";
  const search = $("librarySearch").value.trim().toLowerCase();
  const matches = S.pages.filter(p => [p.page_id, p.image_path, displayName(p)]
    .some(value => String(value || "").toLowerCase().includes(search)));
  $("libList").innerHTML = matches.map(p => '<button type="button" class="lib-item ' +
    (p.page_id === S.pageId ? "cur" : "") + '" data-page="' + esc(p.page_id) + '">' +
    '<span class="lib-item-top">' + esc(pageLabel(p) + " · " + displayName(p)) + '</span><span class="lib-item-desc">' +
    esc(p.engine || "") + "</span></button>").join("") ||
    '<p class="local-note">' + (search && !S.catalogLoading ? "没有匹配的古籍页" : emptyMessage) + "</p>";

  const starred = excerptStarKeys();
  $("scanFilmstrip").innerHTML = S.pages.map(p => {
    const url = p.image_url || "";
    const thumbnail = url && !p.is_demo && !/\.tiff?$/i.test(p.image_path || "")
      ? '<img alt="" loading="lazy" src="' + esc(url) + '">' : "";
    const current = p.page_id === S.pageId;
    const key = "page:" + p.page_id;
    const caption = thumbnail + '<span class="thumb-meta"><b>' + esc(pageLabel(p)) + "</b><span>" + esc(p.page_id) + "</span></span>";
    const star = !p.book_id && !p.is_demo ? excerptStarButton(key, "散页 " + p.page_id, starred.has(key), 'data-star-page="' + esc(p.page_id) + '"') : "";
    return '<div class="thumb-card' + (current ? " cur" : "") + '"><button type="button" class="thumb-open" data-page="' +
      esc(p.page_id) + '"' + (current ? ' aria-current="page"' : "") + '>' + caption + "</button>" + star + "</div>";
  }).join("") || '<p class="local-note">' + (S.catalogLoading ? emptyMessage : "上传扫描页或加载项目示例。") + '</p>';
}
$("librarySearch").oninput = renderLibrary;

function choosePage(event) {
  const button = event.target.closest("[data-page]");
  if (!button) return;
  closeLibrary();
  S.returnOrigin = null;
  if (S.view === "layout") {
    chooseLayoutPage(button.dataset.page);
    return;
  }
  if (S.view !== "reading") switchView("recognize");
  selectPage(button.dataset.page);
}
$("libList").onclick = choosePage;
$("scanFilmstrip").onclick = async event => {
  const star = event.target.closest("[data-star-page]");
  if (!star) return choosePage(event);
  const id = star.dataset.starPage;
  const starKey = star.dataset.excerptStar;
  if (excerptStarKeys().has(starKey)) return toggleExcerptStar({ starKey });
  star.disabled = true;
  try {
    const page = await readPage(id);
    const text = page.blocks.map(block => block.text).join("\n").trim();
    if (!excerptStarKeys().has(starKey)) toggleExcerptStar({ kind: "page", page: id,
      label: excerptPageLabel(id), text: text || "该散页暂无识别文字。",
      sourceVersion: excerptPageVersion(page), starKey });
  } catch (error) {
    toast("无法收藏散页：" + error.message);
  } finally { star.disabled = false; }
};
$("scanFilmstrip").addEventListener("error", e => {
  if (e.target.tagName === "IMG") e.target.remove();
}, true);

// Public entry points for future queue and whole-book features. Refresh never changes selection.
async function refreshBooks() {
  const ticket = ++S.booksTicket;
  const data = await api("/api/books");
  if (ticket === S.booksTicket) { S.books = data.books || []; renderLibrary(); }
  return data;
}
function fetchBookCatalog(bookId) {
  return bookId ? api("/api/books/" + encodeURIComponent(bookId))
    : api(query("/api/pages", { book_id: "__unassigned__" }));
}

async function refreshCurrentBook() {
  const bookId = S.bookId, ticket = ++S.catalogTicket;
  const data = await fetchBookCatalog(bookId);
  if (ticket !== S.catalogTicket || bookId !== S.bookId) return false;
  S.bookDetail = bookId ? data : null;
  S.pages = data.pages || [];
  for (const page of S.pages) S.graphPages.set(page.page_id, page);
  renderPage();
  return true;
}
function setBookContext(bookId, pages = [], bookDetail = null) {
  S.bookId = bookId || "";
  S.bookDetail = bookDetail;
  S.pages = pages;
  const ticket = ++S.catalogTicket;
  window.dispatchEvent(new CustomEvent("workbench:book-selected", { detail: { bookId: S.bookId } }));
  renderLibrary();
  return ticket;
}

let citationNavigation = 0;
async function switchBook(bookId, { selectFirst = true, navigation = null } = {}) {
  if (navigation === null) { ++citationNavigation; S.returnOrigin = null; }
  const ticket = setBookContext(bookId);
  // Clear the old page immediately, so a pending selection cannot restore it.
  if (selectFirst) await selectPage("");
  if (ticket !== S.catalogTicket || S.bookId !== (bookId || "")) return false;
  const ok = await refreshCurrentBook();
  if (ok && selectFirst && ticket + 1 === S.catalogTicket && !S.pageId) await selectPage(S.pages[0]?.page_id || "");
  return ok;
}
window.workbenchBooks = { refreshBooks, refreshCurrentBook, switchBook };
for (const id of ["topBookSelect", "scanBookSelect"]) $(id).onchange = e => {
  switchBook(e.target.value).catch(error => toast("切换书籍失败：" + error.message));
};

let editingBookId = "", orderDraft = [], orderPageNumbers = [];
function renderBookOrder() {
  $("bookOrder").innerHTML = orderDraft.map((p, i) => '<li><span>' + esc("第 " + orderPageNumbers[i] + " 页 · " + p.page_id) +
    '</span><button class="btn xs" type="button" data-move="-1" data-index="' + i + '" ' + (i === 0 ? 'disabled' : '') +
    '>上移</button><button class="btn xs" type="button" data-move="1" data-index="' + i + '" ' + (i === orderDraft.length - 1 ? 'disabled' : '') + '>下移</button></li>').join("") || '<li>暂无书页</li>';
}
$("bookOrder").onclick = e => {
  const btn = e.target.closest("[data-move]"); if (!btn) return;
  const i = Number(btn.dataset.index), j = i + Number(btn.dataset.move);
  [orderDraft[i], orderDraft[j]] = [orderDraft[j], orderDraft[i]]; renderBookOrder();
};
function openBookEditor(create) {
  const book = create ? {} : S.bookDetail?.book;
  if (!book) return toast("书籍详情尚未加载，请重试。");
  editingBookId = create ? "" : S.bookId;
  $("bookDialogTitle").textContent = create ? "新建书籍" : "管理书籍";
  for (const [id, field] of [["bookTitle", "title"], ["bookAuthor", "author"], ["bookDynasty", "dynasty"], ["bookDescription", "description"]]) $(id).value = book[field] || "";
  $("bookOrderArea").hidden = create;
  $("bookDeleteKeep").hidden = $("bookDeleteAll").hidden = create;
  $("bookFormError").textContent = "";
  orderDraft = S.pages.slice(); orderPageNumbers = S.pages.map(p => p.page_no);
  renderBookOrder(); $("bookDialog").showModal();
}
$("topNewBook").onclick = $("scanNewBook").onclick = () => { closeLibrary(); openBookEditor(true); };
$("editBook").onclick = () => openBookEditor(false);
$("bookCancel").onclick = () => $("bookDialog").close();
$("bookForm").onsubmit = async e => {
  e.preventDefault();
  const title = $("bookTitle").value.trim();
  if (!title) { $("bookFormError").textContent = "请输入书名。"; return; }
  const body = { title, author: $("bookAuthor").value, dynasty: $("bookDynasty").value, description: $("bookDescription").value };
  if (editingBookId) body.page_order = orderDraft.map(p => p.page_id);
  const id = editingBookId;
  const submit = e.submitter; if (submit) submit.disabled = true;
  try {
    await api(id ? "/api/books/" + encodeURIComponent(id) : "/api/books", { method: id ? "PATCH" : "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    $("bookDialog").close();
    if (id) window.dispatchEvent(new CustomEvent("workbench:book-changed", { detail: { bookId: id } }));
    try {
      await refreshBooks();
      if (id && S.bookId === id) await refreshCurrentBook();
      toast(id ? "书籍已保存。" : "书籍已创建，可从书籍列表选择。");
    } catch (error) { toast("书籍已保存，但列表刷新失败：" + error.message); }
  } catch (error) { $("bookFormError").textContent = "保存失败：" + error.message; }
  finally { if (submit) submit.disabled = false; }
};
async function deleteBook(deletePages) {
  const id = editingBookId;
  if (!id || !confirm(deletePages ? "确认删除此书及全部书页？页面识别数据也将删除，无法撤销。" : "确认删除此书？书页将保留为未归属散页。")) return;
  const selection = S.selection, previousPage = S.pageId;
  $("bookDeleteKeep").disabled = $("bookDeleteAll").disabled = true;
  try {
    await api("/api/books/" + encodeURIComponent(id) + "?delete_pages=" + deletePages, { method: "DELETE" });
    $("bookDialog").close();
    window.dispatchEvent(new CustomEvent("workbench:book-changed", { detail: { bookId: id, deleted: true } }));
    if (deletePages) for (const p of orderDraft) S.cachedPages.delete(p.page_id);
    await refreshBooks().catch(error => toast("书籍已删除，但列表刷新失败：" + error.message));
    if (S.bookId === id && S.selection === selection) {
      if (deletePages) await switchBook("");
      else {
        await switchBook("", { selectFirst: false });
        if (S.selection === selection && S.pageId === previousPage) renderPage();
      }
    }
    toast(deletePages ? "书籍及书页已删除。" : "书籍已删除，书页已保留为散页。");
  } catch (error) { $("bookFormError").textContent = "删除失败：" + error.message; }
  finally { $("bookDeleteKeep").disabled = $("bookDeleteAll").disabled = false; }
}
$("bookDeleteKeep").onclick = () => deleteBook(false);
$("bookDeleteAll").onclick = () => deleteBook(true);

function validBox(bbox) {
  return Array.isArray(bbox) && bbox.length === 4 && bbox.every(Number.isFinite)
    && bbox[2] > bbox[0] && bbox[3] > bbox[1];
}

function normalizePage(id, result) {
  const page = result.page || {};
  return {
    ...page, id, result,
    width: page.width > 0 ? page.width : 720,
    height: page.height > 0 ? page.height : 1000,
    imageUrl: result.image_url || result.image?.url || "", is_demo: Boolean(result.is_demo),
    blocks: (result.blocks || page.blocks || []).map((b, i) => ({
      ...b, line_id: String(b.line_id || ""), text: String(b.text || ""),
      text_norm: String(b.text_norm || ""), reading_order: b.reading_order ?? i + 1
    })),
    tables: result.tables || page.tables || [],
    entities: result.entities || [], triples: result.triples || [],
    unresolved: result.unresolved || page.unresolved || []
  };
}

async function readPage(id, { fresh = false } = {}) {
  if (fresh || !S.cachedPages.has(id)) {
    const pending = api(ocrPath(id)).then(result => normalizePage(id, result));
    S.cachedPages.set(id, pending);
    pending.catch(() => {
      if (S.cachedPages.get(id) === pending) S.cachedPages.delete(id);
    });
  }
  return S.cachedPages.get(id);
}

async function selectPage(id, { lineIds = [], source = null, excerptRefs = [], navigation = null } = {}) {
  if (navigation === null) ++citationNavigation;
  const ticket = ++S.selection;
  S.pageId = id;
  S.page = EMPTY_PAGE;
  S.selectedLines = [];
  S.lineAnchor = "";
  S.rangeMode = false;
  S.pendingReviews = [];
  S.handledAuditKeys = new Set();
  S.pendingReviewError = "";
  S.pageStatus = id ? "正在读取识别结果…" : "请上传扫描页或加载项目示例。";
  $("lineSearch").value = "";
  const url = new URL(location.href);
  if (!excerptRefs.length && (url.searchParams.has("excerpt") || url.searchParams.get("page") !== id)) {
    if (url.searchParams.get("page") !== id) url.searchParams.delete("formula");
    url.searchParams.delete("excerpt");
    history.replaceState(null, "", url);
  }
  renderPage();
  syncAddress();
  if (!id) return false;
  try {
    const page = await readPage(id);
    if (ticket !== S.selection) return false;
    S.page = page;
    S.pageStatus = "";
    renderPage();
    refreshPendingReviews();
    if (excerptRefs.length) {
      const refs = new Set(excerptRefs);
      const blocks = page.blocks.filter(b => refs.has(b.block_ref) || refs.has(b.line_id));
      highlightLines(blocks.map(b => b.line_id), { forceScan: true });
      if (blocks.length !== refs.size) toast(blocks.length ? "已定位仍可找到的收藏行" : "已打开古籍页，收藏的原文位置已找不到");
    } else {
      highlightLines(source ? sourceLines(page, source) : lineIds);
    }
    if (S.view === "smartqa") renderSmartQA();
    return true;
  } catch (error) {
    if (ticket !== S.selection) return false;
    S.pageStatus = "页面读取失败：" + error.message;
    renderPage();
    toast(S.pageStatus);
    return false;
  }
}

function renderPage() {
  const p = curPage();
  if (S.view === "reading") showPlainReading(p);
  const listedPage = S.pages.find(item => item.page_id === S.pageId);
  $("scanTitle").textContent = S.pageId ? (listedPage ? pageLabel(listedPage) + " · " : "") + displayName(p.id ? p : { page_id: S.pageId }) : "古籍扫描原图";
  $("pageStatLine").textContent = p.id
    ? p.blocks.length + " 行 · " + p.tables.length + " 张表 · " + p.triples.length + " 条关系" : "";
  $("cntText").textContent = p.blocks.length;
  $("cntTable").textContent = p.tables.length;
  $("cntEntity").textContent = p.triples.length + " / " + p.entities.length;
  $("btnStructureExport").disabled = !p.id;
  updateExcerptSelection([]);
  $("btnTableExport").disabled = !p.tables.length;
  $("btnRemovePage").hidden = !p.id;
  $("btnRerunPage").disabled = !p.id || rerunningPages.has(p.id);
  $("footQuote").textContent = p.id
    ? (p.result.badge || "点击文字框或结果条目核对出处") : S.pageStatus;
  $("footMeta").textContent = "—";
  $("footConfBadge").textContent = "置信度 —";
  renderLibrary();
  renderScan();
  renderTextTab();
  renderTableTab();
  renderEntityTab();
  renderAuditTab();
  updateJumpBanner();
}

function applyZoom() {
  const p = curPage();
  const viewport = $("scanViewport");
  const width = p.width || 720;
  const height = p.height || 1000;
  const fit = Math.min(Math.max(100, viewport.clientWidth - 20),
    Math.max(100, viewport.clientHeight - 20) * width / height);
  $("scanStage").style.width = Math.round(fit * S.zoom / 100) + "px";
  $("scanStage").style.aspectRatio = width + " / " + height;
  $("zoomLabel").textContent = S.zoom === 100 ? "适应 100%" : S.zoom + "%";
}
if (window.ResizeObserver) new ResizeObserver(applyZoom).observe($("scanViewport"));

function renderScan() {
  const p = curPage();
  const stage = $("scanStage"), img = $("scanImg"), fallback = $("scanFallback");
  applyZoom();
  $("scanDownload").hidden = !p.imageUrl;
  const cbtn = $("btnCollatePage");
  cbtn.disabled = !p.id;
  cbtn.title = p.id ? "对照原图校勘本页正文；确认后重新抽取"
    : "先从古籍库选一页，再进入校勘";
  if (p.imageUrl) $("scanDownload").href = p.imageUrl;
  else $("scanDownload").removeAttribute("href");
  const unavailable = !p.imageUrl || /\.tiff?$/i.test(p.imageUrl);
  stage.classList.toggle("no-img", unavailable);
  fallback.textContent = p.id ? "" : S.pageStatus;
  $("scanImageNote").textContent = unavailable && p.id ? (p.is_demo ? "项目示例，当前仅显示文字框。"
    : /\.tiff?$/i.test(p.imageUrl) ? "此图为 TIFF，可下载原图核对。" : "此页没有可预览的扫描图。") : "";
  img.onload = () => {
    stage.classList.remove("no-img");
    $("scanImageNote").textContent = "";
  };
  img.onerror = () => {
    if (img.getAttribute("src")) {
      stage.classList.add("no-img");
      $("scanImageNote").textContent = "扫描图加载失败，仍可查看识别结果和文字框。";
    }
  };
  if (unavailable) img.removeAttribute("src");
  else img.src = p.imageUrl;
  $("bboxLayer").innerHTML = p.blocks.filter(b => validBox(b.bbox)).map(b => {
    const [x1, y1, x2, y2] = b.bbox;
    const style = "left:" + x1 / p.width * 100 + "%;top:" + y1 / p.height * 100 +
      "%;width:" + (x2 - x1) / p.width * 100 + "%;height:" + (y2 - y1) / p.height * 100 + "%";
    return '<button type="button" class="bbox" data-line="' + esc(b.line_id) + '" style="' + style +
      '" title="' + esc(b.text) + '"><span class="btag">' + esc(b.line_id) +
      '</span><span class="vtxt">' + esc(b.text) + "</span></button>";
  }).join("");
}
$("bboxLayer").onclick = e => {
  const line = e.target.closest("[data-line]")?.dataset.line;
  if (line) pickTextLine(line, e.shiftKey, { scan: false });
};

for (const [button, key, css] of [
  ["btnToggleBoxes", "showBoxes", "hide-boxes"], ["btnToggleTags", "showTags", "hide-tags"]
]) {
  $(button).onclick = () => {
    S[key] = !S[key];
    $(button).classList.toggle("active", S[key]);
    $(button).setAttribute("aria-pressed", String(S[key]));
    $("scanStage").classList.toggle(css, !S[key]);
  };
}
$("btnZoomIn").onclick = () => { S.zoom = Math.min(220, S.zoom + 20); applyZoom(); };
$("btnZoomOut").onclick = () => { S.zoom = Math.max(60, S.zoom - 20); applyZoom(); };
$("btnZoomFit").onclick = () => { S.zoom = 100; applyZoom(); };

$("btnCollatePage").onclick = () => {
  const pid = S.pageId;
  if (!pid) { toast("先从古籍库选一页，再进入校勘"); return; }
  location.href = "/collate?" + new URLSearchParams({ page_id: pid });
};

function highlightLines(ids, { scan = true, forceScan = false } = {}) {
  S.selectedLines = [...new Set(ids.filter(Boolean))];
  const selected = new Set(S.selectedLines);
  let firstBox, firstRow;
  document.querySelectorAll("#bboxLayer [data-line], #lineList [data-line]").forEach(el => {
    const active = selected.has(el.dataset.line);
    el.classList.toggle("sel", active);
    if (el.classList.contains("line-row")) el.setAttribute("aria-pressed", String(active));
    if (active && el.classList.contains("bbox")) firstBox ||= el;
    if (active && el.classList.contains("line-row")) firstRow ||= el;
  });
  const matching = curPage().blocks.filter(b => selected.has(b.line_id));
  const first = matching[0];
  updateExcerptSelection(matching);
  $("footQuote").textContent = first ? matching.map(b => "【" + b.line_id + "】" + b.text).join("  ")
    : (S.pageStatus || curPage().result?.badge || "点击原文或结果条目核对出处");
  $("footMeta").textContent = first && validBox(first.bbox) ? first.bbox.join(", ") : "—";
  $("footConfBadge").textContent = first && Number.isFinite(first.conf)
    ? "置信度 " + Math.round(first.conf * 100) + "%" : "置信度 —";
  if (scan && S.showBoxes && (forceScan || S.zoom > 100)) firstBox?.scrollIntoView({ block: "nearest", inline: "nearest" });
  if (S.structTab === "text") firstRow?.scrollIntoView({ block: "nearest" });
  return matching.length > 0;
}

function updateExcerptSelection(blocks) {
  const range = $("btnExcerptRange");
  range.disabled = !curPage().blocks.length;
  range.setAttribute("aria-pressed", String(S.rangeMode));
  range.classList.toggle("qing", S.rangeMode);
  range.textContent = !S.rangeMode ? "选多行" : S.lineAnchor ? "请选择末行" : "请选择首行";
  const add = $("btnAddExcerpt");
  add.disabled = !blocks.some(b => b.text.trim());
  add.textContent = blocks.length > 1 ? "收藏 " + blocks.length + " 行" : "加入收藏";
  $("btnPlainReading").disabled = add.disabled;
}

function pickTextLine(line, extend, options) {
  const blocks = curPage().blocks;
  const start = blocks.findIndex(b => b.line_id === S.lineAnchor);
  const end = blocks.findIndex(b => b.line_id === line);
  if ((extend || S.rangeMode) && start >= 0 && end >= 0) {
    S.rangeMode = false;
    highlightLines(blocks.slice(Math.min(start, end), Math.max(start, end) + 1).map(b => b.line_id), options);
  } else {
    S.lineAnchor = line;
    highlightLines([line], options);
  }
}

$("btnExcerptRange").onclick = () => {
  S.rangeMode = !S.rangeMode;
  S.lineAnchor = "";
  const selected = new Set(S.selectedLines);
  updateExcerptSelection(curPage().blocks.filter(b => selected.has(b.line_id)));
};

function switchStructTab(tab) {
  S.structTab = tab;
  document.querySelectorAll(".stab").forEach(b => {
    const active = b.dataset.tab === tab;
    b.classList.toggle("active", active);
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(active));
    b.setAttribute("aria-controls", "pane-" + b.dataset.tab);
  });
  document.querySelectorAll(".stab-pane").forEach(p => p.classList.toggle("active", p.id === "pane-" + tab));
  if (tab === "audit") refreshPendingReviews();
}
document.querySelectorAll(".stab").forEach(b => { b.onclick = () => switchStructTab(b.dataset.tab); });

function renderTextTab() {
  const q = $("lineSearch").value.trim().toLowerCase();
  const blocks = curPage().blocks.filter(b => [b.text, b.text_norm, b.line_id]
    .some(value => value.toLowerCase().includes(q)));
  $("lineList").innerHTML = blocks.map(b => '<button type="button" class="line-row ' +
    (S.selectedLines.includes(b.line_id) ? "sel" : "") + '" aria-pressed="' +
    S.selectedLines.includes(b.line_id) + '" data-line="' + esc(b.line_id) + '">' +
    '<span class="line-ord">' + esc(b.reading_order) + " · " + esc(b.line_id) +
    '</span><span class="line-txt">' + esc(b.text) + '</span><span class="line-conf">' +
    (Number.isFinite(b.conf) ? Math.round(b.conf * 100) + "%" : "—") + "</span></button>").join("") ||
    '<p class="local-note">' + esc(S.pageStatus || (q ? "没有匹配的文字" : "本页暂无识别文字")) + "</p>";
}
$("lineList").onclick = e => {
  const line = e.target.closest("[data-line]")?.dataset.line;
  if (line) pickTextLine(line, e.shiftKey);
};
$("lineSearch").oninput = renderTextTab;

const recognitionQueue = [];
let queueRunning = false;
let enqueueChain = Promise.resolve();
function newRequestId() {
  if (globalThis.crypto?.randomUUID) return crypto.randomUUID();
  if (!globalThis.crypto?.getRandomValues) throw new Error("浏览器不支持安全生成请求 ID");
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
}
function renderRecognitionQueue() {
  const editedNumbers = new Map(Array.from($("recognitionQueueList").querySelectorAll("[data-queue-item]"))
    .map(row => [row.dataset.queueItem, row.querySelector("[data-page-number]")?.value]));
  $("recognitionQueueStatus").textContent = recognitionQueue.length ? "共 " + recognitionQueue.length + " 项" : "队列为空";
  $("recognitionQueueList").innerHTML = recognitionQueue.map(item => {
    const labels = { waiting: "等待", running: "识别中", success: "成功", failed: "失败" };
    const summary = item.result?.page_summary, bookSummary = item.result?.book_summary;
    const counts = summary ? "；本页 " + summary.block_count + " 行、" + summary.entity_count + " 实体、" + summary.triple_count + " 关系、" + summary.formula_count + " 方条" : "";
    const total = bookSummary ? "；全书 " + bookSummary.page_count + " 页、" + bookSummary.formula_count + " 方剂、" + bookSummary.node_count + " 节点、" + bookSummary.edge_count + " 关系" : "";
    const conflict = item.conflict && item.bookId ? '<label>新页号 <input type="number" min="1" step="1" data-page-number value="' + esc(editedNumbers.get(item.requestKey) ?? item.pageNo) + '"></label> ' : "";
    return '<li id="queue-item-' + esc(item.requestKey) + '" data-queue-item="' + esc(item.requestKey) + '" data-status="' + item.status + '" data-book-id="' + esc(item.bookId) + '" data-page-no="' + esc(item.pageNo) + '">' +
      '<span>' + esc(item.name + ' → ' + item.target + '，预期第 ' + item.pageNo + ' 页：' + labels[item.status] + counts + total) + '</span>' +
      (item.error ? '<div role="status">' + esc(item.error) + '</div>' : '') +
      (item.status === "failed" ? '<div>' + conflict + '<button type="button" class="btn xs" data-retry="' + esc(item.requestKey) + '">重试</button></div>' : '') + '</li>';
  }).join("");
  $("uprog").classList.toggle("show", queueRunning);
}
// Future book knowledge views can subscribe to this event with the affected book ID.
async function notifyBookChanged(bookId, pageId) {
  window.dispatchEvent(new CustomEvent("workbench:book-changed", { detail: { bookId: bookId || "", pageId } }));
  await Promise.all([
    refreshBooks().catch(error => toast("书籍列表刷新失败：" + error.message)),
    (async () => {
      if (S.bookId === bookId) await refreshCurrentBook();
      else await api(bookId ? "/api/books/" + encodeURIComponent(bookId) : query("/api/pages", { book_id: "__unassigned__" }));
    })().catch(error => toast("目标页面列表刷新失败：" + error.message))
  ]);
}
window.workbenchBooks.notifyBookChanged = notifyBookChanged;
function enqueueRecognition(files, demo = false) {
  const bookId = S.bookId, target = S.books.find(b => b.book_id === bookId)?.title || (bookId || "未归属散页");
  const detail = S.bookDetail, selection = S.selection, existingPage = S.pageId;
  enqueueChain = enqueueChain.then(async () => {
    let next = 0n;
    if (bookId) {
      const book = detail || await api("/api/books/" + encodeURIComponent(bookId));
      if (!Number.isSafeInteger(book.next_page_no) || book.next_page_no < 1) throw new Error("无法取得安全的下一页号，请刷新书籍后重试");
      next = BigInt(book.next_page_no);
      for (const item of recognitionQueue) if (item.bookId === bookId && BigInt(item.pageNo) >= next) next = BigInt(item.pageNo) + 1n;
    }
    const entries = demo ? [null] : files;
    if (bookId && next + BigInt(entries.length) - 1n > 9223372036854775807n) throw new Error("书页页号已超出范围");
    const pending = [];
    for (const file of entries) {
      const requestId = newRequestId();
      pending.push({ requestKey: requestId, requestId, file, demo, name: file?.name || "项目示例", bookId, target, pageNo: String(next), status: "waiting", selection, existingPage });
      if (bookId) next++;
    }
    recognitionQueue.push(...pending);
    renderRecognitionQueue();
    processRecognitionQueue();
  }).catch(error => toast("加入队列失败：" + error.message));
}
async function processRecognitionQueue() {
  if (queueRunning) return;
  queueRunning = true;
  let item;
  while ((item = recognitionQueue.find(entry => entry.status === "waiting"))) {
    item.status = "running"; item.error = ""; item.conflict = false;
    renderRecognitionQueue();
    try {
      const data = new FormData();
      if (item.demo) data.append("demo", "1"); else data.append("file", item.file);
      data.append("page_no", item.pageNo);
      data.append("request_id", item.requestId);
      const path = item.bookId ? "/api/books/" + encodeURIComponent(item.bookId) + "/pages" : "/api/pages";
      const result = await api(path, { method: "POST", body: data });
      if (!result.page_id) throw new Error("服务未返回页面 ID");
      item.result = result; item.status = "success";
      S.cachedPages.delete(result.page_id);
      await notifyBookChanged(item.bookId, result.page_id);
      if (!item.existingPage && S.bookId === item.bookId && S.selection === item.selection) {
        S.returnOrigin = null;
        await selectPage(result.page_id);
      }
    } catch (error) {
      item.status = "failed";
      item.conflict = error.status === 409;
      item.error = (item.conflict ? "目标冲突（" + item.target + "，第 " + item.pageNo + " 页）：" : "识别失败：") + error.message;
    }
    renderRecognitionQueue();
  }
  queueRunning = false;
  renderRecognitionQueue();
}
$("recognitionQueueList").onclick = e => {
  const button = e.target.closest("[data-retry]");
  if (!button) return;
  const item = recognitionQueue.find(entry => entry.requestKey === button.dataset.retry);
  if (!item || item.status !== "failed") return;
  const input = button.parentElement.querySelector("[data-page-number]");
  if (input && input.value !== item.pageNo) {
    const value = input.value;
    if (!/^[1-9]\d*$/.test(value) || BigInt(value) > 9223372036854775807n) return toast("请输入有效的正整数页号");
    if (recognitionQueue.some(other => other !== item && other.bookId === item.bookId && other.pageNo === value)) return toast("该页号已被本队列中的另一项保留");
    try { item.requestId = newRequestId(); } catch (error) { return toast(error.message); }
    item.pageNo = value;
  }
  item.status = "waiting";
  renderRecognitionQueue();
  processRecognitionQueue();
};
$("btnLoadSample").onclick = () => { closeLibrary(); enqueueRecognition([], true); };
$("btnRerunPage").onclick = async () => {
  const id = S.pageId, selection = S.selection;
  if (!id || rerunningPages.has(id)) return;
  rerunningPages.add(id);
  renderPage();
  try {
    const result = await api("/api/pages/" + encodeURIComponent(id) + "/rerun", { method: "POST" });
    // Prevent an older in-flight page read from restoring pre-rerun facts.
    const reloadSelection = S.pageId === id && S.selection === selection ? ++S.selection : null;
    S.cachedPages.delete(id);
    let bookId = result.ingest?.book_id;
    if (bookId == null) {
      const catalog = await api("/api/pages");
      const metadata = (catalog.pages || []).find(page => page.page_id === id);
      if (!metadata) throw new Error("重跑已完成，但无法获取页面最新归属");
      bookId = metadata.book_id || "";
    }
    bookId = bookId || "";
    await notifyBookChanged(bookId, id);
    if (reloadSelection !== null && S.pageId === id && S.selection === reloadSelection && S.bookId === bookId) {
      const page = await readPage(id);
      if (S.pageId === id && S.selection === reloadSelection && S.bookId === bookId) {
        S.page = page;
        S.pageStatus = "";
        renderPage();
      }
    }
    toast("重跑识别完成");
  } catch (error) {
    toast("重跑识别或结果刷新失败：" + error.message);
  } finally {
    rerunningPages.delete(id);
    renderPage();
  }
};
$("btnPopUpload").onclick = () => {
  closeLibrary();
  switchView("recognize");
  $("fileInput").click();
};
$("dropzone").onclick = e => { if (e.target.closest("#dropzoneImportBook")) return; if (e.target !== $("fileInput")) $("fileInput").click(); };
$("dropzone").onkeydown = e => {
  if (e.target === $("dropzone") && ["Enter", " "].includes(e.key)) {
    e.preventDefault();
    $("fileInput").click();
  }
};
$("dropzone").ondragover = e => { e.preventDefault(); $("dropzone").classList.add("drag"); };
$("dropzone").ondragleave = () => $("dropzone").classList.remove("drag");
$("dropzone").ondrop = e => {
  e.preventDefault();
  $("dropzone").classList.remove("drag");
  const files = Array.from(e.dataTransfer.files);
  if (files.length === 1 && /\.(pdf|zip)$/i.test(files[0].name) && window.openBookImportWithFile) {
    window.openBookImportWithFile(files[0]);
    return;
  }
  if (files.length) enqueueRecognition(files);
};
$("fileInput").onchange = e => {
  const files = Array.from(e.target.files);
  e.target.value = "";
  if (files.length) enqueueRecognition(files);
};

$("btnRemovePage").onclick = async () => {
  const id = curPage().id;
  if (!id || !confirm("确定删除「" + id + "」及其识别和结构化结果？")) return;
  $("btnRemovePage").disabled = true;
  try {
    await api("/api/pages/" + encodeURIComponent(id), { method: "DELETE" });
    S.cachedPages.delete(id);
    window.dispatchEvent(new CustomEvent("workbench:book-changed", { detail: { bookId: S.bookId, pageId: id } }));
    S.pages = S.pages.filter(p => p.page_id !== id);
    await Promise.all([refreshBooks(), refreshCurrentBook()]);
    S.returnOrigin = null;
    renderLibrary();
    if (S.pageId === id) await selectPage(S.pages[0]?.page_id || "");
    toast("已删除 " + id);
  } catch (error) {
    toast("删除失败：" + error.message);
  } finally {
    $("btnRemovePage").disabled = false;
  }
};


function blockIndexOfRef(page, ref, expected) {
  if (!ref) return -1;
  const short = String(ref).split(":").pop();
  const i = page.blocks.findIndex(b => b.block_ref === ref || b.line_id === ref || b.line_id === short);
  const block = page.blocks[i];
  if (!block || !validBox(block.bbox)) return -1;
  return expected == null || block.text.trim() === String(expected).trim() ? i : -1;
}

function tableEvidence(page, table, row, col) {
  if (table.source_type === "正文抽取") return fieldSources(page, table, row, col);
  const index = blockIndexOfRef(page, table.cell_refs?.[row]?.[col], table.rows[row][col]);
  return { indices: index >= 0 ? [index] : [], scope: "原文字段" };
}

function captureFormulaEntry(page, table) {
  const name = String(table.rows?.[1]?.[0] ?? "").trim();
  if (table.source_type !== "正文抽取" || !name) return;
  const headings = table.rows[0].slice(1).map(String);
  const readCell = (row, col) => {
    const { indices, scope } = tableEvidence(page, table, row, col);
    return {
      text: String(table.rows[row]?.[col] ?? ""),
      status: String(table.cell_statuses?.[row]?.[col] || ""),
      scope,
      refs: indices.map(index => page.blocks[index].line_id).filter(Boolean)
    };
  };
  const nameField = readCell(1, 0);
  const rows = table.rows.slice(1).map((_, index) => ({
    cells: headings.map((__, col) => readCell(index + 1, col + 1)),
    processing: String(table.row_processing?.[index + 1]?.value || "")
  }));
  const refs = [...new Set([nameField, ...rows.flatMap(row => row.cells)]
    .filter(cell => cell.scope === "原文字段").flatMap(cell => cell.refs))];
  const listed = S.pages.find(item => item.page_id === page.id);
  const book = S.books.find(item => item.book_id === listed?.book_id);
  const label = book && listed.page_no ? "《" + book.title + "》第 " + listed.page_no + " 页" : excerptPageLabel(page.id);
  const formula = {
    name, nameStatus: nameField.status, headers: headings, rows,
    tableId: String(table.table_id || ""), continuation: String(table.continuation || "")
  };
  openExcerptCapture({ kind: "formula", page: page.id, refs, lines: refs, label, formula,
    text: formulaExcerptText(formula), sourceVersion: excerptPageVersion(page) });
}

function renderTableTab() {
  const page = curPage();
  const hints = page.result?.formula_continuation_hints || [];
  $("tableNotice").innerHTML = (page.result?.tables_note ? "<p>" + esc(page.result.tables_note) + "</p>" : "") +
    hints.map((hint, i) => '<button type="button" class="btn xs continuation-hint" data-hint="' + i +
      '">可能续页 · 查看原文</button>').join("");
  $("cellTraceBox").hidden = !page.tables.length;
  $("cellTraceBox").textContent = "选择表格中的单元格查看出处。";
  $("formulaWrap").innerHTML = page.tables.map((table, ti) => {
    const rows = table.rows || [];
    const fromText = table.source_type === "正文抽取";
    const width = rows.reduce((n, row) => Math.max(n, row.length), 0);
    const columns = Array.from({ length: width }, (_, i) => i).slice(fromText ? 1 : 0);
    const head = fromText ? '<thead><tr>' + columns.map(i =>
      '<th scope="col">' + esc(rows[0]?.[i]) + "</th>").join("") + "</tr></thead>" : "";
    const body = rows.map((row, ri) => {
      if (fromText && ri === 0) return "";
      const cells = columns.map(ci => {
        const value = row[ci];
        if (value == null || !String(value).trim()) return "<td>—</td>";
        const evidence = tableEvidence(page, table, ri, ci);
        const lines = evidence.indices.map(i => page.blocks[i].line_id).join("、");
        const context = evidence.scope === "配伍上下文" ? "配伍上下文 · " : "";
        const note = lines ? context + lines : "暂无可核验出处";
        return '<td><button type="button" class="cell-source" data-table="' + ti + '" data-row="' + ri +
          '" data-col="' + ci + '"><span class="ctext">' + esc(value) +
          "</span><small>" + esc(note) + "</small></button></td>";
      });
      return "<tr>" + cells.join("") + "</tr>";
    }).join("");
    const name = fromText ? rows[1]?.[0] : "";
    const canLocateName = name && tableEvidence(page, table, 1, 0).indices.length;
    const title = canLocateName
      ? '<button type="button" class="formula-title-btn formula-name" data-table="' + ti +
        '" data-row="1" data-col="0">' + esc(name) + "</button>"
      : "<b>" + esc(name || "方剂表 " + (ti + 1)) + "</b>";
    const tableKey = ' data-formula-table="' + esc(table.table_id || "") + '"';
    const collect = fromText && String(name || "").trim()
      ? '<button type="button" class="btn xs formula-collect" data-collect-formula="' + ti + '">收藏方剂</button>' : "";
    return '<div class="formula-box"' + tableKey + '><div class="formula-hd">' + title +
      '<span class="badge">' + esc(table.source_type || "原书表格") + "</span>" +
      (table.continuation === "可能续页" ? '<span class="badge gold">可能续页</span>' : "") +
      collect + '</div><table class="fangji-tbl">' + head + "<tbody>" + body + "</tbody></table></div>";
  }).join("") || '<p class="local-note">' + esc(S.pageStatus || "本页暂无方剂表") + "</p>";
}

function showTableEvidence(label, { indices, scope }) {
  const blocks = indices.map(i => curPage().blocks[i]);
  highlightLines(blocks.map(b => b.line_id));
  $("cellTraceBox").hidden = false;
  $("cellTraceBox").textContent = label + (blocks.length ? " · " + scope + "\n" +
    blocks.map(b => b.line_id + " · OCR 原文「" + b.text + "」 · [" + b.bbox.join(", ") + "]").join("\n")
    : " · 暂无可核验出处");
}

$("tableNotice").onclick = e => {
  const button = e.target.closest("[data-hint]");
  if (!button) return;
  const page = curPage();
  const sources = page.result.formula_continuation_hints[+button.dataset.hint]?.passage?.sources || [];
  const evidence = { field_details: [[{ source: { sources } }]],
    cell_refs_multi: [[sources.map(source => source.block_ref)]], cell_ref_scopes: [["配伍上下文"]] };
  showTableEvidence("可能续页", fieldSources(page, evidence, 0, 0));
};

$("formulaWrap").onclick = e => {
  const collect = e.target.closest("[data-collect-formula]");
  if (collect) {
    const page = curPage();
    const table = page.tables[Number(collect.dataset.collectFormula)];
    if (table) captureFormulaEntry(page, table);
    return;
  }
  const button = e.target.closest("button[data-table]");
  if (!button) return;
  const page = curPage();
  const { table: index, row, col } = button.dataset;
  const table = page.tables[+index];
  $("formulaWrap").querySelector(".sel")?.classList.remove("sel");
  button.classList.add("sel");
  showTableEvidence(table.rows[+row][+col], tableEvidence(page, table, +row, +col));
};

function locateButton(line) {
  return line ? '<button type="button" class="loc-link" data-line="' + esc(line) + '">' + esc(line) + "</button>" : "—";
}
function renderEntityTab() {
  const p = curPage();
  const types = ["", ...new Set(p.entities.map(e => e.type).filter(Boolean))];
  if (!types.includes(S.entFilter)) S.entFilter = "";
  $("entFilterPills").innerHTML = types.map(type => '<button type="button" class="fpill ' +
    (type === S.entFilter ? "active" : "") + '" data-type="' + esc(type) + '">' +
    esc(type || "全部类型") + "</button>").join("");
  const entities = p.entities.filter(e => !S.entFilter || e.type === S.entFilter);
  $("triTotalBadge").textContent = p.triples.length + " 条";
  $("entTotalBadge").textContent = entities.length + " / " + p.entities.length;
  $("triTbody").innerHTML = p.triples.map(t => "<tr><td>" + esc(t.head) + "</td><td>" +
    esc(t.relation) + "</td><td>" + esc(t.tail) + "</td><td>" + locateButton(t.line_id) +
    "</td></tr>").join("") || '<tr><td colspan="4" class="local-note">暂无关系</td></tr>';
  $("entTbody").innerHTML = entities.map(e => "<tr><td>" + esc(e.name) + "</td><td>" +
    esc(e.type) + "</td><td>" + esc(e.value || e.quote) + "</td><td>" + locateButton(e.line_id) +
    "</td></tr>").join("") || '<tr><td colspan="4" class="local-note">暂无实体</td></tr>';
}
$("entFilterPills").onclick = e => {
  const button = e.target.closest("button[data-type]");
  if (button) {
    S.entFilter = button.dataset.type;
    renderEntityTab();
  }
};
$("btnJumpGraph").onclick = () => showGraphScope("cur", S.pageId);

let pendingReviewRequest;

async function refreshPendingReviews() {
  const page = curPage();
  const selection = S.selection;
  if (!page.id || pendingReviewRequest?.selection === selection) return;
  const request = { selection };
  pendingReviewRequest = request;
  try {
    const state = await api("/api/pages/" + encodeURIComponent(page.id) + "/collation");
    if (selection !== S.selection) return;
    const { pending, handledAuditKeys } = CollationReview.auditState(state, page.result);
    S.pendingReviews = pending;
    S.handledAuditKeys = handledAuditKeys;
    S.pendingReviewError = "";
  } catch (error) {
    if (selection !== S.selection) return;
    S.pendingReviewError = "人工待核读取失败，可重新打开「待核」重试。";
  } finally {
    if (pendingReviewRequest === request) pendingReviewRequest = null;
    if (selection === S.selection) renderAuditTab();
  }
}

window.addEventListener("pageshow", event => {
  if (event.persisted) refreshPendingReviews();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && S.view === "recognize") refreshPendingReviews();
});

function pendingReviewCard(page, item) {
  const record = item.record;
  const href = query("/collate", { page_id: page.id, review: "mark", scope: item.scope, key: item.key });
  const badge = record.line_id ? '<span class="audit-line">' + esc(record.line_id) + "</span>" : "";
  const title = [item.label, item.title].filter(Boolean).join(" · ");
  return '<a class="audit-card audit-review-link" href="' + esc(href) + '">' +
    '<div class="audit-card-hd"><b>' + esc(title) + "</b>" + badge + "</div>" +
    '<div class="audit-quote">' + esc(record.text || record.quote || record.value || "") + "</div>" +
    (item.note ? '<div class="audit-why">' + esc(item.note) + "</div>" : "") +
    '<span class="audit-review-action">去人工复核 <span aria-hidden="true">→</span></span></a>';
}

function renderAuditTab() {
  const p = curPage();
  const review = p.unresolved.filter(u => _AUDIT_REVIEW_LOG_REASONS.has(u.reason));
  const unresolved = p.unresolved.filter(u => !_AUDIT_REVIEW_LOG_REASONS.has(u.reason) &&
    !S.handledAuditKeys.has(CollationReview.auditLinkKey(u)));
  const pendingCount = S.pendingReviews.length + unresolved.length;
  $("cntAudit").textContent = pendingCount;
  $("tabBtnAudit").classList.toggle("warn-tab", pendingCount > 0);
  $("auditNote").textContent = [p.result?.unresolved_note, S.pendingReviewError].filter(Boolean).join(" ");
  $("auditBadgeTop").textContent = p.result?.unresolved_source === "derived" ? "按原文重算" : "人工复核";
  const cards = (entries, linkToReview = false) => entries.map(u => {
    const heading = esc([u.relation, u.tail].filter(Boolean).join(" · ") || "待核记录");
    const info = '<div class="audit-quote">' + esc(u.quote) + '</div><div class="audit-why">' +
      esc(_AUDIT_REASON_ZH[u.reason] || u.reason || "原因未记录") + "</div>" +
      (validBox(u.bbox) ? '<small class="local-note">坐标 [' + esc(u.bbox.join(", ")) + "]</small>" : "");
    if (!linkToReview) {
      return '<article class="audit-card"><div class="audit-card-hd"><b>' + heading +
        "</b>" + locateButton(u.line_id) + "</div>" + info + "</article>";
    }
    const href = query("/collate", {
      page_id: p.id, review: "audit", block_ref: u.block_ref || "",
      line_id: u.line_id || "", relation: u.relation || "", tail: u.tail || "",
      reason: u.reason || "", source_hash: u.source_hash || "",
    });
    const line = u.line_id ? '<span class="audit-line">' + esc(u.line_id) + "</span>" : "";
    return '<a class="audit-card audit-review-link" href="' + esc(href) + '">' +
      '<div class="audit-card-hd"><b>' + heading + "</b>" + line + "</div>" + info +
      '<span class="audit-review-action">去人工复核 <span aria-hidden="true">→</span></span></a>';
  }).join("");
  const manual = S.pendingReviews.length
    ? '<h3 class="audit-group-title">人工标记待核</h3>' + S.pendingReviews.map(item => pendingReviewCard(p, item)).join("")
    : "";
  const automatic = unresolved.length
    ? '<h3 class="audit-group-title">未确认归属</h3>' + cards(unresolved, true)
    : "";
  const empty = S.pendingReviewError || pendingReviewRequest?.selection === S.selection ? "" :
    '<p class="local-note">' + esc(S.pageStatus || "本页暂无待核项") + "</p>";
  const logs = review.length
    ? "<details><summary>大模型复核审计日志（" + review.length + " 条）</summary>" + cards(review) + "</details>"
    : "";
  $("auditList").innerHTML = (manual + automatic || empty) + logs;
}
for (const target of ["pane-entity", "auditList"]) {
  $(target).addEventListener("click", e => {
    const line = e.target.closest("button[data-line]")?.dataset.line;
    if (line && !highlightLines([line])) toast("未找到对应的 OCR 原文行。");
  });
}

function downloadFile(name, text, mime = "text/plain;charset=utf-8") {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const downloadJSON = (name, data) => downloadFile(name, JSON.stringify(data, null, 2), "application/json");
$("btnStructureExport").onclick = () => {
  const p = curPage();
  if (!p.id) return;
  const { page_id, blocks, entities, triples, tables, unresolved, formula_continuation_hints } = p.result;
  downloadJSON(p.id + "-结构化.json", { page_id, blocks, entities, triples, tables, unresolved, formula_continuation_hints });
};
$("btnTableExport").onclick = () => {
  const p = curPage();
  const rows = [["表", "类型", "行", "列", "内容", "出处"]];
  p.tables.forEach((table, ti) => (table.rows || []).forEach((row, ri) => row.forEach((cell, ci) => {
    const evidence = tableEvidence(p, table, ri, ci);
    rows.push([ti + 1, table.source_type, ri + 1, ci + 1, cell,
      evidence.indices.map(i => p.blocks[i].line_id).join("、")]);
  })));
  const csvCell = value => {
    const text = String(value ?? "");
    const safe = /^[=+\-@\t\r]/.test(text) ? "'" + text : text;
    return '"' + safe.replaceAll('"', '""') + '"';
  };
  downloadFile(p.id + "-方剂表.csv", "\ufeff" + rows.map(row => row.map(csvCell).join(",")).join("\r\n"), "text/csv;charset=utf-8");
};

function setQAOpen(open) {
  S.qaOpen = open;
  $("qaDrawer").classList.toggle("collapsed", !open);
  $("qaHandle").classList.toggle("show", !open);
  $("qaHandle").setAttribute("aria-expanded", String(open));
}
$("btnCollapseQA").onclick = () => {
  setQAOpen(false);
  $("qaHandle").focus();
};
$("qaHandle").onclick = () => {
  setQAOpen(true);
  $("btnCollapseQA").focus();
};

function sourceLines(page, source) {
  const lines = new Set([source.line_id, ...(source.line_ids || [])].filter(Boolean));
  const parts = String(source.line_span || source.line || "").split(/[–—、,，]/).map(s => s.trim());
  const first = page.blocks.findIndex(b => b.line_id === parts[0]);
  const last = page.blocks.findIndex(b => b.line_id === parts.at(-1));
  if (parts.length === 2 && first >= 0 && last >= first && /[–—]/.test(source.line_span || source.line)) {
    page.blocks.slice(first, last + 1).forEach(b => lines.add(b.line_id));
  } else {
    parts.filter(Boolean).forEach(line => lines.add(line));
  }
  const found = page.blocks.filter(b => lines.has(b.line_id)).map(b => b.line_id);
  if (found.length) return found;
  if (source.block_ref) {
    const index = blockIndexOfRef(page, source.block_ref);
    if (index >= 0) return [page.blocks[index].line_id];
  }
  if (validBox(source.bbox)) {
    return page.blocks.filter(b => validBox(b.bbox) && b.bbox.every((value, i) => value === source.bbox[i]))
      .map(b => b.line_id);
  }
  return [];
}

async function jumpToCitation(source) {
  if (!source?.page_id) return toast("这条引用没有可跳转的页号。");
  const navigation = ++citationNavigation;
  const targetBook = Object.hasOwn(source, "book_id") ? (source.book_id || "") : S.bookId;
  const crossView = S.view !== "recognize";
  const crossPage = S.pageId !== source.page_id || S.bookId !== targetBook;
  if (crossView || crossPage || !$("bookKnowledge").hidden) {
    const origin = { view: S.view, id: S.pageId, bookId: S.bookId, lines: [...S.selectedLines], knowledge: S.view === "recognize" && !$("bookKnowledge").hidden, kgScope: S.kgScope, knowledgeFilter: $("knowledgeFilter").value };
    S.returnOrigin = origin;
    if (!$("bookKnowledge").hidden) $("modePage").click();
    switchView("recognize");
    if (S.bookId !== targetBook) {
      const ok = await switchBook(targetBook, { selectFirst: false, navigation });
      if (navigation !== citationNavigation) return;
      if (!ok) { S.returnOrigin = null; updateJumpBanner(); return; }
    }
    if (!await selectPage(source.page_id, { source, navigation })) {
      if (S.returnOrigin === origin) {
        S.returnOrigin = null;
        updateJumpBanner();
      }
      return;
    }
  } else {
    if (!curPage().id && !await selectPage(source.page_id, { source, navigation })) return;
    highlightLines(sourceLines(curPage(), source));
  }
  if (navigation !== citationNavigation) return;
  const previousBox = $("citationBbox");
  if (previousBox) previousBox.remove();
  if (validBox(source.bbox) && curPage().width && curPage().height) {
    const [x1, y1, x2, y2] = source.bbox, box = document.createElement("div");
    box.id = "citationBbox"; box.className = "bbox sel";
    box.style.cssText = `pointer-events:none;left:${x1 / curPage().width * 100}%;top:${y1 / curPage().height * 100}%;width:${(x2-x1) / curPage().width * 100}%;height:${(y2-y1) / curPage().height * 100}%;z-index:5`;
    $("bboxLayer").appendChild(box);
    $("scanStage").classList.remove("hide-boxes");
    if (!S.selectedLines.length) box.scrollIntoView({ block: "center", inline: "center" });
  }
  if (!S.selectedLines.length && !validBox(source.bbox)) toast("已打开出处页，该引用暂无可定位的 OCR 行。");
  updateJumpBanner();
}

function updateJumpBanner() {
  const origin = S.returnOrigin;
  const ready = Boolean(origin) && Boolean(curPage().id);
  $("jumpBanner").classList.toggle("show", ready);
  if (!ready) return;
  $("jumpText").textContent = "出处页 · " + curPage().id +
    (S.selectedLines.length ? " · " + S.selectedLines.join("、") : ($("citationBbox") ? " · 已高亮出处坐标" : " · 暂无匹配行"));
  $("btnReturnOrigin").textContent = origin.knowledge ? "返回全书知识库" : origin.view === "recognize" ? "返回原页" : "返回" + VIEW_NAMES[origin.view];
}
$("btnReturnOrigin").onclick = async () => {
  const origin = S.returnOrigin;
  if (!origin) return;
  const navigation = ++citationNavigation;
  S.returnOrigin = null;
  if (S.bookId !== origin.bookId) {
    const ok = await switchBook(origin.bookId, { selectFirst: false, navigation });
    if (!ok || navigation !== citationNavigation) return;
  }
  await selectPage(origin.id, { lineIds: origin.lines, navigation });
  if (navigation !== citationNavigation) return;
  S.kgScope = origin.kgScope;
  $("knowledgeFilter").value = origin.knowledgeFilter;
  switchView(origin.view);
  if (origin.knowledge) $("modeBook").click();
};

async function boot() {
  const params = new URLSearchParams(location.search);
  const legacyStep = params.get("step");
  const room = params.get("room");
  const excerptRefs = params.getAll("excerpt").filter(Boolean);
  const requestedView = params.get("view") || (room ? "chat" : null) ||
    ({ "3": "graph", "4": "recognize" }[legacyStep] || "recognize");
  const view = Object.hasOwn(VIEW_NAMES, requestedView) ? requestedView : "recognize";
  if (room) CR.room = room;
  const formulaTable = params.get("formula");
  switchStructTab(formulaTable ? "table" : !excerptRefs.length && params.get("tab") === "audit" ? "audit" : "text");
  setQAOpen(window.innerWidth > 1050 || legacyStep === "4");
  $("uprogText").textContent = UPLOAD_HINT;
  initQuestions();
  fbInit();

  api("/api/health").then(data => {
    S.healthData = data;
    $("engineStatus").textContent = "服务已连接 · OCR " +
      (data.modules?.ocr?.rec_model_name || data.modules?.ocr?.backend || "已配置");
  }).catch(() => { $("engineStatus").textContent = "服务状态读取失败"; });

  const initialView = S.view, requested = params.get("page");
  const selection = S.selection, bookTicket = S.catalogTicket;
  const canInitialize = () => selection === S.selection && bookTicket === S.catalogTicket;
  renderLibrary();
  refreshBooks().catch(error => toast("书籍目录读取失败：" + error.message));
  try {
    const catalog = await api("/api/pages");
    const pages = catalog.pages || [];
    const byId = new Map(pages.map(page => [page.page_id, page]));
    S.catalogLoading = false;
    for (const [id, page] of byId) {
      if (!S.graphPages.has(id)) S.graphPages.set(id, page);
    }
    if (canInitialize()) {
      const page = byId.get(requested) || byId.get(catalog.current_page_id) ||
        pages.find(item => !item.is_demo && item.image_url) || pages[0];
      const bookId = page?.book_id || "";
      const shelf = pages.filter(item => (item.book_id || "") === bookId);
      if (bookId) shelf.sort((a, b) => a.page_no - b.page_no || a.page_id.localeCompare(b.page_id));
      setBookContext(bookId, shelf);
      const opened = await selectPage(page?.page_id || "", { excerptRefs });
      if (opened && formulaTable && page?.page_id === requested) {
        const target = [...$("formulaWrap").querySelectorAll("[data-formula-table]")]
          .find(card => card.dataset.formulaTable === formulaTable);
        if (target) {
          target.classList.add("formula-linked");
          target.scrollIntoView({ block: "nearest" });
        } else {
          toast("当前方剂表已更新，仍可从收藏查看保存时的方剂条目。");
        }
      }
      if (bookId) refreshCurrentBook().catch(() => {});
    } else {
      renderLibrary();
    }
  } catch (error) {
    S.catalogLoading = false;
    if (canInitialize()) {
      S.pageStatus = "古籍库读取失败：" + error.message;
      renderPage();
      if (requested) await selectPage(requested, { excerptRefs });
    } else {
      renderLibrary();
    }
  }
  if (S.view === "graph") loadGraph();
  else if (S.view === initialView) {
    if (view === "graph" && ["cur", "book", "all"].includes(params.get("graphScope"))) {
      showGraphScope(params.get("graphScope"), params.get("graphItem") || undefined);
    } else {
      switchView(view);
      if (view === "layout" && params.get("layoutPage")) await chooseLayoutPage(params.get("layoutPage"));
    }
  }
}

