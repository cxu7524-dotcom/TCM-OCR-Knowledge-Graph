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

function isStalePage(page) {
  return page?.extraction_state === "content_stale" || page?.extraction_state === "dependency_stale" ||
    (page?.extracted_content_version != null && page?.content_version != null && page.extracted_content_version !== page.content_version);
}
function resolveEvidenceLocation(page, ref, oldQuote, oldRange) {
  const blocks = page.blocks || [], key = String(ref || "");
  let matches = blocks.map((block, index) => ({block, index})).filter(x => key && x.block.block_ref === key);
  if (page.engine === "h1_v2" && key.includes(":") && !matches.length) return {found:false, reason:"原文引用版本或页面不匹配"};
  if (!matches.length && key) {
    const line = key.split(":").pop();
    matches = blocks.map((block, index) => ({block, index})).filter(x => x.block.line_id === key || x.block.line_id === line);
  }
  if (matches.length !== 1) return {found: false, reason: "该证据对应的原文块已不存在，请重新生成方剂表与图谱"};
  const {block, index} = matches[0], chars = Array.from(String(block.text || "")), quote = String(oldQuote || "");
  const valid = Array.isArray(oldRange) && oldRange.length === 2 && oldRange.every(Number.isInteger) && oldRange[0] >= 0 && oldRange[1] >= oldRange[0] && oldRange[1] <= chars.length;
  if (page.engine === "h1_v2" && window.ColumnEvidence) {
    return window.ColumnEvidence.resolve(block, index, oldRange, quote, isStalePage(page));
  }
  if (quote && valid && chars.slice(oldRange[0], oldRange[1]).join("") === quote) return {found: true, index, block, charRange: oldRange, exact: true, note: ""};
  const needle = Array.from(quote), positions = [];
  if (needle.length) for (let i = 0; i <= chars.length - needle.length; i++) if (chars.slice(i, i + needle.length).join("") === quote) positions.push(i);
  const charRange = positions.length === 1 ? [positions[0], positions[0] + needle.length] : null;
  return {found: true, index, block, charRange, exact: false, note: charRange ? "" : "已定位原图整列（旧引文在当前正文中无法唯一匹配，未展示字级高亮）"};
}
window.resolveEvidenceLocation = resolveEvidenceLocation;
function evidenceSources(page, sources, scope) {
  const indices = [], ranges = [], notes = [];
  for (const src of sources || []) {
    const loc = resolveEvidenceLocation(page, src.block_ref || src.line_id, src.text || src.quote, src.block_raw_range || src.char_range);
    if (!loc.found) { notes.push(loc.reason); continue; }
    indices.push(loc.index);
    if (loc.charRange) ranges.push({line_id: loc.block.line_id, start: loc.charRange[0], end: loc.charRange[1], text: Array.from(loc.block.text).slice(...loc.charRange).join("")});
    if (loc.note) notes.push(loc.note);
  }
  return {indices: [...new Set(indices)], scope, ranges, notes};
}
function fieldSources(page, table, r, c) {
  const detail = table.field_details?.[r]?.[c], scope = table.cell_ref_scopes?.[r]?.[c] || "列";
  const sources = (detail?.source || detail?.evidence_context)?.sources;
  const refs = table.cell_refs_multi?.[r]?.[c] || [];
  if (isStalePage(page)) return evidenceSources(page, sources?.length ? sources : refs.map(block_ref => ({block_ref})), scope);
  if (!Array.isArray(sources) || !refs.length || sources.some(src => !refs.includes(src.block_ref)) ||
      new Set(sources.map(src => src.block_ref)).size !== new Set(refs).size) return {indices: [], scope, ranges: [], notes: []};
  return strictEvidenceSources(page, sources, scope);
}
function strictEvidenceSources(page, sources, scope) {
  const indices = [], ranges = [];
  for (const src of sources) {
    const ref = String(src.block_ref || ""), matches = (page.blocks || []).map((block, index) => ({block, index}))
      .filter(x => ref && x.block.block_ref === ref);
    if (matches.length !== 1) return {indices: [], scope, ranges: [], notes: []};
    const {block, index} = matches[0], range = src.block_raw_range, chars = Array.from(String(block.text || ""));
    if (block.page_id !== page.id || blockIndexOfRef(page, ref) !== index || !Array.isArray(range) || range.length !== 2 ||
        !range.every(Number.isInteger) || range[0] < 0 || range[1] < range[0] || range[1] > chars.length ||
        chars.slice(range[0], range[1]).join("") !== String(src.text || "")) return {indices: [], scope, ranges: [], notes: []};
    indices.push(index);
    ranges.push({line_id: block.line_id, start: range[0], end: range[1], text: chars.slice(...range).join("")});
  }
  return {indices: [...new Set(indices)], scope, ranges, notes: []};
}

const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const VIEW_IDS = { recognize: "viewRecognize", smartqa: "viewSmartQA", graph: "viewGraph", chat: "viewChat", excerpts: "viewExcerpts", reading: "viewPlainReading", layout: "viewPageLayout" };
const VIEW_NAMES = { recognize: "古籍识别", smartqa: "智能问答", graph: "知识图谱", chat: "聊天室", excerpts: "资料收藏", reading: "古文今译", layout: "古籍断句排版" };
const viewButtons = document.querySelectorAll(".topbar button[data-view]");
const EMPTY_PAGE = { id: "", blocks: [], tables: [], entities: [], triples: [], unresolved: [], vlm_review_status: "not_run", vlm_review_audit: null, vlm_review_items: [] };
const S = {
  healthData: null,
  view: "recognize", page: EMPTY_PAGE, pages: [], pageId: "", cachedPages: new Map(),
  bookId: "", books: [], bookDetail: null, catalogTicket: 0, booksTicket: 0, catalogLoading: true,
  selection: 0, pageStatus: "", structTab: "text", entFilter: "", selectedLines: [],
  rangeMode: false, lineAnchor: "",
  pendingReviews: [], handledAuditKeys: new Set(), pendingReviewError: "",
  reviewHistory: [], unresolvedMarks: new Map(),
  zoom: 100, returnOrigin: null, showBoxes: true, showTags: true,
  diagnostics: false, diagnosticFilters: new Set(["normal", "raw", "warning", "annotation", "review"]), diagnosticEntries: [],
  kgScope: "cur", kgPageId: null, kgBookId: null, semanticBookId: null, graphPages: new Map()
};
const UPLOAD_HINT = "拖拽或点击上传（PNG / JPG / BMP / WebP / TIFF）";
const extractingPages = new Set();
const extractErrors = new Map();
const rerunningPages = new Set();
const vlmReviewingPages = new Set();
const vlmDecidingIds = new Set();
const _VLM_TRIGGER_ZH = { "detected_dual_jiazhu": "已检出双列夹注", "weak_track_disagrees_with_column": "低置信小字分段与整列初识不一致", "ultra_short_dual_column": "超短并排双列", "ink_height_ratio_high": "有效墨迹字高偏大", "ink_height_ratio_low": "有效墨迹字高偏小", "severe_ink_underread": "高墨迹极少识字", "top_inverted_or_circle": "列首阴文或圈点", "near_border_or_banxin": "邻近边栏或版心", "fragmented_column_slot": "同列槽纵向碎裂", "empty_read_layout_column": "版面列框空读", "dose_unit_missing_numeral": "剂量单位缺数词", "dose_shared_missing_value": "各／俱／並后缺合法剂量", "dose_similar_wrong_unit": "数词后形近错单位", "dose_rufen_corruption": "疑似入分错字", "unknown_between_herbs": "药间未知短片段", "truncated_formula_title": "疑似残缺方题", "truncated_processing_term": "炮制词断尾", "isolated_radical_or_noise": "孤立偏旁或杂符密集", "formula_composition_zone": "方剂组成区加权", "regular_multi_gaps": "多段规整留白", "trailing_right_small_char": "末位偏右小字",  weak_track_disagrees_with_column: "低置信小字分段与整列初识不一致", dose_unit_glyph_confusion: "剂量单位字形易混", dose_order_or_numeral_confusion: "剂量语序/数字易混", xref_jiazhu_glyph_confusion: "交叉引用夹注易混", jiazhu_or_ocr_anomaly: "双行夹注/列宽异常", suspected_typo_formula_title: "方名疑似错字", herb_missing_dose: "药材缺剂量", low_confidence_or_noise: "低置信或噪声", herb_missing_dose_callback: "抽取回溯缺剂量" };
const _VLM_FALLBACK_ZH = { changed_not_true: "大模型确认无需修改", needs_review_or_missing: "字迹存疑，保留原识别待人工核查", variant_only: "仅繁简/异体差异，保留原字形", unchanged_text: "文本无变化", segment_alignment_failed: "双行夹注分段未对齐，安全回退", short_block_truncation: "短块防截断守卫拦截", excessive_truncation: "防过度截断守卫拦截", excessive_length: "长度异常守卫拦截", non_target_body_modified: "非目标正文被改写，安全拦截", cjk_ratio_drop_or_ascii_noise: "噪声守卫拦截", explanation_or_markdown: "非纯文本输出守卫拦截", empty_or_multiline: "空值/多行输出守卫拦截", invalid_or_low_confidence: "置信度不足，保留原识别", missing_or_invalid_configuration: "未配置视觉大模型服务" };
Object.assign(_VLM_FALLBACK_ZH, { dose_mutation_requires_review: "涉及剂量变动，需人工确认", herb_insertion_requires_review: "新增药材内容，需人工确认", dual_track_order_requires_review: "双行夹注顺序变化，需人工确认", boundary_segment_deleted_requires_review: "边界分段被删除，需人工确认", segment_deleted_requires_review: "分段被删除，需人工确认", human_confirmed_requires_review: "该列含人工已确认文本，新建议需人工确认", empty_read_layout_candidate: "疑似漏读版面列，无对应正文块，请前往人工校勘工作台补录", empty_read_detection_candidate: "疑似漏读检测框，无对应正文块，请前往人工校勘工作台补录" });

function vlmItemButtonState(item) {
  const status = item.effective_status || item.decision_status || item.status;
  const suggestion = String(item.proposed_text ?? item.after_text ?? "").trim();
  const hasValidSuggestion = Boolean(suggestion && suggestion !== String(item.before_text ?? "").trim());
  const state = { acceptDisabled: true, revertDisabled: true, acceptLabel: "同意", revertLabel: "撤销", statusLabel: "无需修改", note: "" };
  if (item.has_writable_block === false) return { ...state, statusLabel: "无对应正文块", note: "该候选无对应正文块，请前往人工校勘工作台补录" };
  if (item.legacy_readonly || item.effective_status === "legacy_readonly") {
    const labels = { pending_manual: "待人工确认", accepted: "人工已同意", reverted: "人工已撤销", auto_applied: "已自动应用", failed: "复核失败", no_change: "无修改" };
    return { ...state, statusLabel: labels[item.decision_status] || "历史复核", note: item.readonly_reason || "历史复核记录，请重新发起复核" };
  }
  if (item.superseded || item.effective_status === "superseded") return { ...state, statusLabel: "已被后续校勘修改", note: "该列已被后续校勘修改，请核对最新正文" };
  if (status === "auto_applied") { state.revertDisabled = false; state.statusLabel = "已自动采纳"; }
  else if (status === "pending_manual") { state.acceptDisabled = !hasValidSuggestion; state.statusLabel = "待人工确认"; }
  else if (status === "accepted") { state.revertDisabled = false; state.statusLabel = "人工已同意"; }
  else if (status === "reverted") { state.acceptDisabled = !hasValidSuggestion; state.acceptLabel = "重新同意"; state.statusLabel = "人工已撤销"; }
  else if (status === "failed") state.statusLabel = "调用失败";
  if (item.can_accept === false) state.acceptDisabled = true;
  if (item.can_revert === false) state.revertDisabled = true;
  return state;
}

async function api(path, options) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail || data?.error?.message || data?.message;
    const error = new Error(typeof detail === "string" ? detail : "请求失败（HTTP " + response.status + "）");
    error.data = data;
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
  const changed = S.view !== view;
  if (changed) stopReadingSpeech();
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
  if (changed) window.SemanticWorkbench?.viewChanged();
  window.ApprovedKnowledge?.check();
  if (updateUrl) syncAddress();
}

function syncAddress() {
  const url = new URL(location.href);
  if (S.pageId) url.searchParams.set("page", S.pageId);
  else url.searchParams.delete("page");
  if (S.view === "recognize") url.searchParams.delete("view");
  else url.searchParams.set("view", S.view);
  if (S.view === "recognize" && !$("bookKnowledge").hidden && S.bookId) url.searchParams.set("knowledge", S.bookId);
  else url.searchParams.delete("knowledge");
  if (S.view !== "excerpts") url.searchParams.delete("topic");
  if (S.view === "graph") {
    url.searchParams.set("graphScope", S.kgScope);
    const graphId = graphSelection();
    if (graphId) url.searchParams.set("graphItem", graphId);
    else url.searchParams.delete("graphItem");
    if (S.kgScope === "semantic") {
      url.searchParams.set("grouping", $("kgGrouping").value);
      url.searchParams.set("visibility", $("kgVisibility").value);
    }
  } else {
    url.searchParams.delete("graphScope");
    url.searchParams.delete("graphItem");
  }
  if (S.view !== "graph" || S.kgScope !== "semantic") {
    url.searchParams.delete("grouping");
    url.searchParams.delete("visibility");
  }
  if (S.view === "smartqa" && $("approvedQA")?.hidden === false) {
    url.searchParams.set("qaScope", "approved");
    url.searchParams.set("qaBook", $("approvedBook").value);
  } else {
    url.searchParams.delete("qaScope");
    url.searchParams.delete("qaBook");
  }
  if (S.view !== "layout") url.searchParams.delete("layoutPage");
  if (S.view === "chat" && CR.room) url.searchParams.set("room", CR.room);
  else url.searchParams.delete("room");
  url.searchParams.delete("step");
  history.replaceState(history.state, "", url);
  window.WorkbenchHistory?.changed();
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
  btn.onclick = () => {
    if (btn.dataset.view === "graph" && S.view === "recognize" && S.bookId && !$("bookKnowledge").hidden) {
      window.SemanticGraph.open(S.bookId);
    } else switchView(btn.dataset.view);
  };
});

const displayName = page => page.is_demo ? page.page_id + " · 示例" :
  page.book_id && /^upload-/.test(page.page_id) ? "扫描原图" : page.page_id;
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

function libraryBooks() {
  // 书页可能比书目先加载，当前书仍然是有效的上传目标。
  if (!S.bookId || S.books.some(b => b.book_id === S.bookId)) return S.books;
  return [...S.books, { book_id: S.bookId, title: S.bookDetail?.book?.title || "当前书籍" }];
}

function renderLibrary() {
  renderLibraryTitle();
  window.recognitionLayout?.syncPages();
  const options = '<option value="">未归属散页</option>' + libraryBooks().map(b =>
    '<option value="' + esc(b.book_id) + '">' + esc(b.title) + '</option>').join("");
  for (const id of ["topBookSelect", "scanBookSelect"]) { $(id).innerHTML = options; $(id).value = S.bookId; }
  $("editBook").disabled = !S.bookId;
  $("chkUploadAutoExtract").closest("label").hidden = Boolean(S.bookId);
  $("uploadScanLabel").textContent = S.bookId ? "追加扫描页到本书" : "上传扫描页";
  $("dropzoneImportBook").textContent = S.bookId ? "追加 PDF / ZIP 到本书" : "导入 PDF / ZIP 整书";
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
    const caption = thumbnail + '<span class="thumb-meta"><b>' + esc(pageLabel(p)) + "</b><span>" + esc(displayName(p)) + "</span></span>";
    const star = !p.book_id && !p.is_demo ? excerptStarButton(key, "散页 " + p.page_id, starred.has(key), 'data-star-page="' + esc(p.page_id) + '"') : "";
    return '<div class="thumb-card' + (current ? " cur" : "") + '"><button type="button" class="thumb-open" data-page="' +
      esc(p.page_id) + '"' + (current ? ' aria-current="page"' : "") + '>' + caption + "</button>" + star + "</div>";
  }).join("") || '<p class="local-note">' + (S.catalogLoading ? emptyMessage : "上传扫描页或加载项目示例。") + '</p>';
}
$("librarySearch").oninput = renderLibrary;

function setScanShelf(open) {
  $("toggleShelf").setAttribute("aria-expanded", String(open));
  $("scanShelf").classList.toggle("expanded", open);
  if (open) {
    $("closeShelf").focus({ preventScroll: true });
    $("scanFilmstrip").querySelector(".cur")?.scrollIntoView({ block: "nearest" });
  }
}
$("toggleShelf").onclick = () => setScanShelf(!$("scanShelf").classList.contains("expanded"));
$("closeShelf").onclick = () => {
  setScanShelf(false);
  $("toggleShelf").focus({ preventScroll: true });
};
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && $("scanShelf").classList.contains("expanded") && !document.querySelector("dialog[open]")) {
    $("closeShelf").click();
  }
});
document.addEventListener("click", event => {
  if ($("scanShelf").classList.contains("expanded") && !event.target.closest("#scanShelf, #toggleShelf, dialog")) setScanShelf(false);
});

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
  if (!star) {
    if (event.target.closest("[data-page]") && $("scanShelf").classList.contains("expanded")) {
      $("closeShelf").click();
      $("scanViewport").scrollIntoView({ block: "nearest" });
    }
    return choosePage(event);
  }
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
  else body.whole_book = true;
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
    try {
      await api("/api/books/" + encodeURIComponent(id) + "?delete_pages=" + deletePages, { method: "DELETE" });
    } catch (error) {
      if (deletePages && error.code === "collation_protected") {
        if (!confirm("该书中包含带有人工校勘或大模型定点复核记录的页面，默认受保护以防误删。\n\n确定连同所有校勘与复核记录一起强制永久删除此书及全部书页吗？（不可恢复）")) {
          $("bookFormError").textContent = "已取消删除（书内含受保护的校勘/复核记录）。";
          return;
        }
        await api("/api/books/" + encodeURIComponent(id) + "?delete_pages=true&force=true", { method: "DELETE" });
      } else {
        throw error;
      }
    }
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

function vlmEffectiveApplied(audit) {
  const status = audit.effective_status || audit.decision_status || audit.status || "";
  if (audit.superseded || audit.legacy_readonly || ["superseded", "reverted", "legacy_readonly", "pending_manual"].includes(status)) return false;
  if (typeof audit.effective_applied === "boolean") return audit.effective_applied;
  return status === "accepted" || status === "auto_applied" || audit.applied === true;
}

function vlmOperationsSummary(audit) {
  return (Array.isArray(audit.character_operations) ? audit.character_operations : [])
    .filter(op => op && typeof op === "object").map(op => {
      const kind = {insert:"补字", delete:"删字", replace:"替换"}[op.type] || "字符调整";
      const source = op.original || "∅";
      const target = op.proposed || "∅";
      const active = op.effective_applied ?? (vlmEffectiveApplied(audit) && op.applied === true);
      return kind + " " + source + "→" + target + "（" + (active ? "已生效" : "未生效") + "）";
    }).join("；");
}

function diagnosticReviewStatus(audit) {
  const status = audit.effective_status || audit.decision_status || audit.status || "";
  const reason = audit.fallback_reason || audit.gate_reason || "";
  const handled = {accepted: "人工已采纳", auto_applied: "已自动采纳", reverted: "已撤销", superseded: "已被后续修改", legacy_readonly: "历史只读"};
  if (handled[status]) return handled[status];
  if (vlmEffectiveApplied(audit)) return "已采纳";
  if (status === "pending_manual" || audit.requires_manual_review || audit.has_writable_block === false) return "待处理";
  const blocked = ["segment_alignment_failed", "short_block_truncation", "excessive_truncation", "excessive_length", "non_target_body_modified", "cjk_ratio_drop_or_ascii_noise", "explanation_or_markdown", "empty_or_multiline", "invalid_or_low_confidence", "needs_review_or_missing"];
  if (blocked.includes(reason)) return "被拦截";
  if (status === "failed" || reason === "missing_or_invalid_configuration" || reason.startsWith("request_or_response_error:")) return "复核失败";
  return "无变动";
}

// Diagnostic entries retain their own geometry; no proximity-based association is assumed.
function buildDiagnosticEntries(page) {
  page = page || {};
  const blocks = Array.isArray(page.blocks) ? page.blocks.filter(b => b && typeof b === "object") : [];
  const detections = Array.isArray(page.detections) ? page.detections : [];
  const items = Array.isArray(page.vlm_review_items) ? page.vlm_review_items : [];
  const audits = (Array.isArray(page.vlm_review_audit) ? page.vlm_review_audit : []).map(a => {
    const item = a && a.review_id && items.find(i => i && i.review_id === a.review_id);
    return item ? {...a, ...item} : a;
  });
  const matchBlock = item => blocks.find(b => (item.block_ref && b.block_ref === item.block_ref) ||
    (item.line_id != null && String(item.line_id) !== "" && String(b.line_id) === String(item.line_id)));
  const matchAudit = block => block && audits.find(a => a && ((a.block_ref && a.block_ref === block.block_ref) ||
    (a.line_id != null && String(a.line_id) !== "" && String(a.line_id) === String(block.line_id))));
  const entries = [];
  const add = (kind, item, block, audit) => {
    const detection = kind === "raw" || kind === "warning" ? item : block && detections.find(d =>
      d && d.line_id != null && String(d.line_id) !== "" && String(d.line_id) === String(block.line_id));
    if (item && validBox(item.bbox)) entries.push({kind, engine: page.engine, item, block: block || null, audit: audit || null, detection: detection || null, bbox: item.bbox});
  };
  for (const block of blocks) {
    add("normal", block, block, matchAudit(block));
    for (const segment of Array.isArray(block.segments) ? block.segments : []) {
      if (!segment || typeof segment !== "object") continue;
      const type = String(segment.seg_type || segment.kind || segment.type || segment.role || "");
      add(/dual|single_track|annotation|jiazhu/i.test(type) ? "annotation" : "normal", segment, block, matchAudit(block));
      if (segment.character_coverage?.needs_rerecognition) {
        add("missing", {...segment, status: "疑似漏字"}, block, matchAudit(block));
        const bands = segment.character_coverage.bands;
        if (Array.isArray(bands)) {
          for (const bbox of bands) add("character", {...segment, bbox, status: "估计字框"}, block, matchAudit(block));
        }
      }
    }
  }
  for (const detection of detections) {
    if (!detection || typeof detection !== "object") continue;
    const block = matchBlock(detection);
    add(["empty", "low"].includes(detection.status) ? "warning" : "raw", detection, block, matchAudit(block));
  }
  for (const audit of audits) {
    if (!audit || typeof audit !== "object") continue;
    if (!["待处理", "被拦截"].includes(diagnosticReviewStatus(audit))) continue;
    const block = matchBlock(audit);
    add("review", validBox(audit.bbox) ? audit : {...audit, bbox: block?.bbox}, block, audit);
  }
  return entries;
}

function diagnosticDetails(entry) {
  const item = entry.item || {}, block = entry.block || {}, audit = entry.audit || {};
  const detection = entry.detection || {};
  const present = value => value === null || value === undefined || value === "" ? "—" : String(value);
  const segments = Array.isArray(block.segments) ? block.segments : [];
  const reason = audit.fallback_reason || audit.gate_reason || (item.status === "suppressed" ? "检测框被抑制" : "");
  return [
    ["类型", {normal: "正常", raw: "原始检测", warning: "空读／低分", annotation: "夹注", review: "复核风险", missing: "疑似漏字", character: "估计字框"}[entry.kind]],
    ["行号 / 状态 / 角色", [item.line_id || block.line_id, item.status, item.role || item.seg_type].filter(Boolean).join(" / ")],
    ["检测分数", detection.score ?? item.score], ["识别置信度", entry.engine === "h1_v2" ? "未提供" : item.conf ?? detection.conf ?? block.conf],
    ["初识", block.text_original ?? audit.before_ocr ?? item.text],
    ["分段", segments.length ? segments.map(s => s && s.text || "").join("") : (entry.kind === "annotation" ? item.text : "")],
    ["字符完整度", item.character_coverage ? `已识别 ${item.character_coverage.recognized_char_count} 字；图像估计 ${item.character_coverage.expected_count_min}–${item.character_coverage.expected_count_max} 字（待人工核对）` : ""],
    ["局部重识别候选", (item.character_coverage?.candidates || []).map(c => c.text + "（" + (c.reads || []).map(r => r.variant).join("、") + "）").join("；")],
    ["复核状态", entry.audit ? diagnosticReviewStatus(audit) : ""],
    ["复核建议", audit.proposed_ocr ?? audit.proposed_text ?? audit.after_ocr],
    ["采用文字", audit.effective_text ?? block.text ?? audit.applied_ocr ?? audit.applied_text],
    ["字符操作", vlmOperationsSummary(audit)],
    [vlmEffectiveApplied(audit) ? "原始门禁原因" : "未采用原因", reason.startsWith("request_or_response_error:") ? "模型调用或响应异常" : (_VLM_FALLBACK_ZH[reason] || reason)],
    ["翻转 / 重试", [item.flipped === true ? "已翻转" : item.flipped === false ? "未翻转" : "", item.retried === true ? "已重试" : item.retried === false ? "未重试" : ""].filter(Boolean).join(" / ")],
    ["父检测框", validBox(item.parent_bbox) ? item.parent_bbox.join(", ") : ""]
  ].map(([label, value]) => [label, present(value)]);
}

function normalizePage(id, result) {
  const page = result.page || {};
  return {
    ...page, id, result, column_alignment: result.column_alignment,
    content_version: result.content_version ?? page.content_version ?? 1,
    extracted_content_version: result.extracted_content_version ?? page.extracted_content_version ?? null,
    needs_recompute: result.needs_recompute ?? page.needs_recompute ?? false,
    recompute_reason: result.recompute_reason ?? page.recompute_reason ?? "",
    extraction_state: result.extraction_state || page.extraction_state || ((result.extracted_content_version ?? page.extracted_content_version) == null ? "not_generated" : (result.extracted_content_version ?? page.extracted_content_version) !== (result.content_version ?? page.content_version ?? 1) ? "content_stale" : (result.needs_recompute ?? page.needs_recompute) ? "dependency_stale" : "up_to_date"),
    width: page.width > 0 ? page.width : 720,
    height: page.height > 0 ? page.height : 1000,
    imageUrl: result.image_url || result.image?.url || "", is_demo: Boolean(result.is_demo),
    detections: Array.isArray(page.detections) ? page.detections : (Array.isArray(result.detections) ? result.detections : []),
    blocks: (result.blocks || page.blocks || []).map((b, i) => ({
      ...b, line_id: String(b.line_id || ""), text: String(b.text || ""),
      text_norm: String(b.text_norm || ""), reading_order: b.reading_order ?? i + 1
    })),
    tables: result.tables || page.tables || [],
    entities: result.entities || [], triples: result.triples || [],
    vlm_review_status: result.vlm_review_status || page.vlm_review_status || "not_run",
    vlm_review_audit: Array.isArray(result.vlm_review_audit) ? result.vlm_review_audit : (Array.isArray(page.vlm_review_audit) ? page.vlm_review_audit : null),
    vlm_review_items: Array.isArray(result.vlm_review_items) ? result.vlm_review_items : (Array.isArray(page.vlm_review_items) ? page.vlm_review_items : []),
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
  window.SemanticWorkbench?.pageChanged(id);
  S.pageId = id;
  S.page = EMPTY_PAGE;
  S.selectedLines = [];
  S.lineAnchor = "";
  S.rangeMode = false;
  S.pendingReviews = [];
  S.reviewHistory = [];
  S.unresolvedMarks = new Map();
  S.handledAuditKeys = new Set();
  S.pendingReviewError = "";
  S.pageStatus = id ? "正在读取识别结果…" : "请上传扫描页或加载项目示例。";
  $("lineSearch").value = "";
  const url = new URL(location.href);
  if (url.searchParams.get("page") !== id) url.searchParams.delete("column");
  if (!excerptRefs.length && (url.searchParams.has("excerpt") || url.searchParams.get("page") !== id)) {
    if (url.searchParams.get("page") !== id) url.searchParams.delete("formula");
    url.searchParams.delete("excerpt");
    history.replaceState(history.state, "", url);
  }
  renderPage();
  syncAddress();
  if (!id) return false;
  try {
    const page = await readPage(id, { fresh: true });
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
      if (!source && !lineIds.length && url.searchParams.has("column")) {
        window.ColumnEvidence?.restore(url.searchParams.get("column"));
        window.recognitionLayout?.reveal("results");
      }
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

function renderVlmBar() {
  const p = curPage(), audit = p.vlm_review_audit || [];
  const items = p.vlm_review_items || [];
  const count = (items.length ? items : audit).filter(vlmEffectiveApplied).length;
  const pending = items.filter(a => !a.superseded && !a.legacy_readonly && a.effective_status !== "legacy_readonly" && (a.effective_status || a.decision_status) === "pending_manual").length;
  const busy = rerunningPages.has(p.id) || vlmReviewingPages.has(p.id);
  $("btnRerunPage").disabled = !p.id || busy;
  const button = $("btnVlmReview");
  button.disabled = !p.id || p.is_demo || busy;
  button.textContent = vlmReviewingPages.has(p.id) ? "定点复核中…" : "大模型定点复核";
  button.title = p.is_demo ? "示例页无真实扫描原图，不支持视觉大模型定点复核" : "对本页低置信、双行夹注与剂量易混块发起视觉大模型定点复核；不影响默认本地离线识别";
  let label = "纯本地离线识别 (Tier-1)", style = "ok";
  let meta = "默认纯本地离线模型，按需启用视觉大模型定点复核";
  const vlm = S.healthData?.modules?.vlm;
  if (vlm?.configured === true) meta = "默认纯本地离线模型 · 视觉大模型已就绪" + (vlm.model ? "（" + vlm.model + "）" : "");
  else if (vlm?.configured === false) meta = "默认纯本地离线模型 · 视觉大模型未配置（需设置 TCM_VLM_*）";
  if (p.vlm_review_status === "completed") {
    label = count ? "Tier-2 定点复核已完成（采纳 " + count + " 处）" : audit.length ? "Tier-2 已核验（无生效建议）" : "Tier-2 已核验（无高风险块）";
    style = count ? "gold" : "ok";
    meta = "可点击重跑识别，一键恢复纯本地离线结果。";
  } else if (p.vlm_review_status === "partial") {
    label = "Tier-2 部分完成（采纳 " + count + " 处）"; style = "gold";
    meta = "可点击重跑识别，一键恢复纯本地离线结果。";
  } else if (["failed", "skipped"].includes(p.vlm_review_status)) {
    label = "Tier-2 未生效（保持本地识别）"; style = "red";
  }
  if (items.length && pending) { label = "Tier-2 定点复核：待人工确认 " + pending + " 处（已生效 " + count + " 处）"; style = "gold"; }
  else if (items.length) label += " · 已生效 " + count + " 处";
  $("vlmTierBadge").className = "badge " + style;
  $("vlmTierBadge").textContent = label;
  $("vlmTierMeta").textContent = meta;
  const status = $("pageTools");
  const stale = isStalePage(p);
  const alert = stale || pending || style === "red" || p.vlm_review_status === "partial";
  status.textContent = (busy || extractingPages.has(p.id) ? "处理中" : stale ? "待更新" :
    pending ? "待复核" : style === "red" ? "复核异常" : p.vlm_review_status === "partial" ? "部分完成" : "识别") + " ▾";
  status.title = button.textContent + " · " + label + " · 页面操作";
  status.toggleAttribute("data-alert", Boolean(alert));
}

function renderVlmAuditPanel() {
  const p = curPage(), panel = $("vlmAuditPanel");
  const items = p.vlm_review_items || [];
  if (!p.id || (!items.length && p.vlm_review_status === "not_run")) { panel.hidden = true; panel.innerHTML = ""; return; }
  if (items.length) {
    panel.hidden = false;
    panel.innerHTML = '<details open><summary>Tier-2 视觉定点复核对照（' + items.length + ' 处）</summary>' + items.map(item => {
      const state = vlmItemButtonState(item), busy = vlmDecidingIds.has(item.review_id);
      const reason = String(item.gate_reason || item.fallback_reason || "");
      const explanation = reason.startsWith("request_or_response_error:") ? "模型调用或响应异常" : (_VLM_FALLBACK_ZH[reason] || reason);
      const tags = item.suspect_tags || item.trigger_reasons || [];
      return '<div class="vlm-diff-card vlm-card-grid">' + (item.crop_url ? '<img class="vlm-crop-img" src="' + esc(item.crop_url) + '" alt="复核原图裁片" loading="lazy">' : '') +
        '<div class="vlm-card-main"><div>' + (item.line_id ? '<button type="button" class="btn xs" data-line="' + esc(item.line_id) + '">' + esc(item.line_id) + '</button> ' : '') + '<span class="badge">' + esc(state.statusLabel) + '</span> ' + (item.content_version != null ? '<span class="badge">正文 v' + esc(item.content_version) + '</span>' : '') + '</div>' +
        '<div>' + (Array.isArray(tags) ? tags.map(tag => '<span class="vlm-tag">' + esc(_VLM_TRIGGER_ZH[tag] || tag) + '</span> ').join('') : '') + '</div>' +
        '<div>复核前文本：' + esc(item.before_text || '') + '</div><div>模型建议：' + esc(item.proposed_text || item.after_text || '（无）') + '</div><div>当前生效文本：' + esc(item.effective_text ?? item.current_text ?? '（无）') + '</div>' +
        (vlmOperationsSummary(item) ? '<div>字符操作：' + esc(vlmOperationsSummary(item)) + '</div>' : '') +
        (explanation ? '<div class="vlm-gate-line">门禁原因：' + esc(explanation) + '</div>' : '') + (state.note ? '<div class="vlm-superseded-note">' + esc(state.note) + '</div>' : '') +
        (item.events?.length ? '<div>决策记录 ' + item.events.length + ' 条</div>' : '') +
        '<div class="vlm-card-actions"><button type="button" class="btn xs" data-vlm-action="accept" data-review-id="' + esc(item.review_id) + '"' + (busy || state.acceptDisabled ? ' disabled' : '') + '>' + esc(state.acceptLabel) + '</button> <button type="button" class="btn xs" data-vlm-action="revert" data-review-id="' + esc(item.review_id) + '"' + (busy || state.revertDisabled ? ' disabled' : '') + '>' + esc(state.revertLabel) + '</button></div></div></div>';
    }).join('') + '</details>';
    return;
  }
  const audit = p.vlm_review_audit || [], applied = audit.filter(vlmEffectiveApplied);
  const doses = applied.filter(a => a.dose_mutation).length;
  panel.hidden = false;
  panel.innerHTML = '<details open><summary>Tier-2 视觉定点复核对照（核验 ' + esc(audit.length) + ' 块 · 采纳 ' + esc(applied.length) + ' 块）' + (doses ? ' <span class="badge red">⚠ 涉及剂量变动 ' + esc(doses) + ' 处</span>' : '') + '</summary>' + (audit.length ? audit.map(a => {
    const reason = String(a.fallback_reason || "");
    const explanation = reason.startsWith("request_or_response_error:") ? "模型调用或响应异常" : (_VLM_FALLBACK_ZH[reason] || reason);
    return '<div class="vlm-diff-card"><div>' + (a.line_id ? '<button type="button" class="btn xs" data-line="' + esc(a.line_id) + '">' + esc(a.line_id) + '</button> ' : '') + '<span class="badge' + (vlmEffectiveApplied(a) ? ' ok">' : '">') + esc(diagnosticReviewStatus(a)) + '</span> ' + (a.dose_mutation ? '<span class="badge red">⚠ 涉及剂量变动</span> ' : '') + (Number.isFinite(a.confidence) ? esc(Math.round(a.confidence * 100)) + '% ' : '') + (a.dual_image ? '<span class="badge">双图放大</span> ' : '') + (a.cache_hit ? '<span class="badge">缓存命中</span>' : '') + '</div><div>' + (Array.isArray(a.trigger_reasons) ? a.trigger_reasons.map(r => '<span class="vlm-tag">' + esc(_VLM_TRIGGER_ZH[r] || r) + '</span> ').join('') : '') + '</div><div>' + (vlmEffectiveApplied(a) ? '<del class="vlm-before">' + esc(a.before_ocr || '') + '</del> <span aria-hidden="true">→</span> <ins class="vlm-after">' + esc(a.effective_text ?? a.applied_ocr ?? '') + '</ins>' : '原识别：' + esc(a.before_ocr || '') + (a.after_ocr && a.after_ocr !== a.before_ocr ? '<br>大模型建议：' + esc(a.after_ocr) : '') + (explanation ? '<br>未采纳原因：' + esc(explanation) : '')) + '</div>' +
      (a.effective_text != null ? '<div>当前生效文本：' + esc(a.effective_text) + '</div>' : '') +
      (vlmOperationsSummary(a) ? '<div>字符操作：' + esc(vlmOperationsSummary(a)) + '</div>' : '') + '</div>';
  }).join('') : '<p>本页未检出低置信、夹注异常或剂量易混高风险块，保持纯本地离线识别结果。</p>') + '</details>';
}
$("vlmAuditPanel").onclick = async e => {
  const line = e.target.closest("button[data-line]")?.dataset.line;
  if (line && !highlightLines([line], { forceScan: true })) toast("未找到对应的 OCR 原文行。");
  const button = e.target.closest('button[data-vlm-action]');
  if (!button || button.disabled) return;
  const { vlmAction: action, reviewId } = button.dataset, id = curPage().id, bookId = curPage().book_id || S.bookId;
  if (!id || !reviewId || !["accept", "revert"].includes(action) || vlmDecidingIds.has(reviewId)) return;
  vlmDecidingIds.add(reviewId); renderVlmAuditPanel();
  const refresh = async () => {
    S.cachedPages.delete(id);
    if (S.pageId === id) { const page = await readPage(id, {fresh: true}); if (S.pageId === id) { S.page = page; renderPage(); } }
  };
  try {
    await api('/api/pages/' + encodeURIComponent(id) + '/vlm-review/items/' + encodeURIComponent(reviewId) + '/decision', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action, request_id: "vrd-" + Date.now() + "-" + Math.random().toString(16).slice(2, 10)})});
    await refresh();
    await notifyBookChanged(bookId, id);
    toast(action === 'accept' ? '已同意该复核建议' : '已撤销该复核建议');
  } catch (error) {
    if (error.status === 409) { try { await refresh(); } catch (_) {} }
    toast(error.message);
  } finally { vlmDecidingIds.delete(reviewId); renderVlmAuditPanel(); }
};

function extractionMessage(p) {
  if (!p?.id) return "";
  if (p.extraction_state === "not_generated") return "本页尚未生成方剂表与图谱，请点击「生成方剂表与图谱」。";
  if (p.extraction_state === "content_stale") return `当前方剂表与图谱基于正文 v${p.extracted_content_version} 生成，最新正文为 v${p.content_version}，请点击更新。`;
  if (p.extraction_state === "dependency_stale") return `前页依赖已变化（${p.recompute_reason || "前页方题或组方已修改"}），请点击更新方剂表与图谱。`;
  return "";
}
function renderExtractionState(p) {
  const button = $("btnExtractPage"), busy = extractingPages.has(p.id);
  const labels = {not_generated: "生成方剂表与图谱", up_to_date: "重新生成（已是最新）", content_stale: "正文已修改，点击更新方剂表与图谱", dependency_stale: "前页依赖已变化，点击更新方剂表与图谱"};
  button.disabled = !p.id || busy;
  button.textContent = busy ? "正在生成…" : labels[p.extraction_state] || labels.not_generated;
  button.classList.toggle("primary", ["content_stale", "dependency_stale"].includes(p.extraction_state));
  $("tableExtractionBanner").textContent = (busy ? "正在生成… " : "") + extractionMessage(p) + (extractErrors.has(p.id) ? " 生成失败：" + extractErrors.get(p.id) : "");
  $("extractErrorBanner").textContent = extractErrors.has(p.id) ? "生成失败：" + extractErrors.get(p.id) : "";
}
$("btnExtractPage").onclick = async () => {
  const id = curPage().id, bookId = curPage().book_id || S.bookId;
  if (!id || extractingPages.has(id)) return;
  extractingPages.add(id); extractErrors.delete(id); renderPage();
  try {
    await api("/api/pages/" + encodeURIComponent(id) + "/extract", {method: "POST"});
    S.cachedPages.delete(id);
    if (S.pageId === id) { const refreshed = await readPage(id, {fresh: true}); if (S.pageId === id) { S.page = refreshed; renderPage(); } }
    await notifyBookChanged(bookId, id);
    toast("方剂表与图谱生成完成");
  } catch (error) { extractErrors.set(id, error.message); toast("生成失败：" + error.message); }
  finally { extractingPages.delete(id); renderPage(); }
};

function renderPage() {
  const p = curPage();
  renderExtractionState(p);
  const inBook = Boolean(p.book_id || S.bookId);
  $("btnExtractPage").hidden = inBook;
  for (const prompt of document.querySelectorAll('[data-run="btnExtractPage"]')) {
    prompt.hidden = inBook || !p.id || p.extraction_state === "up_to_date";
    prompt.disabled = $("btnExtractPage").disabled;
    prompt.textContent = $("btnExtractPage").textContent;
  }
  $("btnVlmReview").hidden = inBook;
  $("btnJumpGraph").hidden = inBook;
  $("entityTabLabel").textContent = inBook ? "本页实体" : "实体关系";
  document.querySelector('.stab[data-tab="table"]').hidden = inBook;
  $("tabBtnAudit").hidden = inBook && p.engine !== "h1_v2";
  $("triTotalBadge").parentElement.hidden = inBook;
  $("triTbody").closest("table").hidden = inBook;
  if (inBook && (S.structTab === "table" || (S.structTab === "audit" && $("tabBtnAudit").hidden))) switchStructTab("text");
  $("openBookKnowledge").hidden = !inBook;
  if (inBook) $("extractErrorBanner").textContent = "";
  if (S.view === "reading") showPlainReading(p);
  const listedPage = S.pages.find(item => item.page_id === S.pageId);
  $("scanTitle").textContent = S.pageId ? (listedPage ? pageLabel(listedPage) + " · " : "") +
    displayName(listedPage || (p.id ? p : { page_id: S.pageId, book_id: S.bookId })) : "古籍扫描原图";
  $("scanTitle").title = $("scanTitle").textContent;
  $("pageStatLine").textContent = p.id
    ? p.blocks.length + (p.engine === "h1_v2" ? " 正文块 · " : " 行 · ") + (inBook ? p.entities.length + " 个实体" : p.tables.length + " 张表 · " + p.triples.length + " 条关系") : "";
  $("cntText").textContent = p.blocks.length;
  $("cntTable").textContent = p.tables.length;
  $("cntEntity").textContent = inBook ? p.entities.length : p.triples.length + " / " + p.entities.length;
  $("btnAskCurrentPage").disabled = !p.id;
  $("btnStructureExport").disabled = !p.id;
  updateExcerptSelection(p.blocks.filter(b => S.selectedLines.includes(b.line_id)));
  $("btnTableExport").disabled = !p.tables.length;
  $("btnRemovePage").hidden = !p.id;
  renderVlmBar();
  renderVlmAuditPanel();
  $("footQuote").textContent = p.id
    ? (p.result.badge || "点击文字框或结果条目核对出处") : S.pageStatus;
  $("footMeta").textContent = "—";
  $("footConfBadge").textContent = p.engine === "h1_v2" ? "置信度 未提供" : "置信度 —";
  renderLibrary();
  renderScan();
  renderTextTab();
  renderTableTab();
  renderEntityTab();
  renderAuditTab();
  updateJumpBanner();
}

// Remember the image-space centre before the containing pane changes dimensions.
let scanAnchor = null;
function rememberScanAnchor() {
  const viewport = $("scanViewport"), stage = $("scanStage");
  if (!viewport.clientWidth || !stage.offsetWidth || !stage.offsetHeight) return;
  const v = viewport.getBoundingClientRect(), s = stage.getBoundingClientRect();
  scanAnchor = { page: S.pageId, x: (v.left + v.width / 2 - s.left) / s.width,
    y: (v.top + v.height / 2 - s.top) / s.height };
}
$("scanViewport").addEventListener("scroll", rememberScanAnchor, {passive:true});
function applyZoom() {
  const p = curPage();
  const viewport = $("scanViewport");
  const width = p.width || 720;
  const height = p.height || 1000;
  const style = getComputedStyle(viewport);
  const availableWidth = viewport.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
  // Calculate against the unreserved canvas so the zoom dock cannot oscillate.
  const fullHeight = viewport.clientHeight - 2 * parseFloat(style.paddingTop);
  if (availableWidth <= 0 || fullHeight <= 0) return;
  const scaled = Math.min(availableWidth, fullHeight * width / height) * S.zoom / 100;
  viewport.parentElement.classList.toggle("zoom-inline",
    scaled > availableWidth - 286 && scaled * height / width > fullHeight - 84);
  const availableHeight = viewport.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom);
  if (availableHeight <= 0) return;
  const fit = Math.min(availableWidth, availableHeight * width / height);
  $("scanStage").style.width = Math.floor(fit * S.zoom / 100) + "px";
  $("scanStage").style.aspectRatio = width + " / " + height;
  const stage = $("scanStage");
  const v = viewport.getBoundingClientRect(), s = stage.getBoundingClientRect();
  if (scanAnchor?.page === S.pageId && S.zoom > 100) {
    viewport.scrollLeft += s.left + scanAnchor.x * s.width - v.left - v.width / 2;
    viewport.scrollTop += s.top + scanAnchor.y * s.height - v.top - v.height / 2;
  }
  rememberScanAnchor();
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
  $("btnCollatePageAction").disabled = cbtn.disabled;
  cbtn.title = p.id ? "对照原图校勘本页正文；确认后保存正文"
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
    return '<button type="button" class="bbox' + (x2 / p.width < 0.12 ? " at-left" : "") + '" data-line="' + esc(b.line_id) + '" style="' + style +
      '" title="' + esc(b.text) + '"><span class="btag">' + esc(scanLabel(b.line_id, p)) +
      '</span><span class="vtxt">' + esc(b.text) + "</span></button>";
  }).join("");
  window.ColumnEvidence?.scan(p);
  renderDiagnostics();
}

function renderDiagnostics() {
  const panel = $("diagnosticPanel"), layer = $("diagnosticLayer"), detail = $("diagnosticDetail"), bboxLayer = $("bboxLayer");
  panel.hidden = layer.hidden = !S.diagnostics;
  bboxLayer.hidden = S.diagnostics;
  detail.hidden = true;
  detail.replaceChildren();
  layer.replaceChildren();
  S.diagnosticEntries = [];
  if (!S.diagnostics) return;
  const page = curPage();
  if (!page || !page.id || page.id !== S.pageId) {
    $("diagnosticHint").textContent = "请先选择已加载的页面。";
    return;
  }
  S.diagnosticEntries = buildDiagnosticEntries(page);
  const visible = S.diagnosticEntries.filter(entry => S.diagnosticFilters.has(entry.kind)).sort((a, b) =>
    (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1]) - (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1]));
  $("diagnosticHint").textContent = S.diagnosticEntries.length
    ? (visible.length ? "点击图框查看详情；重叠时可用图例筛选。" : "当前筛选没有可显示的图框。")
    : "本页没有可显示的识别诊断数据。";
  for (const entry of visible) {
    const [x1, y1, x2, y2] = entry.bbox, box = document.createElement("button");
    box.type = "button";
    box.className = "diagnostic-box " + entry.kind;
    box.style.left = x1 / page.width * 100 + "%";
    box.style.top = y1 / page.height * 100 + "%";
    box.style.width = (x2 - x1) / page.width * 100 + "%";
    box.style.height = (y2 - y1) / page.height * 100 + "%";
    box.setAttribute("aria-label", diagnosticDetails(entry)[0][1] + "，点击查看诊断详情");
    box.onclick = () => {
      detail.replaceChildren();
      for (const [label, value] of diagnosticDetails(entry)) {
        const row = document.createElement("div"), name = document.createElement("b"), text = document.createElement("span");
        name.textContent = label + "：";
        text.textContent = value;
        row.append(name, text); detail.appendChild(row);
      }
      detail.hidden = false;
    };
    layer.appendChild(box);
  }
}
$("btnDiagnostics").onclick = () => {
  S.diagnostics = !S.diagnostics;
  $("btnDiagnostics").classList.toggle("active", S.diagnostics);
  $("btnDiagnostics").setAttribute("aria-pressed", String(S.diagnostics));
  renderDiagnostics();
};
$("diagnosticLegend").onchange = e => {
  const input = e.target.closest("input[data-diagnostic-filter]");
  if (!input) return;
  if (input.checked) S.diagnosticFilters.add(input.dataset.diagnosticFilter);
  else S.diagnosticFilters.delete(input.dataset.diagnosticFilter);
  renderDiagnostics();
};
$("bboxLayer").onclick = e => {
  if (window.ColumnEvidence?.pick(e, true)) return;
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

$("btnCollatePage").onclick = $("btnCollatePageAction").onclick = () => {
  const pid = S.pageId;
  if (!pid) { toast("先从古籍库选一页，再进入校勘"); return; }
  const params = window.ColumnEvidence?.collateParams() || {};
  if ("column" in params) {
    const url = new URL(location.href);
    url.searchParams.set("column", params.column);
    history.replaceState(history.state, "", url);
  }
  location.href = "/collate?" + new URLSearchParams({ page_id: pid, ...params });
};

function highlightLines(ids, { scan = true, forceScan = false } = {}) {
  if (forceScan && ids.length) window.recognitionLayout?.reveal("scan");
  S.selectedLines = [...new Set(ids.filter(Boolean))];
  window.ColumnEvidence?.reset();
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
  // Keep coordinates available when the footer truncates them.
  $("footMeta").textContent = first && validBox(first.bbox) ? first.bbox.join(", ") : "—";
  $("footConfBadge").textContent = curPage().engine === "h1_v2" ? "置信度 未提供" : first && Number.isFinite(first.conf)
    ? "置信度 " + Math.round(first.conf * 100) + "%" : "置信度 —";
  if (first) $("footQuote").parentElement.title += "\n" + $("footMeta").textContent + " · " + $("footConfBadge").textContent;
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
  $("selectionTools").hidden = add.disabled;
  $("askSelection").title = "引用选中原文和行号，在当前页范围内提问";
  const quote = $("footQuote").parentElement;
  quote.title = blocks.map(b => b.line_id + " · " + b.text).join("\n");
}

$("clearSelection").onclick = () => {
  S.lineAnchor = "";
  S.rangeMode = false;
  window.ColumnEvidence?.resetAnchor();
  highlightLines([]);
  $("btnExcerptRange").focus();
};
$("askSelection").onclick = () => {
  const lines = curPage().blocks.filter(b => S.selectedLines.includes(b.line_id));
  if (!curPage().id || !lines.length) return;
  const quote = lines.map(b => "【" + b.line_id + "】" + b.text).join(" ");
  const input = $("sqInput");
  const prefix = "请结合本页原文「" + quote + "」回答：";
  openQuestionForPage(prefix);
  input.setSelectionRange(input.value.length, input.value.length);
};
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
  window.ColumnEvidence?.resetAnchor();
  S.lineAnchor = "";
  const selected = new Set(S.selectedLines);
  updateExcerptSelection(curPage().blocks.filter(b => selected.has(b.line_id)));
};

function switchStructTab(tab) {
  if (S.bookId && (tab === "table" || (tab === "audit" && $("tabBtnAudit").hidden))) tab = "text";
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
  window.WorkbenchHistory?.changed();
}
document.querySelectorAll(".stab").forEach(b => { b.onclick = () => switchStructTab(b.dataset.tab); });

function scanLabel(line, page = curPage()) {
  if (!/^h1_/i.test(line)) return line;
  const index = page.blocks.findIndex(b => b.line_id === line);
  if (index < 0) return "查看原文";
  const kind = page.blocks[index].kind === "small_column_evidence" ? "夹注" : "正文块";
  return kind + " " + (index + 1);
}
function renderTextTab() {
  if (window.ColumnEvidence?.render(curPage())) return;
  const q = $("lineSearch").value.trim().toLowerCase();
  const applied = new Map((curPage().vlm_review_audit || []).filter(a => a.applied === true).map(a => [String(a.line_id), a]));
  const blocks = curPage().blocks.filter(b => [b.text, b.text_norm, b.line_id]
    .some(value => value.toLowerCase().includes(q)) ||
    (curPage().engine === "h1_v2" && b.text.replace(/\s/gu, "").toLowerCase().includes(q.replace(/\s/gu, ""))));
  $("lineList").innerHTML = blocks.map(b => '<button type="button" class="line-row ' +
    (S.selectedLines.includes(b.line_id) ? "sel " : "") + (applied.has(b.line_id) ? "vlm-applied" : "") + '" aria-pressed="' +
    S.selectedLines.includes(b.line_id) + '" data-line="' + esc(b.line_id) + '">' +
    '<span class="line-ord">' + esc(/^h1_/i.test(b.line_id) ? scanLabel(b.line_id) : b.reading_order + " · " + b.line_id) +
    '</span><span class="line-txt">' + esc(b.text) + '</span>' + (applied.has(b.line_id) ? '<span class="vlm-tag" title="原本地识别：' + esc(applied.get(b.line_id).before_ocr || '') + '">Tier-2复核</span>' : '') + '<span class="line-conf">' +
    (curPage().engine === "h1_v2" ? "未提供" : Number.isFinite(b.conf) ? Math.round(b.conf * 100) + "%" : "—") + "</span></button>").join("") +
    (window.ColumnEvidence?.margins(curPage(), q) || "") ||
    '<p class="local-note">' + esc(S.pageStatus || (q ? "没有匹配的文字" : "本页暂无识别文字")) + "</p>";
}
$("lineList").onclick = e => {
  if (window.ColumnEvidence?.pick(e, false)) return;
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
  const failures = recognitionQueue.filter(item => item.status === "failed").length;
  const pending = recognitionQueue.filter(item => ["waiting", "running"].includes(item.status)).length;
  $("recognitionQueueStatus").textContent = "共 " + recognitionQueue.length + " 项" +
    (pending ? " · 待完成 " + pending : "") + (failures ? " · 失败 " + failures + "，可重试" : "");
  $("recognitionQueueList").innerHTML = recognitionQueue.map(item => {
    const labels = { waiting: "等待", running: "识别中", success: "成功", failed: "失败" };
    const summary = item.result?.page_summary, bookSummary = item.result?.book_summary;
    const counts = summary ? "；本页 " + summary.block_count + " 行、" + summary.entity_count + " 实体、" + summary.triple_count + " 关系、" + summary.formula_count + " 方条" : "";
    const total = bookSummary ? "；全书 " + bookSummary.page_count + " 页、" + bookSummary.formula_count + " 方剂、" + bookSummary.node_count + " 节点、" + bookSummary.edge_count + " 关系" : "";
    const conflict = item.conflict && item.bookId ? '<label>新页号 <input type="number" min="1" step="1" data-page-number value="' + esc(editedNumbers.get(item.requestKey) ?? item.pageNo) + '"></label> ' : "";
    return '<li id="queue-item-' + esc(item.requestKey) + '" data-queue-item="' + esc(item.requestKey) + '" data-status="' + item.status + '" data-book-id="' + esc(item.bookId) + '" data-page-no="' + esc(item.pageNo) + '">' +
      '<span>' + esc(item.name + ' → ' + item.target + '，预期第 ' + item.pageNo + ' 页：' + labels[item.status] + counts + total) + '</span>' +
      (item.error ? '<div role="status">' + esc(item.error) + '</div>' : '') +
      (item.status === "failed" ? '<div>' + (item.savedPageId ? '<button type="button" class="btn xs" data-open-saved-page="' + esc(item.savedPageId) + '">打开已保存页面</button> <button type="button" class="btn xs primary" data-generate-saved-page="' + esc(item.savedPageId) + '" data-queue-key="' + esc(item.requestKey) + '">手动生成方剂表与图谱</button> ' : '') + conflict + '<button type="button" class="btn xs" data-retry="' + esc(item.requestKey) + '">重试</button></div>' : '') + '</li>';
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
  const autoExtract = !S.bookId && $("chkUploadAutoExtract").checked;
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
      pending.push({ requestKey: requestId, requestId, file, demo, autoExtract, name: file?.name || "项目示例", bookId, target, pageNo: String(next), status: "waiting", selection, existingPage });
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
      data.append("auto_extract", item.autoExtract ? "1" : "0");
      data.append("page_no", item.pageNo);
      data.append("request_id", item.requestId);
      const path = item.bookId ? "/api/books/" + encodeURIComponent(item.bookId) + "/pages" : "/api/pages";
      const result = await api(path, { method: "POST", body: data });
      if (!result.page_id) throw new Error("服务未返回页面 ID");
      item.result = result; item.status = "success";
      S.cachedPages.delete(result.page_id);
      // 书目刷新和读取刚保存的 OCR 相互独立，保留用户切页保护和上传队列顺序。
      const updates = [notifyBookChanged(item.bookId, result.page_id)];
      if (!item.existingPage && S.bookId === item.bookId && S.selection === item.selection) {
        S.returnOrigin = null;
        updates.push(selectPage(result.page_id));
      }
      await Promise.all(updates);
    } catch (error) {
      item.status = "failed";
      item.conflict = error.status === 409 && !error.data?.page_id;
      item.error = (item.conflict ? "目标冲突（" + item.target + "，第 " + item.pageNo + " 页）：" : "识别失败：") + error.message;
      if (error.data?.page_id) {
        item.savedPageId = error.data.page_id;
        item.savedBookId = error.data.book_id ?? item.bookId;
        item.failureStage = error.data.failure_stage || "extract";
        item.error = "OCR 已保存，自动生成失败：" + error.message;
        await notifyBookChanged(item.savedBookId, item.savedPageId);
      }
    }
    renderRecognitionQueue();
  }
  queueRunning = false;
  renderRecognitionQueue();
}
$("recognitionQueueList").onclick = async e => {
  const saved = e.target.closest("[data-open-saved-page], [data-generate-saved-page]");
  if (saved) {
    const pageId = saved.dataset.openSavedPage || saved.dataset.generateSavedPage;
    try {
      await selectPage(pageId);
      if (saved.dataset.generateSavedPage) {
        const item = recognitionQueue.find(entry => entry.requestKey === saved.dataset.queueKey);
        await api("/api/pages/" + encodeURIComponent(pageId) + "/extract", { method: "POST" });
        S.cachedPages.delete(pageId);
        await selectPage(pageId);
        await notifyBookChanged(item.savedBookId, pageId);
        item.status = "success"; item.error = "";
        renderRecognitionQueue();
      }
    } catch (error) { toast(error.message); }
    return;
  }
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
  if (!id || rerunningPages.has(id) || vlmReviewingPages.has(id)) return;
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
$("btnVlmReview").onclick = async () => {
  const id = S.pageId, selection = S.selection;
  if (!id || curPage().is_demo || rerunningPages.has(id) || vlmReviewingPages.has(id)) return;
  vlmReviewingPages.add(id);
  renderPage();
  try {
    const result = await api("/api/pages/" + encodeURIComponent(id) + "/vlm-review", { method: "POST" });
    const reloadSelection = S.pageId === id && S.selection === selection ? ++S.selection : null;
    S.cachedPages.delete(id);
    let bookId = result.ingest?.book_id;
    if (bookId == null) {
      const catalog = await api("/api/pages");
      const metadata = (catalog.pages || []).find(page => page.page_id === id);
      if (!metadata) throw new Error("复核已完成，但无法获取页面最新归属");
      bookId = metadata.book_id || "";
    }
    bookId = bookId || "";
    await notifyBookChanged(bookId, id);
    if (reloadSelection !== null && S.pageId === id && S.selection === reloadSelection && S.bookId === bookId) {
      const page = await readPage(id);
      if (S.pageId === id && S.selection === reloadSelection && S.bookId === bookId) {
        S.page = page; S.pageStatus = ""; renderPage();
      }
    }
    const review = result.vlm_review || {};
    toast(!review.reviewed ? "定点复核完成：未发现高风险块。" : review.applied ? "定点复核完成：采纳 " + review.applied + " 处" + (review.dose_mutations ? "，其中 " + review.dose_mutations + " 处涉及剂量变动，请核查。" : "。") : "定点复核完成：已核验，均保留原识别。");
  } catch (error) {
    toast("大模型定点复核失败：" + error.message);
  } finally {
    vlmReviewingPages.delete(id); renderPage();
  }
};
$("btnPopUpload").onclick = () => {
  closeLibrary();
  switchView("recognize");
  $("fileInput").click();
};
$("dropzone").onclick = e => { if (e.target !== $("fileInput")) $("fileInput").click(); };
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
  acceptDroppedFiles(e);
};
function acceptDroppedFiles(e) {
  const files = Array.from(e.dataTransfer.files);
  if (files.length === 1 && /\.(pdf|zip)$/i.test(files[0].name) && window.openBookImportWithFile) {
    window.openBookImportWithFile(files[0]);
    return;
  }
  if (files.length) enqueueRecognition(files);
}
$("viewRecognize").addEventListener("dragover", e => {
  if (!e.dataTransfer.types.includes("Files") || e.target.closest("#dropzone")) return;
  e.preventDefault();
  e.currentTarget.classList.add("file-over");
});
$("viewRecognize").addEventListener("dragleave", e => {
  if (!e.currentTarget.contains(e.relatedTarget)) e.currentTarget.classList.remove("file-over");
});
$("viewRecognize").addEventListener("drop", e => {
  e.currentTarget.classList.remove("file-over");
  if (e.defaultPrevented || !e.dataTransfer.files.length) return;
  e.preventDefault();
  acceptDroppedFiles(e);
});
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
    try {
      await api("/api/pages/" + encodeURIComponent(id), { method: "DELETE" });
    } catch (error) {
      if (error.code === "collation_protected") {
        const meta = S.pages.find(p => p.page_id === id);
        const reasons = meta?.protection_reasons?.length ? meta.protection_reasons.join("、") : "校勘或大模型复核记录";
        if (!confirm("「" + id + "」包含" + reasons + "，默认受保护以防误删。\n\n确定连同这些记录一起永久删除吗？（不可恢复）")) {
          return;
        }
        await api("/api/pages/" + encodeURIComponent(id) + "?force=true", { method: "DELETE" });
      } else {
        throw error;
      }
    }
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

// ---------------- 批量删除古籍页 ----------------
const batchDel = { pages: [], selected: new Set(), lastIndex: -1, loading: false, submitting: false };

function batchBookTitle(bookId) {
  if (!bookId) return "未归属散页";
  return S.books.find(b => b.book_id === bookId)?.title || bookId;
}

function batchFilteredPages() {
  const scope = $("batchDeleteBookFilter").value;
  const kw = $("batchDeleteSearch").value.trim().toLowerCase();
  return batchDel.pages.filter(p => {
    const bid = p.book_id || "";
    if (scope === "__unassigned__" && bid) return false;
    if (scope !== "__all__" && scope !== "__unassigned__" && bid !== scope) return false;
    if (!kw) return true;
    const bookTitle = batchBookTitle(bid);
    const label = bid && p.page_no ? "第 " + p.page_no + " 页" : "散页";
    const reasons = (p.protection_reasons || []).join(" ");
    return [p.page_id, bookTitle, label, p.created_at, p.image_path, reasons]
      .some(v => String(v || "").toLowerCase().includes(kw));
  });
}

function renderBatchDeleteBookFilter(preferredScope) {
  const counts = new Map();
  let looseCount = 0;
  for (const p of batchDel.pages) {
    if (p.book_id) counts.set(p.book_id, (counts.get(p.book_id) || 0) + 1);
    else looseCount++;
  }
  const seen = new Set();
  const options = [
    '<option value="__all__">全部页面（共 ' + batchDel.pages.length + ' 页）</option>',
    '<option value="__unassigned__">未归属散页（' + looseCount + ' 页）</option>',
  ];
  for (const b of S.books) {
    seen.add(b.book_id);
    const cnt = counts.get(b.book_id) || 0;
    options.push('<option value="' + esc(b.book_id) + '">' + esc(b.title) + '（' + cnt + ' 页）</option>');
  }
  for (const [bid, cnt] of counts.entries()) {
    if (!seen.has(bid)) {
      options.push('<option value="' + esc(bid) + '">' + esc(bid) + '（' + cnt + ' 页）</option>');
    }
  }
  const sel = $("batchDeleteBookFilter");
  sel.innerHTML = options.join("");
  const target = preferredScope != null ? preferredScope : sel.value;
  if ([...sel.options].some(o => o.value === target)) sel.value = target;
  else sel.value = "__all__";
}

function updateBatchDeleteSummary() {
  const filtered = batchFilteredPages();
  const pageMap = new Map(batchDel.pages.map(p => [p.page_id, p]));
  let selectedTotal = 0, protectedSelected = 0;
  for (const id of batchDel.selected) {
    const p = pageMap.get(id);
    if (!p) continue;
    selectedTotal++;
    if (p.delete_protected) protectedSelected++;
  }
  const summaryParts = ["当前列表 " + filtered.length + " 页", "已选 " + selectedTotal + " 页"];
  if (protectedSelected > 0) summaryParts.push("其中 " + protectedSelected + " 页含校勘/复核记录");
  $("batchDeleteSummary").textContent = summaryParts.join(" · ");
  const submit = $("batchDeleteSubmit");
  submit.disabled = batchDel.submitting || batchDel.loading || selectedTotal === 0;
  submit.textContent = batchDel.submitting ? "正在删除…" : (selectedTotal ? "删除所选（" + selectedTotal + " 页）" : "删除所选");
}

function renderBatchDeleteList() {
  const list = $("batchDeleteList");
  if (batchDel.loading) {
    list.innerHTML = '<p class="local-note">正在读取已入库古籍页…</p>';
    updateBatchDeleteSummary();
    return;
  }
  const filtered = batchFilteredPages();
  if (!filtered.length) {
    list.innerHTML = '<p class="local-note">当前筛选条件下没有可显示的古籍页。</p>';
    updateBatchDeleteSummary();
    return;
  }
  list.innerHTML = filtered.map((p, idx) => {
    const checked = batchDel.selected.has(p.page_id);
    const bid = p.book_id || "";
    const loc = bid ? (batchBookTitle(bid) + (p.page_no ? " · 第 " + p.page_no + " 页" : "")) : "未归属散页";
    const url = p.image_url || "";
    const thumb = url && !p.is_demo && !/\.tiff?$/i.test(p.image_path || "")
      ? '<img class="batch-del-thumb" alt="" loading="lazy" src="' + esc(url) + '">' : "";
    const tags = [];
    if (p.is_demo) tags.push('<span class="batch-del-tag demo">示例页</span>');
    if (p.delete_protected) {
      const reasons = (p.protection_reasons || []).join("、") || "校勘/复核记录";
      tags.push('<span class="batch-del-tag" title="该页包含' + esc(reasons) + '，需勾选强制删除才能一并清理">受保护 · ' + esc(reasons) + '</span>');
    }
    return '<label class="batch-del-item' + (checked ? " selected" : "") + '" data-batch-idx="' + idx + '" data-batch-id="' + esc(p.page_id) + '">' +
      '<input type="checkbox" ' + (checked ? "checked" : "") + '>' +
      thumb +
      '<span class="batch-del-info">' +
        '<span class="batch-del-title"><b>' + esc(loc) + '</b><span class="batch-del-id">' + esc(p.page_id) + '</span>' + tags.join("") + '</span>' +
        '<span class="batch-del-meta"><span>入库：' + esc(p.created_at || "未知") + '</span><span>' + esc(p.engine || "") + '</span></span>' +
      '</span>' +
    '</label>';
  }).join("");
  updateBatchDeleteSummary();
}

async function openBatchDeleteDialog() {
  closeLibrary();
  if ($("scanShelf")?.classList.contains("expanded")) setScanShelf(false);
  batchDel.selected.clear();
  batchDel.lastIndex = -1;
  batchDel.loading = true;
  batchDel.submitting = false;
  $("batchDeleteSearch").value = "";
  $("batchDeleteForce").checked = false;
  $("batchDeleteFeedback").textContent = "";
  const preferred = S.bookId ? S.bookId : "__unassigned__";
  renderBatchDeleteBookFilter(preferred);
  renderBatchDeleteList();
  $("batchDeleteDialog").showModal();
  try {
    const data = await api("/api/pages");
    batchDel.pages = data.pages || [];
    batchDel.loading = false;
    renderBatchDeleteBookFilter(preferred);
    renderBatchDeleteList();
  } catch (error) {
    batchDel.loading = false;
    $("batchDeleteList").innerHTML = '<p class="local-note">读取页面列表失败：' + esc(error.message) + "</p>";
    updateBatchDeleteSummary();
  }
}

$("btnBatchDeletePages").onclick = openBatchDeleteDialog;
$("btnLibBatchDelete").onclick = openBatchDeleteDialog;
$("batchDeleteClose").onclick = $("batchDeleteCancel").onclick = () => $("batchDeleteDialog").close();
$("batchDeleteBookFilter").onchange = () => { batchDel.lastIndex = -1; renderBatchDeleteList(); };
$("batchDeleteSearch").oninput = () => { batchDel.lastIndex = -1; renderBatchDeleteList(); };
$("batchDeleteList").addEventListener("error", e => {
  if (e.target.tagName === "IMG") e.target.remove();
}, true);
$("batchDeleteList").onclick = e => {
  const row = e.target.closest("[data-batch-id]");
  if (!row) return;
  const idx = Number(row.dataset.batchIdx);
  const id = row.dataset.batchId;
  const cb = row.querySelector('input[type="checkbox"]');
  const filtered = batchFilteredPages();
  // When clicking directly on the checkbox, its checked state already flipped; otherwise toggle manually.
  const nextChecked = e.target === cb ? cb.checked : !batchDel.selected.has(id);
  if (e.target !== cb) e.preventDefault();
  if (e.shiftKey && batchDel.lastIndex >= 0 && batchDel.lastIndex < filtered.length) {
    const start = Math.min(batchDel.lastIndex, idx);
    const end = Math.max(batchDel.lastIndex, idx);
    for (let i = start; i <= end; i++) {
      const pid = filtered[i].page_id;
      if (nextChecked) batchDel.selected.add(pid);
      else batchDel.selected.delete(pid);
    }
    renderBatchDeleteList();
  } else {
    if (nextChecked) batchDel.selected.add(id);
    else batchDel.selected.delete(id);
    cb.checked = nextChecked;
    row.classList.toggle("selected", nextChecked);
    updateBatchDeleteSummary();
  }
  batchDel.lastIndex = idx;
};
$("batchSelectAll").onclick = () => {
  for (const p of batchFilteredPages()) batchDel.selected.add(p.page_id);
  renderBatchDeleteList();
};
$("batchSelectNone").onclick = () => {
  batchDel.selected.clear();
  batchDel.lastIndex = -1;
  renderBatchDeleteList();
};
$("batchSelectInvert").onclick = () => {
  for (const p of batchFilteredPages()) {
    if (batchDel.selected.has(p.page_id)) batchDel.selected.delete(p.page_id);
    else batchDel.selected.add(p.page_id);
  }
  renderBatchDeleteList();
};
$("batchSelectBefore").onclick = () => {
  const cutoff = $("batchDateBefore").value;
  if (!cutoff) {
    $("batchDeleteFeedback").textContent = "请先选择一个截止日期，再点击「选中该日期及之前」。";
    return;
  }
  let matched = 0;
  for (const p of batchFilteredPages()) {
    const day = String(p.created_at || "").slice(0, 10);
    if (day && day <= cutoff) {
      batchDel.selected.add(p.page_id);
      matched++;
    }
  }
  $("batchDeleteFeedback").textContent = matched
    ? "已在当前列表中额外勾选 " + matched + " 页（入库日期 ≤ " + cutoff + "）。"
    : "当前列表中没有入库日期在 " + cutoff + " 及之前的页面。";
  renderBatchDeleteList();
};
$("batchDeleteSubmit").onclick = async () => {
  const pageMap = new Map(batchDel.pages.map(p => [p.page_id, p]));
  const ids = [...batchDel.selected].filter(id => pageMap.has(id));
  if (!ids.length) return;
  const protectedIds = ids.filter(id => pageMap.get(id)?.delete_protected);
  let force = $("batchDeleteForce").checked;
  if (protectedIds.length === ids.length && !force) {
    if (!confirm("你选中的 " + ids.length + " 页全部包含校勘或大模型复核记录，默认受保护以防误删。\n\n是否直接连同校勘/复核记录一起强制永久删除？（不可恢复）")) {
      $("batchDeleteFeedback").textContent = "所选页面均受保护。如需删除，请勾选下方「同时强制删除」后重试。";
      return;
    }
    force = true;
    $("batchDeleteForce").checked = true;
  } else {
    let msg = "确定永久删除选中的 " + ids.length + " 页及其识别与结构化结果？";
    if (protectedIds.length > 0 && force) {
      msg = "确定永久删除选中的 " + ids.length + " 页（其中 " + protectedIds.length + " 页含校勘/大模型复核记录，也将一并彻底删除）？此操作不可恢复。";
    } else if (protectedIds.length > 0 && !force) {
      msg = "选中的 " + ids.length + " 页中有 " + protectedIds.length + " 页含校勘/复核记录，未勾选强制删除时将自动跳过，本次仅永久删除其余 " + (ids.length - protectedIds.length) + " 页。确定继续？";
    }
    if (!confirm(msg)) return;
  }
  batchDel.submitting = true;
  $("batchDeleteFeedback").textContent = "";
  updateBatchDeleteSummary();
  try {
    const res = await post("/api/pages/batch-delete", { page_ids: ids, force });
    const deletedSet = new Set(res.deleted || []);
    for (const id of deletedSet) {
      S.cachedPages.delete(id);
      batchDel.selected.delete(id);
    }
    batchDel.pages = batchDel.pages.filter(p => !deletedSet.has(p.page_id));
    if (deletedSet.size > 0) {
      window.dispatchEvent(new CustomEvent("workbench:book-changed", { detail: { bookId: S.bookId, deletedIds: res.deleted } }));
      S.pages = S.pages.filter(p => !deletedSet.has(p.page_id));
      await Promise.all([refreshBooks(), refreshCurrentBook()]);
      S.returnOrigin = null;
      renderLibrary();
      if (S.pageId && deletedSet.has(S.pageId)) {
        await selectPage(S.pages[0]?.page_id || "");
      }
    }
    const parts = [];
    if (res.deleted_count > 0) parts.push("已永久删除 " + res.deleted_count + " 页");
    if (res.protected_count > 0) parts.push("跳过 " + res.protected_count + " 页受保护页面（如需一并删除，请勾选下方强制删除后重试）");
    if (res.missing?.length) parts.push(res.missing.length + " 页已不存在");
    const notice = parts.join("；") || "未删除任何页面。";
    $("batchDeleteFeedback").textContent = notice;
    toast(res.deleted_count > 0 ? "批量删除完成：已删除 " + res.deleted_count + " 页" : notice);
    renderBatchDeleteBookFilter();
    renderBatchDeleteList();
  } catch (error) {
    $("batchDeleteFeedback").textContent = "批量删除失败：" + error.message;
    toast("批量删除失败：" + error.message);
  } finally {
    batchDel.submitting = false;
    updateBatchDeleteSummary();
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
  const ref = table.cell_refs?.[row]?.[col];
  return evidenceSources(page, ref ? [{block_ref: ref, text: table.rows[row][col]}] : [], "原文字段");
}

function rowRoleOf(table, row) {
  return table.row_roles?.[row] ?? table.field_details?.[row]?.[1]?.role ?? "base";
}

function rowConditionOf(table, row) {
  return table.row_condition?.[row] ?? table.field_details?.[row]?.[1]?.condition ?? null;
}

function conditionEvidence(page, table, row) {
  const sources = rowConditionOf(table, row)?.source?.sources || [];
  return isStalePage(page) ? evidenceSources(page, sources, "加味条件") : strictEvidenceSources(page, sources, "加味条件");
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
    const hasConditions = fromText && rows.some((row, ri) => ri > 0 &&
      (rowRoleOf(table, ri) === "addition" || Boolean(rowConditionOf(table, ri)?.value)));
    const width = rows.reduce((n, row) => Math.max(n, row.length), 0);
    const columns = Array.from({ length: width }, (_, i) => i).slice(fromText ? 1 : 0);
    const head = fromText ? '<thead><tr>' + columns.map(i =>
      '<th scope="col">' + esc(rows[0]?.[i]) + "</th>").join("") +
      (hasConditions ? '<th scope="col">加味条件</th>' : "") + "</tr></thead>" : "";
    const body = rows.map((row, ri) => {
      if (fromText && ri === 0) return "";
      const cond = rowConditionOf(table, ri);
      const isAddition = rowRoleOf(table, ri) === "addition" || Boolean(cond?.value);
      const cells = columns.map(ci => {
        const value = row[ci];
        if (value == null || !String(value).trim()) return "<td>—" +
          (hasConditions && isAddition && ci === 1 ? '<span class="badge gold cond-badge">条件加味</span>' : "") + "</td>";
        const evidence = tableEvidence(page, table, ri, ci);
        const lines = evidence.indices.map(i => page.blocks[i].line_id).join("、");
        const context = evidence.scope === "配伍上下文" ? "配伍上下文 · " : "";
        const note = lines ? context + lines : (evidence.notes?.[0] || "暂无可核验出处");
        return '<td><button type="button" class="cell-source" data-table="' + ti + '" data-row="' + ri +
          '" data-col="' + ci + '"><span class="ctext">' + esc(value) +
          "</span><small>" + esc(note) + "</small></button>" +
          (hasConditions && isAddition && ci === 1 ? '<span class="badge gold cond-badge">条件加味</span>' : "") + "</td>";
      });
      if (hasConditions) {
        if (isAddition) {
          const ev = conditionEvidence(page, table, ri);
          const condNote = ev.ranges.length ? ev.ranges.map(r => r.line_id + " [" + r.start + ", " + r.end + "]").join("、") : "暂无可核验出处";
          cells.push('<td><button type="button" class="cell-source cond-source" data-table="' + ti +
            '" data-row="' + ri + '" data-col="condition"><span class="ctext">' + esc(cond?.value || "条件加味") +
            "</span><small>" + esc(condNote) + "</small></button></td>");
        } else cells.push('<td class="cond-base">基础组成</td>');
      }
      return "<tr>" + cells.join("") + "</tr>";
    }).join("");
    const name = fromText ? rows[1]?.[0] : "";
    const canLocateName = name && (tableEvidence(page, table, 1, 0).indices.length || tableEvidence(page, table, 1, 0).notes?.length);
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

function showTableEvidence(label, { indices, scope, ranges = [], notes = [] }) {
  const blocks = indices.map(i => curPage().blocks[i]);
  highlightLines(blocks.map(b => b.line_id));
  if (!notes.length) window.ColumnEvidence?.trace(ranges);
  $("cellTraceBox").hidden = false;
  $("cellTraceBox").textContent = label + (blocks.length ? " · " + scope + "\n" +
    blocks.map(b => b.line_id + " · OCR 原文「" + b.text + "」 · [" + (b.bbox || []).join(", ") + "]").join("\n")
    : (notes.length ? "" : " · 暂无可核验出处")) + (ranges.length ? "\n" + ranges.map(r =>
      r.line_id + " · 「" + r.text + "」[" + r.start + ", " + r.end + "]").join("\n") : "") + (notes.length ? "\n" + [...new Set(notes)].join("\n") : "");
  if (notes.length) toast(notes[0]);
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
  const button = e.target.closest("button[data-table], button[data-collect-formula]");
  if (!button) return;
  const page = curPage();
  if (button.dataset.collectFormula !== undefined) {
    const table = page.tables[Number(button.dataset.collectFormula)];
    if (table) captureFormulaEntry(page, table);
    return;
  }
  const { table: index, row, col } = button.dataset;
  const table = page.tables[+index];
  $("formulaWrap").querySelector(".sel")?.classList.remove("sel");
  button.classList.add("sel");
  if (col === "condition") {
    const cond = rowConditionOf(table, +row);
    showTableEvidence("加味条件 · " + (cond?.value || "条件加味"), conditionEvidence(page, table, +row));
  } else showTableEvidence(table.rows[+row][+col], tableEvidence(page, table, +row, +col));
};

function locateButton(line) {
  return line ? '<button type="button" class="loc-link" data-line="' + esc(line) + '">' + esc(scanLabel(line)) + "</button>" : "—";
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

async function refreshPendingReviews(force = false) {
  const page = curPage();
  const selection = S.selection;
  if (!page.id || (!force && pendingReviewRequest?.selection === selection)) return;
  const request = { selection };
  pendingReviewRequest = request;
  try {
    const state = await api("/api/pages/" + encodeURIComponent(page.id) + "/collation");
    if (selection !== S.selection || pendingReviewRequest !== request) return;
    const { pending, handledAuditKeys, unresolvedMarks, history } = CollationReview.auditState(state, page.result);
    S.pendingReviews = pending;
    S.reviewHistory = history;
    S.unresolvedMarks = unresolvedMarks;
    S.handledAuditKeys = handledAuditKeys;
    S.pendingReviewError = "";
  } catch (error) {
    if (selection !== S.selection || pendingReviewRequest !== request) return;
    S.pendingReviewError = "人工待核读取失败，可重新打开「待核」重试。";
  } finally {
    if (pendingReviewRequest === request) pendingReviewRequest = null;
    if (selection === S.selection) renderAuditTab();
  }
}

window.addEventListener("pageshow", event => {
  if (event.persisted && window.WorkbenchHistory?.resume()) return;
  if (event.persisted && curPage().engine === "h1_v2") selectPage(S.pageId);
  else if (event.persisted) refreshPendingReviews();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && S.view === "recognize") refreshPendingReviews();
});

function withReviewActions(link, item) {
  if (!item) return link;
  const index = S.auditActions.push(item) - 1;
  const handled = item.status === "confirmed" || item.status === "dismissed";
  const buttons = handled ?
    '<span>' + (item.status === "confirmed" ? "已确认" : "已删除待核") + '</span>' +
    '<button type="button" class="btn xs" data-mark-status="pending">恢复待核</button>' :
    '<button type="button" class="btn xs qing" data-mark-status="confirmed">确认</button>' +
    '<button type="button" class="btn xs" data-mark-status="dismissed" title="仅移出待核列表，可恢复，保留正文与原图">删除待核</button>';
  return '<article class="column-audit-card">' + link + '<div class="column-audit-actions" data-mark-index="' +
    index + '">' + buttons + '</div></article>';
}

$("auditList").addEventListener("click", async event => {
  const button = event.target.closest("[data-mark-status]");
  if (!button) return;
  const group = button.closest("[data-mark-index]");
  const item = S.auditActions[Number(group.dataset.markIndex)];
  const page = curPage(), status = button.dataset.markStatus;
  group.querySelectorAll("button").forEach(b => { b.disabled = true; });
  try {
    await api("/api/pages/" + encodeURIComponent(page.id) + "/collation/review", {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scope: item.scope, key: item.key, status, note: item.note || "",
        base_version: page.content_version, expected_revision: item.revision || 0 })
    });
    if (page === curPage()) toast(status === "pending" ? "已恢复待核" :
      status === "confirmed" ? "已确认" : "已删除待核，可在已处理记录中恢复");
  } catch (error) {
    if (page === curPage()) toast("保存失败，" + error.message);
  } finally {
    if (page === curPage()) await refreshPendingReviews(true);
  }
});

function pendingReviewCard(page, item) {
  const record = item.record;
  const href = query("/collate", { page_id: page.id, review: "mark", scope: item.scope, key: item.key });
  const badge = record.line_id ? '<span class="audit-line">' + esc(record.line_id) + "</span>" : "";
  const title = [item.label, item.title].filter(Boolean).join(" · ");
  return withReviewActions('<a class="audit-card audit-review-link" href="' + esc(href) + '">' +
    '<div class="audit-card-hd"><b>' + esc(title) + "</b>" + badge + "</div>" +
    '<div class="audit-quote">' + esc(record.text || record.quote || record.value || "") + "</div>" +
    (item.note ? '<div class="audit-why">' + esc(item.note) + "</div>" : "") +
    '<span class="audit-review-action">去人工复核 <span aria-hidden="true">→</span></span></a>', item);
}

function renderAuditTab() {
  const p = curPage();
  S.auditActions = [];
  const review = p.unresolved.filter(u => _AUDIT_REVIEW_LOG_REASONS.has(u.reason));
  const unresolved = p.unresolved.filter(u => !_AUDIT_REVIEW_LOG_REASONS.has(u.reason) &&
    !S.handledAuditKeys.has(CollationReview.auditLinkKey(u)));
  const ocr = window.ColumnEvidence?.audit(p) || { count: 0, html: "" };
  const pendingCount = S.pendingReviews.length + unresolved.length + ocr.count;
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
    return withReviewActions('<a class="audit-card audit-review-link" href="' + esc(href) + '">' +
      '<div class="audit-card-hd"><b>' + heading + "</b>" + line + "</div>" + info +
      '<span class="audit-review-action">去人工复核 <span aria-hidden="true">→</span></span></a>',
      S.unresolvedMarks.get(CollationReview.auditLinkKey(u)));
  }).join("");
  const manual = S.pendingReviews.length
    ? '<h3 class="audit-group-title">人工标记待核（' + S.pendingReviews.length + '）</h3>' + S.pendingReviews.map(item => pendingReviewCard(p, item)).join("")
    : "";
  const automatic = unresolved.length
    ? '<h3 class="audit-group-title">实体及关系未确认归属（' + unresolved.length + '）</h3>' + cards(unresolved, true)
    : "";
  const empty = S.pendingReviewError || pendingReviewRequest?.selection === S.selection ? "" :
    '<p class="local-note">' + esc(S.pageStatus || "本页暂无待核项") + "</p>";
  const logs = review.length
    ? "<details><summary>大模型复核审计日志（" + review.length + " 条）</summary>" + cards(review) + "</details>"
    : "";
  const history = S.reviewHistory.length ?
    '<details class="column-audit-history"><summary>已处理的人工与归属核对（' + S.reviewHistory.length +
    '）</summary>' + S.reviewHistory.map(item => pendingReviewCard(p, item)).join("") + "</details>" : "";
  $("auditList").innerHTML = (ocr.html + manual + automatic || empty) + (ocr.history || "") + history + logs;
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
  downloadJSON(p.id + "-结构化.json", { page_id, blocks, entities, triples, tables, unresolved, formula_continuation_hints,
    ...(p.engine === "h1_v2" ? {column_alignment: p.column_alignment || null, layout: p.layout, content_version: p.content_version} : {}) });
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

function openQuestionForPage(prefix = "") {
  if (!curPage().id) return toast("请先选择古籍页。");
  const input = $("sqInput");
  const previous = input.dataset.selectionPrefix || "";
  const draft = input.value.startsWith(previous) ? input.value.slice(previous.length) : input.value;
  input.value = prefix + draft;
  input.dataset.selectionPrefix = prefix;
  $("sqScope").value = "current";
  switchView("smartqa");
  input.focus();
}
$("btnAskCurrentPage").onclick = () => openQuestionForPage();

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
  window.recognitionLayout?.reveal("scan");
  if (source.block_ref || source.line_id) {
    const loc = resolveEvidenceLocation(curPage(), source.block_ref || source.line_id, source.text || source.quote, source.block_raw_range || source.char_range);
    if (!loc.found) { highlightLines([]); toast(loc.reason); $("cellTraceBox").hidden = false; $("cellTraceBox").textContent = loc.reason; return; }
    highlightLines([loc.block.line_id]);
    if (loc.note) toast(loc.note);
    const sameVersion = source.content_version == null || source.content_version === curPage().content_version;
    if (!sameVersion && curPage().engine === "h1_v2") toast("引文版本已变化，仅定位半叶");
    if (loc.charRange && sameVersion &&
        window.ColumnEvidence?.trace([{line_id:loc.block.line_id, start:loc.charRange[0], end:loc.charRange[1]}])) {
      updateJumpBanner();
      return;
    }
    source = {...source, bbox: loc.block.bbox};
  }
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
  $("jumpText").title = $("jumpText").textContent;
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
    ({ "3": "graph", "4": "smartqa" }[legacyStep] || "recognize");
  const view = Object.hasOwn(VIEW_NAMES, requestedView) ? requestedView : "recognize";
  if (room) CR.room = room;
  const formulaTable = params.get("formula");
  switchStructTab(formulaTable ? "table" : !excerptRefs.length && params.get("tab") === "audit" ? "audit" : "text");
  $("uprogText").textContent = UPLOAD_HINT;
  initQuestions();
  fbInit();

  api("/api/health").then(data => {
    S.healthData = data;
    renderVlmBar();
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
      if (formulaTable || params.get("tab") === "audit") window.recognitionLayout?.reveal("results");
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
    if (view === "graph" && ["cur", "book", "all", "semantic", "approved"].includes(params.get("graphScope"))) {
      if (params.get("graphScope") === "semantic") {
        $("kgGrouping").value = params.get("grouping") === "canonical" ? "canonical" : "occurrence";
        $("kgVisibility").value = ["clear","verified"].includes(params.get("visibility")) ? params.get("visibility") : "all";
      }
      showGraphScope(params.get("graphScope"), params.get("graphItem") || undefined);
    } else if (view === "smartqa" && params.get("qaScope") === "approved") {
      if (!S.books.length) await refreshBooks().catch(() => {});
      await window.ApprovedKnowledge.openQA(params.get("qaBook") || S.bookId);
    } else {
      switchView(view);
      if (view === "recognize" && params.get("knowledge") && S.bookId === params.get("knowledge")) {
        await setKnowledgeMode(true);
      }
      if (view === "layout" && params.get("layoutPage")) await chooseLayoutPage(params.get("layoutPage"));
    }
  }
}

