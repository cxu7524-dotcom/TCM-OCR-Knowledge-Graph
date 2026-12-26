"use strict";

const layoutWorkspace = {
  page: null, data: null, initialText: "", candidate: "", phase: "", error: "", notice: "",
  needsReload: false, ticket: 0, completed: 0, controller: null, tab: "desk", batches: [], sentenceIndex: null
};
const layoutDraftKey = pageId => "tcm.layout.draft." + encodeURIComponent(pageId);
const layoutCatalog = { pages: [], phase: "", error: "", ticket: 0, archiveStatus: "complete" };
const layoutPicker = { completed: false, choose: null };
const layoutReadingAid = createReadingAid("btnLayoutPinyin", "btnLayoutSpeak",
  () => renderLayoutPreview($("pageLayoutPreview"), layoutWorkspace));

const layoutPath = id => "/api/pages/" + encodeURIComponent(id) + "/layout";
const layoutVersion = page => page.result?.content_version ?? 1;

function formatLayoutRefs(ids) {
  return ids.length > 1 ? ids[0] + "–" + ids.at(-1) : ids[0] || "";
}

function jumpToReadingSource(ids) {
  switchView("recognize");
  switchStructTab("text");
  $("lineSearch").value = "";
  renderTextTab();
  if (!S.showBoxes) $("btnToggleBoxes").click();
  highlightLines(ids, { forceScan: true });
}

function openLayoutLibrary(event) {
  event.stopPropagation();
  if ($("btnLib").getAttribute("aria-expanded") !== "true") $("btnLib").click();
}

function reloadLayoutPage() {
  const id = curPage().id;
  if (!id) return;
  S.cachedPages.delete(id);
  return selectPage(id);
}

function sameLayoutSpan(a, b) {
  return a.length === b.length && a.every((id, index) => id === b[index]);
}

const unformattedLayout = text => text.replace(/[\s，。！？；：、…「」『』“”‘’（）《》〈〉]/gu, "");

function confirmedLayoutDraft() {
  const state = layoutWorkspace;
  if (state.data.whole_page) return state.data.segments[0].text;
  const byStart = new Map(state.data.segments.map(item => [item.line_ids[0], item]));
  const parts = [];
  const blocks = state.page.blocks;
  for (let index = 0; index < blocks.length;) {
    const saved = byStart.get(blocks[index].line_id);
    parts.push(saved?.text ?? blocks[index].text);
    index += saved?.line_ids.length || 1;
  }
  return parts.join("\n");
}

function layoutSavedRevision(data) {
  return data.whole_page ? data.segments[0].revision : 0;
}

function clearLayoutDraft() {
  const state = layoutWorkspace;
  if (state.page) {
    try { localStorage.removeItem(layoutDraftKey(state.page.id)); } catch { /* storage unavailable */ }
  }
  state.draftStored = false;
  state.draftStatus = "";
  state.sentenceDraft = null;
}

function persistLayoutDraft() {
  const state = layoutWorkspace;
  if (!state.page || !state.data) return;
  const text = $("pageLayoutText").value;
  if (text === state.initialText && !state.batches.length && !state.sentenceDraft) {
    if (state.draftStored) clearLayoutDraft();
    return;
  }
  try {
    localStorage.setItem(layoutDraftKey(state.page.id), JSON.stringify({
      version: state.data.content_version, revision: layoutSavedRevision(state.data),
      text, candidate: state.candidate, batches: state.batches, sentence: state.sentenceDraft,
      withContext: $("layoutWithContext").checked
    }));
    state.draftStored = true;
    state.draftStatus = "草稿已保存到此浏览器";
  } catch {
    state.draftStored = false;
    state.draftStatus = "浏览器无法暂存草稿";
  }
}

function loadLayoutDraft() {
  const state = layoutWorkspace;
  try {
    const draft = JSON.parse(localStorage.getItem(layoutDraftKey(state.page.id)));
    if (!draft || draft.version !== state.data.content_version ||
        draft.revision !== layoutSavedRevision(state.data) || typeof draft.text !== "string") return;
    const validBatches = Array.isArray(draft.batches) && draft.batches.length === state.data.batch_count &&
      draft.batches.every((batch, index) => typeof batch?.text === "string" &&
        unformattedLayout(batch.text) === unformattedLayout(state.data.batch_sources[index]));
    const sentence = draft.sentence;
    const rows = state.data.whole_page ? state.data.segments[0].sentences : [];
    if (Number.isInteger(sentence?.index) && Number.isInteger(sentence.end) &&
        rows[sentence.index] && rows[sentence.end] && sentence.end >= sentence.index &&
        typeof sentence.text === "string") state.sentenceDraft = sentence;
    state.batches = validBatches ? draft.batches : [];
    state.candidate = validBatches ? state.batches.map(batch => batch.text).join("") : "";
    $("pageLayoutText").value = draft.text;
    $("pageLayoutAdjust").open = draft.text !== (state.candidate || state.initialText);
    $("layoutWithContext").checked = Boolean(draft.withContext) && !$("layoutContextOption").hidden;
    state.draftStored = true;
    state.draftStatus = "已接续此浏览器中的草稿";
  } catch {
    // An unavailable browser store should not prevent opening a saved layout.
  }
}

function renderLayoutActions() {
  const state = layoutWorkspace;
  const editor = $("pageLayoutText");
  const ready = Boolean(state.data && state.sourceText && !state.needsReload && !state.phase);
  const valid = state.sourceText && unformattedLayout(editor.value) === state.sourceText;
  const changed = editor.value.trim() !== state.initialText.trim();
  const saved = Boolean(state.data?.whole_page);
  editor.disabled = !ready;
  $("layoutPunctuation").querySelectorAll("button").forEach(button => { button.disabled = !ready; });
  $("btnLayoutSuggest").disabled = !ready;
  const resume = state.batches.some(batch => batch.pending) && editor.value === state.candidate;
  $("btnLayoutSuggest").textContent = state.phase === "generate" ? "断句中…" : resume ? "继续断句"
    : state.error ? "重试断句" : saved ? "重新断句" : "开始断句";
  $("layoutWithContext").disabled = !ready;
  $("layoutDraftBar").hidden = !state.draftStatus;
  $("layoutDraftStatus").textContent = state.draftStatus || "";
  $("btnLayoutDiscardDraft").disabled = !ready;
  $("btnLayoutResumeSentence").hidden = !state.sentenceDraft;
  $("btnLayoutResumeSentence").disabled = !ready;
  $("layoutDraftTitle").textContent = state.candidate ? "断句草稿" : saved ? "断句正文" : "识别原文";
  $("layoutDocumentFoot").hidden = !saved;
  const restore = $("btnLayoutRestore");
  restore.hidden = !state.data?.segments[0]?.previous_text || !saved;
  restore.disabled = !ready;
  $("pageLayoutPreview").querySelectorAll("[data-layout-retry]").forEach(button => {
    button.disabled = !ready || editor.value !== state.candidate;
  });
  $("btnLayoutSave").disabled = !ready || !valid || (saved && !changed);
  $("btnLayoutToReading").disabled = !saved || state.phase === "save";
  $("btnLayoutCollect").disabled = $("btnLayoutCopy").disabled = $("btnLayoutToReading").disabled;
  const exportButton = $("btnLayoutExport");
  exportButton.disabled = !saved || Boolean(state.phase || state.needsReload || exportButton.dataset.downloading);
  $("btnLayoutReload").hidden = !state.needsReload;
  const adjust = $("pageLayoutAdjust");
  adjust.hidden = !ready || (!saved && !state.error && !state.candidate && !state.draftStored && !adjust.open);
  const lines = state.page.blocks;
  $("pageLayoutCount").textContent = "正文 v" + layoutVersion(state.page) + " · 整页 " + lines.length +
    " 行 · " + Array.from(state.sourceText).length + " 字";
  const status = $("pageLayoutEditStatus");
  status.dataset.saved = String(saved);
  status.dataset.phase = state.phase;
  status.textContent = state.phase === "generate" ? "自动断句中" : state.phase === "save" ? "正在保存" :
    state.candidate ? "待复核" : saved ? "已保存" : state.error ? "待处理" : "待断句";
  const progress = $("pageLayoutProgress");
  $("pageLayoutProgressWrap").hidden = state.phase !== "generate";
  progress.max = state.data?.batch_count || 1;
  progress.value = state.completed;
  const invalid = ready && editor.value && !valid;
  const feedback = $("pageLayoutFeedback");
  feedback.textContent = invalid ? "请只调整中文标点和换行，保持原字与字序。" :
    state.error || state.notice || (saved && !state.candidate ? "点击正文中的句子查看原图。" : "");
  feedback.dataset.error = String(Boolean(state.error || invalid));
}

function renderLayoutPreview(preview, state) {
  if (state.candidate && state.batches.some(batch => batch.needs_review)) {
    preview.replaceChildren(...state.batches.map((batch, index) => {
      const section = document.createElement("section");
      section.className = "layout-batch";
      section.dataset.review = String(Boolean(batch.needs_review));
      if (batch.needs_review) {
        const bar = document.createElement("div");
        bar.className = "layout-batch-actions";
        const title = document.createElement("strong");
        title.textContent = "第 " + (index + 1) + (batch.pending ? " 段 · 未开始" : " 段 · 待复核");
        const retry = document.createElement("button");
        retry.type = "button";
        retry.className = "btn xs";
        retry.dataset.layoutRetry = index;
        retry.textContent = batch.pending ? "断句这一段" : "重试这一段";
        bar.append(title, retry);
        section.append(bar);
      }
      const text = document.createElement("p");
      text.textContent = batch.text;
      section.append(text);
      return section;
    }));
    return;
  }
  const saved = !state.candidate && state.data?.whole_page ? state.data.segments[0] : null;
  if (saved?.sentences.every(row => Number.isInteger(row.start) && Number.isInteger(row.end))) {
    const paragraph = document.createElement("p");
    const chars = Array.from(saved.text);
    let offset = 0;
    const tones = layoutReadingAid.tones(0);
    saved.sentences.forEach((row, index) => {
      paragraph.append(chars.slice(offset, row.start).join(""));
      const sentence = document.createElement("span");
      sentence.className = "layout-sentence";
      sentence.tabIndex = 0;
      sentence.setAttribute("role", "button");
      sentence.dataset.layoutSentence = index;
      sentence.title = "核对这句在原图中的位置";
      sentence.innerHTML = pinyinMarkup(chars.slice(row.start, row.end).join(""), tones?.slice(row.start, row.end));
      paragraph.append(sentence);
      offset = row.end;
    });
    paragraph.append(chars.slice(offset).join(""));
    preview.replaceChildren(paragraph);
    return;
  }
  const paragraph = document.createElement("p");
  paragraph.innerHTML = pinyinMarkup(state.candidate || saved?.text || state.initialText, layoutReadingAid.tones(0));
  preview.replaceChildren(paragraph);
}

function renderLayoutWorkspace() {
  const state = layoutWorkspace;
  const preview = $("pageLayoutPreview");
  preview.dataset.raw = String(!state.candidate && !state.data?.whole_page);
  const savedText = !state.candidate && state.data?.whole_page ? state.data.segments[0].text : "";
  $("layoutReadingAid").hidden = !savedText;
  layoutReadingAid.update(savedText ? [savedText] : []);
  renderLayoutPreview(preview, state);
  const list = $("pageLayoutLines");
  const scroll = list.scrollTop;
  list.innerHTML = state.page.blocks.map((line, index) =>
    '<div class="layout-reference-row"><button type="button" class="plain-line-ref" data-layout-ref="' + index +
    '" aria-label="在原图中查看 ' + esc(line.line_id) + '">' + esc(line.line_id) + '</button>' +
    '<span>' + esc(line.text || "（空白）") + '</span></div>'
  ).join("") || '<p class="plain-empty">暂无识别原文。</p>';
  list.scrollTop = scroll;
  const stale = state.data?.stale || [];
  $("pageLayoutHistory").hidden = !stale.length;
  $("pageLayoutStale").textContent = stale.map(item =>
    "正文 v" + item.content_version + " · " + formatLayoutRefs(item.line_ids) + "\n" + item.text).join("\n\n");
  renderLayoutActions();
}

function layoutPageLabel(item) {
  const legacy = /^(.*?)__p(\d+)$/u.exec(item.page_id);
  const title = item.book_title || legacy?.[1];
  const number = item.page_no || legacy?.[2];
  if (!title || !number) return item.page_id;
  const book = title.startsWith("《") && title.endsWith("》") ? title : "《" + title + "》";
  return book + " · 第 " + number + " 页";
}

function layoutEntries(list, search, message, status = "") {
  const source = layoutCatalog.pages.filter(item => !status || item.status === status);
  const term = $(search).value.trim().toLowerCase();
  const filtered = source.filter(item =>
    [item.page_id, layoutPageLabel(item), item.page_no ? "p" + item.page_no : ""].some(
      value => value.toLowerCase().includes(term)));
  $(list).innerHTML = filtered.map(item => {
    const statusLabel = item.status === "complete" ? "已断句 · " + item.sentence_count + " 句"
      : item.status === "review" ? "正文已更新 · 待重新断句" : "待断句";
    return '<li><button type="button" class="layout-page-entry" data-status="' + esc(item.status) +
      '" data-layout-page="' + esc(item.page_id) + '">' +
      '<span><span class="layout-entry-title">' + esc(layoutPageLabel(item)) + '</span><span class="layout-entry-meta">' +
      esc(statusLabel + " · 正文 v" + item.content_version) + '</span></span>' +
      '<span class="layout-entry-action">' + (status === "review" ? "打开待处理页" : status === "complete" ? "查看断句" : "选择 →") + '</span></button></li>';
  }).join("");
  const empty = status === "review" ? "暂无待重新断句的古籍页。"
    : status === "complete" ? "整页断句保存后会显示在这里。" : "古籍库暂无可选页面。";
  $(message).textContent = layoutCatalog.error || (layoutCatalog.phase === "loading" ? "正在读取古籍页…" :
    filtered.length ? "" : term ? "没有匹配的古籍页。" : empty);
}

function renderLayoutCatalog() {
  const complete = layoutCatalog.pages.filter(item => item.status === "complete").length;
  const review = layoutCatalog.pages.filter(item => item.status === "review").length;
  layoutEntries("layoutPickerList", "layoutPickerSearch", "layoutPickerMessage", layoutPicker.completed ? "complete" : "");
  $("layoutPickerCreate").hidden = !layoutPicker.completed || Boolean(layoutCatalog.phase || layoutCatalog.error) || Boolean(complete);
  $("layoutCompleteCount").textContent = complete;
  $("layoutReviewCount").textContent = review;
  $("layoutArchiveFilters").querySelectorAll("[data-layout-status]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.layoutStatus === layoutCatalog.archiveStatus));
  });
  layoutEntries("layoutArchiveList", "layoutArchiveSearch", "layoutArchiveMessage", layoutCatalog.archiveStatus);
}

async function refreshLayoutCatalog() {
  const ticket = ++layoutCatalog.ticket;
  layoutCatalog.phase = "loading";
  layoutCatalog.error = "";
  renderLayoutCatalog();
  try {
    const data = await api("/api/layout/pages");
    if (ticket === layoutCatalog.ticket) layoutCatalog.pages = data.pages;
  } catch (error) {
    if (ticket === layoutCatalog.ticket) layoutCatalog.error = error.message;
  } finally {
    if (ticket === layoutCatalog.ticket) {
      layoutCatalog.phase = "";
      renderLayoutCatalog();
    }
  }
}

function setLayoutTab(tab) {
  layoutWorkspace.tab = tab;
  window.WorkbenchHistory?.changed();
  $("viewPageLayout").scrollTop = 0;
  const archive = tab === "archive";
  if (archive) stopReadingSpeech($("btnLayoutSpeak"));
  $("pageLayoutDesk").hidden = archive;
  $("pageLayoutArchive").hidden = !archive;
  $("btnLayoutDesk").setAttribute("aria-pressed", String(!archive));
  $("btnLayoutArchive").setAttribute("aria-pressed", String(archive));
  if (archive) refreshLayoutCatalog();
}

function resetLayoutDocument(message) {
  const state = layoutWorkspace;
  state.controller?.abort();
  layoutReadingAid.update([]);
  Object.assign(state, { page: null, data: null, initialText: "", candidate: "", phase: "",
    error: "", notice: "", needsReload: false, completed: 0, controller: null, sourceText: "", batches: [], sentenceIndex: null,
    draftStored: false, draftStatus: "", sentenceDraft: null });
  $("layoutContextOption").hidden = true;
  $("layoutWithContext").checked = false;
  $("pageLayoutText").value = "";
  $("pageLayoutAdjust").open = false;
  $("pageLayoutHistory").open = false;
  $("layoutDocument").hidden = true;
  $("pageLayoutDesk").dataset.stage = "empty";
  $("btnLayoutLibrary").classList.add("primary");
  $("btnLayoutSuggest").disabled = true;
  $("btnLayoutSuggest").textContent = "开始断句";
  $("pageLayoutBook").textContent = "尚未选择古籍页";
  $("btnLayoutReadingGuide").hidden = false;
  renderLibraryTitle();
  $("pageLayoutCount").textContent = "";
  $("layoutDeskMessage").textContent = message;
  return ++state.ticket;
}

function showPageLayout() {
  setLayoutTab("desk");
  resetLayoutDocument("选择古籍页后，点击「开始断句」。保存后可用断句版翻译。");
}

async function chooseLayoutPage(pageId, { reload = false } = {}) {
  const state = layoutWorkspace;
  if (state.page?.id === pageId && !reload) {
    $("layoutPagePicker").close();
    setLayoutTab("desk");
    return;
  }
  if (!canLeaveLayoutPage()) return;
  $("layoutPagePicker").close();
  setLayoutTab("desk");
  const ticket = resetLayoutDocument("正在读取古籍页…");
  try {
    const [page, data, context] = await Promise.all([
      readPage(pageId, { fresh: true }),
      api(layoutPath(pageId)),
      api(layoutPath(pageId) + "/context").catch(() => ({ neighbors: {} }))
    ]);
    if (ticket !== state.ticket || S.view !== "layout") return;
    if (data.content_version !== layoutVersion(page)) throw new Error("原文已更新，请重新选择该页。");
    const entry = layoutCatalog.pages.find(item => item.page_id === pageId);
    const book = S.books.find(item => item.book_id === page.book_id);
    $("pageLayoutBook").textContent = layoutPageLabel(entry || {
      page_id: pageId, book_title: book?.title, page_no: page.page_no
    });
    const url = new URL(location.href);
    url.searchParams.set("layoutPage", page.id);
    history.replaceState(history.state, "", url);
    window.WorkbenchHistory?.changed();
    state.page = page;
    state.data = data;
    $("btnLayoutReadingGuide").hidden = true;
    renderLibraryTitle();
    state.sourceText = unformattedLayout(page.blocks.map(block => block.text).join(""));
    state.initialText = $("pageLayoutText").value = confirmedLayoutDraft();
    const { previous, next } = context.neighbors;
    $("layoutContextOption").hidden = !previous && !next;
    $("layoutContextHint").textContent = [
      previous && "第 " + previous.page_no + " 页末",
      next && "第 " + next.page_no + " 页首"
    ].filter(Boolean).join("、");
    loadLayoutDraft();
    state.notice = data.whole_page ? "" : data.stale.length ? "正文已更新，待重新断句。点击「开始断句」整理当前版本。" :
      state.sourceText ? "点击「开始断句」生成整页断句版。" : "当前页没有可断句的识别正文。";
    $("layoutDeskMessage").textContent = "";
    $("btnLayoutLibrary").classList.remove("primary");
    $("layoutDocument").hidden = false;
    $("pageLayoutDesk").dataset.stage = "ready";
    $("pageLayoutLines").scrollTop = 0;
    renderLayoutWorkspace();
  } catch (error) {
    if (ticket === state.ticket) $("layoutDeskMessage").textContent = error.message;
  }
}

function canLeaveLayoutPage() {
  return layoutWorkspace.phase !== "save" && (layoutWorkspace.draftStored || (!layoutWorkspace.sentenceDraft && $("pageLayoutText").value.trim() === layoutWorkspace.initialText.trim()) ||
    confirm("断句正文有未保存的修改，要离开当前页吗？"));
}

function openPageLayout() {
  if (!canLeaveLayoutPage()) return;
  switchView("layout");
  $("pageLayoutTitle").focus();
}

function openLayoutSentence(index) {
  const state = layoutWorkspace;
  const sentence = state.data?.segments[0]?.sentences[index];
  if (!sentence) return;
  state.sentenceIndex = index;
  const page = state.page;
  const refs = new Set(sentence.line_ids);
  const blocks = page.blocks.filter(block => refs.has(block.line_id));
  $("layoutSentenceText").textContent = sentence.text;
  const draft = state.sentenceDraft?.index === index ? state.sentenceDraft : null;
  $("layoutSentenceAdjust").open = Boolean(draft);
  $("layoutSentenceEdit").value = draft?.text ?? sentence.text;
  $("layoutSentenceError").textContent = "";
  $("btnLayoutNewParagraph").setAttribute("aria-pressed", String(Boolean(draft?.paragraph)));
  state.sentenceEditEnd = draft?.end ?? index;
  renderSentenceEditActions();
  $("layoutSentenceRefs").textContent = "对应行号 " + sentence.line_ids.join("、");
  $("layoutSentenceLines").replaceChildren(...blocks.map(block => {
    const li = document.createElement("li");
    li.textContent = block.line_id + " · " + block.text;
    return li;
  }));
  $("layoutCollateLine").replaceChildren(...blocks.map(block => new Option(block.line_id, block.line_id)));
  $("layoutCollateTarget").hidden = blocks.length < 2;
  $("btnLayoutSentenceCollate").disabled = !blocks.length;
  const scan = $("layoutSentenceScan");
  const image = $("layoutSentenceImage");
  const note = $("layoutSentenceImageNote");
  const available = Boolean(page.imageUrl);
  scan.hidden = !available;
  note.hidden = available;
  scan.style.aspectRatio = page.width + " / " + page.height;
  scan.style.maxWidth = Math.min(540, 420 * page.width / page.height) + "px";
  image.onerror = () => {
    scan.hidden = true;
    note.hidden = false;
  };
  if (available) image.src = page.imageUrl;
  else image.removeAttribute("src");
  $("layoutSentenceBoxes").replaceChildren(...blocks.filter(block => validBox(block.bbox)).map(block => {
    const [x1, y1, x2, y2] = block.bbox;
    const box = document.createElement("span");
    box.className = "layout-sentence-box";
    Object.assign(box.style, { left: x1 / page.width * 100 + "%", top: y1 / page.height * 100 + "%",
      width: (x2 - x1) / page.width * 100 + "%", height: (y2 - y1) / page.height * 100 + "%" });
    return box;
  }));
  $("layoutSentenceDialog").showModal();
  $("layoutSentenceDialog").querySelector(".layout-sentence-evidence").scrollTop = 0;
}

function renderSentenceEditActions() {
  const state = layoutWorkspace;
  const rows = state.data.segments[0].sentences;
  const editor = $("layoutSentenceEdit");
  const hasDraft = $("pageLayoutText").value !== state.initialText || Boolean(state.batches.length);
  const anotherSentence = state.sentenceDraft && state.sentenceDraft.index !== state.sentenceIndex;
  const ready = !state.phase && !state.needsReload && !hasDraft && !anotherSentence;
  const original = rows.slice(state.sentenceIndex, state.sentenceEditEnd + 1).map(row => row.text).join("");
  const valid = unformattedLayout(editor.value) === unformattedLayout(original);
  editor.disabled = !ready;
  $("btnLayoutMergeNext").disabled = !ready || !valid || !rows[state.sentenceEditEnd + 1];
  $("btnLayoutNewParagraph").disabled = !ready || state.sentenceIndex === 0;
  $("btnLayoutSaveSentence").disabled = !ready || !valid;
  if (anotherSentence) $("layoutSentenceError").textContent = "请先完成另一句的草稿，可从正文上方继续调整。";
  else if (hasDraft) $("layoutSentenceError").textContent = "请先保存当前草稿，再在此处保存单句调整。";
  else if (!valid) $("layoutSentenceError").textContent = "请保留选句的原字和字序。";
}

function rememberLayoutSentence() {
  const state = layoutWorkspace;
  const { sentenceIndex: index, sentenceEditEnd: end } = state;
  const text = $("layoutSentenceEdit").value;
  const paragraph = $("btnLayoutNewParagraph").getAttribute("aria-pressed") === "true";
  const original = state.data.segments[0].sentences[index].text;
  state.sentenceDraft = end === index && text === original && !paragraph ? null : { index, end, text, paragraph };
  persistLayoutDraft();
}

function mergeNextLayoutSentence() {
  const state = layoutWorkspace;
  const next = state.data.segments[0].sentences[state.sentenceEditEnd + 1];
  if (!next) return;
  const editor = $("layoutSentenceEdit");
  const value = editor.value.trimEnd();
  if (/[!?][」』”’）》〉]*$/u.test(value)) {
    $("layoutSentenceError").textContent = "此句末尾的英文标点属于原文，不能用合并移除。";
    return;
  }
  editor.value = value.replace(/[。！？]+(?=[」』”’）》〉]*$)/u, "，") + next.text;
  state.sentenceEditEnd++;
  rememberLayoutSentence();
  $("layoutSentenceError").textContent = "";
  renderSentenceEditActions();
  editor.focus();
}

function saveLayoutSentence() {
  if ($("btnLayoutSaveSentence").disabled) return;
  const state = layoutWorkspace;
  const saved = state.data.segments[0];
  const rows = saved.sentences;
  const chars = Array.from(saved.text);
  let before = chars.slice(0, rows[state.sentenceIndex].start).join("");
  if ($("btnLayoutNewParagraph").getAttribute("aria-pressed") === "true") before = before.trimEnd() + "\n\n";
  const text = before + $("layoutSentenceEdit").value.trim() + chars.slice(rows[state.sentenceEditEnd].end).join("");
  if (unformattedLayout(text) !== state.sourceText) {
    $("layoutSentenceError").textContent = "请确保全页原字和字序一致。";
    return;
  }
  if (text === saved.text) {
    $("layoutSentenceError").textContent = "这句还没有调整。";
    return;
  }
  state.candidate = text;
  state.sentenceDraft = null;
  $("pageLayoutText").value = text;
  persistLayoutDraft();
  $("layoutSentenceDialog").close();
  renderLayoutWorkspace();
  performLayoutAction(true);
}

async function useLayoutSource(view, lineIds = [], sentenceIndex = null) {
  const { page, data } = layoutWorkspace;
  if ((!page && view !== "reading") || !canLeaveLayoutPage()) return;
  try {
    if (page) {
      if (S.bookId !== (page.book_id || "")) await switchBook(page.book_id || "", { selectFirst: false });
      if (!(await selectPage(page.id)) || S.view !== "layout" || layoutWorkspace.page !== page) return;
    }
    $("layoutSentenceDialog").close();
    if (view === "reading") {
      switchView("reading");
      if (data?.whole_page && layoutVersion(curPage()) === data.content_version) {
        showSavedReadingLayout(data, data.segments[0].line_ids[0], sentenceIndex);
      }
      $("plainReadingTitle").focus();
    } else {
      $("layoutSourceDialog").close();
      jumpToReadingSource(lineIds);
    }
  } catch (error) {
    toast("打开古籍页失败：" + error.message);
  }
}

async function saveLayoutDraft(draft, signal) {
  const state = layoutWorkspace;
  const { page, data, ticket } = state;
  state.phase = "save";
  state.notice = "原字校验通过，正在保存整页断句。";
  renderLayoutActions();
  const revision = layoutSavedRevision(data);
  const saved = await api(layoutPath(page.id), {
    method: "PUT", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify({ content_version: layoutVersion(page), text: draft,
      expected_revision: revision, whole_page: true })
  });
  if (ticket !== state.ticket) return;
  clearLayoutDraft();
  state.data.segments = [saved];
  state.data.whole_page = true;
  state.data.stale = [];
  state.candidate = "";
  state.batches = [];
  state.initialText = $("pageLayoutText").value = saved.text;
  $("pageLayoutAdjust").open = false;
  state.notice = "整页断句已保存，可在古文今译中选用。";
  if (state.tab === "archive") refreshLayoutCatalog();
}

async function requestLayoutBatch(path, data, index, signal, withContext) {
  try {
    return await api(path + "/suggest", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal,
      body: JSON.stringify({ content_version: data.content_version, batch_index: index, with_page_context: withContext })
    });
  } catch (error) {
    if (signal.aborted || error.status === 409 || data.batch_sources?.[index] === undefined) throw error;
    return { text: data.batch_sources[index], needs_review: true, error: error.message };
  }
}

async function performLayoutAction(save, { batchIndex = null, restore = false } = {}) {
  const state = layoutWorkspace;
  if ($(restore ? "btnLayoutRestore" : save ? "btnLayoutSave" : "btnLayoutSuggest").disabled) return;
  const editor = $("pageLayoutText");
  if (batchIndex !== null && (!state.batches[batchIndex]?.needs_review || editor.value !== state.candidate)) return;
  const draft = restore ? state.data.segments[0].previous_text : editor.value;
  if (restore && (!draft || !confirm("恢复上一版会替换当前显示的断句，继续吗？"))) return;
  const resume = !save && batchIndex === null && state.batches.some(batch => batch.pending) && draft === state.candidate;
  if (!save && !resume && batchIndex === null && (state.data.whole_page || draft.trim() !== state.initialText.trim()) &&
      !confirm("重新生成会更新当前页的断句版，继续吗？")) return;
  const ticket = state.ticket;
  const path = layoutPath(state.page.id);
  const data = state.data;
  const controller = new AbortController();
  state.controller = controller;
  state.error = "";
  state.notice = "";
  try {
    if (save) {
      await saveLayoutDraft(draft, controller.signal);
      if (restore && ticket === state.ticket) state.notice = "已恢复上一版断句。";
      return;
    }
    state.phase = "generate";
    const batches = batchIndex === null && !resume
      ? data.batch_sources.map(text => ({ text, needs_review: true, pending: true })) : [...state.batches];
    const count = data.batch_count;
    const indices = batchIndex === null ? batches.flatMap((batch, index) => batch.pending ? [index] : []) : [batchIndex];
    const withContext = $("layoutWithContext").checked;
    state.completed = count - indices.length;
    for (const index of indices) {
      state.notice = batchIndex === null ? "正在自动断句 · 第 " + (index + 1) + " / " + count + " 段"
        : "正在重试第 " + (index + 1) + " 段";
      renderLayoutActions();
      const result = await requestLayoutBatch(path, data, index, controller.signal, withContext);
      if (ticket !== state.ticket) return;
      const suggested = batches.map((batch, position) => (position === index ? result : batch).text).join("");
      if (unformattedLayout(suggested) !== state.sourceText) {
        throw new Error("整页字序校验未通过，请重试自动断句。");
      }
      batches[index] = result;
      state.batches = batches;
      state.candidate = suggested;
      editor.value = suggested;
      state.completed++;
      persistLayoutDraft();
    }
    const suggested = state.candidate;
    const reviewCount = batches.filter(batch => batch.needs_review).length;
    if (reviewCount) {
      state.notice = reviewCount + " 段需要复核。可以重试标出的段落，或手动调整后保存。";
      state.error = batches.find(batch => batch.error)?.error || "";
    } else {
      await saveLayoutDraft(suggested, controller.signal);
    }
  } catch (error) {
    if (ticket !== state.ticket) return;
    state.error = error.message;
    state.needsReload = error.status === 409;
  } finally {
    if (ticket === state.ticket) {
      state.controller = null;
      state.phase = "";
      renderLayoutWorkspace();
    }
  }
}

function openLayoutPagePicker(choose, { completed = false } = {}) {
  layoutPicker.completed = completed;
  layoutPicker.choose = choose;
  $("layoutPickerTitle").textContent = completed ? "选择已断句古籍页" : "选择古籍页";
  $("layoutPickerSearch").value = "";
  $("layoutPagePicker").showModal();
  refreshLayoutCatalog();
}

$("btnLayoutLibrary").onclick = () => openLayoutPagePicker(chooseLayoutPage);
$("layoutPickerCreate").onclick = () => {
  $("layoutPagePicker").close();
  openPageLayout();
};
$("btnLayoutDesk").onclick = () => setLayoutTab("desk");
$("btnLayoutArchive").onclick = () => setLayoutTab("archive");
$("layoutArchiveFilters").onclick = event => {
  const button = event.target.closest("[data-layout-status]");
  if (!button) return;
  layoutCatalog.archiveStatus = button.dataset.layoutStatus;
  renderLayoutCatalog();
};
$("layoutArchiveSearch").oninput = renderLayoutCatalog;
$("layoutPickerSearch").oninput = renderLayoutCatalog;
$("layoutPickerList").onclick = event => {
  const button = event.target.closest("[data-layout-page]");
  if (button) layoutPicker.choose?.(button.dataset.layoutPage);
};
$("layoutArchiveList").onclick = event => {
  const button = event.target.closest("[data-layout-page]");
  if (button) chooseLayoutPage(button.dataset.layoutPage);
};
$("btnLayoutBack").onclick = () => { if (canLeaveLayoutPage()) switchView("recognize"); };
$("btnOpenLayout").onclick = openPageLayout;
$("btnReadingLayout").onclick = openPageLayout;
$("btnLayoutReload").onclick = () => chooseLayoutPage(layoutWorkspace.page.id, { reload: true });
$("btnLayoutSource").onclick = () => $("layoutSourceDialog").showModal();
$("btnLayoutSuggest").onclick = () => performLayoutAction(false);
$("btnLayoutSave").onclick = () => performLayoutAction(true);
$("btnLayoutRestore").onclick = () => performLayoutAction(true, { restore: true });
$("pageLayoutPreview").onclick = event => {
  const retry = event.target.closest("[data-layout-retry]");
  if (retry) {
    performLayoutAction(false, { batchIndex: Number(retry.dataset.layoutRetry) });
    return;
  }
  const sentence = event.target.closest("[data-layout-sentence]");
  if (sentence && window.getSelection()?.isCollapsed !== false) openLayoutSentence(Number(sentence.dataset.layoutSentence));
};
$("pageLayoutPreview").onkeydown = event => {
  const sentence = event.target.closest("[data-layout-sentence]");
  if (!sentence || !["Enter", " "].includes(event.key)) return;
  event.preventDefault();
  openLayoutSentence(Number(sentence.dataset.layoutSentence));
};
$("btnLayoutSentenceSource").onclick = () => {
  const state = layoutWorkspace;
  useLayoutSource("recognize", state.data.segments[0].sentences[state.sentenceIndex].line_ids);
};
$("btnLayoutSentenceCollate").onclick = () => {
  const { page, data } = layoutWorkspace;
  const line = $("layoutCollateLine").value;
  const block = page?.blocks.find(item => item.line_id === line);
  if (!block || !canLeaveLayoutPage()) return;
  const params = { page_id: page.id, line_id: line, source_version: data.content_version, from: "layout" };
  if (block.block_ref) params.block_ref = block.block_ref;
  location.assign(query("/collate", params));
};
$("btnLayoutSentenceTranslate").onclick = () => useLayoutSource("reading", [], layoutWorkspace.sentenceIndex);
$("layoutSentenceEdit").oninput = () => {
  rememberLayoutSentence();
  $("layoutSentenceError").textContent = "";
  renderSentenceEditActions();
};
$("btnLayoutMergeNext").onclick = mergeNextLayoutSentence;
$("btnLayoutNewParagraph").onclick = event => {
  const button = event.currentTarget;
  button.setAttribute("aria-pressed", String(button.getAttribute("aria-pressed") !== "true"));
  rememberLayoutSentence();
};
$("btnLayoutSaveSentence").onclick = saveLayoutSentence;
$("btnLayoutResumeSentence").onclick = () => openLayoutSentence(layoutWorkspace.sentenceDraft.index);
$("layoutSentenceDialog").onclose = () => {
  if (layoutWorkspace.page) renderLayoutActions();
};
$("pageLayoutText").oninput = () => {
  layoutWorkspace.error = "";
  layoutWorkspace.notice = "";
  persistLayoutDraft();
  renderLayoutActions();
};
$("layoutWithContext").onchange = () => {
  if (layoutWorkspace.draftStored) persistLayoutDraft();
};
$("btnLayoutDiscardDraft").onclick = () => {
  if (!confirm("确定丢弃此浏览器中该页的断句草稿？")) return;
  const state = layoutWorkspace;
  clearLayoutDraft();
  state.candidate = "";
  state.batches = [];
  state.error = "";
  state.notice = "草稿已丢弃。";
  $("pageLayoutText").value = state.initialText;
  $("pageLayoutAdjust").open = false;
  renderLayoutWorkspace();
};
$("layoutPunctuation").onclick = event => {
  const mark = event.target.closest("[data-mark]")?.dataset.mark;
  if (!mark) return;
  const editor = $("pageLayoutText");
  editor.setRangeText(mark === "paragraph" ? "\n\n" : mark, editor.selectionStart, editor.selectionEnd, "end");
  editor.focus();
  editor.oninput();
};
$("btnLayoutCollect").onclick = () => {
  const { page, data } = layoutWorkspace;
  if (!data?.whole_page) return;
  const saved = data.segments[0];
  openExcerptCapture({ kind: "layout", page: page.id, label: excerptPageLabel(page.id) + " · 断句修订 v" + saved.revision,
    text: saved.text, sourceVersion: data.content_version, layoutRevision: saved.revision });
};
$("btnLayoutCopy").onclick = async () => {
  try {
    await navigator.clipboard.writeText(layoutWorkspace.data.segments[0].text);
    toast("已复制整页断句正文");
  } catch {
    toast("无法访问剪贴板，请从编辑区手动复制。");
  }
};
$("btnLayoutExport").onclick = async () => {
  const button = $("btnLayoutExport");
  if (button.disabled) return;
  const { page, data } = layoutWorkspace;
  button.dataset.downloading = "true";
  renderLayoutActions();
  try {
    const url = query(layoutPath(page.id) + "/export", {
      content_version: data.content_version, revision: layoutSavedRevision(data)
    });
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) {
      const error = await response.json().catch(() => null);
      throw new Error(error?.detail || "导出失败，请重试。");
    }
    const file = await response.blob();
    const filename = response.headers.get("Content-Disposition")?.split("filename*=UTF-8''")[1];
    if (!filename || !file.size) throw new Error("服务没有返回断句稿，请重试。");
    downloadFile(decodeURIComponent(filename), file, file.type);
  } catch (error) {
    toast(error.message);
  } finally {
    delete button.dataset.downloading;
    if (layoutWorkspace.page && layoutWorkspace.data) renderLayoutActions();
  }
};
$("btnLayoutReadingGuide").onclick = () => useLayoutSource("reading");
$("btnLayoutToReading").onclick = () => useLayoutSource("reading");
$("pageLayoutLines").onclick = event => {
  const ref = event.target.closest("[data-layout-ref]");
  if (ref) useLayoutSource("recognize", [layoutWorkspace.page.blocks[Number(ref.dataset.layoutRef)].line_id]);
};
