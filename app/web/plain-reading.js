"use strict";

const MAX_READING_ROWS = 8;
const MAX_READING_CHARS = 400;

const reading = { page: null, indices: [], anchor: -1, request: null, result: null, error: "",
  mode: "ocr", layouts: [], layoutStart: "", layoutNote: "", layoutError: false, reload: false,
  preferLayout: true, layoutTicket: 0, pageChoice: 0, sourceConflict: false, reloading: false };
const plainReadingAid = createReadingAid("btnReadingPinyin", "btnReadingSpeak", renderReadingLines);

function showPlainReading(page, { refresh = false } = {}) {
  if (reading.page === page) {
    if (refresh) loadReadingLayouts();
    return;
  }
  Object.assign(reading, { page, anchor: -1, mode: "ocr", layouts: [], layoutStart: "",
    preferLayout: true, layoutNote: "", layoutError: false, reload: false, sourceConflict: false, reloading: false });
  ++reading.layoutTicket;
  const version = page.result?.content_version ?? 1;
  const book = /^(.*?)__p(\d+)$/u.exec(page.id);
  $("plainReadingSource").textContent = book ? "《" + book[1] + "》"
    : page.id || S.pageStatus || "请从古籍库选择一页";
  $("plainReadingPage").textContent = book ? "第 " + book[2] + " 页" : "";
  $("plainReadingPage").hidden = !book;
  $("plainReadingVersion").textContent = "校勘后正文 v" + version;
  $("plainReadingVersion").hidden = version <= 1;
  $("plainReadingLines").scrollTop = 0;
  setReadingSelection([]);
  loadReadingLayouts();
}

function readingSegment() {
  return reading.layouts.find(item => item.line_ids[0] === reading.layoutStart);
}

function renderReadingVersions() {
  $("readingSourceMode").querySelectorAll("[data-reading-mode]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.readingMode === reading.mode));
  });
  const segment = $("readingSegment");
  $("readingSegmentControl").hidden = reading.mode !== "layout" || reading.layouts.length < 2;
  segment.innerHTML = reading.layouts.map((item, index) =>
    '<option value="' + index + '">' + esc(formatLayoutRefs(item.line_ids)) + ' · ' +
    esc(item.sentences[0]?.text.slice(0, 20) || "") + '</option>').join("");
  segment.selectedIndex = reading.layouts.indexOf(readingSegment());
  $("readingSelectHint").textContent = reading.mode === "layout"
    ? "点一句即可选中，点另一句可选中两句之间的内容。点行号查看原图。"
    : "点一行即可选中，点另一行可选中两行之间的原文。点行号查看原图。";
  $("btnReadingReload").hidden = !reading.reload || reading.sourceConflict;
  $("btnReadingReload").disabled = reading.reloading;
  const status = $("readingLayoutNote");
  status.hidden = !reading.layoutNote;
  status.textContent = reading.layoutNote;
  status.dataset.error = String(reading.layoutError);
}

function applyReadingLayouts(data, preferredStart = "", sentenceIndex = null) {
  const previous = readingSegment();
  reading.layouts = data.segments;
  const next = reading.layouts.find(item => item.line_ids[0] === (preferredStart || reading.layoutStart))
    || reading.layouts[0];
  reading.layoutStart = next?.line_ids[0] || "";
  const stale = data.stale.some(item => !reading.layouts.some(active => sameLayoutSpan(active.line_ids, item.line_ids)));
  reading.layoutNote = stale ? "部分旧版断句待复核，可在断句工作台查看。"
    : reading.layouts.length ? "" : "本页还没有断句版。可选一页已断句古籍，或先整理本页。";
  reading.layoutError = false;
  reading.reload = false;
  const previousMode = reading.mode;
  if (!next) reading.mode = "ocr";
  else if (preferredStart || (reading.preferLayout && !reading.indices.length)) reading.mode = "layout";
  if (preferredStart && next) {
    if (sentenceIndex !== null && next.sentences[sentenceIndex]) {
      reading.anchor = sentenceIndex;
      setReadingSelection([sentenceIndex]);
      $("plainReadingLines").querySelector(".selected")?.scrollIntoView({ block: "nearest" });
    } else {
      reading.anchor = 0;
      const all = next.sentences.reduce((size, sentence) => size + Array.from(sentence.text).length, 0);
      const limit = next.sentences.length <= MAX_READING_ROWS && all <= MAX_READING_CHARS ? next.sentences.length : 1;
      setReadingSelection(Array.from({ length: limit }, (_, index) => index));
    }
  } else if (previousMode !== reading.mode || (reading.mode === "layout" &&
      (previous?.line_ids[0] !== next?.line_ids[0] || previous?.revision !== next?.revision))) {
    reading.anchor = -1;
    setReadingSelection([]);
  } else {
    renderReadingVersions();
  }
}

async function loadReadingLayouts() {
  const page = reading.page;
  if (!page.id) return;
  const ticket = ++reading.layoutTicket;
  try {
    const data = await api(layoutPath(page.id));
    if (ticket !== reading.layoutTicket) return;
    if (data.content_version !== layoutVersion(page)) {
      throw Object.assign(new Error("原文版本已更新，请刷新后继续。"), { status: 409 });
    }
    applyReadingLayouts(data);
  } catch (error) {
    if (ticket !== reading.layoutTicket) return;
    reading.layoutNote = error.message;
    reading.layoutError = true;
    reading.reload = true;
    if (error.status === 409) {
      reading.sourceConflict = true;
      reading.mode = "ocr";
      reading.layouts = [];
      reading.layoutStart = "";
      reading.anchor = -1;
      setReadingSelection([]);
    } else {
      renderReadingVersions();
    }
  }
}

async function reloadReadingSource() {
  const page = reading.page;
  if (!page.id || reading.reloading) return;

  reading.reloading = true;
  reading.error = "";
  const selection = S.selection;
  renderReadingVersions();
  renderReadingResult();
  try {
    await readPage(page.id, { fresh: true });
    if (selection !== S.selection || S.view !== "reading") return;
    if (await selectPage(page.id) && S.view === "reading") {
      toast("原文已重新载入，请重新选段。");
    }
  } catch (error) {
    if (reading.page !== page) return;
    const message = "重新载入失败：" + error.message;
    if (reading.sourceConflict) {
      reading.error = message;
    } else {
      reading.layoutNote = message;
      reading.layoutError = true;
    }
  } finally {
    if (reading.page === page) {
      reading.reloading = false;
      renderReadingVersions();
      renderReadingResult();
    }
  }
}

function showSavedReadingLayout(data, firstLine, sentenceIndex = null) {
  reading.sourceConflict = false;
  ++reading.layoutTicket;
  reading.preferLayout = true;
  applyReadingLayouts(data, firstLine, sentenceIndex);
}

function readingRows() {
  if (reading.mode === "ocr") return reading.page.blocks;
  return (readingSegment()?.sentences || []).map((row, index) =>
    ({ ...row, line_id: String(index + 1), sourceLineIds: row.line_ids }));
}

function readingSelection() {
  const rows = readingRows();
  return reading.indices.map(index => rows[index]);
}

function readingSelectedSourceIds() {
  return [...new Set(readingSelection().flatMap(line => line.sourceLineIds || [line.line_id]))];
}

function readingSelectionError(lines) {
  if (lines.length > MAX_READING_ROWS ||
      lines.reduce((length, line) => length + Array.from(line.text).length, 0) > MAX_READING_CHARS) {
    return "每次最多译读 " + MAX_READING_ROWS + " " + (reading.mode === "layout" ? "句" : "行") +
      "、" + MAX_READING_CHARS + " 字，请缩短选段。";
  }
  if (reading.indices.some((index, offset) => offset && index !== reading.indices[offset - 1] + 1)) {
    return reading.mode === "layout" ? "请选择连续的句子。" : "请选择连续的原文行。";
  }
  return "";
}

function nextReadingPassage() {
  const segment = readingSegment();
  const pageRows = reading.page.blocks;
  let rows = readingRows();
  let layoutStart = reading.layoutStart;
  let start = reading.indices.at(-1) + 1;
  if (reading.mode === "layout" && start === rows.length) {
    const last = pageRows.findIndex(line => line.line_id === segment.line_ids.at(-1));
    const nextId = pageRows[last + 1]?.line_id;
    const next = last >= 0 && reading.layouts.find(item => item.line_ids[0] === nextId);
    if (next) {
      rows = next.sentences;
      layoutStart = nextId;
      start = 0;
    }
  }
  while (start < rows.length && !rows[start].text.trim()) start++;
  const indices = [];
  let length = 0;
  for (let index = start; index < rows.length && indices.length < MAX_READING_ROWS; index++) {
    length += Array.from(rows[index].text).length;
    if (length > MAX_READING_CHARS) break;
    indices.push(index);
  }
  let end = "";
  if (!indices.length) {
    const atPageEnd = reading.mode === "ocr" || segment.line_ids.at(-1) === pageRows.at(-1)?.line_id;
    end = start < rows.length ? "下一" + (reading.mode === "layout" ? "句" : "行") + "超过单次翻译字数上限"
      : atPageEnd ? "已读到本页末尾" : "已读到本断句选段末尾";
  }
  return { indices, layoutStart, end };
}

function renderReadingWarnings(result) {
  const lines = result?.lines || [];
  const reviewed = lines.filter(line => line.low_confidence || line.pending);
  $("plainReadingWarning").hidden = !reviewed.length;
  const types = [reviewed.some(line => line.low_confidence) && "低置信",
    reviewed.some(line => line.pending) && "待核"].filter(Boolean);
  $("plainReviewTitle").textContent = reviewed.length ? "本段含" + types.join("或") + "原文" : "";
  const refs = new Set(reviewed.flatMap(line => line.review_line_ids || line.source_line_ids || [line.line_id]));
  $("plainReviewRefs").innerHTML = [...refs].filter(Boolean).map(ref =>
    '<button type="button" class="btn xs" data-review-ref="' + esc(ref) +
    '" aria-label="核对原图 ' + esc(ref) + '">' + esc(ref) + '</button>').join("");
  $("plainReadingIncomplete").hidden = !result?.incomplete;
}

function renderReadingLines() {
  const list = $("plainReadingLines");
  const scroll = list.scrollTop;
  const selected = new Map(reading.indices.map((row, index) => [row, index]));
  const reviews = new Map((reading.result?.lines || []).map(line => [line.line_id, line]));
  list.innerHTML = readingRows().map((line, index) => {
    const ref = formatLayoutRefs(line.sourceLineIds || [line.line_id]);
    const review = reviews.get(line.line_id);
    const note = [review?.pending && "待核", review?.low_confidence && "低置信"].filter(Boolean).join(" · ");
    return '<div class="plain-source-row' + (selected.has(index) ? ' selected' : '') +
      (line.new_paragraph ? ' paragraph-start' : '') + '">' +
      '<button type="button" class="plain-line-ref" data-reading-ref="' + index +
      '" title="在扫描图中查看 ' + esc(ref) + '" aria-label="在扫描图中查看 ' +
      esc(ref) + '">' + esc(ref) + '</button>' +
      '<button type="button" class="plain-source-text" data-reading-index="' + index +
      '" aria-pressed="' + selected.has(index) + '">' +
      pinyinMarkup(line.text || "（空白）", plainReadingAid.tones(selected.get(index))) +
      (note ? '<span class="plain-source-note">' + esc(note) + '</span>' : '') + '</button></div>';
  }).join("") || '<p class="plain-empty">当前页暂无可译读的原文。</p>';
  list.scrollTop = scroll;
}

function renderReadingStatus(lines, invalid) {
  let title, message;
  const problem = reading.error || invalid;
  const translating = Boolean(reading.request);
  if (reading.reloading) {
    title = "正在重新载入原文";
    message = "请稍候，载入后可重新选段。";
  } else if (reading.sourceConflict) {
    title = "原文或断句版本已更新";
    message = reading.error || "请重新载入原文，再选择要翻译的选段。";
  } else if (translating) {
    title = "正在翻译";
    message = "本机模型正在处理所选原文。";
  } else if (problem) {
    title = reading.error ? "暂未生成译文" : "请调整选段";
    message = problem;
  } else if (!reading.result) {
    title = lines.length ? "选段已就绪" : "等待选段";
    message = lines.length ? "点击「翻译」查看白话译文。" : "请在左侧选择要翻译的原文。";
  }
  const status = $("plainReadingStatus");
  status.hidden = !title;
  status.toggleAttribute("data-translating", translating);
  $("plainReadingProgress").hidden = !translating;
  $("plainReadingStatusTitle").textContent = title || "";
  $("plainReadingStatusText").textContent = message || "";
}

function renderReadingResult() {
  const lines = readingSelection();
  const result = reading.result;
  $("btnClearReadingSelection").hidden = !lines.length;
  const layout = reading.mode === "layout";
  const selectionLabel = formatLayoutRefs(readingSelectedSourceIds());
  $("plainSelectionCount").textContent = lines.length
    ? "已选 " + lines.length + (layout ? " 句 · " : " 行 · ") + selectionLabel : "未选原文";
  const invalid = readingSelectionError(lines);
  $("btnTranslatePassage").disabled = Boolean(reading.request || invalid) ||
    reading.sourceConflict || reading.reloading || !lines.some(line => line.text.trim());
  $("btnTranslatePassage").textContent = reading.request ? "正在翻译…" : result ? "重新翻译" : "翻译";
  const recovery = $("btnRetryPlainReading");
  recovery.hidden = reading.reloading || !(reading.error || reading.sourceConflict);
  recovery.textContent = reading.sourceConflict ? "重新载入原文" : "重试";
  recovery.classList.toggle("primary", reading.sourceConflict);
  renderReadingStatus(lines, invalid);
  const hasTranslation = Boolean(result?.translation);
  $("btnReadingCopy").hidden = $("btnReadingCollect").hidden = $("plainReadingOutput").hidden = !hasTranslation;
  $("btnViewPlainTranslation").hidden = !hasTranslation;
  const next = hasTranslation && !reading.reloading ? nextReadingPassage() : null;
  $("btnReadingNext").hidden = !next?.indices.length;
  $("plainReadingEnd").hidden = !next?.end;
  $("plainReadingEnd").textContent = next?.end || "";
  $("plainTranslation").textContent = result?.translation || "";
  $("plainTranslationSource").textContent = (layout ? "译自断句版 " : "译自原文 ") + selectionLabel;
  $("plainPunctuationLabel").textContent = layout ? "查看选用的断句" : "查看 AI 断句";
  $("plainPunctuation").hidden = !result?.punctuated;
  $("plainPunctuatedText").textContent = result?.punctuated || "";
  $("plainGlossary").hidden = !result?.glossary.length;
  $("plainGlossaryList").innerHTML = (result?.glossary || []).map(entry =>
    "<dt>" + esc(entry.term) + "</dt><dd>" + esc(entry.meaning) + "</dd>").join("");
  renderReadingWarnings(result);
  if (result) $("plainReadingDisclaimer").textContent = result.disclaimer;
}

function setReadingSelection(indices) {
  reading.indices = indices;
  plainReadingAid.update(readingSelection().map(line => line.text));
  reading.request = null;
  reading.result = null;
  reading.error = "";
  $("plainPunctuation").open = false;
  $("plainGlossary").open = false;
  $("plainResultBody").scrollTop = 0;
  renderReadingVersions();
  renderReadingLines();
  renderReadingResult();
}

async function translateReadingSelection() {
  if ($("btnTranslatePassage").disabled) return;
  const page = reading.page;
  const segment = readingSegment();
  const request = { content_version: layoutVersion(page), ...(reading.mode === "layout"
    ? { layout_start: segment.line_ids[0], layout_revision: segment.revision, sentence_indices: reading.indices }
    : { line_ids: readingSelection().map(line => line.line_id) }) };
  reading.request = request;
  reading.result = null;
  reading.error = "";
  renderReadingLines();
  renderReadingResult();
  try {
    const result = await post("/api/pages/" + encodeURIComponent(page.id) + "/plain-reading", request);
    if (reading.request !== request) return;
    reading.result = result;
  } catch (error) {
    if (reading.request !== request) return;
    if (error.status === 409) {
      reading.sourceConflict = true;
      renderReadingVersions();
    } else {
      reading.error = error.message;
    }
  } finally {
    if (reading.request === request) {
      reading.request = null;
      renderReadingLines();
      renderReadingResult();
    }
  }
}

$("btnPlainReading").onclick = () => {
  const selected = new Set(S.selectedLines);
  switchView("reading");
  $("plainReadingTitle").focus();
  if (!selected.size) return;
  reading.preferLayout = false;
  reading.mode = "ocr";
  const indices = reading.page.blocks.flatMap((line, index) => selected.has(line.line_id) ? [index] : []);
  reading.anchor = indices[0] ?? -1;
  setReadingSelection(indices);
  $("plainReadingLines").querySelector(".selected")?.scrollIntoView({ block: "nearest" });
  translateReadingSelection();
};

$("btnClearReadingSelection").onclick = () => {
  const anchor = reading.anchor;
  reading.anchor = -1;
  setReadingSelection([]);
  $("plainReadingLines").querySelector('[data-reading-index="' + anchor + '"]')?.focus();
};

$("btnReadingCollect").onclick = () => {
  const { page, result } = reading;
  if (!result?.translation || !page) return;
  const refs = [...new Set(result.lines.flatMap(line => line.source_line_ids || [line.line_id]).filter(Boolean))];
  openExcerptCapture({ kind: "translation", page: page.id, refs, lines: refs, label: excerptPageLabel(page.id),
    text: result.lines.map(line => line.text).join("\n"), translation: result.translation, sourceVersion: result.content_version });
};
$("btnReadingCopy").onclick = async () => {
  const translation = reading.result?.translation;
  if (!translation) return;
  try {
    await navigator.clipboard.writeText(translation);
    toast("已复制译文");
  } catch {
    toast("无法访问剪贴板，请选中译文后手动复制。");
  }
};
$("plainReviewRefs").onclick = event => {
  const link = event.target.closest("[data-review-ref]");
  if (link) jumpToReadingSource([link.dataset.reviewRef]);
};
$("btnViewPlainTranslation").onclick = () => {
  const title = $("plainTranslationTitle");
  title.focus({ preventScroll: true });
  title.closest(".plain-panel-head").scrollIntoView({ block: "start" });
};
$("btnReadingNext").onclick = () => {
  if (!reading.result?.translation || reading.reloading) return;
  const next = nextReadingPassage();
  if (!next.indices.length) return;
  reading.layoutStart = next.layoutStart;
  reading.anchor = next.indices[0];
  setReadingSelection(next.indices);
  $("plainReadingLines").querySelector(".selected")?.scrollIntoView({ block: "nearest" });
  $("btnTranslatePassage").focus({ preventScroll: true });
};
$("btnTranslatePassage").onclick = translateReadingSelection;
$("btnRetryPlainReading").onclick = () =>
  reading.sourceConflict ? reloadReadingSource() : translateReadingSelection();
$("btnReadingBack").onclick = () => switchView("recognize");
$("btnReadingLibrary").onclick = openLayoutLibrary;
$("btnReadingReload").onclick = reloadReadingSource;
async function chooseSavedReadingPage(pageId) {
  $("layoutPagePicker").close();
  const ticket = ++reading.pageChoice;
  const selection = S.selection;
  const isCurrent = () => ticket === reading.pageChoice && S.view === "reading";
  reading.layoutError = false;
  reading.layoutNote = "正在载入断句版…";
  renderReadingVersions();
  try {
    const [page, data] = await Promise.all([readPage(pageId, { fresh: true }), api(layoutPath(pageId))]);
    if (!isCurrent() || selection !== S.selection) return;
    if (!data.whole_page || data.content_version !== layoutVersion(page)) {
      throw new Error("这页的断句版需要重新核对，请选择其他古籍页。");
    }
    if (S.bookId !== (page.book_id || "")) {
      if (!(await switchBook(page.book_id || "", { selectFirst: false }))) return;
    }
    if (!isCurrent() || selection !== S.selection || !(await selectPage(page.id))) return;
    if (!isCurrent() || reading.page.id !== page.id) return;
    showSavedReadingLayout(data, data.segments[0].line_ids[0]);
  } catch (error) {
    if (!isCurrent()) return;
    reading.layoutNote = error.message;
    reading.layoutError = true;
    renderReadingVersions();
  }
}

function openSavedReadingPages() {
  openLayoutPagePicker(chooseSavedReadingPage, { completed: true });
}

$("btnReadingSavedPages").onclick = openSavedReadingPages;
$("readingSourceMode").onclick = event => {
  const button = event.target.closest("[data-reading-mode]");
  if (!button) return;
  const mode = button.dataset.readingMode;
  if (mode === "layout" && !reading.layouts.length) {
    openSavedReadingPages();
    return;
  }
  reading.preferLayout = mode === "layout";
  if (mode === reading.mode) return;
  reading.mode = mode;
  reading.anchor = -1;
  setReadingSelection([]);
};
$("readingSegment").onchange = event => {
  reading.layoutStart = reading.layouts[Number(event.target.value)].line_ids[0];
  reading.anchor = -1;
  setReadingSelection([]);
};

$("plainReadingLines").onclick = event => {
  const ref = event.target.closest("[data-reading-ref]");
  if (ref) {
    const line = readingRows()[Number(ref.dataset.readingRef)];
    jumpToReadingSource(line.sourceLineIds || [line.line_id]);
    return;
  }
  const button = event.target.closest("[data-reading-index]");
  if (!button) return;
  const index = Number(button.dataset.readingIndex);
  reading.preferLayout = reading.mode === "layout";
  if (reading.anchor >= 0) {
    const start = Math.min(reading.anchor, index);
    const end = Math.max(reading.anchor, index);
    setReadingSelection(Array.from({ length: end - start + 1 }, (_, offset) => start + offset));
  } else {
    reading.anchor = index;
    setReadingSelection([index]);
  }
  $("plainReadingLines").querySelector('[data-reading-index="' + index + '"]')?.focus({ preventScroll: true });
};
