"use strict";

const reading = { page: null, indices: [], anchor: -1, request: null, result: null, error: "" };

function showPlainReading(page) {
  if (reading.page === page) return;
  reading.page = page;
  reading.anchor = -1;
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
}

function readingSelection() {
  return reading.indices.map(index => reading.page.blocks[index]);
}

function readingSelectionError(lines) {
  if (lines.length > 8 || lines.reduce((length, line) => length + Array.from(line.text).length, 0) > 400) {
    return "每次最多译读 8 行、400 字，请缩短选段。";
  }
  if (reading.indices.some((index, offset) => offset && index !== reading.indices[offset - 1] + 1)) {
    return "请选择连续的原文行。";
  }
  return "";
}

function renderReadingLines() {
  const list = $("plainReadingLines");
  const scroll = list.scrollTop;
  const selected = new Set(reading.indices);
  const reviews = new Map((reading.result?.lines || []).map(line => [line.line_id, line]));
  list.innerHTML = reading.page.blocks.map((line, index) => {
    const review = reviews.get(line.line_id);
    const note = [review?.pending && "待核", review?.low_confidence && "低置信"].filter(Boolean).join(" · ");
    return '<div class="plain-source-row' + (selected.has(index) ? ' selected' : '') + '">' +
      '<button type="button" class="plain-line-ref" data-reading-ref="' + index +
      '" title="在扫描图中查看 ' + esc(line.line_id) + '" aria-label="在扫描图中查看 ' +
      esc(line.line_id) + '">' + esc(line.line_id) + '</button>' +
      '<button type="button" class="plain-source-text" data-reading-index="' + index +
      '" aria-pressed="' + selected.has(index) + '">' + esc(line.text || "（空白）") +
      (note ? '<span class="plain-source-note">' + esc(note) + '</span>' : '') + '</button></div>';
  }).join("") || '<p class="plain-empty">当前页暂无可译读的原文。</p>';
  list.scrollTop = scroll;
}

function renderReadingStatus(lines, invalid) {
  let title, message;
  const problem = reading.error || invalid;
  if (reading.request) {
    title = "正在翻译";
    message = "本机模型正在处理所选原文。";
  } else if (problem) {
    title = reading.error ? "暂未生成译文" : "请调整选段";
    message = problem;
  } else if (reading.result && !reading.result.translation) {
    title = "请先核对原图";
    message = "点击左侧行号，核对这段原文。";
  } else if (!reading.result) {
    title = lines.length ? "选段已就绪" : "等待选段";
    message = lines.length ? "点击「翻译」查看白话译文。" : "请在左侧选择要翻译的原文。";
  }
  $("plainReadingStatus").hidden = !title;
  $("plainReadingStatusTitle").textContent = title || "";
  $("plainReadingStatusText").textContent = message || "";
}

function renderReadingResult() {
  const lines = readingSelection();
  const result = reading.result;
  $("btnClearReadingSelection").hidden = !lines.length;
  const selectionLabel = lines.length > 1 ? lines[0].line_id + " 至 " + lines.at(-1).line_id
    : lines[0]?.line_id || "";
  $("plainSelectionCount").textContent = lines.length
    ? "已选 " + lines.length + " 行 · " + selectionLabel : "未选原文";
  const invalid = readingSelectionError(lines);
  $("btnTranslatePassage").disabled = Boolean(reading.request || invalid) ||
    !lines.some(line => line.text.trim());
  $("btnTranslatePassage").textContent = reading.request ? "正在翻译…" : result ? "重新翻译" : "翻译";
  $("btnRetryPlainReading").hidden = !reading.error;
  renderReadingStatus(lines, invalid);
  $("plainReadingOutput").hidden = !result?.translation;
  $("plainTranslation").textContent = result?.translation || "";
  $("plainTranslationSource").textContent = "译自原文 " + selectionLabel;
  $("plainPunctuation").hidden = !result?.punctuated;
  $("plainPunctuatedText").textContent = result?.punctuated || "";
  $("plainGlossary").hidden = !result?.glossary.length;
  $("plainGlossaryList").innerHTML = (result?.glossary || []).map(entry =>
    "<dt>" + esc(entry.term) + "</dt><dd>" + esc(entry.meaning) + "</dd>").join("");
  const warnings = [];
  if (result?.lines.some(line => line.pending || line.low_confidence)) {
    warnings.push("标记的行可能影响译文，请回原图核对。");
  }
  if (result?.lines.some(line => line.skip_translation)) {
    warnings.push("识别置信度低于 50% 且未经核对的行仅显示原文。");
  }
  if (result?.incomplete) warnings.push("模型提示选段可能含残句，可以补选上下文。");
  $("plainReadingWarning").hidden = !warnings.length;
  $("plainReadingWarning").textContent = warnings.join(" ");
  if (result) $("plainReadingDisclaimer").textContent = result.disclaimer;
}

function setReadingSelection(indices) {
  reading.indices = indices;
  reading.request = null;
  reading.result = null;
  reading.error = "";
  $("plainPunctuation").open = false;
  $("plainGlossary").open = false;
  $("plainResultBody").scrollTop = 0;
  renderReadingLines();
  renderReadingResult();
}

async function translateReadingSelection() {
  if ($("btnTranslatePassage").disabled) return;
  const page = reading.page;
  const request = { line_ids: readingSelection().map(line => line.line_id),
    content_version: page.result.content_version ?? 1 };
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
    reading.error = error.message;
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

$("btnTranslatePassage").onclick = translateReadingSelection;
$("btnRetryPlainReading").onclick = translateReadingSelection;
$("btnReadingBack").onclick = () => switchView("recognize");
$("btnReadingLibrary").onclick = event => {
  event.stopPropagation();
  if ($("btnLib").getAttribute("aria-expanded") !== "true") $("btnLib").click();
};

$("plainReadingLines").onclick = event => {
  const ref = event.target.closest("[data-reading-ref]");
  if (ref) {
    const line = reading.page.blocks[Number(ref.dataset.readingRef)];
    switchView("recognize");
    switchStructTab("text");
    $("lineSearch").value = "";
    renderTextTab();
    if (!S.showBoxes) $("btnToggleBoxes").click();
    highlightLines([line.line_id], { forceScan: true });
    return;
  }
  const button = event.target.closest("[data-reading-index]");
  if (!button) return;
  const index = Number(button.dataset.readingIndex);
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
