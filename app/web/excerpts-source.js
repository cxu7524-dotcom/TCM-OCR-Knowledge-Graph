"use strict";

const excerptSourceReviews = new Map();
let excerptSourceCheck = 0;
let openExcerptReview;

const excerptPageVersion = page => Number(page.result.content_version) || 1;
const compactExcerpt = text => text.replace(/\s/gu, "");

function excerptPageBlocks(page, refs) {
  const byRef = new Map();
  for (const block of page.blocks) {
    if (block.block_ref) byRef.set(block.block_ref, block);
    if (block.line_id) byRef.set(block.line_id, block);
  }
  const matches = new Set(refs.map(ref => byRef.get(ref)));
  return matches.has(undefined) ? [] : page.blocks.filter(block => matches.has(block));
}

function quoteExcerptProvenance(page, lines, quote) {
  const sourceText = excerptPageBlocks(page, lines).map(block => block.text).join("\n");
  const text = compactExcerpt(sourceText);
  const target = compactExcerpt(quote);
  if (target && text === target) return { captureMode: "lines", sourceVersion: excerptPageVersion(page) };
  if (target && text.includes(target) && text.indexOf(target) === text.lastIndexOf(target)) {
    return { captureMode: "quote", sourceText, sourceVersion: excerptPageVersion(page) };
  }
  return { captureMode: "quote" };
}

function excerptQuoteBounds(text, quote) {
  const target = compactExcerpt(quote);
  if (!target) return null;
  const start = text.indexOf(target);
  return start >= 0 && start === text.lastIndexOf(target) ? [start, start + target.length] : null;
}

function excerptQuoteAtOffsets(text, start, end) {
  if (end <= start) return "";
  const offsets = [...text.matchAll(/\S/g)].map(match => match.index);
  return text.slice(offsets[start], offsets[end - 1] + 1);
}

async function compareExcerptSource(item, page, blocks, getHistory) {
  if (!blocks.length) return null;
  const text = blocks.map(block => block.text).join("\n");
  const latest = compactExcerpt(text);
  const saved = compactExcerpt(item.text);
  const version = excerptPageVersion(page);
  if (latest === saved) return null;
  if (item.captureMode !== "lines" && latest.includes(saved)) return null;
  const review = { text, sourceVersion: version, captureMode: "lines" };
  if (item.captureMode === "lines") return review;

  // Older backups did not record whether the saved quote covered whole lines.
  let baseline = item.sourceText || blocks.map(block => block.text_original || block.text).join("\n");
  if (!excerptQuoteBounds(compactExcerpt(baseline), item.text) && version > 1) {
    const versions = await getHistory();
    const prior = blocks.map(block => block.text);
    for (const revision of versions) {
      if (revision.kind !== "confirm") continue;
      for (const change of revision.changes || []) {
        const index = blocks.findIndex(block =>
          (change.block_ref && block.block_ref === change.block_ref) || block.line_id === change.line_id);
        if (index >= 0 && prior[index] === change.after) prior[index] = change.before;
      }
      const candidate = prior.join("\n");
      if (excerptQuoteBounds(compactExcerpt(candidate), item.text)) {
        baseline = candidate;
        break;
      }
    }
  }
  const previous = compactExcerpt(baseline);
  if (previous === saved) return review;
  const bounds = excerptQuoteBounds(previous, item.text);
  if (bounds) {
    const [start, end] = bounds;
    const prefix = previous.slice(0, start);
    const suffix = previous.slice(end);
    // A partial quote can be updated only if its surrounding text still fixes both boundaries.
    const endOffset = latest.length - suffix.length;
    if (latest.startsWith(prefix) && latest.endsWith(suffix) && endOffset >= start) {
      const quote = excerptQuoteAtOffsets(text, start, endOffset);
      if (quote.trim()) return { ...review, text: quote, captureMode: "quote", sourceText: text };
    }
    return { ...review, uncertain: true };
  }
  if (version > 1 && blocks.some(block => block.text_original && block.text_original !== block.text)) {
    return { ...review, uncertain: true };
  }
  return null;
}

async function refreshExcerptSources(topic, manual = false) {
  const check = ++excerptSourceCheck;
  excerptSourceReviews.clear();
  const checkButton = $("excerptCheckSources");
  const cards = new Map([...$("excerptCards").querySelectorAll("[data-item]")].map(card => [card.dataset.item, card]));
  const byPage = new Map();
  for (const item of topic?.items || []) {
    if (!cards.has(item.id) || !isOriginalExcerpt(item) || !excerptRefs(item).length) continue;
    if (!byPage.has(item.page)) byPage.set(item.page, []);
    byPage.get(item.page).push(item);
  }
  const groups = [...byPage];
  for (const card of cards.values()) card.querySelector('[data-action="review"]').hidden = true;
  checkButton.disabled = true;
  checkButton.textContent = groups.length ? "正在检查校改…" : "检查校改";
  let failed = 0;
  let offset = 0;
  const stillCurrent = () => S.view === "excerpts" && check === excerptSourceCheck;
  async function checkPages() {
    while (offset < groups.length && stillCurrent()) {
      const [id, items] = groups[offset++];
      try {
        const page = await readPage(id, { fresh: true });
        if (!stillCurrent()) return;
        let history;
        const getHistory = () => history ??= api("/api/pages/" + encodeURIComponent(id) + "/collation")
          .then(data => data.revisions || []).catch(() => []);
        for (const item of items) {
          const blocks = excerptPageBlocks(page, excerptRefs(item));
          const card = cards.get(item.id);
          if (!card) continue;
          const image = card.querySelector('[data-action="image"]');
          const available = page.imageUrl && blocks.length && blocks.every(block => validBox(block.bbox));
          image.disabled = !available;
          image.textContent = available ? "导出原图局部" : !page.imageUrl ? "无扫描原图" : "原图位置不可用";
          const review = await compareExcerptSource(item, page, blocks, getHistory);
          if (!stillCurrent()) return;
          if (!review) continue;
          excerptSourceReviews.set(item.id, review);
          const button = card.querySelector('[data-action="review"]');
          button.hidden = false;
          button.textContent = review.uncertain ? "请核对出处" :
            item.keptSourceText === review.text ? "已保留收藏版" : "原文已校改";
        }
      } catch {
        failed++;
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, groups.length) }, checkPages));
  if (check !== excerptSourceCheck) return;
  checkButton.textContent = "检查校改";
  checkButton.disabled = !groups.length;
  if (manual && stillCurrent()) {
    toast(failed ? "有 " + failed + " 页原文暂时无法检查" :
      excerptSourceReviews.size ? "已检查，请查看收藏卡片上的提示" : "已检查，收藏的原文没有变化");
  }
}

function excerptTextChanges(before, after) {
  const oldChars = Array.from(before);
  const newChars = Array.from(after);
  let start = 0;
  while (start < oldChars.length && start < newChars.length && oldChars[start] === newChars[start]) start++;
  let oldEnd = oldChars.length, newEnd = newChars.length;
  while (oldEnd > start && newEnd > start && oldChars[oldEnd - 1] === newChars[newEnd - 1]) {
    oldEnd--;
    newEnd--;
  }
  const left = esc(oldChars.slice(0, start).join(""));
  const right = esc(oldChars.slice(oldEnd).join(""));
  const middle = excerptDiffMiddle(oldChars.slice(start, oldEnd), newChars.slice(start, newEnd));
  return middle.map(part => left + part + right);
}

function excerptDiffMiddle(before, after) {
  const marked = (chars, tag) => chars.length ? "<" + tag + ">" + esc(chars.join("")) + "</" + tag + ">" : "";
  if (!before.length || !after.length || before.length * after.length > 200000) {
    return [marked(before, "del"), marked(after, "mark")];
  }
  const stride = after.length + 1;
  const common = new Uint32Array((before.length + 1) * stride);
  for (let i = before.length - 1; i >= 0; i--) {
    for (let j = after.length - 1; j >= 0; j--) {
      const at = i * stride + j;
      common[at] = before[i] === after[j] ? 1 + common[at + stride + 1] :
        Math.max(common[at + stride], common[at + 1]);
    }
  }
  const oldParts = [], newParts = [];
  let removed = [], added = [];
  function flush() {
    oldParts.push(marked(removed, "del"));
    newParts.push(marked(added, "mark"));
    removed = [];
    added = [];
  }
  let row = 0, col = 0;
  while (row < before.length && col < after.length) {
    if (before[row] === after[col]) {
      flush();
      const char = esc(before[row]);
      oldParts.push(char);
      newParts.push(char);
      row++;
      col++;
    } else if (common[(row + 1) * stride + col] >= common[row * stride + col + 1]) {
      removed.push(before[row++]);
    } else {
      added.push(after[col++]);
    }
  }
  removed = removed.concat(before.slice(row));
  added = added.concat(after.slice(col));
  flush();
  return [oldParts.join(""), newParts.join("")];
}

function showExcerptReview(item, review) {
  openExcerptReview = { topicId: excerptTopicId, item, review };
  $("excerptReviewSource").textContent = excerptSourceLabel(item);
  $("excerptReviewLink").href = excerptSourceUrl(item);
  $("excerptReviewNote").textContent = review.uncertain
    ? "当前行的文字已有变化，请打开出处核对引文范围。"
    : [item.sourceVersion ? "收藏时 v" + item.sourceVersion : "", "当前原文 v" + review.sourceVersion].filter(Boolean).join(" · ");
  const [before, after] = excerptTextChanges(item.text, review.text);
  $("excerptReviewBefore").innerHTML = before;
  $("excerptReviewAfter").innerHTML = after;
  $("excerptUpdateVersion").hidden = review.uncertain;
  $("excerptKeepVersion").hidden = review.uncertain || item.keptSourceText === review.text;
  openExcerptDialog("excerptReview");
}

async function saveExcerptReview(update) {
  const { topicId, item, review } = openExcerptReview;
  const error = $("excerptReview").querySelector(".excerpt-error");
  const buttons = [$("excerptKeepVersion"), $("excerptUpdateVersion")];
  buttons.forEach(button => button.disabled = true);
  try {
    const page = await readPage(item.page, { fresh: true });
    const confirmed = await compareExcerptSource(item, page, excerptPageBlocks(page, excerptRefs(item)),
      () => api("/api/pages/" + encodeURIComponent(item.page) + "/collation").then(data => data.revisions || []));
    if (!confirmed || confirmed.uncertain || confirmed.text !== review.text) {
      throw new Error("原文又有变化，请关闭后重新检查校改。");
    }
    editExcerpts(topics => {
      const saved = topics.find(topic => topic.id === topicId)?.items.find(row => row.id === item.id);
      if (!saved || saved.text !== item.text || saved.keptSourceText !== item.keptSourceText) {
        throw new Error("收藏已有变化，请重新打开对照。");
      }
      if (update) {
        const { text, captureMode, sourceVersion, sourceText } = confirmed;
        Object.assign(saved, { text, captureMode, sourceVersion, sourceText });
        delete saved.keptSourceText;
      } else {
        saved.keptSourceText = confirmed.text;
      }
    }, { dialog: "excerptReview", message: update ? "收藏已更新" : "已保留收藏时的引文" });
  } catch (err) {
    error.textContent = err.message;
  } finally {
    buttons.forEach(button => button.disabled = false);
  }
}

async function handleExcerptSourceAction(action, button, id) {
  button.disabled = true;
  try {
    const item = getExcerptTopic(readExcerptTopics()).items.find(row => row.id === id);
    if (!item) throw new Error("这条收藏已移出专题");
    if (action === "review") {
      const review = excerptSourceReviews.get(id);
      if (review) showExcerptReview(item, review);
    } else if (action === "graph-json") {
      downloadFile("图谱收藏.json", item.graph, "application/json;charset=utf-8");
    } else if (action === "copy") {
      const link = new URL(excerptSourceUrl(item), location.origin).href;
      const citation = [excerptDetails(item), "出处 " + excerptSourceLabel(item), link].join("\n");
      await navigator.clipboard.writeText(citation);
      toast("已复制收藏内容和出处");
    } else {
      const response = await fetch("/api/pages/" + encodeURIComponent(item.page) + "/excerpt-image", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refs: excerptRefs(item) })
      });
      if (!response.ok) {
        const error = await response.json().catch(() => null);
        throw new Error(error?.detail || "原图局部导出失败");
      }
      const filename = excerptSourceLabel(item).replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_").slice(0, 100);
      downloadFile(filename + " 原图局部.png", await response.blob(), "image/png");
      toast("已导出原图局部");
    }
  } catch (error) {
    toast(action === "copy" ? "无法访问剪贴板，请允许当前页面复制内容后重试。" : error.message);
  } finally {
    button.disabled = false;
  }
}

$("excerptCheckSources").onclick = () => refreshExcerptSources(getExcerptTopic(readExcerptTopics()), true);
$("excerptKeepVersion").onclick = () => saveExcerptReview(false);
$("excerptUpdateVersion").onclick = () => saveExcerptReview(true);
