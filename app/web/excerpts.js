"use strict";

const excerptStorageKey = "tcm.workbench.excerpts.v1";
let excerptTopicId = new URLSearchParams(location.search).get("topic");
let excerptCaptureSource;
let excerptEditAction;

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
  const params = new URLSearchParams({ page: item.page });
  excerptRefs(item).forEach(ref => params.append("excerpt", ref));
  return "/?" + params;
}

function excerptPageLabel(id) {
  const bookPage = /^(.*)__p(\d+)$/u.exec(id);
  return bookPage ? "《" + bookPage[1] + "》p" + bookPage[2] : id;
}

function openExcerptCapture(source) {
  excerptCaptureSource = source;
  try {
    const topics = readExcerptTopics();
    const select = $("excerptDestination");
    select.replaceChildren(...topics.map(t => new Option(t.name, t.id)), new Option("＋ 新建专题", ""));
    select.value = topics.find(t => t.id === excerptTopicId)?.id ?? topics[0]?.id ?? "";
    $("excerptCaptureSource").textContent = excerptSourceLabel(excerptCaptureSource);
    $("excerptCaptureQuote").textContent = source.text;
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
  openExcerptCapture({
    page: page.id, refs: lines, lines, label: excerptPageLabel(page.id),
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
  openExcerptCapture({ page: pageId, refs, lines: labels, label: excerptPageLabel(pageId), text: source.quote, ...provenance });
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

$("excerptCaptureForm").onsubmit = event => {
  event.preventDefault();
  editExcerpts(topics => {
    const id = $("excerptDestination").value;
    const topic = id ? topics.find(t => t.id === id) : makeExcerptTopic(topics, $("excerptCaptureName").value.trim());
    if (!topic) throw new Error("该专题已删除，请重新打开收藏窗口");
    const source = excerptCaptureSource;
    if (topic.items.some(item => item.page === source.page &&
      (item.text === source.text || item.text.replace(/\s/g, "") === source.text.replace(/\s/g, "")) &&
      (JSON.stringify(excerptRefs(item)) === JSON.stringify(excerptRefs(source)) ||
       (item.line && source.lines?.length === 1 && item.line === source.lines[0])))) {
      throw new Error("这段原文已在该专题中");
    }
    topic.items.push({ ...source, id: crypto.randomUUID(), note: $("excerptCaptureNote").value.trim() });
    return topic.id;
  }, { dialog: "excerptCapture", message: "已加入古籍收藏" });
};

function renderExcerpts() {
  let topics;
  let loadError = false;
  try { topics = readExcerptTopics(); }
  catch { topics = []; loadError = true; }
  const topic = topics.find(t => t.id === excerptTopicId) || topics[0];
  excerptTopicId = topic?.id ?? null;
  const url = new URL(location.href);
  if (topic) url.searchParams.set("topic", topic.id);
  else url.searchParams.delete("topic");
  history.replaceState(null, "", url);
  $("excerptTopicList").innerHTML = topics.map(t => `
    <button type="button" class="excerpt-topic" data-topic="${esc(t.id)}" aria-pressed="${t === topic}">
      <span>${esc(t.name)}</span><span class="excerpt-topic-count">${t.items.length}</span>
    </button>`).join("");
  $("excerptNewTopic").disabled = loadError;
  $("excerptTopicTitle").textContent = topic?.name ?? "我的收藏";
  const items = topic?.items ?? [];
  $("excerptCount").textContent = topic ? items.length + " 段原文" : "";
  $("excerptRenameTopic").disabled = !topic;
  $("excerptDeleteTopic").disabled = !topic;
  $("excerptExport").disabled = !items.length;
  $("excerptBackup").disabled = loadError || !topics.length;
  $("excerptCards").innerHTML = items.map((item, i) => {
    const bookPage = /^(《.+》)\s*(p\d+)$/iu.exec(item.label);
    const lines = excerptSourceLines(item);
    return `
    <article class="excerpt-card" data-item="${esc(item.id)}">
      <div class="excerpt-card-head">
        <div class="excerpt-card-source">
          <h3>${esc(bookPage ? bookPage[1] : item.label)}</h3>
          ${bookPage ? `<span class="excerpt-page">${esc(bookPage[2])}</span>` : ""}
          ${lines ? `<span class="excerpt-source-lines">${esc(lines)}</span>` : ""}
        </div>
        <div class="excerpt-actions">
          <button type="button" class="btn xs excerpt-change" data-action="review" hidden></button>
          <a class="btn xs excerpt-open-source" href="${esc(excerptSourceUrl(item))}">查看原文</a>
        </div>
      </div>
      <blockquote>${esc(item.text)}</blockquote>
      ${item.note ? `<div class="excerpt-note"><b>个人笔记</b><p>${esc(item.note)}</p></div>` : ""}
      <footer class="excerpt-card-actions">
        <div class="excerpt-actions" role="group" aria-label="引文和笔记">
          <button type="button" class="btn xs" data-action="copy">复制引文</button>
          <button type="button" class="btn xs" data-action="image" ${excerptRefs(item).length ? "" : "disabled"}>导出原图局部</button>
          <button type="button" class="btn xs" data-action="note">${item.note ? "编辑笔记" : "添加笔记"}</button>
        </div>
        <div class="excerpt-actions excerpt-order-actions" role="group" aria-label="整理收藏">
          <button type="button" class="btn xs" data-action="up" ${i === 0 ? "disabled" : ""}>上移</button>
          <button type="button" class="btn xs" data-action="down" ${i === items.length - 1 ? "disabled" : ""}>下移</button>
          <button type="button" class="btn xs excerpt-danger" data-action="remove">移出专题</button>
        </div>
      </footer>
    </article>`;
  }).join("") || '<p class="excerpt-empty">' + (
      loadError ? "无法读取当前浏览器的收藏。" :
      topic ? "从「古籍识别」选取文字，或从问答出处加入收藏。" : "新建一个专题，开始整理古籍原文。"
    ) + "</p>";
  refreshExcerptSources(topic);
}

function getExcerptTopic(topics) {
  const topic = topics.find(t => t.id === excerptTopicId);
  if (!topic) throw new Error("该专题已删除");
  return topic;
}

function openExcerptEditor(action, value = "", itemId = "") {
  const note = action === "note";
  excerptEditAction = { action, itemId };
  $("excerptEditTitle").textContent = note ? "编辑个人笔记" : action === "new" ? "新建专题" : "重命名专题";
  $("excerptNameField").hidden = note;
  $("excerptName").required = !note;
  $("excerptNoteField").hidden = !note;
  const field = $(note ? "excerptNote" : "excerptName");
  field.value = value;
  openExcerptDialog("excerptEdit");
  field.focus();
}

$("excerptEditForm").onsubmit = event => {
  event.preventDefault();
  editExcerpts(topics => {
    const { action, itemId } = excerptEditAction;
    const name = $("excerptName").value.trim();
    if (action === "new") return makeExcerptTopic(topics, name).id;
    const topic = getExcerptTopic(topics);
    if (action === "rename") {
      if (!name) throw new Error("请输入专题名称");
      if (topics.some(t => t.id !== topic.id && t.name === name)) throw new Error("已有同名专题");
      topic.name = name;
    } else {
      const item = topic.items.find(i => i.id === itemId);
      if (!item) throw new Error("这条收藏已移出专题");
      item.note = $("excerptNote").value.trim();
    }
  }, { dialog: "excerptEdit", message: "已保存" });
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
$("excerptCards").onclick = event => {
  const button = event.target.closest("[data-action]");
  if (!button) return;
  const action = button.dataset.action;
  const card = button.closest("[data-item]");
  const id = card.dataset.item;
  if (["copy", "image", "review"].includes(action)) {
    handleExcerptSourceAction(action, button, id);
    return;
  }
  if (action === "note") {
    openExcerptEditor("note", card.querySelector(".excerpt-note p")?.textContent || "", id);
    return;
  }
  if (action === "remove" && !confirm("将这条收藏移出当前专题？")) return;
  editExcerpts(topics => {
    const items = getExcerptTopic(topics).items;
    const index = items.findIndex(item => item.id === id);
    if (index < 0) throw new Error("这条收藏已移出专题");
    const target = index + (action === "up" ? -1 : 1);
    if (action === "remove") items.splice(index, 1);
    else if (items[target]) [items[target], items[index]] = [items[index], items[target]];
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
    const quote = item.text.split(/\r?\n/).map(line => "> " + literal(line)).join("\n");
    parts.push("## " + (i + 1) + ". " + literal(source) + "\n\n" + quote + "\n\n[查看原文](<" + link + ">)");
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
    const data = { format: excerptBackupFormat, version: 1, topics: readExcerptTopics() };
    downloadFile("古籍收藏备份.json", JSON.stringify(data, null, 2), "application/json;charset=utf-8");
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
  const itemValid = item => item && string(item.id, 1, 100) && string(item.page, 1, 500) &&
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
  if (data?.format !== excerptBackupFormat || data.version !== 1 ||
      !Array.isArray(data.topics) || !data.topics.every(topicValid)) {
    throw new Error("请选择本系统导出的有效收藏备份");
  }
  return normalizeDefaultCollectionName(data.topics);
}

window.addEventListener("pageshow", event => {
  if (event.persisted && S.view === "excerpts") renderExcerpts();
});
window.addEventListener("storage", event => {
  if ((event.key === excerptStorageKey || event.key === null) && S.view === "excerpts") renderExcerpts();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && S.view === "excerpts") refreshExcerptSources(readExcerptTopics().find(t => t.id === excerptTopicId));
});
