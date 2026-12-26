"use strict";

const FB_FEATS = [
  { key: "qa", name: "智能问答", sub: "三档模式 · 语音 · 出处" },
  { key: "upload", name: "上传古籍页", sub: "选图 / 拖拽 / 进度" },
  { key: "ocr", name: "识别与方剂表", sub: "文字框 / 方表 / 待核" },
  { key: "graph", name: "图谱可视化", sub: "节点 / 关系 / 定位" },
  { key: "chat", name: "研习聊天室", sub: "主题房 / @古籍问答助手" },
  { key: "collation", name: "人工校勘", sub: "原图对照 / 文字校勘 / 待核" },
  { key: "layout", name: "断句排版", sub: "自动断句 / 段落 / 导出" },
  { key: "reading", name: "古文今译", sub: "原文版本 / 白话译文 / 原图定位" },
  { key: "other", name: "其他建议", sub: "布局、投影对比度等" }
];
const FB_TAGS = [
  "答案有出处，好核对", "跨页跳转很直观", "古籍排版还原得好", "图谱关系看得懂", "专家自查很有亮点",
  "答案偏长，想再精简", "识别偶有错字或待核", "字号/对比度可再调大", "入口还能更顺手"
];
const FB_STAR_WORD = ["请选择星级", "1 分 · 很差", "2 分 · 一般", "3 分 · 还行", "4 分 · 满意", "5 分 · 很满意"];
const FB_VIEW_FEATS = {
  recognize: "ocr", smartqa: "qa", graph: "graph", chat: "chat",
  layout: "layout", reading: "reading", excerpts: "other"
};
const FB = { feat: "ocr", rating: 0, tags: [], list: [], view: null, hasDraft: false };

const FB_KEY = "tcm.workbench.feedback";

function readFeedbackRecords() {
  const records = JSON.parse(localStorage.getItem(FB_KEY) || "[]");
  if (!Array.isArray(records)) throw new Error("Invalid feedback records");
  return records.filter(record => record && typeof record === "object");
}

function selectFeedbackFeature(feat) {
  FB.feat = feat;
  $("fbFeats").querySelectorAll(".fb-feat").forEach(button => {
    const selected = button.dataset.k === feat;
    button.classList.toggle("sel", selected);
    button.setAttribute("aria-pressed", String(selected));
  });
}

function fbInit() {
  try { FB.list = readFeedbackRecords(); } catch {}

  $("fbFeats").innerHTML = FB_FEATS.map(f => `<button type="button" class="fb-feat ${f.key === FB.feat ? "sel" : ""}" data-k="${f.key}" aria-pressed="${f.key === FB.feat}">${esc(f.name)}<small>${esc(f.sub)}</small></button>`).join("");
  $("fbFeats").querySelectorAll(".fb-feat").forEach(b => {
    b.onclick = () => selectFeedbackFeature(b.dataset.k);
  });

  const paintStars = () => {
    $("fbStars").querySelectorAll(".fb-star").forEach(s => {
      const value = Number(s.dataset.v);
      s.classList.toggle("on", value <= FB.rating);
      s.textContent = value <= FB.rating ? "★" : "☆";
      s.setAttribute("aria-pressed", String(value === FB.rating));
    });
    $("fbStarHint").textContent = FB_STAR_WORD[FB.rating] || "";
  };
  $("fbStars").querySelectorAll(".fb-star").forEach(star => {
    star.onclick = () => {
      FB.rating = Number(star.dataset.v);
      FB.hasDraft = true;
      paintStars();
    };
  });
  paintStars();

  $("fbTags").innerHTML = FB_TAGS.map((t, i) => `<button type="button" class="fb-tag" data-i="${i}" aria-pressed="false">${esc(t)}</button>`).join("");
  $("fbTags").querySelectorAll(".fb-tag").forEach(b => {
    b.onclick = () => {
      const t = FB_TAGS[+b.dataset.i];
      if (FB.tags.includes(t)) FB.tags = FB.tags.filter(x => x !== t);
      else if (FB.tags.length < 4) FB.tags.push(t);
      else { toast("最多选择 4 个快捷标签"); return; }
      FB.hasDraft = true;
      b.classList.toggle("sel", FB.tags.includes(t));
      b.setAttribute("aria-pressed", String(FB.tags.includes(t)));
    };
  });

  $("fbText").oninput = () => {
    FB.hasDraft = true;
    $("fbCharCnt").textContent = $("fbText").value.length;
  };
  const openFb = () => {
    if (!FB.hasDraft || !(FB.rating || FB.tags.length || $("fbText").value.trim())) {
      FB.view = S.view;
      selectFeedbackFeature(FB_VIEW_FEATS[FB.view] || "other");
    }
    $("fbMask").hidden = false;
    fbShowTab("form");
    fbRenderHist();
    $("btnFbTabForm").focus();
  };
  const closeFb = () => {
    $("fbMask").hidden = true;
    $("openTools").focus();
  };
  $("btnFeedback").onclick = openFb;
  $("btnFbClose").onclick = closeFb;
  $("btnFbCancel").onclick = closeFb;
  $("fbMask").onclick = e => { if (e.target === $("fbMask")) closeFb(); };
  document.addEventListener("keydown", e => {
    if ($("fbMask").hidden) return;
    if (e.key === "Escape") {
      e.preventDefault();
      closeFb();
    } else if (e.key === "Tab") {
      const controls = [...$("fbMask").querySelectorAll("button:enabled, textarea:enabled")]
        .filter(element => element.getClientRects().length);
      const edge = e.shiftKey ? controls[0] : controls.at(-1);
      if (document.activeElement === edge) {
        e.preventDefault();
        (e.shiftKey ? controls.at(-1) : controls[0])?.focus();
      }
    }
  });
  $("btnFbTabForm").onclick = () => fbShowTab("form");
  $("btnFbTabHist").onclick = () => fbShowTab("hist");

  $("btnFbSubmit").onclick = () => {
    if (!FB.rating) { toast("请先点选评分星级"); return; }
    const featName = FB_FEATS.find(f => f.key === FB.feat)?.name || "其他";
    const feedback = {
      time: new Date().toLocaleString("zh-CN", { hour12: false }),
      feat: featName,
      rating: FB.rating,
      tags: [...FB.tags],
      text: $("fbText").value.trim() || "（未填写补充文字）",
      view: VIEW_NAMES[FB.view] || "古籍识别"
    };
    try {
      const records = [feedback, ...readFeedbackRecords()];
      localStorage.setItem(FB_KEY, JSON.stringify(records));
      FB.list = records;
    } catch {
      toast("保存失败。已保留填写内容，可以重试。");
      return;
    }
    FB.hasDraft = false;
    FB.tags = [];
    $("fbTags").querySelectorAll(".fb-tag").forEach(b => {
      b.classList.remove("sel");
      b.setAttribute("aria-pressed", "false");
    });
    $("fbText").value = ""; $("fbCharCnt").textContent = "0";
    fbRenderHist();
    fbShowTab("hist");
    $("btnFbTabHist").focus();
    toast("感谢反馈！已保存到本机记录");
  };
  fbRenderHist();
}

function fbShowTab(tab) {
  const form = tab === "form";
  $("fbFormView").hidden = !form;
  $("fbHistView").hidden = form;
  for (const [id, active] of [["btnFbTabForm", form], ["btnFbTabHist", !form]]) {
    $(id).classList.toggle("active", active);
    $(id).setAttribute("aria-pressed", String(active));
  }
  $("btnFbSubmit").hidden = !form;
  $("btnFbCancel").textContent = form ? "取消" : "关闭";
}

function fbRenderHist() {
  $("fbHistCnt").textContent = FB.list.length;
  $("fbHistList").innerHTML = FB.list.length ? FB.list.map(it => {
    const score = Math.floor(Math.max(0, Math.min(5, Number(it.rating) || 0)));
    const tags = Array.isArray(it.tags) ? it.tags : [];
    return `
    <article class="fb-hist-card">
      <header class="fb-hist-head">
        <h3>${esc(it.feat)}</h3>
        <span class="fb-hist-score" aria-label="${score} 星">${"★".repeat(score)}${"☆".repeat(5 - score)}</span>
      </header>
      <div class="fb-hist-meta">${esc(it.time)} · 来自${esc(it.view)}</div>
      <p class="fb-hist-text">${esc(it.text)}</p>
      ${tags.length ? `<div class="fb-hist-tags">${tags.map(t => `<span class="fb-hist-tag">${esc(t)}</span>`).join("")}</div>` : ""}
    </article>`;
  }).join("") : '<p class="fb-hist-empty">暂无提交记录</p>';
}


let graphRun = 0;
let graphRevision = 0;
let graphExplorer = null;
let graphData = null;
let graphCollection = null;
let graphKey = null;
let graphSearchMapping = null;
let usageMapping = {};
function requestSearchMapping() {
  if (!graphSearchMapping) {
    const request = api("/api/knowledge/search-mapping").then(mapping => {
      usageMapping = mapping || {};
      return usageMapping;
    }).catch(() => {
      if (graphSearchMapping === request) graphSearchMapping = null;
      return null;
    });
    graphSearchMapping = request;
  }
  return graphSearchMapping;
}

const graphScopeButtons = {cur: "btnKgScopeCur", book: "btnKgScopeBook", all: "btnKgScopeAll", semantic: "btnKgSemantic", approved: "btnKgApproved"};
function graphSelection(scope = S.kgScope) {
  if (scope === "cur") return S.kgPageId ?? S.pageId;
  if (scope === "semantic") return S.semanticBookId || S.bookId;
  if (scope === "approved") return S.approvedBookId || S.bookId;
  if (scope === "book") return S.kgBookId ?? S.bookId;
  return "";
}

function showGraphScope(scope, id) {
  S.kgScope = scope;
  if (scope === "cur") S.kgPageId = id;
  if (scope === "book") S.kgBookId = id;
  if (scope === "approved") S.approvedBookId = id;
  if (scope === "semantic") S.semanticBookId = id;
  $("btnGraphReturnKnowledge").hidden = !["book","semantic","approved"].includes(scope) || !graphSelection(scope);
  if (S.view === "graph") {
    syncAddress();
    loadGraph();
  } else switchView("graph");
}

function graphPageTitle(page, bookTitle) {
  const leaf = page.page_no > 0 ? "第 " + page.page_no + " 页" : page.page_id;
  return bookTitle ? bookTitle + " · " + leaf : leaf;
}

function graphBookTitle(id, books) {
  return books.get(id)?.title || id || "未归属散页";
}

async function openGraphCitation(source) {
  try {
    const owner = Object.hasOwn(source, "book_id") ? source.book_id :
      (S.graphPages.get(source.page_id) || await readPage(source.page_id)).book_id;
    await jumpToCitation({...source, book_id: owner || ""});
  } catch (error) {
    toast("原图出处读取失败：" + error.message);
  }
}

async function loadGraph() {
  const ticket = ++graphRun, scope = S.kgScope, id = graphSelection(scope);
  const revision = scope === "book" ? (knowledgeGeneration.get(id) || 0) : graphRevision;
  const key = JSON.stringify([scope, id, revision]);
  const host = $("graphExplorer");
  $("graphExtractionBanner").textContent = "";
  $("semanticGraphTools").hidden = scope !== "semantic";
  window.SemanticGraph?.reset();
  $("btnGraphReturnKnowledge").hidden = !["book","semantic","approved"].includes(scope) || !id;
  if (scope === "cur" && id) {
    try { const page = await readPage(id); if (ticket === graphRun) $("graphExtractionBanner").textContent = (extractingPages.has(id) ? "正在生成… " : "") + extractionMessage(page) + (extractErrors.has(id) ? " 生成失败：" + extractErrors.get(id) : ""); } catch (_) {}
    if (ticket !== graphRun) return;
  }
  for (const [value, buttonId] of Object.entries(graphScopeButtons)) {
    $(buttonId).classList.toggle("active", value === scope);
    $(buttonId).setAttribute("aria-pressed", value === scope);
  }
  if (!["semantic","approved"].includes(scope) && graphExplorer && graphKey === key) return;

  graphExplorer?.destroy();
  graphExplorer = graphData = graphKey = graphCollection = null;
  $("btnKgCollect").disabled = $("btnKgJson").disabled = true;
  if (!id && scope !== "all") {
    host.textContent = scope === "cur" ? "请从上方选择一张已入库的古籍页。" : "请从上方选择一本书。";
    host.setAttribute("aria-busy", "false");
    return;
  }
  const context = scope === "semantic" ? "当前抽取" : scope === "approved" ? "已审核" : scope === "cur" ? "单页" : scope === "book" ? "整书" : "全库";
  host.textContent = "正在读取" + context + "图谱…";
  host.setAttribute("aria-busy", "true");
  const current = () => ticket === graphRun && S.view === "graph" && scope === S.kgScope && id === graphSelection(scope);
  try {
    const graphRequest = scope === "semantic" ? window.SemanticGraph.request(id) :
      scope === "approved" ? api("/api/books/" + encodeURIComponent(id) + "/approved") :
      scope === "book" ? requestKnowledge(id, revision) : scope === "cur" ?
      api("/api/pages/" + encodeURIComponent(id) + "/graph") : api(query("/api/graph", {scope: "all"}));
    const [data, mapping, catalog] = await Promise.all([
      graphRequest, requestSearchMapping(), scope === "all" ? api("/api/pages").catch(() => null) : null
    ]);
    if (!current() || !data) return;
    if (catalog) S.graphPages = new Map((catalog.pages || []).map(page => [page.page_id, page]));

    const graph = data.graph || data;
    if (scope === "semantic") {
      window.SemanticGraph.describe(data);
      if (!graph.nodes.length) {
        host.textContent = data.stale ? "正文、原图或页序已变化。请在全书知识库重新生成，旧图谱已停用。" :
          !graph.job_id ? "本书还没有抽取结果。请返回全书知识库生成。" :
          graph.visibility !== "all" ? "没有符合当前筛选的实体，请切换到全部候选与已核实。" :
          "本次没有可定位的实体，请在全书知识库核对原文。";
        return;
      }
    }
    if (scope === "approved") {
      window.ApprovedKnowledge?.watchGraph(data);
      $("graphExtractionBanner").textContent = graph.badge + " · 仅显示有效审批 · " +
        (graph.nodes.length ? graph.nodes.length + " 个节点，" + graph.links.length + " 条关系" : "本书暂未发布任何知识");
    }
    const books = new Map(S.books.map(book => [book.book_id, book]));
    const pages = new Map();
    for (const pageId of graph.page_ids || []) {
      if (graph.page_numbers?.[pageId]) pages.set(pageId, "第 " + graph.page_numbers[pageId] + " 页");
      const page = scope === "cur" ? data : S.graphPages.get(pageId);
      if (page) pages.set(pageId, graphPageTitle(page, scope === "all" ? graphBookTitle(page.book_id, books) : ""));
    }
    const currentPage = {page_id: id, ...S.graphPages.get(id), ...data};
    const title = scope === "cur" ? graphPageTitle(currentPage, graphBookTitle(currentPage.book_id, books)) :
      (["book","approved","semantic"].includes(scope)) ? (data.book?.title || id) : "古籍全库";
    host.replaceChildren();
    graphExplorer = KnowledgeExplorer.mount(host, data, {
      semantic: scope === "semantic", approved: scope === "approved", testOnly: Boolean(data.test_only),
      mapping: mapping || {},
      title,
      scopeLabel: ["semantic","approved"].includes(scope) ? graph.badge : context + (graph.is_demo && graph.page_ids?.length ? " · 示例" : ""),
      pageLabels: pages,
      showPageFilter: scope !== "cur",
      readScan: async pageId => {
        const page = await readPage(pageId);
        const raw = page.result?.page || {};
        return {image: page.imageUrl, width: raw.width, height: raw.height};
      },
      openFull: scope === "semantic" ?
        source => {
          window.SemanticGraph.remember(graphExplorer);
          window.SemanticWorkbench.traceCurrent(id, source.subject, data.version);
        } : scope === "approved" ?
        source => window.SemanticWorkbench.trace(id, source.subject, "图谱", source.approval_id) : openGraphCitation
    });
    graphData = graph;
    graphCollection = { title, context, scope, id };
    graphKey = key;
    if (scope === "semantic") window.SemanticGraph.focus(graphExplorer);
    $("btnKgCollect").disabled = scope === "approved" || scope === "semantic";
    $("btnKgJson").disabled = false;
  } catch (error) {
    if (current() && scope === "semantic" && error.code === "semantic_version_changed") {
      // A write landed during graph compilation. The old graph and its
      // export are already unmounted. Never retry integrity errors.
      host.textContent = "抽取或复核记录有更新，正在重新构建…";
      setTimeout(() => { if (current()) loadGraph(); }, 450);
      return;
    }
    if (current()) host.textContent = scope === "semantic" && error.status === 404 && error.data?.detail === "Not Found"
      ? "当前服务没有新版图谱接口。请先保存工作，重启操作台并刷新页面。"
      : context + "图谱读取失败：" + error.message;
  } finally {
    if (current()) host.setAttribute("aria-busy", "false");
  }
}

function invalidateGraph(bookId, pageId) {
  graphRevision++;
  if (S.view !== "graph") return;
  const id = graphSelection();
  if (S.kgScope === "all" || ["book", "semantic", "approved"].includes(S.kgScope) && bookId === id ||
      S.kgScope === "cur" && (pageId ? pageId === id : S.graphPages.get(id)?.book_id === bookId)) {
    loadGraph();
  }
}

let graphPickerScope = "cur";
let graphPickerRun = 0;
let graphPickerReady = false;
function renderGraphChoices() {
  if (!graphPickerReady) return;
  const books = new Map(S.books.map(book => [book.book_id, book]));
  const selected = graphSelection(graphPickerScope);
  const options = graphPickerScope === "cur" ? [...S.graphPages.values()].map(page => ({
    id: page.page_id, name: graphPageTitle(page, graphBookTitle(page.book_id, books)),
    detail: [page.is_demo ? "示例" : "", page.page_no > 0 ? page.page_id : ""].filter(Boolean).join(" · ")
  })) : [...books.values()].map(book => ({
    id: book.book_id, name: book.title,
    detail: [book.author, book.dynasty, (book.page_count || 0) + " 页"].filter(Boolean).join(" · ")
  }));
  const norm = KnowledgeExplorer.normalizer(usageMapping);
  const searchKey = value => norm(value).replace(/[\s·・《》]+/g, "");
  const search = searchKey($("graphPickerSearch").value);
  const matches = options.filter(option => searchKey([option.name, option.detail, option.id].join(" ")).includes(search));
  const rows = document.createDocumentFragment();
  for (const option of matches) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "graph-picker-choice";
    button.dataset.choice = option.id;
    if (option.id === selected) button.setAttribute("aria-current", "true");
    const name = document.createElement("b");
    name.textContent = option.name;
    button.append(name);
    if (option.detail) {
      const detail = document.createElement("small");
      detail.textContent = option.detail;
      button.append(detail);
    }
    rows.append(button);
  }
  $("graphPickerChoices").replaceChildren(rows);
  $("graphPickerStatus").textContent = matches.length ? "共 " + matches.length + " 项" :
    search ? "没有找到匹配项。" : graphPickerScope === "cur" ? "还没有已入库的书页。" : "还没有已入库的书籍。";
}

async function openGraphPicker(scope) {
  const ticket = ++graphPickerRun, dialog = $("graphPicker");
  const search = $("graphPickerSearch");
  graphPickerScope = scope;
  graphPickerReady = false;
  $("graphPickerTitle").textContent = scope === "cur" ? "选择古籍页" : "选择书籍";
  search.value = "";
  search.placeholder = scope === "cur" ? "搜索书名、页码或页面编号" : "搜索书名或作者";
  $("graphPickerStatus").textContent = "正在读取古籍库…";
  $("graphPickerChoices").replaceChildren();
  if (!dialog.open) dialog.showModal();
  search.focus();
  try {
    const [catalog] = await Promise.all([
      scope === "cur" ? api("/api/pages") : null,
      refreshBooks(), requestSearchMapping()
    ]);
    if (ticket !== graphPickerRun || !dialog.open) return;
    if (catalog) S.graphPages = new Map((catalog.pages || []).map(page => [page.page_id, page]));
    graphPickerReady = true;
    renderGraphChoices();
  } catch (error) {
    if (ticket === graphPickerRun && dialog.open) $("graphPickerStatus").textContent = "古籍库读取失败：" + error.message;
  }
}

$("btnKgScopeCur").onclick = () => openGraphPicker("cur");
$("btnKgScopeBook").onclick = () => openGraphPicker("book");
$("btnKgScopeAll").onclick = () => showGraphScope("all");
$("btnKgApproved").onclick = () => {
  const id = ["book","semantic","approved"].includes(S.kgScope) ? graphSelection() : S.bookId || S.kgBookId;
  if (id) showGraphScope("approved", id); else openGraphPicker("approved");
};
$("graphPickerSearch").oninput = renderGraphChoices;
$("graphPickerSearch").onkeydown = event => {
  if (event.isComposing) return;
  if (event.key === "Enter") {
    event.preventDefault();
    $("graphPickerChoices").firstElementChild?.click();
  }
  if (event.key === "ArrowDown") {
    event.preventDefault();
    $("graphPickerChoices").firstElementChild?.focus();
  }
};
$("graphPickerChoices").onclick = event => {
  const button = event.target.closest("[data-choice]");
  if (!button) return;
  $("graphPicker").close();
  showGraphScope(graphPickerScope, button.dataset.choice);
};
$("btnKgCollect").onclick = () => {
  if (!graphData || !graphCollection) return;
  const { title, context, scope, id } = graphCollection;
  openExcerptCapture({ kind: "graph", page: scope === "cur" ? id : "",
    label: title + " · " + context + "图谱",
    text: (graphData.nodes?.length || 0) + " 个节点，" + ((graphData.edges || graphData.links)?.length || 0) + " 条连接",
    graphScope: scope, graphItem: id || "", graph: JSON.stringify(graphData) });
};
$("btnKgJson").onclick = () => {
  if (S.kgScope === "semantic") return window.SemanticGraph.download(graphSelection());
  if (S.kgScope === "approved") return window.ApprovedKnowledge.download(graphSelection(), true);
  if (graphData) downloadJSON("古籍知识图谱.json", graphData);
};

const QA_MODES = {
  fast: { label: "极速", note: "仅返回当前已识别库中的原文摘录，不经大模型改写。" },
  standard: { label: "标准", note: "严格依据已识别古籍库（OCR + 方剂卡 + 图谱）作答，无依据即拒答。" },
  expert: { label: "专家", note: "扩大本库检索面、分条对照异文，并执行逐句原文自查。" }
};
const WEB_POLICIES = {
  off: { label: "仅本库", note: "严格闭卷：只使用当前已识别古籍库回答，不触发外部联网检索。" },
  smart: { label: "智能补充", note: "本库部分有据或拒答时，自动异步检索外部权威古籍原文分区补充。" },
  compare: { label: "联网对照", note: "无论本库是否命中，均异步检索外部权威古籍原文同屏对照。" }
};
const SESSION_KEY = "tcm.workbench.sessions";
const WEB_POLICY_KEY = "tcm.workbench.webPolicy";
let sessions = [];
try {
  const saved = localStorage.getItem(SESSION_KEY);
  if (saved !== null) {
    const parsed = JSON.parse(saved);
    if (Array.isArray(parsed)) sessions = parsed.filter(s => s?.id && Array.isArray(s.turns)).slice(0, 8);
  } else {
    const legacy = JSON.parse(localStorage.getItem("tcm.chats") || "[]");
    if (Array.isArray(legacy)) sessions = legacy.filter(s => s?.id && s.turns?.length).slice(0, 8).map(s => ({
      id: "legacy-" + s.id, turns: s.turns.map(t => ({ question: t.q,
        answer: { text: t.a, refused: t.refused, sources: t.sources, evidences: t.evidences, retrieval: t.retrieval } }))
    }));
  }
} catch {}
let session = sessions[0] || newSession();
let qaMode = "standard";
let webPolicy = "smart";
try {
  const savedPolicy = localStorage.getItem(WEB_POLICY_KEY);
  if (savedPolicy && Object.hasOwn(WEB_POLICIES, savedPolicy)) webPolicy = savedPolicy;
} catch {}
const pendingQA = new Set();
const pendingWeb = new WeakSet();
let pendingQAPage;
let smartQaPageError = "";

function newSession() {
  return { id: String(Date.now()) + "-" + Math.random().toString(36).slice(2), turns: [] };
}
function rememberSession(item) {
  sessions = [item, ...sessions.filter(s => s.id !== item.id)].slice(0, 8);
  const records = sessions.map(item => ({
    ...item,
    turns: item.turns.filter(turn => turn.answer || turn.failedRequest).map(turn =>
      turn.answer ? turn : { ...turn, error: turn.error || "上次问答未完成，可以重试。" })
  }));
  try { localStorage.setItem(SESSION_KEY, JSON.stringify(records)); } catch {}
}
function answerSources(answer) {
  if (answer.sources?.length) return answer.sources;
  return (answer.evidences || []).map((source, i) => ({ ...source, index: i + 1 }));
}

function renderSmartSources(sources, citationNumbers) {
  const cited = [], related = [];
  const kindLabel = { formula: "方剂卡", graph: "图谱关系", curated: "人工核定" };
  sources.forEach((source, i) => {
    const number = Number(source.index) || i + 1;
    const used = typeof source.cited === "boolean" ? source.cited : citationNumbers.has(number);
    const legacy = /^(.*?)__p(\d+)$/u.exec(source.page_id || "");
    const book = source.book || legacy?.[1];
    const page = source.page_no > 0 ? source.page_no : legacy?.[2];
    const place = book && page ? [book, "第 " + page + " 页"].join(" · ") :
      source.label || [book, source.page_id].filter(Boolean).join(" · ") || "原文资料";
    const line = source.line_span || source.line_id || source.line;
    const quote = String(source.quote || "");
    const kTag = kindLabel[source.source_kind];
    const collateHref = source.page_id ? "/collate?page_id=" + encodeURIComponent(source.page_id) : "";
    const card = '<article class="sq-source' + (used ? " sq-source-cited" : "") + '"><div class="sq-source-content">' +
      '<span class="sq-source-index">[L' + number + ']</span>' +
      '<div class="sq-source-title">' + esc(place) +
      (line && !/h1_\w+/i.test(line) ? ' <span class="sq-source-line">' + esc(line) + "</span>" : "") +
      (kTag ? ' <span class="sq-kind-badge">' + esc(kTag) + "</span>" : "") +
      (used ? ' <span class="sq-citation-badge">正文已引用</span>' : "") + "</div>" +
      (quote.trim() ? '<div class="sq-source-quote">' + esc(quote) + "</div>" : "") + "</div>" +
      (source.page_id ? '<div class="sq-source-actions">' +
        '<button type="button" class="btn xs sq-source-jump" data-source="' + i + '">核对原图</button>' +
        '<a class="btn xs" href="' + collateHref + '">去人工校勘</a>' +
        (quote.trim() ? '<button type="button" class="btn xs" data-capture-source="' + i + '">加入收藏</button>' : "") +
        "</div>" : "") + "</article>";
    (used ? cited : related).push(card);
  });
  const visible = cited.length ? '<h3>本库原文出处</h3><div class="sq-source-grid">' + cited.join("") + "</div>" : "";
  const additional = related.length ? '<details class="sq-related-sources"><summary>本库相关原文 <span class="sq-related-count">' +
    related.length + ' 条</span></summary><div class="sq-source-grid">' + related.join("") + "</div></details>" : "";
  return '<section class="sq-sources" aria-label="本库答复的原文资料">' + visible + additional + "</section>";
}

const LOCAL_QA_LANGUAGES = {
  "en-US": { code: "en", label: "English", chat: "Ask AI…", search: "Ask about the collection…" },
  "vi-VN": { code: "vi", label: "Tiếng Việt", chat: "Nhập câu hỏi cho AI…", search: "Nhập câu hỏi về sách cổ…" },
  "th-TH": { code: "th", label: "ไทย", chat: "พิมพ์คำถามถึง AI…", search: "พิมพ์คำถามเกี่ยวกับตำราโบราณ…" },
  "id-ID": { code: "id", label: "Bahasa Indonesia", chat: "Tanya AI…", search: "Tanya tentang naskah kuno…" },
  "ms-MY": { code: "ms", label: "Bahasa Melayu", chat: "Tanya AI…", search: "Tanya tentang manuskrip lama…" },
  "lo-LA": { code: "lo", label: "ລາວ", chat: "ຖາມ AI…", search: "ຖາມກ່ຽວກັບຕຳລາບູຮານ…" },
  "my-MM": { code: "my", label: "မြန်မာ", chat: "AI ကို မေးပါ…", search: "ရှေးဟောင်းကျမ်းများအကြောင်း မေးပါ…" }
};

const QA_SCOPE_LABELS = { page: "本页检索", book: "全书检索", library: "全库检索" };

function renderQaSearchTools(answer, busy, index) {
  const scope = QA_SCOPE_LABELS[answer.scope];
  if (!scope || ["about", "boundary"].includes(answer.backend)) return "";
  const info = {
    cited: "已找到原文出处",
    related: "找到相关片段，原文依据仍不足。",
    none: "当前范围未找到可核对的原文依据。"
  }[answer.grounding_status];
  const disabled = busy ? " disabled" : "";
  const options = (answer.broader_scopes || []).filter(item =>
    item.scope === "library" || (item.scope === "book" && item.book_id));
  const actions = options.map((option, i) => '<button type="button" class="btn xs" data-qa-broaden="' + i + '"' +
    disabled + ">" + (option.scope === "book" ? "扩大到全书" : "扩大到全库") + "</button>").join("");
  const searchId = "sqSearchQuery-" + index;
  const query = answer.search_question ? '<details class="sq-query-tools"><summary>本次中文检索词</summary>' +
    '<form class="sq-query-edit" data-qa-search-edit><label class="visually-hidden" for="' + searchId + '">中文检索词</label>' +
    '<input type="text" id="' + searchId + '" name="search" maxlength="1200" required value="' + esc(answer.search_question) + '"' + disabled + '>' +
    '<button type="submit" class="btn xs"' + disabled + '>按修改重查</button></form></details>' : "";
  return '<div class="sq-search-tools"><div class="sq-evidence-row" data-evidence="' + esc(answer.grounding_status || "") + '">' +
    '<span class="sq-scope-label">' + scope + "</span>" + (info ? "<span>" + info + "</span>" : "") +
    (actions ? '<div class="sq-broaden-actions">' + actions + "</div>" : "") + "</div>" + query + "</div>";
}

function renderWebSupplement(turn, index) {
  const answer = turn.answer;
  if (!answer || answer.scope === "chat" || ["about", "boundary"].includes(answer.backend)) return "";
  const allowWeb = answer.allow_web_supplement !== false && answer.retrieval?.allow_web_supplement !== false;
  if (!allowWeb) return "";
  const loading = pendingWeb.has(turn);
  const web = turn.web;
  if (!loading && !web) {
    if (webPolicy === "off") return "";
    return '<div class="sq-web-trigger">' +
      '<button type="button" class="btn xs qing" data-qa-web-fetch>🔎 联网检索权威古籍原文对照</button>' +
      '<span class="local-note">从中文维基文库等权威古籍源检索原文作为外部参考（独立于本库）</span></div>';
  }
  if (loading) {
    return '<section class="sq-web-card sq-web-loading" aria-label="外部权威古籍补充">' +
      '<div class="sq-web-hd"><span class="sq-zone-pill web">全网权威古籍补充 · 外部文献</span>' +
      '<span class="local-note">正在检索并抓取权威古籍原文…</span></div></section>';
  }
  const statusLabel = {
    ok: "已检索到外部古籍原文",
    no_source: "外部古籍源未检索到可核验原文",
    blocked: "已拦截",
    error: "联网检索受限",
    disabled: "未启用"
  }[web.status] || "";
  const sources = Array.isArray(web.sources) ? web.sources : [];
  const webText = esc(web.text || "").replace(/\[W(\d{1,2})\]/g, (raw, value) => {
    const idx = Number(value);
    const hit = sources.find(s => Number(s.index) === idx);
    if (!hit) return raw;
    return '<a class="loc-link web-link" href="' + esc(hit.url || "#") + '" target="_blank" rel="noopener" title="' +
      esc((hit.site || "") + " · " + (hit.title || "")) + '">' + raw + "</a>";
  });
  const sourceCards = sources.length ? '<div class="sq-web-sources"><h3>外部古籍原文出处</h3><div class="sq-source-grid">' +
    sources.map((s, i) => '<article class="sq-source sq-web-source' + (s.cited ? " sq-source-cited" : "") + '">' +
      '<div class="sq-source-content"><span class="sq-source-index web">[W' + (s.index || i + 1) + ']</span>' +
      '<div class="sq-source-title">' + esc(s.title || "外部古籍文献") +
      ' <span class="sq-source-line">' + esc(s.site || "") + (s.fetched_at ? " · " + esc(s.fetched_at) : "") + "</span>" +
      (s.cited ? ' <span class="sq-citation-badge web">正文已引用</span>' : "") + "</div>" +
      (s.quote ? '<div class="sq-source-quote">' + esc(s.quote) + "</div>" : "") + "</div>" +
      (s.url ? '<div class="sq-source-actions"><a class="btn xs" href="' + esc(s.url) + '" target="_blank" rel="noopener">查看外部原文 ↗</a></div>' : "") +
      "</article>").join("") + "</div></div>" : "";
  const metaParts = [
    statusLabel,
    web.cached ? "已复用独立文献缓存" : "",
    Number.isFinite(web.elapsed) ? web.elapsed + " 秒" : "",
    web.note || ""
  ].filter(Boolean);
  return '<section class="sq-web-card" data-web-status="' + esc(web.status || "") + '" aria-label="外部权威古籍补充">' +
    '<div class="sq-web-hd"><span class="sq-zone-pill web">全网权威古籍补充 · 非本库识别内容</span>' +
    '<button type="button" class="btn xs" data-qa-web-refresh title="忽略缓存重新检索外部古籍原文">重新检索</button></div>' +
    (metaParts.length ? '<div class="local-note">' + esc(metaParts.join(" · ")) + "</div>" : "") +
    '<div class="answer-text">' + webText + "</div>" + sourceCards + "</section>";
}

function renderAnswer(answer, smart = true, busy = false, index = 0, turn = null) {
  const sources = answerSources(answer);
  const indices = new Map(sources.map((s, i) => [Number(s.index) || i + 1, i]));
  const citationNumbers = new Set();
  const text = esc(answer.text || "").replace(/\[(\d+)\]/g, (raw, value) => {
    const number = +value;
    if (!indices.has(number)) return raw;
    citationNumbers.add(number);
    return '<button type="button" class="loc-link" data-source="' + indices.get(number) + '">[L' + number + "]</button>";
  });
  const check = answer.retrieval?.self_check;
  const citeCheck = answer.retrieval?.citation_check;
  const retrievalLabel = {
    vector: "语义向量检索", keyword: "段落词频检索", graph: "图谱检索",
    formula: "方剂卡检索", hybrid: "多路融合检索", structured: "确定性数据库统计"
  }[answer.retrieval?.retrieval_method];
  const answerType = {
    about: "助手说明", stub: "原文摘录", boundary: "诊疗安全边界", graph: "图谱检索",
    structured: "确定性结构化统计",
    rag: (retrievalLabel || "本库多路检索") + " · 大模型闭卷解释",
    "rag-fast": (retrievalLabel || "本库多路检索") + " · 原文摘录",
    "rag-extractive": (retrievalLabel || "本库多路检索") + " · 原文摘录",
    "rag-open": "常识补充 · 无原文出处",
    "direct-chat": "大模型直接对话 · 未检索古籍"
  }[answer.backend];
  const evStatus = answer.evidence_status || answer.retrieval?.evidence_status ||
    (answer.refused ? "insufficient" : answer.grounding_status === "related" ? "partial" : "sufficient");
  const statusPill = answer.backend === "boundary"
    ? '<span class="sq-zone-pill danger">诊疗安全边界 · 已拒答</span>'
    : answer.scope === "chat"
      ? '<span class="sq-zone-pill neutral">直接与 AI 对话 · 未检索古籍</span>'
      : answer.backend === "about"
        ? '<span class="sq-zone-pill neutral">助手说明</span>'
        : evStatus === "sufficient"
          ? '<span class="sq-zone-pill ok">已识别古籍库回答 · 依据充分</span>'
          : evStatus === "partial"
            ? '<span class="sq-zone-pill warn">已识别古籍库回答 · 部分有据</span>'
            : '<span class="sq-zone-pill danger">已识别古籍库 · 未检索到依据（已拒答）</span>';
  const stats = [
    Object.values(LOCAL_QA_LANGUAGES).find(item => item.code === answer.answer_language)?.label,
    answer.translation_notice,
    answer.refused ? "" : answerType || answer.backend,
    Number.isFinite(answer.elapsed) ? answer.elapsed + " 秒" : "",
    check?.marked ? "自查标出 " + check.marked + " 句未获原文支持"
      : check?.ran ? "已执行自查 · " + (check.cited || 0) + " 句有原文依据" : ""
  ].filter(Boolean);
  const verifyBanner = citeCheck && citeCheck.note
    ? '<div class="sq-verify-note' + (citeCheck.verified ? "" : " warn") + '">' + esc(citeCheck.note) + "</div>"
    : "";
  return '<section class="sq-local-card" data-evidence-status="' + esc(evStatus) + '">' +
    '<div class="sq-local-hd">' + statusPill +
    (stats.length ? '<span class="local-note">' + esc(stats.join(" · ")) + "</span>" : "") + "</div>" +
    '<div class="answer-text">' + text + "</div>" + verifyBanner +
    renderQaSearchTools(answer, busy, index) +
    (sources.length ? renderSmartSources(sources, citationNumbers) : "") +
    "</section>" + (turn ? renderWebSupplement(turn, index) : "");
}

function renderConversation(stream, item, directChat = false, focusIndex = -1) {
  if (!stream) return;
  const saved = excerptStarKeys();
  const busy = pendingQA.has(item);
  const html = item.turns.map((turn, i) => '<div class="msg user"><div class="avatar">問</div>' +
    '<div class="bubble">' + esc(turn.question) + "</div></div>" + (turn.answer
    ? '<div class="msg ai" data-turn="' + i + '"><div class="avatar">醫</div><div class="bubble ' +
      (turn.answer.refused ? "refused" : "") + '">' + excerptStarButton("qa:" + item.id + ":" + i, "本条问答", saved.has("qa:" + item.id + ":" + i), "data-qa-star") + renderAnswer(turn.answer, true, busy, i, turn) + "</div></div>"
    : '<div class="msg ai" data-turn="' + i + '"><div class="avatar">醫</div><div class="bubble">' +
      esc(turn.error || (turn.scope === "chat" ? "大模型正在回复…" : "正在检索已识别古籍库…")) +
      (turn.error && turn.failedRequest ? '<div class="sq-retry-actions"><button type="button" class="btn xs" data-qa-retry' +
        (busy ? " disabled" : "") + '>重试</button></div>' : "") + "</div></div>")).join("");
  const hint = directChat ? "可以闲聊，也可以问古籍术语和背景。" : "优先基于当前已识别古籍库严格作答，点击 [L1] 可直达古籍原图，找不到自动拒答并可按策略联网检索权威古籍原文补充。";
  stream.innerHTML = html ||
    '<div class="sq-empty"><span class="layout-bookmark" aria-hidden="true"></span><strong>' +
    (directChat ? "和 AI 聊聊" : "你想查哪一段古籍？") + "</strong><p>" + hint + "</p></div>";
  const questions = Array.from(stream.querySelectorAll(".msg.user"));
  const latest = questions[focusIndex] || questions.at(-1);
  stream.scrollTop = latest
    ? latest.getBoundingClientRect().top - stream.getBoundingClientRect().top + stream.scrollTop - 15
    : stream.scrollHeight;
  stream.onclick = e => {
    const button = e.target.closest("[data-source], [data-capture-source], [data-qa-broaden], [data-qa-star], [data-qa-retry], [data-qa-web-fetch], [data-qa-web-refresh]");
    if (!button) return;
    const index = Number(button.closest("[data-turn]")?.dataset.turn);
    const turn = item.turns[index];
    if (button.hasAttribute("data-qa-retry")) {
      if (item === session && turn?.error && turn.failedRequest && !pendingQA.has(item)) {
        sendQuestionTurn(item, turn, turn.failedRequest);
      }
      return;
    }
    if (!turn?.answer) return;
    if (button.hasAttribute("data-qa-web-fetch") || button.hasAttribute("data-qa-web-refresh")) {
      fetchWebSupplement(item, turn, button.hasAttribute("data-qa-web-refresh"));
    } else if (button.hasAttribute("data-qa-star")) {
      captureQaAnswer(turn.question, turn.answer, button.dataset.excerptStar);
    } else if (button.hasAttribute("data-qa-broaden")) {
      const target = turn.answer.broader_scopes[Number(button.dataset.qaBroaden)];
      if (target) retrySmartQuestion(item, index, { scope: target.scope, bookId: target.book_id });
    } else {
      actOnAnswerSource(button, answerSources(turn.answer));
    }
  };
  stream.onsubmit = e => {
    if (!e.target.matches("[data-qa-search-edit]")) return;
    e.preventDefault();
    const index = Number(e.target.closest("[data-turn]")?.dataset.turn);
    const search = e.target.elements.search.value.trim();
    if (!/[\u3400-\u9fff]/u.test(search)) return toast("请输入含汉字的中文检索词。");
    retrySmartQuestion(item, index, { search });
  };
}

async function actOnAnswerSource(button, sources) {
  if (button.hasAttribute("data-capture-source")) {
    button.disabled = true;
    try { await captureAnswerSource(sources[+button.dataset.captureSource]); }
    finally { button.disabled = false; }
  } else {
    await jumpToCitation(sources[+button.dataset.source]);
  }
}

let smartQaPages = null, smartQaPageRequest = 0;

async function refreshSmartQaPages() {
  const request = ++smartQaPageRequest;
  try {
    const data = await api("/api/pages");
    if (request !== smartQaPageRequest) return;
    smartQaPages = data.pages || [];
    if (S.view === "smartqa") renderSmartQA();
  } catch (error) {
    if (request === smartQaPageRequest && S.view === "smartqa") toast("无法读取问答页面列表：" + error.message);
  }
}

function renderSmartQA(focusIndex = -1) {
  const list = $("sqHistList");
  $("sqHistCnt").textContent = sessions.length;
  list.innerHTML = sessions.map((item, i) => {
    const title = item.turns[0]?.question || "新对话";
    return '<button type="button" class="btn xs session-button ' + (item === session ? "active" : "") +
      '" data-session="' + i + '" aria-pressed="' + (item === session) + '" title="' + esc(title) + '">' + esc(title) + "</button>";
  }).join("") || '<p class="local-note">暂无对话记录。</p>';
  $("btnSqExport").disabled = !session.turns.some(t => t.answer);
  $("sqScope").querySelector('[value="book"]').disabled = !S.bookId;
  if (!S.bookId && $("sqScope").value === "book" && !pendingQAPage) $("sqScope").value = "library";
  const scope = $("sqScope").value;
  $("btnSqSend").disabled = pendingQA.has(session) || ((scope === "current" || scope === "book") && Boolean(pendingQAPage));
  const directChat = scope === "chat";
  const pageControls = $("sqPageControls");
  pageControls.hidden = scope !== "current";
  if (!pageControls.hidden) {
    const pick = $("sqPagePick"), currentId = pendingQAPage?.id ?? (curPage().id || S.pageId || "");
    const pages = (smartQaPages || S.pages || []).filter(page => page.page_id);
    pick.innerHTML = '<option value="">请选择古籍页</option>' + pages.map(page =>
      '<option value="' + esc(page.page_id) + '">' + esc(displayName(page)) + "</option>").join("");
    if (currentId && !pages.some(page => page.page_id === currentId)) {
      pick.innerHTML += '<option value="' + esc(currentId) + '">' + esc(currentId) + "</option>";
    }
    pick.value = currentId;
    $("sqPageBadge").textContent = pendingQAPage ? "加载中" : curPage().id ? "已指定" : "未指定";
    const error = $("sqPageError");
    error.textContent = smartQaPageError;
    error.hidden = !smartQaPageError;
  }
  $("sqIndexBadge").hidden = directChat;
  $("sqPresets").hidden = directChat;
  if ($("sqWebSection")) $("sqWebSection").hidden = directChat;
  $("sqInput").placeholder = directChat ? "输入你想和 AI 聊的问题…" : "向古籍知识库提问（支持方剂、药材、主治、本库统计）…";
  const language = LOCAL_QA_LANGUAGES[$("sqVoiceLang").value];
  if (language) $("sqInput").placeholder = directChat ? language.chat : language.search;
  setMode(qaMode);
  setWebPolicy(webPolicy);
  renderConversation($("sqStream"), session, directChat, focusIndex);
}

function setWebPolicy(policy) {
  if (!Object.hasOwn(WEB_POLICIES, policy)) policy = "smart";
  webPolicy = policy;
  try { localStorage.setItem(WEB_POLICY_KEY, policy); } catch {}
  const note = $("sqWebNote");
  if (note) note.textContent = WEB_POLICIES[policy].note;
  const wrap = $("sqWebModes");
  if (wrap) {
    wrap.querySelectorAll("button[data-web]").forEach(b => {
      const active = b.dataset.web === policy;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });
  }
}
if ($("sqWebModes")) {
  $("sqWebModes").onclick = e => {
    const button = e.target.closest("button[data-web]");
    if (button) {
      setWebPolicy(button.dataset.web);
      renderSmartQA();
    }
  };
}

function setMode(mode) {
  qaMode = mode;
  const directChat = $("sqScope").value === "chat";
  $("sqModeTitle").textContent = directChat ? "大模型" : "回答模式";
  $("sqModes").hidden = directChat;
  $("sqCurModeChip").textContent = directChat
    ? "直接与 AI 对话"
    : "当前：" + QA_MODES[mode].label + " · " + WEB_POLICIES[webPolicy].label;
  $("sqModeNote").textContent = directChat ? "直接由大模型回答，未检索古籍库。" : QA_MODES[mode].note;
  $("sqModes").querySelectorAll("button").forEach(b => {
    const active = b.dataset.mode === mode;
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
  });
}
$("sqModes").onclick = e => {
  const button = e.target.closest("button[data-mode]");
  if (button) setMode(button.dataset.mode);
};
$("sqHistList").onclick = e => {
  const button = e.target.closest("button[data-session]");
  if (!button) return;
  session = sessions[+button.dataset.session];
  renderSmartQA();
  window.WorkbenchHistory?.changed();
};
$("btnSqNew").onclick = () => {
  session = newSession();
  $("sqInput").value = "";
  renderSmartQA();
  window.WorkbenchHistory?.changed();
  $("sqInput").focus();
};

$("sqScope").onchange = () => renderSmartQA();
$("sqVoiceLang").onchange = () => renderSmartQA();

$("sqPagePick").onchange = async () => {
  const id = $("sqPagePick").value;
  const change = { id };
  const selection = S.selection, catalogTicket = S.catalogTicket;
  const canApply = () => pendingQAPage === change && S.view === "smartqa" &&
    S.selection === selection && S.catalogTicket === catalogTicket;
  pendingQAPage = change;
  smartQaPageError = "";
  renderSmartQA();
  try {
    if (!id) {
      await selectPage("");
      return;
    }
    const listed = (smartQaPages || S.pages).find(item => item.page_id === id);
    const page = await readPage(id);
    if (!canApply()) return;
    const bookId = page.book_id ?? listed?.book_id ?? "";
    const catalog = bookId !== S.bookId ? await fetchBookCatalog(bookId) : null;
    if (!canApply()) return;
    if (catalog) {
      const pages = catalog.pages || [];
      if (!pages.some(item => item.page_id === id)) throw new Error("该页已移出这本书，请重新选择。");
      for (const entry of pages) S.graphPages.set(entry.page_id, entry);
      setBookContext(bookId, pages, bookId ? catalog : null);
    }
    S.returnOrigin = null;
    await selectPage(id);
  } catch (error) {
    if (canApply()) {
      const hint = curPage().id ? "已保留原来的古籍页。" : "请选择可用的古籍页。";
      smartQaPageError = "选页失败。" + hint + " " + error.message;
    }
  } finally {
    if (pendingQAPage === change) {
      pendingQAPage = null;
      if (S.view === "smartqa") {
        renderSmartQA();
        if ($("sqScope").value === "current" && !smartQaPageError) $("sqInput").focus();
      }
    }
  }
};
$("btnSqExport").onclick = () => {
  const text = session.turns.filter(t => t.answer).map(t => {
    const localRefs = answerSources(t.answer).map((s, i) => "- [L" + (s.index || i + 1) + "] " + [
      s.book, s.page_no ? "第 " + s.page_no + " 页" : s.page_id, s.line_span || s.line_id, s.quote
    ].filter(Boolean).join(" · ")).join("\n");
    const webPart = t.web?.text
      ? "\n\n### 外部权威古籍补充（非当前识别库）\n\n" + t.web.text + "\n\n" +
        (t.web.sources || []).map((s, i) => "- [W" + (s.index || i + 1) + "] " + [s.site, s.title, s.url, s.quote].filter(Boolean).join(" · ")).join("\n")
      : "";
    return "## " + t.question + "\n\n### 已识别古籍库回答\n\n" + t.answer.text + (localRefs ? "\n\n" + localRefs : "") + webPart;
  }).join("\n\n---\n\n");
  downloadFile("古籍可溯源问答.md", "# 古籍可溯源问答\n\n" + text, "text/markdown;charset=utf-8");
};

function retrySmartQuestion(item, index, options) {
  const turn = item.turns[index];
  if (item !== session || !turn?.answer || pendingQA.has(item)) return;
  const { answer } = turn;
  const scope = options.scope || answer.scope;
  const language = turn.language || answer.requested_answer_language ||
    (answer.search_question && answer.answer_language !== "zh" ? answer.answer_language : "");
  return askQuestion(turn.question, {
    index, scope, language,
    pageId: scope === "page" ? answer.page_id : "",
    bookId: scope === "book" ? options.bookId || answer.book_id || turn.bookId : "",
    mode: answer.qa_mode || turn.mode || qaMode,
    search: language ? options.search || answer.search_question : ""
  });
}

async function fetchWebSupplement(item, turn, forceRefresh = false) {
  if (!turn?.answer || pendingWeb.has(turn)) return;
  const answer = turn.answer;
  const allowWeb = answer.allow_web_supplement !== false && answer.retrieval?.allow_web_supplement !== false;
  if (!allowWeb || answer.scope === "chat" || ["about", "boundary"].includes(answer.backend)) return;
  pendingWeb.add(turn);
  if (session === item) renderSmartQA(item.turns.indexOf(turn));
  try {
    turn.web = await post("/api/qa/web-supplement", {
      question: turn.question,
      search_query: answer.search_question || turn.question,
      local_status: answer.evidence_status || answer.retrieval?.evidence_status || (answer.refused ? "insufficient" : "sufficient"),
      force_refresh: Boolean(forceRefresh)
    });
  } catch (error) {
    turn.web = {
      status: "error",
      text: "外部古籍检索补充暂时不可用：" + error.message,
      sources: [],
      cached: false
    };
  } finally {
    pendingWeb.delete(turn);
    rememberSession(item);
    if (session === item) renderSmartQA(item.turns.indexOf(turn));
  }
}

async function askQuestion(question, retry = null) {
  question = question.trim();
  if (!question) return;
  const item = session;
  const pageId = retry ? retry.pageId : curPage().id;
  const bookId = retry ? retry.bookId : S.bookId;
  const choice = $("sqScope").value;
  if (pendingQA.has(item) || (!retry && (choice === "current" || choice === "book") && pendingQAPage)) return;
  const scope = retry?.scope || (choice === "current" ? "page" : choice);
  if (scope === "page" && !pageId) return toast("请先选择古籍页。");
  if (scope === "book" && !bookId) return toast("请先选择书籍。");
  const priorTurns = retry ? item.turns.slice(0, retry.index) : item.turns;
  const history = priorTurns.filter(t => t.answer && ((t.answer.scope === "chat") === (scope === "chat"))).slice(-3).flatMap(t => [
    { role: "user", content: t.answer.search_question || t.question }, { role: "assistant", content: t.answer.text }
  ]);
  const language = retry ? retry.language : LOCAL_QA_LANGUAGES[$("sqVoiceLang").value]?.code;
  const mode = retry?.mode || qaMode;
  const turn = { question, scope, language, mode, bookId, webPolicy };
  item.turns.push(turn);
  if (!retry) $("sqInput").value = "";
  return sendQuestionTurn(item, turn, {
    question, history, mode, scope,
    ...(language ? { answer_language: language } : {}),
    ...(retry?.search ? { search_override: retry.search } : {}),
    ...(scope === "book" ? { book_id: bookId } : scope === "page" ? { page_id: pageId } : {})
  });
}

async function sendQuestionTurn(item, turn, request) {
  delete turn.error;
  delete turn.web;
  pendingQA.add(item);
  turn.failedRequest = request;
  rememberSession(item);
  const refresh = () => renderSmartQA(session === item ? item.turns.indexOf(turn) : -1);
  refresh();
  let answer = null;
  try {
    answer = await post("/api/qa", request);
    turn.answer = answer;
    delete turn.failedRequest;
  } catch (error) {
    turn.error = "问答失败：" + error.message;
  } finally {
    pendingQA.delete(item);
    rememberSession(item);
    refresh();
  }
  // 两阶段异步补充：主回答已立即渲染，再按联网策略在后台拉取权威古籍原文
  if (answer && answer.allow_web_supplement !== false && answer.scope !== "chat" &&
      !["about", "boundary"].includes(answer.backend)) {
    const evStatus = answer.evidence_status || answer.retrieval?.evidence_status ||
      (answer.refused ? "insufficient" : "sufficient");
    const policy = turn.webPolicy || webPolicy;
    const shouldAutoWeb = policy === "compare" || (policy === "smart" && (evStatus !== "sufficient" || answer.refused));
    if (shouldAutoWeb) fetchWebSupplement(item, turn, false);
  }
}

function bindSend(input, button, action) {
  const elIn = $(input), elBtn = $(button);
  if (!elIn || !elBtn) return;
  elBtn.onclick = () => action(elIn.value);
  elIn.onkeydown = e => {
    if (e.key === "Enter" && !e.isComposing) {
      e.preventDefault();
      elBtn.click();
    }
  };
}
bindSend("sqInput", "btnSqSend", question => askQuestion(question));

function initQuestions() {
  setMode(qaMode);
  setWebPolicy(webPolicy);
  renderSmartQA();
  api("/api/meta").then(data => {
    const box = $("sqPresetList");
    if (!box) return;
    const questions = (data.questions || []).filter(item => item.q);
    box.innerHTML = questions.slice(0, 6).map(({ q, expect }, i) =>
      '<button type="button" title="' + esc(q) + '" class="qchip ' + (expect === "refuse" ? "refuse" : "") +
      '" data-question="' + i + '">' + esc(q) + "</button>").join("");
    box.onclick = e => {
      const button = e.target.closest("[data-question]");
      if (button) askQuestion(questions[+button.dataset.question].q);
    };
  }).catch(() => {
    if ($("sqPresetList")) $("sqPresetList").textContent = "示例问题暂不可用。";
  });
  api("/api/llm").then(data => {
    const tag = data.is_cloud ? "云端 · " : "";
    $("sqModelBadge").textContent = data.ready ? tag + data.model : "模型未就绪";
    $("sqModelBadge").title = data.note || "";
  }).catch(() => { $("sqModelBadge").textContent = "模型状态未知"; });
  api("/api/rag/status").then(data => {
    const badge = $("sqIndexBadge");
    const index = data.index || {};
    const library = data.library || {};
    const pages = library.pages || 0;
    const formulas = library.formulas || 0;
    badge.textContent = !data.enabled ? "检索未启用"
      : index.available && !index.stale ? pages + " 页 · " + formulas + " 方 · 语义+结构化"
      : pages ? "已识别 " + pages + " 页 · " + formulas + " 首方剂"
      : "知识库暂无识别页";
    badge.title = "已识别 " + pages + " 页、" + (library.passages || 0) + " 段原文、" + formulas + " 首结构化方剂" +
      (index.available ? "（已启用语义向量）" : "（当前启用方剂卡+词频多路检索）");
  }).catch(() => { $("sqIndexBadge").textContent = "知识库状态未知"; });
}

function bindVoice({ button, input, language, bar, note, cancel }) {
  let recognition = null;
  let recording = null;
  let generation = 0;
  function reset() {
    $(bar).classList.remove("show");
    $(button).classList.remove("rec");
  }
  function stopLocal(discard) {
    if (!recording) return;
    recording.discard = discard;
    if (recording.recorder?.state === "recording") recording.recorder.stop();
    recording.stream?.getTracks().forEach(track => track.stop());
    recording = null;
    reset();
  }
  async function startLocal(ticket, locale) {
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      reset();
      return toast("此浏览器不支持录音，请输入文字。");
    }
    let stream;
    try {
      const status = await api("/api/asr/status");
      if (ticket !== generation) return;
      if (!status.ready) throw new Error(status.error || "本地语音服务未就绪。");
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (ticket !== generation) return stream.getTracks().forEach(track => track.stop());
      const recorder = new MediaRecorder(stream);
      const state = { recorder, stream, discard: false };
      recording = state;
      const chunks = [];
      recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      recorder.onstop = async () => {
        if (state.discard || !chunks.length) return;
        const data = new FormData();
        const mime = recorder.mimeType || "audio/webm";
        const ext = mime.includes("ogg") ? "ogg" : mime.includes("mp4") ? "m4a" : "webm";
        data.append("file", new Blob(chunks, { type: mime }), "录音." + ext);
        data.append("lang", LOCAL_QA_LANGUAGES[locale]?.code || { "zh-CN": "zh", "yue-Hant-HK": "yue" }[locale]);
        try {
          const result = await api("/api/asr", { method: "POST", body: data });
          if (ticket !== generation) return;
          if (result.text) $(input).value = result.text;
          else toast("未识别到文字，请再试一次。");
        } catch (error) { if (ticket === generation) toast(error.message); }
      };
      recorder.start();
      $(note).textContent = "正在本地录音，再点麦克风提交识别。";
    } catch (error) {
      stream?.getTracks().forEach(track => track.stop());
      if (ticket === generation) {
        recording = null;
        reset();
        toast(error.message);
      }
    }
  }
  $(button).onclick = () => {
    if (recording) return stopLocal(false);
    if (recognition) return recognition.stop();
    const ticket = ++generation;
    $(bar).classList.add("show");
    $(button).classList.add("rec");
    $(note).textContent = "正在开启语音输入…";
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    const locale = $(language).value;
    if ((LOCAL_QA_LANGUAGES[locale] && locale !== "en-US") || !SpeechRecognition) return startLocal(ticket, locale);
    const speech = new SpeechRecognition();
    recognition = speech;
    speech.lang = locale;
    speech.onstart = () => { $(note).textContent = "正在聆听，再点麦克风结束。"; };
    speech.onresult = e => { if (ticket === generation) $(input).value = e.results[0][0].transcript; };
    let fallback = false;
    speech.onerror = e => {
      if (ticket !== generation) return;
      if (e.error === "network" || e.error === "service-not-allowed") {
        fallback = true;
        recognition = null;
        startLocal(ticket, locale);
      } else if (e.error !== "aborted") toast("语音识别失败：" + e.error);
    };
    speech.onend = () => {
      if (recognition === speech) recognition = null;
      if (!fallback && ticket === generation) reset();
    };
    try { speech.start(); }
    catch { recognition = null; startLocal(ticket, locale); }
  };
  $(cancel).onclick = () => {
    generation++;
    recognition?.abort();
    recognition = null;
    stopLocal(true);
    reset();
  };
}

bindVoice({ button: "btnSqMic", input: "sqInput", language: "sqVoiceLang", bar: "sqVoiceBar", note: "sqVoiceTxt", cancel: "btnSqCancelVoice" });


const CR = {
  id: window.tcmGuest.current(), room: "", rooms: [], messages: [], cursor: 0,
  selection: 0, invites: new Map(), drafts: new Map(), pending: false, notice: null, members: [], highlighted: null
};
const emptyChatDraft = { text: "", reply: null };

function currentChatDraft() {
  return CR.drafts.get(CR.room) || emptyChatDraft;
}

function renderChatDraft() {
  const { text, reply } = currentChatDraft();
  const input = $("crInput");
  if (input.value !== text) input.value = text;
  $("crReplyBar").classList.toggle("show", Boolean(reply));
  $("crReplyTxt").textContent = reply ? "引用：" + String(reply.q || reply.text).slice(0, 80) : "";
}

function updateChatDraft(text, reply = currentChatDraft().reply) {
  if (!CR.room) return;
  if (text || reply) CR.drafts.set(CR.room, { text, reply });
  else CR.drafts.delete(CR.room);
  renderChatDraft();
}

$("crInput").addEventListener("input", event => updateChatDraft(event.target.value));

function renderRooms() {
  const selected = CR.rooms.find(room => room.id === CR.room);
  $("crGuestName").textContent = "游客" + CR.id;
  $("crRoomTitle").textContent = selected?.name || "古籍研习聊天室";
  $("crRoomKind").textContent = selected ? (selected.kind === "official" ? "官方" : "自建") : "";
  $("crRoomKind").hidden = !selected;
  const unread = CR.rooms.reduce((n, room) => n + (room.id === CR.room ? 0 : room.unread || 0), 0);
  $("navChatCnt").textContent = unread;
  $("navChatCnt").hidden = !unread;
  for (const [kind, list, count] of [
    ["official", "crOfficialList", "crOfficialCnt"], ["guest", "crGuestList", "crGuestCnt"]
  ]) {
    const rooms = CR.rooms.filter(room => room.kind === kind);
    $(count).textContent = rooms.length;
    const markup = rooms.map(room => {
      const active = CR.room === room.id;
      const description = room.desc || room.topic;
      return '<button type="button" class="cr-room-item' + (active ? ' cur' : '') +
        '" data-room="' + esc(room.id) + '"' + (active ? ' aria-current="true"' : '') + '><span class="cr-room-top">' +
        '<span>' + esc(room.name) + '</span>' +
        (room.unread && !active ? '<span class="badge red">' + esc(room.unread) + "</span>" : "") +
        '</span>' + (description ? '<span class="cr-room-desc">' + esc(description) + '</span>' : '') + '</button>';
    }).join("") || '<p class="local-note">暂无房间</p>';
    if ($(list).innerHTML !== markup) $(list).innerHTML = markup;
  }
  $("btnCrSend").disabled = !selected || CR.pending;
  $("btnCrAskBot").disabled = !selected || CR.pending;
  $("btnCrExport").disabled = !selected;
  document.querySelectorAll("[data-chat-tool]").forEach(button => {
    button.disabled = !selected || (button.dataset.chatTool === "edit" && !CR.notice?.can_manage);
  });
}

function selectRoom(id) {
  if ($("crToolDialog").open) $("crToolDialog").close();
  CR.selection++;
  CR.room = id;
  syncAddress();
  CR.messages = [];
  CR.cursor = 0;
  CR.notice = null;
  CR.members = [];
  CR.highlighted = null;
  $("crNoticeBar").hidden = true;
  $("crMemberList").replaceChildren();
  $("crStatus").textContent = "";
  $("crMemberCnt").textContent = "0 在线";
  renderChatDraft();
  renderRooms();
  renderChatMessages(true);
}
for (const id of ["crOfficialList", "crGuestList"]) {
  $(id).onclick = e => {
    const button = e.target.closest("[data-room]");
    if (button && button.dataset.room !== CR.room) {
      selectRoom(button.dataset.room);
      refreshChat();
    }
  };
}

function renderChatMessages(scroll) {
  const stream = $("crStream");
  const bottom = stream.scrollHeight - stream.scrollTop - stream.clientHeight < 48;
  const saved = excerptStarKeys();
  stream.innerHTML = CR.messages.map(msg => {
    const bot = msg.kind === "qa";
    const answer = { text: msg.text, refused: msg.refused, sources: msg.cites || [] };
    const starKey = "chat:" + CR.room + ":" + msg.seq + ":" + (msg.at || 0);
    const clock = msg.at ? new Date(msg.at * 1000).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" }) : "";
    return '<article class="cr-msg' + (msg.id === CR.id ? " me" : "") + (bot ? " bot" : "") +
      (msg.seq === CR.highlighted ? " cr-search-hit" : "") + '" data-seq="' + esc(msg.seq) + '">' +
      '<div class="avatar" aria-hidden="true">' + (bot ? "醫" : "客") + '</div><div class="cr-body"><div class="cr-msg-hd"><b>' +
      esc(bot ? "古籍问答助手" : msg.name) + "</b><span>" + esc(clock) +
      '</span><button type="button" class="btn xs" data-reply>引用</button>' +
      (bot ? excerptStarButton(starKey, "助手回答", saved.has(starKey), "data-chat-star") : "") + '</div><div class="cr-bubble">' +
      (msg.reply ? '<p class="local-note">引用 ' + esc(msg.reply_name) + " · " + esc(msg.reply_text) + "</p>" : "") +
      (bot ? "<b>" + esc(msg.q) + "</b>" + renderAnswer(answer) : '<div class="answer-text">' + esc(msg.text) + "</div>") +
      (msg.annotation ? CollationDiscussion.card(msg.annotation, msg.annotation_event).outerHTML : "") +
      "</div></div></article>";
  }).join("") || '<p class="local-note cr-stream-empty">暂无消息，可以发一条开始讨论。</p>';
  if (scroll || bottom) stream.scrollTop = stream.scrollHeight;
}

$("crStream").onclick = e => {
  const article = e.target.closest("[data-seq]");
  if (!article) return;
  const msg = CR.messages.find(row => row.seq === +article.dataset.seq);
  if (!msg) return;
  const star = e.target.closest("[data-chat-star]");
  if (star && msg.kind === "qa") {
    captureQaAnswer(msg.q, { text: msg.text, sources: msg.cites || [] }, star.dataset.excerptStar, CR.room);
    return;
  }
  const cite = e.target.closest("[data-source], [data-capture-source]");
  if (cite) actOnAnswerSource(cite, msg.cites || []);
  if (e.target.closest("[data-reply]")) {
    updateChatDraft(currentChatDraft().text, msg);
    $("crInput").focus();
  }
};

$("btnCrCancelReply").onclick = () => updateChatDraft(currentChatDraft().text, null);

function renderInvites() {
  $("crInvites").innerHTML = [...CR.invites.values()].map(invite =>
    '<div class="local-note cr-invite"><b>' + esc(invite.name) + "</b> 邀请你加入 " + esc(invite.room_name) +
    '<div><button type="button" class="btn xs" data-action="accept" data-invite="' + esc(invite.id) +
    '">加入</button> <button type="button" class="btn xs" data-action="decline" data-invite="' + esc(invite.id) +
    '">拒绝</button></div></div>').join("");
}
$("crInvites").onclick = async e => {
  const button = e.target.closest("[data-invite]");
  const invite = CR.invites.get(button?.dataset.invite);
  if (!invite) return;
  const guest = CR.id;
  button.disabled = true;
  try {
    await post("/api/chat/invite/respond", { id: invite.id, me: guest, action: button.dataset.action });
    if (CR.id !== guest) return;
    CR.invites.delete(invite.id);
    renderInvites();
    if (button.dataset.action === "accept") {
      selectRoom(invite.room);
      refreshChat();
    }
  } catch (error) {
    toast(error.message);
    button.disabled = false;
  }
};

let chatRefresh = 0;
async function refreshChat() {
  if (S.view !== "chat") return;
  const ticket = ++chatRefresh;
  const initial = CR.selection;
  try {
    const data = await api(query("/api/rooms", { id: CR.id }));
    if (ticket !== chatRefresh || initial !== CR.selection || S.view !== "chat") return;
    CR.rooms = [...(data.official || []), ...(data.guest || [])];
    if (!CR.rooms.some(room => room.id === CR.room)) selectRoom(CR.rooms[0]?.id || "");
    renderRooms();
    if (!CR.room) return;
    const id = CR.room, selection = CR.selection;
    const params = { room: id, id: CR.id };
    const [snapshot, notice] = await Promise.all([
      api(query("/api/chat/messages", { ...params, since: CR.cursor })),
      api(query("/api/chat/notice", params))
    ]);
    if (ticket !== chatRefresh || selection !== CR.selection || S.view !== "chat") return;
    const restarted = snapshot.seq < CR.cursor;
    if (restarted) CR.messages = [];
    CR.cursor = snapshot.seq;
    if (snapshot.messages?.length || restarted) {
      CR.messages = snapshot.total ? [...CR.messages, ...snapshot.messages].slice(-snapshot.total) : [];
      renderChatMessages(false);
    }
    paintChatNotice(notice);
    CR.members = snapshot.members || [];
    refreshChatToolMembers();
    $("crMemberCnt").textContent = snapshot.online + " 在线";
    $("crMemberList").innerHTML = CR.members.map(member => {
      const role = { owner: "房主", admin: "管理员" }[member.role];
      const details = [member.id === CR.id && "我", role].filter(Boolean).join(" · ");
      return '<div class="cr-member"><div class="cr-person"><span class="cr-person-mark" aria-hidden="true">客</span>' +
        '<div class="cr-member-meta"><b>' + esc(member.name) + '</b>' +
        (details ? '<small>' + esc(details) + '</small>' : '') + '</div></div>' +
        '<span class="cr-presence' + (member.online ? ' online' : '') + '">' +
        (member.online ? "在线" : "离线") + "</span></div>";
    }).join("");
    if (snapshot.invites?.length) {
      snapshot.invites.forEach(invite => CR.invites.set(String(invite.id), invite));
      renderInvites();
    }
    $("crStatus").textContent = "";
  } catch (error) {
    if (ticket === chatRefresh && S.view === "chat") $("crStatus").textContent = "聊天室读取失败：" + error.message;
  }
}

let polling = false;
setInterval(async () => {
  if (S.view !== "chat" || document.hidden || polling) return;
  polling = true;
  try { await refreshChat(); } finally { polling = false; }
}, 3000);

async function sendChat(text, ask = false) {
  text = text.trim();
  const botPrefix = ["@古籍问答助手", "@古籍助手"].find(prefix => text.startsWith(prefix));
  if (botPrefix) {
    ask = true;
    text = text.slice(botPrefix.length).trim();
  }
  if (!text || !CR.room || CR.pending) return;
  const identity = { room: CR.room, id: CR.id };
  const drafts = CR.drafts;
  const draft = currentChatDraft();
  CR.pending = true;
  renderRooms();
  try {
    if (ask) await post("/api/chat/ask", { ...identity, question: text, mode: "fast" });
    else await post("/api/chat/send", { ...identity, text, reply: draft.reply?.seq });
    if (drafts.get(identity.room) === draft) {
      drafts.delete(identity.room);
      if (CR.drafts === drafts && CR.room === identity.room) renderChatDraft();
    }
    refreshChat();
  } catch (error) {
    toast("发送失败：" + error.message);
  } finally {
    CR.pending = false;
    renderRooms();
  }
}
bindSend("crInput", "btnCrSend", sendChat);
$("btnCrAskBot").onclick = () => {
  if (!$("crInput").value.trim()) {
    updateChatDraft("@古籍问答助手 ");
    return $("crInput").focus();
  }
  sendChat($("crInput").value, true);
};
$("btnCrExport").onclick = () => {
  if (CR.room) location.assign(query("/api/chat/export", { room: CR.room, id: CR.id }));
};
$("btnCrRename").onclick = event => {
  event.stopPropagation();
  window.tcmGuest.open();
};
$("umExistingForm").onsubmit = event => {
  event.preventDefault();
  const input = $("umExistingId");
  const id = input.value.trim();
  if (!/^\d{5}$/.test(id)) return;
  window.tcmGuest.switchTo(id);
  input.value = "";
  input.closest("details").open = false;
  $("umClose").focus();
};
document.addEventListener("tcm:guest", event => {
  const id = event.detail.id;
  if (id === CR.id) return;
  CR.id = id;
  CR.rooms = [];
  CR.invites.clear();
  CR.drafts = new Map();
  renderInvites();
  selectRoom(CR.room);
  refreshChat();
});
$("btnCrNewRoom").onclick = async () => {
  const name = prompt("新房间名称（2–20 字）")?.trim();
  if (!name) return;
  const guest = CR.id;
  $("btnCrNewRoom").disabled = true;
  try {
    const { room } = await post("/api/rooms", { name, owner: guest });
    if (CR.id !== guest) return;
    selectRoom(room.id);
    refreshChat();
  } catch (error) {
    toast("创建房间失败：" + error.message);
  } finally {
    $("btnCrNewRoom").disabled = false;
  }
};

$("btnDemoBar").onclick = () => {
  const open = $("demoBar").hidden;
  $("demoBar").hidden = !open;
  $("demoBar").classList.toggle("show", open);
  $("btnDemoBar").classList.toggle("active", open);
  $("btnDemoBar").setAttribute("aria-expanded", String(open));
};
$("demoBar").onclick = e => {
  const demo = e.target.closest("[data-demo]")?.dataset.demo;
  const question = "桂枝汤由哪些药材组成？";
  if (demo === "table" || demo === "audit") {
    switchView("recognize");
    window.recognitionLayout?.reveal("results");
    switchStructTab(demo);
    $("viewRecognize").querySelector(".col-struct").scrollIntoView({ block: "nearest" });
  } else if (demo === "citation" || demo === "refusal") {
    switchView("smartqa");
    $("sqInput").value = demo === "citation" ? question : "这个方子能治好我的失眠吗？该吃多少？";
    $("sqInput").focus();
  } else if (demo === "expert") {
    switchView("smartqa");
    setMode("expert");
    $("sqInput").value = question;
    $("sqInput").focus();
  } else if (demo === "chat") {
    if (!CR.room) selectRoom("o-peiwu");
    switchView("chat");
    if (!currentChatDraft().text) updateChatDraft("@古籍问答助手 " + question);
    $("crInput").focus();
  }
};

// Book snapshots are keyed and versioned independently so stale requests cannot repopulate them.
const knowledgeCache = new Map(), knowledgeGeneration = new Map(), knowledgeRequests = new Map();

function requestKnowledge(id, generation) {
  if (knowledgeCache.has(id)) return Promise.resolve(knowledgeCache.get(id));
  const existing = knowledgeRequests.get(id);
  if (existing?.generation === generation) return existing.promise;
  const request = {generation};
  request.promise = api('/api/books/' + encodeURIComponent(id) + '/knowledge').then(data => {
    if ((knowledgeGeneration.get(id) || 0) !== generation) return null;
    knowledgeCache.set(id, data);
    return data;
  }).finally(() => {
    if (knowledgeRequests.get(id) === request) knowledgeRequests.delete(id);
  });
  knowledgeRequests.set(id, request);
  return request.promise;
}
// Writes for one book are serialized; external invalidation wins over an in-flight response.
const curationWrites = new Map();
function updateCurationHeader(data) {
  const stats = data?.stats;
  $('knowledgeCurationSummary').textContent = stats ? '已核定 ' + (stats.curated_count || 0) + ' 项 · 待核 ' + (stats.pending_review_count || 0) + ' 项' : '';
  $('knowledgeCurationOpen').disabled = !data;
  const stale = stats?.stale_curation_count || 0;
  $('knowledgeCurationStale').hidden = !stale;
  $('knowledgeCurationStale').textContent = stale ? '有 ' + stale + ' 条历史校对因页面重跑/变动失效，请复核' : '';
}
function curationDescription(record) {
  const payload = record.payload || {};
  if (record.kind === 'formula_field_edit') return (payload.original_value || '（空）') + ' → ' + (payload.curated_value || '（空）');
  const actions = {confirm: '确认续接', dismiss: record.kind === 'continuation_link' ? '不予续接' : '排除待核事项', assign: '指定主体', coexist: '并存', prefer_entry: '优先条目'};
  const action = actions[payload.action || payload.verdict] || payload.action || payload.verdict || '—';
  return action + (payload.subject_name ? '：' + payload.subject_name : '') + (payload.preferred_entry_id ? '：' + payload.preferred_entry_id : '');
}
function renderCurationRecords(data) {
  const kinds = {formula_field_edit: '方剂字段', continuation_link: '跨页续接', unresolved_resolve: '待核事项', conflict_note: '冲突核定'};
  const statuses = {active: '生效', stale: '已失效', revoked: '已撤销'};
  const records = Array.isArray(data?.curations) ? data.curations : [];
  $('curationRecords').innerHTML = records.map(record => '<article class="curation-record"><b>' + esc(kinds[record.kind] || record.kind || '核定') + '</b> · ' + esc(statuses[record.status] || record.status || '未知') +
    '<p>' + esc(curationDescription(record)) + '</p><p class="curation-meta">时间：' + esc(record.updated_at || record.created_at || '—') + ' · 备注：' + esc(record.note || '—') + '</p>' +
    (record.status === 'active' ? '<button type="button" class="btn xs" data-revoke-curation="' + esc(record.curation_id) + '">撤销还原</button>' : '') + '</article>').join('') || '<p class="local-note">本书暂无校对记录。</p>';
}
function refreshCurationViews(id, data) {
  if (S.bookId !== id) return;
  if (!$('bookKnowledge').hidden && $('knowledgeArchive').open) renderKnowledge(data);
  if ($('curationDialog').open) renderCurationRecords(data);
}
function writeBookCuration(id, request, success, failure) {
  const previous = curationWrites.get(id) || Promise.resolve();
  const operation = previous.catch(() => {}).then(async () => {
    const generation = (knowledgeGeneration.get(id) || 0) + 1;
    knowledgeGeneration.set(id, generation);
    knowledgeCache.delete(id);
    try {
      const result = await request();
      if (!result.knowledge || result.knowledge.book?.book_id !== id) throw new Error('服务未返回当前书籍的知识数据');
      if ((knowledgeGeneration.get(id) || 0) === generation) {
        knowledgeGeneration.set(id, generation + 1);
        knowledgeCache.set(id, result.knowledge);
        refreshCurationViews(id, result.knowledge);
        invalidateGraph(id);
      } else {
        knowledgeGeneration.set(id, (knowledgeGeneration.get(id) || 0) + 1);
        knowledgeCache.delete(id);
        if (S.bookId === id) await loadKnowledge(id);
        invalidateGraph(id);
      }
      toast(success);
      return result;
    } catch (error) {
      if ((knowledgeGeneration.get(id) || 0) === generation) {
        knowledgeGeneration.set(id, generation + 1);
        knowledgeCache.delete(id);
        if (S.bookId === id) loadKnowledge(id);
        invalidateGraph(id);
      }
      toast(failure + '：' + error.message);
      throw error;
    }
  });
  curationWrites.set(id, operation);
  operation.finally(() => { if (curationWrites.get(id) === operation) curationWrites.delete(id); }).catch(() => {});
  return operation;
}
function submitBookCuration(bookId, body) {
  const success = body.kind === 'unresolved_resolve' && body.payload?.action === 'assign' ? '已归属至《' + body.payload.subject_name + '》并更新全书图谱' : '核定已保存。';
  return writeBookCuration(bookId, () => post('/api/books/' + encodeURIComponent(bookId) + '/curations', body), success, '核定保存失败');
}
function revokeBookCuration(bookId, curationId) {
  return writeBookCuration(bookId, () => api('/api/books/' + encodeURIComponent(bookId) + '/curations/' + encodeURIComponent(curationId), {method: 'DELETE'}), '核定已撤销并还原。', '撤销核定失败');
}
window.workbenchCurations = { submitBookCuration, revokeBookCuration };
$('knowledgeCurationOpen').onclick = () => {
  const data = knowledgeCache.get(S.bookId);
  if (!data) return;
  renderCurationRecords(data);
  $('curationDialog').showModal();
};
$('curationDialogClose').onclick = () => $('curationDialog').close();
$('curationRecords').onclick = async e => {
  const button = e.target.closest('[data-revoke-curation]');
  if (!button) return;
  const id = S.bookId;
  button.disabled = true;
  try { await revokeBookCuration(id, button.dataset.revokeCuration); }
  catch (_) { if (button.isConnected) button.disabled = false; }
};
function evidenceHTML(items) {
  if (!Array.isArray(items) || !items.length) return '<span class="local-note"> 暂无出处</span>';
  return items.map(source => {
    const book = source.book_id ? S.books.find(item => item.book_id === source.book_id) : null;
    const where = source.page_no === 0 ? '散页' + (source.page_id ? ' · ' + source.page_id : '') :
      source.page_no != null ? (book ? book.title + ' · ' : '') + '第 ' + source.page_no + ' 页' : (source.page_id || '未知页');
    const location = validBox(source.bbox) ? '可定位' : '仅可打开页（无坐标）';
    const demo = source.is_demo === true || source.page_is_demo === true || source.record_is_demo === true;
    return ' <button type="button" class="loc-link" data-citation="' + esc(JSON.stringify(source)) + '">' + esc(where + (demo ? ' · 示例' : '') + ' · ' + location + (source.scope === 'context' ? ' · 上下文' : '') + (source.quote ? ' · ' + source.quote : '')) + '</button>';
  }).join('');
}
document.addEventListener('click', e => {
  const button = e.target.closest('[data-citation]');
  if (button) jumpToCitation(JSON.parse(button.dataset.citation));
});
// Action objects stay in memory; only escaped indexes and display text enter the markup.
let knowledgeActions = [];
let knowledgeEditAction = null;
const knowledgeOpen = new Map();
function knowledgeAction(action) { return knowledgeActions.push(action) - 1; }
function revokeHTML(id, label = '撤销') {
  return id ? '<button type="button" class="btn xs" data-knowledge-action="' + knowledgeAction({type: 'revoke', id}) + '">' + esc(label) + '</button>' : '';
}
function fieldHTML(label, field, entry, path, pageId) {
  field = field || {};
  const evidence = (field.evidences || []).find(ev => ev.page_id === pageId && validBox(ev.bbox));
  const editable = entry && entry.entry_id && pageId && evidence;
  const edit = editable ? '<button type="button" class="btn xs" data-knowledge-action="' + knowledgeAction({type: 'field', field, entry, path, pageId, evidence}) + '">校对</button>' : '';
  return '<div><b>' + esc(label) + '：</b>' + esc(field.value || '—') + (field.status ? '（' + esc(field.status) + '）' : '') +
    (field.curated ? ' <span class="knowledge-badge">人工核定</span> <span class="knowledge-original">原：' + esc(field.raw_ocr_value ?? '') + '</span> ' + revokeHTML(field.curation_id, '一键还原原文') : '') +
    evidenceHTML(field.evidences) + ' ' + edit + '</div>';
}
function summarizeBookUsage(formulas, normalizeName = name => name.normalize('NFKC').trim()) {
  const herbs = new Map(), pairs = new Map();
  const compare = (a, b) => a < b ? -1 : a > b ? 1 : 0;
  const placeholder = /^(?:待核|未载|原文未载|缺载|未识别)(?:\s*[（(].*[）)])?$/;

  for (const group of formulas || []) {
    for (const entry of group.entries || []) {
      const id = entry.entry_id;
      if (id == null || id === '') continue;
      const keys = new Set();
      for (const row of entry.composition || []) {
        const field = row.herb;
        if (!field || (field.status !== '已识别' && field.status !== '人工核定' && field.curated !== true) || typeof field.value !== 'string') continue;
        const name = field.value.trim();
        if (!name || placeholder.test(name.normalize('NFKC'))) continue;
        const key = normalizeName(name);
        if (typeof key !== 'string' || !key.trim() || placeholder.test(key.normalize('NFKC').trim())) continue;
        keys.add(key);
        if (!herbs.has(key)) herbs.set(key, {name, entryIds: new Set()});
        const herb = herbs.get(key);
        if (compare(name, herb.name) < 0) herb.name = name;
        herb.entryIds.add(id);
      }
      // 仅在当前方条内生成药对，重复条目通过条目 ID 去重。
      const ordered = [...keys].sort(compare);
      for (let i = 0; i < ordered.length; i++) {
        for (let j = i + 1; j < ordered.length; j++) {
          const pairKey = JSON.stringify([ordered[i], ordered[j]]);
          if (!pairs.has(pairKey)) pairs.set(pairKey, {keys: [ordered[i], ordered[j]], entryIds: new Set()});
          pairs.get(pairKey).entryIds.add(id);
        }
      }
    }
  }

  const topHerbs = [...herbs].map(([key, item]) => ({key, name: item.name, count: item.entryIds.size, entryIds: item.entryIds}))
    .sort((a, b) => b.count - a.count || compare(a.name, b.name) || compare(a.key, b.key)).slice(0, 10);
  const topPairs = [...pairs.values()].map(item => ({
    keys: item.keys, names: item.keys.map(key => herbs.get(key).name),
    count: item.entryIds.size, entryIds: item.entryIds
  })).sort((a, b) => b.count - a.count || compare(a.names[0], b.names[0]) || compare(a.names[1], b.names[1]) ||
    compare(a.keys[0], b.keys[0]) || compare(a.keys[1], b.keys[1])).slice(0, 8);
  return {herbs: topHerbs, pairs: topPairs, herbIndex: herbs, pairIndex: pairs};
}

function compositionHTML(rows, entry) {
  return (rows || []).map((row, i) => {
    const origin = entry ? {entry_id: row.source_entry_id || entry.entry_id} : null;
    const page = row.source_page_id || entry?.page_id;
    const index = Number.isInteger(row.source_row_index) ? row.source_row_index : i;
    const path = key => 'composition[' + index + '].' + key;
    const qualifier = row.qualifier_field || row._qualifier_field || (row.qualifier ? {value: row.qualifier, evidences: row.qualifier_evidences} : null);
    return '<div class="audit-card" data-composition-row>' + fieldHTML('药材', row.herb, origin, path('herb'), page) + fieldHTML('剂量', row.dose, origin, path('dose'), page) + fieldHTML('炮制', row.processing, origin, path('processing'), page) +
      (qualifier ? fieldHTML('限定', qualifier, origin, path('qualifier'), page) : '') + '</div>';
  }).join('') || '<p class="local-note">暂无配伍</p>';
}
function conflictControls(item) {
  if (!item.conflict_key || !item.page_ids?.length) return '';
  const saved = item.curation_verdict ? '<div><span class="knowledge-badge">已存批注</span> ' + esc(item.curation_verdict === 'coexist' ? '并存' : '优先条目：' + (item.preferred_entry_id || '')) + ' · ' + esc(item.curation_note || '无备注') + ' ' + revokeHTML(item.curation_id) + '</div>' : '';
  return saved + '<div class="knowledge-controls"><button type="button" class="btn xs" data-knowledge-action="' + knowledgeAction({type: 'conflict', item}) + '">添加考据批注</button></div>';
}
function differenceHTML(diff) {
  const sets = diff.compositions || (diff.rows ? [diff.rows] : []);
  return '<details data-knowledge-difference><summary>' + esc((diff.formula_name || '') + ' 配伍差异 · ' + (diff.type || '')) + '</summary>' +
    sets.map((rows, i) => '<div><b>记录 ' + (i + 1) + '</b>' + compositionHTML(rows) + '</div>').join('') + evidenceHTML(diff.evidences) + conflictControls(diff) + '</details>';
}
let usageSelection = null;
const usageCache = new WeakMap();
function bookUsage(data) {
  let cached = usageCache.get(data);
  if (!cached || cached.mapping !== usageMapping) {
    cached = {mapping: usageMapping, usage: summarizeBookUsage(data.formulas, KnowledgeExplorer.normalizer(usageMapping))};
    usageCache.set(data, cached);
  }
  return cached.usage;
}
function renderUsage(data) {
  const usage = bookUsage(data);
  const norm = KnowledgeExplorer.normalizer(usageMapping);
  const selectedKeys = usageSelection?.names.map(norm).sort();
  const selectedKey = selectedKeys && (selectedKeys.length === 1 ? selectedKeys[0] : JSON.stringify(selectedKeys));
  const matches = usageSelection ? (selectedKeys.length === 1 ? usage.herbIndex.get(selectedKey) : usage.pairIndex.get(selectedKey))?.entryIds || new Set() : null;
  const renderList = (id, items, kind) => {
    $(id).innerHTML = items.map((item, index) => {
      const key = kind === 'herb' ? item.key : JSON.stringify(item.keys);
      const label = kind === 'herb' ? item.name : item.names.join(' + ');
      return '<button type="button" data-usage-kind="' + kind + '" data-usage-index="' + index + '" aria-pressed="' + String(!!usageSelection && selectedKey === key) + '">' + esc(label) + ' · ' + item.count + ' 方条</button>';
    }).join('') || '<span class="usage-empty">暂无统计</span>';
  };
  renderList('knowledgeHerbRanking', usage.herbs, 'herb');
  renderList('knowledgePairRanking', usage.pairs, 'pair');
  $('knowledgeRankingFilter').hidden = !usageSelection;
  $('knowledgeRankingStatus').textContent = usageSelection ? '筛选：' + usageSelection.names.join(' + ') + ' · 匹配 ' + matches.size + ' 方条' : '';
  return matches;
}
$('knowledgeRankings').addEventListener('click', e => {
  const button = e.target.closest('[data-usage-kind]');
  const data = knowledgeCache.get(S.bookId);
  if (!button || !data) return;
  const usage = bookUsage(data), kind = button.dataset.usageKind;
  const item = (kind === 'herb' ? usage.herbs : usage.pairs)[Number(button.dataset.usageIndex)];
  if (!item) return;
  usageSelection = {names: kind === 'herb' ? [item.name] : [...item.names]};
  $('knowledgeFilter').value = '';
  renderKnowledge(data);
  $(kind === 'herb' ? 'knowledgeHerbRanking' : 'knowledgePairRanking').querySelector('[data-usage-index="' + button.dataset.usageIndex + '"]')?.focus();
});
$('knowledgeRankingClear').onclick = () => {
  usageSelection = null;
  const data = knowledgeCache.get(S.bookId);
  if (data) renderKnowledge(data);
};
const bookExtractStates = new Map();
function updateBookExtractControls(data) {
  const state = bookExtractStates.get(S.bookId) || {};
  const count = data?.stats?.page_count ?? S.pages.length;
  const busy = !!state.running;
  $('btnBookReview').disabled = busy || count < 2;
  $('btnBookText').disabled = busy || !count;
  $('btnBookReview').textContent = state.running === 'review' ? '正在逐页核对原图…' : '整书 OCR 二审（可选）';
  $('btnBookRetryFailed').hidden = !(state.failedIds || []).length;
  $('btnBookRetryFailed').disabled = busy;
  $('bookWorkflowNote').textContent = count < 2 ? '整书 OCR 二审至少需要两页，也可在当前页人工校勘。' :
    '可用视觉模型逐页核对疑字，也可在当前页进行人工校勘。语义分析只读取已保存的最新正文。';
  $('bookExtractSummary').hidden = !state.message;
  $('bookExtractSummary').textContent = state.message || '';
}
async function reviewBookOcr(retry = false) {
  const id = S.bookId;
  if (!id) return;
  const state = bookExtractStates.get(id) || {};
  if (state.running || (retry && !state.failedIds?.length)) return;
  state.running = 'review'; state.message = ''; bookExtractStates.set(id, state);
  updateBookExtractControls(knowledgeCache.get(id));
  try {
    const url = '/api/books/' + encodeURIComponent(id);
    const result = await post(url + '/ocr-review', retry ? {page_ids: state.failedIds} : {});
    state.failedIds = result.failed_page_ids;
    state.message = '已复核 ' + result.reviewed.length + ' 页，待人工确认 ' + result.pending_manual_review + ' 处。' +
      result.failed.map(x => '第 ' + x.page_no + ' 页未完成，' + x.reason).join(' ');
    if (S.bookId === id) for (const page of S.pages) S.cachedPages.delete(page.page_id);
    window.dispatchEvent(new CustomEvent('workbench:book-changed', {detail: {bookId: id}}));
    if (S.bookId === id) await refreshCurrentBook();
    if (S.pageId && curPage().book_id === id) await selectPage(S.pageId);
  } catch (error) {
    state.message = '整书二审未完成。' + error.message;
  } finally {
    state.running = ''; if (S.bookId === id) updateBookExtractControls(knowledgeCache.get(id));
  }
}
$('btnBookReview').onclick = () => reviewBookOcr();
$('btnBookRetryFailed').onclick = () => reviewBookOcr(true);
$('btnBookText').onclick = async () => {
  const id = S.bookId, panel = $('bookTextPreview');
  if (!panel.hidden) { panel.hidden = true; return; }
  try {
    const data = await api('/api/books/' + encodeURIComponent(id) + '/text');
    if (S.bookId !== id) return;
    panel.innerHTML = data.pages.map(p => '<details><summary>第 ' + esc(p.page_no) + ' 页 · 正文 v' +
      esc(p.content_version) + '</summary>' + p.lines.map(line => '<div>' +
      evidenceHTML([{...line, page_id: p.page_id, page_no: p.page_no, book_id: id}]) + esc(line.text) +
      '</div>').join('') + '</details>').join('');
    panel.hidden = false;
  } catch (error) { toast(error.message); }
};

function renderKnowledge(data) {
  if ($('bookTextPreview').dataset.bookId !== S.bookId) {
    $('bookTextPreview').hidden = true;
    $('bookTextPreview').dataset.bookId = S.bookId;
  }
  updateBookExtractControls(data);
  const container = $('knowledgeContent');
  if (container.dataset.bookId) container.querySelectorAll('[data-open-key]').forEach(el => knowledgeOpen.set(container.dataset.bookId + ':' + el.dataset.openKey, el.open));
  container.dataset.bookId = S.bookId;
  knowledgeActions = [];
  updateCurationHeader(data);
  if ($('curationDialog').open) renderCurationRecords(data);
  const rankingMatches = renderUsage(data);
  const term = $('knowledgeFilter').value.trim().toLocaleLowerCase();
  const match = text => !term || String(text || '').toLocaleLowerCase().includes(term);
  const formulas = (data.formulas || []).map(group => {
    const openKey = (group.entries || [])[0]?.entry_id || group.name || '';
    if (!rankingMatches) {
      const text = [group.name, ...(group.aliases || []), ...(group.entries || []).flatMap(e => (e.composition || []).map(r => r.herb?.value))].join(' ');
      return match(text) ? {group, openKey} : null;
    }
    const entries = (group.entries || []).filter(entry => rankingMatches.has(entry.entry_id));
    if (!entries.length) return null;
    const visibleIds = new Set(entries.map(entry => entry.entry_id));
    const differences = (group.differences || []).filter(difference =>
      difference.entry_ids?.length && difference.entry_ids.every(id => visibleIds.has(id)));
    return {group: {...group, entries, differences, has_conflict: differences.length > 0}, openKey};
  }).filter(Boolean);
  const entities = (data.entities || []).filter(item => match([item.name, ...(item.aliases || [])].join(' ')));
  const subjects = [];
  (data.entities || []).filter(e => ['方剂', '药材'].includes(e.type)).forEach(e => [e.name, ...(e.aliases || [])].filter(Boolean).forEach(name => subjects.push({name, type: e.type})));
  (data.formulas || []).filter(g => g.name).forEach(g => subjects.push({name: g.name, type: '方剂'}));
  const unresolved = data.unresolved || {};
  $('knowledgeStatus').textContent = (data.book?.title || '当前书籍') + ' · 方剂 ' + (data.formulas || []).length + ' 组 · 实体 ' + (data.entities || []).length + ' 项 · 待生成 ' + (data.stats?.pending_generate_count || 0) + ' 页 · 待更新 ' + (data.stats?.pending_update_count || 0) + ' 页';
  container.innerHTML = '<h3>方剂</h3>' + (formulas.map(({group, openKey}) => '<details data-formula-group data-open-key="' + esc('group:' + openKey) + '"><summary>' + esc(group.name || '未命名方剂') + ' · 别名：' + esc((group.aliases || []).join('、') || '—') + ' · ' + (group.entries || []).length + ' 条' + (group.has_conflict ? ' · 存在差异' : '') + '</summary>' +
    (group.entries || []).map(entry => '<details data-formula-entry data-open-key="' + esc('entry:' + entry.entry_id) + '"><summary>' + esc((entry.name?.value || group.name || '未命名') + ' · 第 ' + (entry.page_no ?? '?') + ' 页 · ' + (entry.status || '')) + (entry.is_stale ? ' <span class="knowledge-badge">' + esc(entry.extraction_state === 'content_stale' ? `过期（基于 v${entry.extracted_content_version}，最新 v${entry.content_version}）` : entry.extraction_state === 'dependency_stale' ? '前页依赖已变化' : '过期') + '</span>' : '') + '</summary>' + fieldHTML('方名', entry.name, entry, 'name', entry.page_id) + evidenceHTML(entry.evidences) + compositionHTML(entry.composition, entry) +
      (entry.facts || []).map(f => '<div><b>' + esc(f.relation) + '：</b>' + esc(f.value) + (f.qualifier ? '（' + esc(f.qualifier) + '）' : '') + evidenceHTML(f.evidences) + evidenceHTML(f.subject_evidences) + evidenceHTML(f.condition_evidences) + '</div>').join('') + '</details>').join('') + (group.differences || []).map(differenceHTML).join('') + '</details>').join('') || '<p>没有匹配的方剂。</p>') +
    '<h3>实体</h3>' + (entities.map(item => '<details data-knowledge-entity><summary>' + esc(item.name + ' · ' + item.type + ' · 别名：' + (item.aliases || []).join('、')) + '</summary>' + evidenceHTML(item.evidences) + '</details>').join('') || '<p>没有匹配的实体。</p>') +
    '<h3>待核查</h3>' + (unresolved.audits || []).map(item => {
      const options = subjects.filter((v, i, a) => a.findIndex(x => x.name === v.name && x.type === v.type) === i);
      const action = knowledgeAction({type: 'audit', item, subjects: options});
      return '<div class="audit-card" data-knowledge-audit><b>' + esc([item.relation, item.tail, item.reason].filter(Boolean).join(' · ') || '待核查') + '</b><div>' + esc(item.quote || '') + '</div>' + evidenceHTML(item.evidences) +
        (item.curation_status ? '<div><span class="knowledge-badge">' + esc(item.curation_status) + '</span> ' + esc(item.subject_name || '') + ' ' + revokeHTML(item.curation_id) + '</div>' :
        '<div class="knowledge-controls"><input list="audit-subject-' + action + '" placeholder="输入本书方剂或药材" data-audit-subject><datalist id="audit-subject-' + action + '">' + options.map(o => '<option value="' + esc(o.type + '：' + o.name) + '"></option>').join('') + '</datalist><button type="button" class="btn xs" data-knowledge-action="' + action + '" data-choice="assign">确认归属</button><button type="button" class="btn xs" data-knowledge-action="' + action + '" data-choice="dismiss">忽略</button></div>') + '</div>';
    }).join('') + (unresolved.formula_differences || []).map(differenceHTML).join('') + (unresolved.graph_conflicts || []).map(item => '<div class="audit-card" data-graph-conflict>' + esc([item.head, item.relation, item.tails, item.qualifier].filter(Boolean).join(' · ')) + evidenceHTML(item.evidences) + compositionHTML(item.rows) + conflictControls(item) + '</div>').join('') +
    '<h3>疑似续方</h3>' + ((data.cross_page_hints || []).map(hint => {
      const targets = (hint.target_entries || []).filter(e => e.entry_id), sources = (hint.source_candidates || []).filter(e => e.entry_id);
      const action = knowledgeAction({type: 'continuation', hint});
      const options = entries => entries.map(e => '<option value="' + esc(e.entry_id) + '">' + esc((e.name?.value || '无名方') + ' · ' + (e.composition || []).map(r => r.herb?.value).filter(Boolean).join('、')) + '</option>').join('');
      return '<div class="audit-card" data-cross-page-hint><b>疑似续方</b> ' + esc((hint.reasons || []).join('；')) + '<div>前页：' + evidenceHTML(hint.previous_evidences) + '</div><div>后页：' + evidenceHTML(hint.next_evidences) + '</div>' +
        (hint.curation_id ? '<div><span class="knowledge-badge">' + esc(hint.status || '已处理') + '</span> ' + revokeHTML(hint.curation_id) + '</div>' : '<div class="knowledge-controls">' +
          (targets.length && sources.length ? '<label>上页方剂 <select data-target-entry>' + options(targets) + '</select></label><label>下页来源项 <select data-source-entry>' + options(sources) + '</select></label><button type="button" class="btn xs" data-knowledge-action="' + action + '" data-choice="confirm">确认续接至上页方剂</button>' : '<span class="local-note">' + (!targets.length ? '上页没有可核准的方剂目标' : '下页没有可核准的来源项') + '</span>') +
          '<button type="button" class="btn xs" data-knowledge-action="' + action + '" data-choice="dismiss">非续方（忽略）</button></div>') + '</div>';
    }).join('') || '<p>暂无疑似续方。</p>');
  container.querySelectorAll('[data-open-key]').forEach(el => { el.open = !!knowledgeOpen.get(S.bookId + ':' + el.dataset.openKey); });
}
$('knowledgeContent').addEventListener('click', async e => {
  const button = e.target.closest('[data-knowledge-action]');
  if (!button) return;
  const action = knowledgeActions[Number(button.dataset.knowledgeAction)], bookId = S.bookId;
  if (!action) return;
  if (action.type === 'field' || action.type === 'conflict') {
    knowledgeEditAction = {...action, bookId};
    $('knowledgeEditTitle').textContent = action.type === 'field' ? '校对字段' : '添加考据批注';
    if (action.type === 'field') {
      const ev = action.evidence;
      $('knowledgeEditFields').innerHTML = '<p>原页：' + esc(ev.page_no != null ? '第 ' + ev.page_no + ' 页' : ev.page_id) + '</p><p>原 OCR 引文：' + esc(ev.quote || action.field.raw_ocr_value || action.field.value || '—') + '</p><label>修订输入<input name="value" required value="' + esc(action.field.value || '') + '"></label><label>备注（可选）<textarea name="note"></textarea></label>';
    } else {
      const item = action.item, ids = item.entry_ids || (item.entry_id ? [item.entry_id] : []);
      $('knowledgeEditFields').innerHTML = '<label>结论<select name="verdict"><option value="coexist">并存</option>' + (ids.length ? '<option value="prefer_entry">优先条目</option>' : '') + '</select></label>' + (ids.length ? '<label>条目<select name="entry">' + ids.map(id => '<option value="' + esc(id) + '">' + esc(id) + '</option>').join('') + '</select></label>' : '') + '<label>备注<textarea name="note">' + esc(item.curation_note || '') + '</textarea></label>';
    }
    $('knowledgeEditDialog').showModal();
    return;
  }
  let body;
  if (action.type === 'continuation') {
    const h = action.hint, card = button.closest('[data-cross-page-hint]');
    const payload = {action: button.dataset.choice, previous_page_id: h.previous_page_id, next_page_id: h.next_page_id};
    if (payload.action === 'confirm') { payload.target_entry_id = card.querySelector('[data-target-entry]').value; payload.source_entry_id = card.querySelector('[data-source-entry]').value; }
    body = {kind: 'continuation_link', target_key: h.target_key, page_ids: [h.previous_page_id, h.next_page_id], payload};
  } else if (action.type === 'audit') {
    const item = action.item, payload = {action: button.dataset.choice};
    if (item.fingerprint) payload.audit_fingerprint = item.fingerprint;
    if (item.line_id) payload.line_id = item.line_id;
    if (item.relation) payload.relation = item.relation;
    if (item.tail) payload.tail = item.tail;
    if (payload.action === 'assign') {
      const input = button.closest('[data-knowledge-audit]').querySelector('[data-audit-subject]');
      const subject = action.subjects.find(s => s.type + '：' + s.name === input.value.trim());
      if (!subject) { input.setCustomValidity('请选择本书中的方剂或药材'); input.reportValidity(); input.setCustomValidity(''); return; }
      payload.subject_name = subject.name; payload.subject_type = subject.type;
    }
    body = {kind: 'unresolved_resolve', target_key: item.target_key, page_ids: [item.page_id], payload};
  }
  button.disabled = true;
  try { if (action.type === 'revoke') await window.workbenchCurations.revokeBookCuration(bookId, action.id); else await window.workbenchCurations.submitBookCuration(bookId, body); }
  catch (_) { if (button.isConnected) button.disabled = false; }
});
$('knowledgeEditClose').onclick = () => $('knowledgeEditDialog').close();
$('knowledgeEditForm').onsubmit = async e => {
  e.preventDefault();
  const action = knowledgeEditAction;
  if (!action || action.bookId !== S.bookId) return;
  const form = e.currentTarget, values = new FormData(form), note = String(values.get('note') || '');
  let body;
  if (action.type === 'field') {
    const value = String(values.get('value') || '').trim();
    if (!value) { form.elements.value.setCustomValidity('请输入修订值'); form.elements.value.reportValidity(); form.elements.value.setCustomValidity(''); return; }
    const curations = knowledgeCache.get(action.bookId)?.curations;
    const existing = action.field.curation_id && Array.isArray(curations) ? curations.find(record => record.curation_id === action.field.curation_id && record.status === 'active') : null;
    body = {kind: 'formula_field_edit', target_key: existing ? existing.target_key : 'field:' + JSON.stringify([action.pageId, action.entry.entry_id, action.path]), page_ids: [action.pageId], payload: {entry_id: action.entry.entry_id, field: action.path, original_value: action.field.raw_ocr_value ?? action.field.value ?? '', curated_value: value}, note};
  } else {
    const item = action.item, verdict = values.get('verdict');
    const payload = {verdict};
    if (verdict === 'prefer_entry') payload.preferred_entry_id = values.get('entry');
    body = {kind: 'conflict_note', target_key: item.conflict_key, page_ids: item.page_ids, payload, note};
  }
  const submit = form.querySelector('[type="submit"]'); submit.disabled = true;
  try { await window.workbenchCurations.submitBookCuration(action.bookId, body); $('knowledgeEditDialog').close(); }
  catch (_) {} finally { submit.disabled = false; }
};
async function loadKnowledge(id = S.bookId) {
  if (id === S.bookId && $('knowledgeContent').dataset.bookId !== id) {
    $('bookTextPreview').hidden = true;
    updateBookExtractControls(null);
  }
  if (!id) { updateCurationHeader(null); $('knowledgeStatus').textContent = '请选择书籍以查看全书知识。'; $('knowledgeContent').replaceChildren(); return; }
  const container = $('knowledgeContent');
  if (container.dataset.bookId && container.dataset.bookId !== id) {
    container.querySelectorAll('[data-open-key]').forEach(el => knowledgeOpen.set(container.dataset.bookId + ':' + el.dataset.openKey, el.open));
    container.replaceChildren();
    container.dataset.bookId = '';
  }
  requestSearchMapping().then(mapping => {
    if (mapping && S.bookId === id && !$('bookKnowledge').hidden) {
      const data = knowledgeCache.get(id);
      if (data) renderKnowledge(data);
    }
  });
  const generation = knowledgeGeneration.get(id) || 0;
  if (knowledgeCache.has(id)) { if (S.bookId === id && !$("bookKnowledge").hidden) renderKnowledge(knowledgeCache.get(id)); return; }
  if (S.bookId === id && !$('bookKnowledge').hidden) { updateCurationHeader(null); $('knowledgeStatus').textContent = '正在读取全书知识…'; }
  try {
    const data = await requestKnowledge(id, generation);
    if (data && S.bookId === id && !$('bookKnowledge').hidden) renderKnowledge(data);
  } catch (error) {
    if ((knowledgeGeneration.get(id) || 0) === generation && S.bookId === id && !$('bookKnowledge').hidden) $('knowledgeStatus').textContent = '全书知识读取失败：' + error.message;
  }
}
function setKnowledgeMode(book) {
  $('currentPageResults').style.display = book ? 'none' : 'contents';
  $('bookKnowledge').hidden = !book;
  $('scopeLabel').textContent = book ? "全书 ▾" : "本页 ▾";
  $("knowledgeModeTabs").querySelector(".struct-tabs").hidden = book;
  $("pageTools").hidden = book;
  if (book) window.recognitionLayout?.reveal("results");
  $('modePage').classList.toggle('active', !book); $('modeBook').classList.toggle('active', book);
  if (book && $('knowledgeArchive').open) loadKnowledge();
  if (!book) $('knowledgeArchive').open = false;
  syncAddress();
  return window.SemanticWorkbench?.enter();
}
$('modePage').onclick = () => setKnowledgeMode(false);
$('openBookKnowledge').onclick = $('modeBook').onclick = () => setKnowledgeMode(true);
$('knowledgeArchive').ontoggle = () => {
  if ($('knowledgeArchive').open && !$('bookKnowledge').hidden) loadKnowledge();
};
$('knowledgeFilter').oninput = () => { usageSelection = null; const data = knowledgeCache.get(S.bookId); if (data) renderKnowledge(data); };
async function exportKnowledge(format) {
  const id = S.bookId;
  if (!id) { $('knowledgeStatus').textContent = '请先选择书籍再导出。'; return; }
  try {
    const response = await fetch('/api/books/' + encodeURIComponent(id) + '/export?format=' + format, { cache: 'no-store' });
    if (!response.ok) {
      const data = await response.json().catch(() => null);
      throw new Error(typeof data?.detail === 'string' ? data.detail : 'HTTP ' + response.status);
    }
    const blob = await response.blob();
    const match = (response.headers.get('Content-Disposition') || '').match(/filename\*=UTF-8''([^;]+)/i);
    let filename = '全书知识库.' + format;
    if (match) { try { filename = decodeURIComponent(match[1]); } catch (_) {} }
    const url = URL.createObjectURL(blob), link = document.createElement('a');
    link.href = url; link.download = filename; document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) {
    if (S.bookId === id) $('knowledgeStatus').textContent = '导出失败：' + error.message;
  }
}
$('knowledgeExportJson').onclick = () => exportKnowledge('json');
$('knowledgeExportCsv').onclick = () => exportKnowledge('csv');
$('knowledgeGraph').onclick = () => {
  showGraphScope('book', S.bookId);
};
$('btnGraphReturnKnowledge').onclick = async () => {
  const id = graphSelection();
  if (id && S.bookId !== id && !await switchBook(id)) return;
  switchView('recognize');
  await setKnowledgeMode(true);
};
window.addEventListener('workbench:book-selected', () => { updateBookExtractControls(knowledgeCache.get(S.bookId)); usageSelection = null; $('knowledgeFilter').value = ''; $('knowledgeRankingFilter').hidden = true; $('knowledgeHerbRanking').innerHTML = '<span class="usage-empty">暂无统计</span>'; $('knowledgePairRanking').innerHTML = '<span class="usage-empty">暂无统计</span>'; if ($('knowledgeEditDialog').open) $('knowledgeEditDialog').close(); if ($('curationDialog').open) $('curationDialog').close(); updateCurationHeader(null); $('knowledgeArchive').open = false; $('bookSources').open = false; $('bookTextPreview').hidden = true; });
window.addEventListener('workbench:book-changed', e => {
  const id = e.detail?.bookId || '';
  if (S.bookId === id) {
    $('bookTextPreview').hidden = true;
    if (id) for (const page of S.pages) S.cachedPages.delete(page.page_id);
  }
  knowledgeGeneration.set(id, (knowledgeGeneration.get(id) || 0) + 1); knowledgeCache.delete(id);
  if (id && !e.detail?.deleted) {
    if (S.bookId === id && $('knowledgeArchive').open) loadKnowledge(id);
  }
  else if (S.bookId === id && !$('bookKnowledge').hidden) { updateCurationHeader(null); $('knowledgeStatus').textContent = '该书籍已删除。'; $('knowledgeContent').replaceChildren(); }
  invalidateGraph(id, e.detail?.pageId);
});

// 整书导入控制器：租约只协调浏览器标签页，页面处理仍由服务端认领。
const IMPORT_TAB_ID = "tab-" + Math.random().toString(36).slice(2, 10) + "-" + Date.now();
const importLeasePrefix = "tcm.import.lease.";
let importStageData = null, importUpload = null, importJob = null, importItems = [];
let importRunning = false, pauseRequested = false, knowledgeDirty = false;
let importHeartbeat = null, importPoll = null, importBusy = false, importSelectionTicket = 0;

function readLease(jobId) {
  try {
    const lease = JSON.parse(localStorage.getItem(importLeasePrefix + jobId));
    return lease && lease.expiresAt > Date.now() ? lease : null;
  } catch (_) { return null; }
}
function isHeldByOtherTab(jobId) {
  const lease = readLease(jobId);
  return !!lease && lease.tabId !== IMPORT_TAB_ID;
}
function acquireLease(jobId) {
  try {
    if (isHeldByOtherTab(jobId)) return false;
    localStorage.setItem(importLeasePrefix + jobId, JSON.stringify({ tabId: IMPORT_TAB_ID, expiresAt: Date.now() + 15000 }));
    return readLease(jobId)?.tabId === IMPORT_TAB_ID;
  } catch (_) { toast("无法使用本地存储，不能安全启动整书导入"); return false; }
}
function startLeaseHeartbeat(jobId) {
  clearInterval(importHeartbeat);
  importHeartbeat = setInterval(() => {
    if (!acquireLease(jobId)) { pauseRequested = true; clearInterval(importHeartbeat); importHeartbeat = null; renderImportPanel(); scheduleImportPoll(); }
  }, 5000);
}
function releaseLease(jobId) {
  try {
    if (readLease(jobId)?.tabId === IMPORT_TAB_ID) localStorage.removeItem(importLeasePrefix + jobId);
  } catch (_) { /* 本地存储不可用时租约会自行过期。 */ }
  clearInterval(importHeartbeat); importHeartbeat = null;
}
function releaseAllImportLeases() {
  try {
    for (let i = localStorage.length - 1; i >= 0; i--) {
      const key = localStorage.key(i);
      if (key?.startsWith(importLeasePrefix)) {
        const lease = JSON.parse(localStorage.getItem(key));
        if (lease?.tabId === IMPORT_TAB_ID) localStorage.removeItem(key);
      }
    }
  } catch (_) { /* 本地存储不可用时租约会自行过期。 */ }
  clearInterval(importHeartbeat); importHeartbeat = null;
}
window.addEventListener("beforeunload", releaseAllImportLeases);

function importPath(job = importJob) {
  return "/api/books/" + encodeURIComponent(job.book_id) + "/imports/" + encodeURIComponent(job.job_id);
}
function flushBookKnowledge(bookId, pageId) {
  window.dispatchEvent(new CustomEvent("workbench:book-changed", { detail: { bookId, pageId } }));
  knowledgeDirty = false;
}
async function flushPendingImportKnowledge(bookId) {
  if (knowledgeDirty) { flushBookKnowledge(bookId); await refreshBooks(); }
}
function setImportStep(step) {
  $("importStep1").hidden = step !== 1; $("importStep2").hidden = step !== 2;
  $("importStepBadge1").classList.toggle("active", step === 1);
  $("importStepBadge2").classList.toggle("active", step === 2);
}
async function updateImportHealth() {
  $("importHealthNote").textContent = "正在读取导入能力配置…";
  try {
    if (!S.healthData?.modules?.book_import) S.healthData = await api("/api/health");
    const info = S.healthData.modules?.book_import;
    if (!info) throw new Error("未返回导入能力配置");
    $("importHealthNote").textContent = (info.ready ? "PDF 已就绪（" + info.backend + "）" : "PDF 渲染库未安装（仅支持 ZIP）") +
      "；" + (info.zip_ready ? "支持 ZIP" : "ZIP 暂不可用") + "；单归档上限 " + info.max_archive_upload_mb + " MB；单次最多导入 " + info.max_import_pages + " 页";
  } catch (error) { $("importHealthNote").textContent = "导入能力读取失败：" + error.message; }
}
function openImportWizard() {
  if (importUpload) { importUpload.abort(); importUpload = null; }
  importStageData = null; setImportStep(1);
  // 打开时确定目标，文件预检和重新上传都不重置用户的选择。
  const books = libraryBooks(), target = $("importTargetBookSelect");
  target.replaceChildren(...books.map(book => new Option(book.title, book.book_id)));
  if (S.bookId) target.value = S.bookId;
  $("importModeExisting").disabled = !books.length;
  $(S.bookId ? "importModeExisting" : "importModeNew").checked = true;
  updateImportMode();
  $("importStep1Error").textContent = ""; $("importStep2Error").textContent = "";
  $("importFileInput").value = ""; $("importUploadProg").hidden = true;
  if (!$("importBookDialog").open) $("importBookDialog").showModal();
  updateImportHealth();
}
function closeImportWizard() {
  if (importUpload) { importUpload.abort(); importUpload = null; }
  if ($("importBookDialog").open) $("importBookDialog").close();
}
function updateImportMode() {
  const existing = $("importModeExisting").checked;
  $("importNewBookFields").hidden = existing; $("importExistingBookFields").hidden = !existing;
  $("importStartSubmit").textContent = existing ? "追加到书末" : "新建并导入";
}
function showImportStage(data) {
  importStageData = data;
  const skipped = data.skipped_count > 0 ? "；跳过非图片 " + data.skipped_count + " 项" + ((data.skipped_samples || []).length ? "（例如：" + data.skipped_samples.join("、") + "）" : "") : "；跳过非图片 0 项";
  $("importStageSummary").textContent = data.filename + " · " + data.source_kind.toUpperCase() + " · 共检测有效页数 " + data.total_source_pages + skipped;
  $("importPreviewList").replaceChildren(...(data.preview_items || []).slice(0, 60).map(item => {
    const li = document.createElement("li"); li.textContent = "#" + item.source_page_no + " · " + item.source_label; return li;
  }));
  $("importPreviewSummary").textContent = data.total_source_pages > 60 ? "展示前 60 页 / 共 " + data.total_source_pages + " 页" : "页序预览（自然排序）";
  $("importTitle").value = data.suggested_title || "";
  for (const id of ["importAuthor", "importDynasty", "importDescription"]) $(id).value = "";
  const max = data.max_import_pages || S.healthData?.modules?.book_import?.max_import_pages;
  $("importPageRange").value = max && data.total_source_pages > max ? "1-" + max : "";
  $("importPageRangeHint").textContent = max && data.total_source_pages > max ? "总页数超过单次上限 " + max + " 页，请填写范围分段导入，例如 1-" + max : "";
  $("importDpiWrap").hidden = data.source_kind !== "pdf";
  $("importStep2Error").textContent = ""; setImportStep(2);
}
function stageArchiveFile(file) {
  if (importUpload) { importUpload.abort(); importUpload = null; }
  $("importStep1Error").textContent = "";
  if (!file || !/\.(pdf|zip)$/i.test(file.name)) { $("importStep1Error").textContent = "请选择 PDF 或 ZIP 文件"; return; }
  const xhr = new XMLHttpRequest(); importUpload = xhr;
  $("importUploadProg").hidden = false; $("importUploadBarFill").style.width = "0%";
  $("importUploadPct").textContent = "0%"; $("importUploadStatus").textContent = "正在上传…";
  xhr.open("POST", "/api/books/import/stage");
  xhr.upload.onprogress = e => {
    if (!e.lengthComputable) return;
    const pct = Math.round(e.loaded / e.total * 100);
    $("importUploadBarFill").style.width = pct + "%"; $("importUploadPct").textContent = pct + "%";
    if (pct === 100) $("importUploadStatus").textContent = "上传完成 100%，正在服务端安全预检与统计页数…";
  };
  xhr.onload = () => {
    if (importUpload !== xhr) return;
    importUpload = null;
    let data = null; try { data = JSON.parse(xhr.responseText); } catch (_) { /* 统一显示服务端错误。 */ }
    if (xhr.status < 200 || xhr.status >= 300 || !data) {
      $("importStep1Error").textContent = typeof data?.detail === "string" ? data.detail : "上传或预检失败（HTTP " + xhr.status + "）"; return;
    }
    showImportStage(data);
  };
  xhr.onerror = () => { if (importUpload === xhr) { importUpload = null; $("importStep1Error").textContent = "上传失败，请检查网络后重试"; } };
  xhr.onabort = () => { if (importUpload === xhr) importUpload = null; };
  const form = new FormData(); form.append("file", file); xhr.send(form);
}
window.openBookImportWithFile = file => { openImportWizard(); stageArchiveFile(file); };
$("topImportBook").onclick = () => { closeLibrary(); openImportWizard(); };
$("scanImportBook").onclick = openImportWizard;
$("dropzoneImportBook").onclick = e => { e.stopPropagation(); openImportWizard(); };
$("importDropzone").onclick = e => { if (e.target !== $("importFileInput")) $("importFileInput").click(); };
$("importDropzone").onkeydown = e => { if (e.target === $("importDropzone") && ["Enter", " "].includes(e.key)) { e.preventDefault(); $("importFileInput").click(); } };
$("importDropzone").ondragover = e => { e.preventDefault(); $("importDropzone").classList.add("drag"); };
$("importDropzone").ondragleave = () => $("importDropzone").classList.remove("drag");
$("importDropzone").ondrop = e => { e.preventDefault(); $("importDropzone").classList.remove("drag"); stageArchiveFile(e.dataTransfer.files[0]); };
$("importFileInput").onchange = e => { const file = e.target.files[0]; e.target.value = ""; if (file) stageArchiveFile(file); };
$("importModeNew").onchange = updateImportMode; $("importModeExisting").onchange = updateImportMode;
$("importBackStep1").onclick = () => setImportStep(1);
$("importDialogClose").onclick = closeImportWizard; $("importDialogCancel").onclick = closeImportWizard;
$("importBookDialog").addEventListener("close", e => {
  // close 事件异步触发，窗口重新打开后不能中断下一批上传。
  if (!e.currentTarget.open && importUpload) { importUpload.abort(); importUpload = null; }
});

function importHasProcessing() { return importItems.some(item => item.status === "processing"); }
function renderImportPanel() {
  if (!importJob) return;
  const job = importJob, total = job.selected_count || 0, done = (job.succeeded_count || 0) + (job.failed_count || 0);
  const other = isHeldByOtherTab(job.job_id), processing = importHasProcessing();
  const title = S.books.find(book => book.book_id === job.book_id)?.title || (S.bookId === job.book_id ? S.bookDetail?.book?.title : "") || "书籍";
  let text;
  if (job.status === "cancelled") text = "导入已取消：已入库 " + (job.succeeded_count || 0) + " 页";
  else if (job.status === "completed_with_errors") text = "导入结束（含失败页）：成功 " + (job.succeeded_count || 0) + " / " + total + " · 失败 " + (job.failed_count || 0);
  else if (job.status === "completed") text = "整书导入完成：共 " + total + " 页 · 成功 " + (job.succeeded_count || 0) + " · 失败 " + (job.failed_count || 0);
  else if (job.status === "paused") text = "导入已暂停：已完成 " + done + " / " + total + " 页 · 成功 " + (job.succeeded_count || 0) + " · 失败 " + (job.failed_count || 0);
  else text = "导入中：第 " + Math.min(total, done + (processing ? 1 : 0)) + " / " + total + " 页 · 成功 " + (job.succeeded_count || 0) + " · 失败 " + (job.failed_count || 0);
  $("bookImportPanel").hidden = false; $("importBarTitle").textContent = "《" + title + "》" + text;
  $("importProgressFill").style.width = Math.min(100, done / Math.max(1, total) * 100) + "%";
  $("importLeaseNote").hidden = !other && !(processing && !importRunning);
  $("importLeaseNote").textContent = other ? "另一标签页正在导入此批次（只读同步中）" : "上一页正在后台处理收尾，自动同步中…";
  const terminal = ["completed", "completed_with_errors", "cancelled"].includes(job.status);
  $("btnImportPause").hidden = !(["ready", "running"].includes(job.status) && (importRunning || other));
  $("btnImportResume").hidden = !(["ready", "running", "paused"].includes(job.status) && (!importRunning || other));
  $("btnImportRetryFailed").hidden = !(job.failed_count > 0 && !importRunning && job.status !== "cancelled");
  $("btnImportCancel").hidden = job.status === "completed" || job.status === "cancelled";
  $("btnImportDismiss").hidden = !terminal;
  for (const id of ["btnImportPause", "btnImportResume", "btnImportRetryFailed", "btnImportCancel"]) $(id).disabled = other || importBusy || (id === "btnImportResume" && processing) || (id === "btnImportRetryFailed" && processing);
  $("importItemList").replaceChildren(...importItems.map(item => {
    const li = document.createElement("li"), label = document.createElement("span"), badge = document.createElement("span");
    label.textContent = "#" + item.item_index + " · " + item.source_label + " ";
    const statuses = { pending: "待处理", processing: "识别中", succeeded: "已入库 第 " + item.target_page_no + " 页", failed: item.failure_stage === "extract" ? "OCR 已保存，抽取失败" : "OCR 失败", skipped: "已跳过" };
    badge.textContent = statuses[item.status] || item.status; badge.className = "import-item-status";
    li.append(label, badge);
    if ((item.status === "succeeded" || item.status === "failed" && item.failure_stage === "extract") && item.page_id) {
      const button = document.createElement("button"); button.type = "button"; button.className = "btn xs"; button.textContent = "查看原图";
      button.onclick = () => jumpToCitation({ page_id: item.page_id, book_id: job.book_id }); li.append(" ", button);
    }
    if (item.status === "failed") {
      const error = document.createElement("span"); error.className = "import-error"; error.textContent = " " + (item.error || "识别失败"); li.append(error);
      const button = document.createElement("button"); button.type = "button"; button.className = "btn xs"; button.textContent = "重试";
      button.disabled = other || importRunning || importBusy || processing || job.status === "cancelled";
      button.onclick = () => retryImportItem(item); li.append(" ", button);
    }
    return li;
  }));
}
function setImportDetail(data) { importJob = data.job; importItems = data.items || []; renderImportPanel(); }
async function fetchImportDetail(job = importJob) {
  const data = await api(importPath(job));
  if (importJob?.job_id === job.job_id) setImportDetail(data);
  return data;
}
function scheduleImportPoll() {
  clearTimeout(importPoll); importPoll = null;
  if (!importJob || importRunning) return;
  const job = importJob, other = isHeldByOtherTab(job.job_id), processing = importHasProcessing();
  if (!other && !processing) { renderImportPanel(); return; }
  importPoll = setTimeout(async () => {
    try { await fetchImportDetail(job); } catch (error) { toast("同步导入进度失败：" + error.message); }
    if (importJob?.job_id === job.job_id) scheduleImportPoll();
  }, other ? 3000 : 2000);
}
window.addEventListener("storage", e => {
  if (!importJob || e.key !== importLeasePrefix + importJob.job_id) return;
  if (isHeldByOtherTab(importJob.job_id) && importRunning) pauseRequested = true;
  renderImportPanel();
  if (!importRunning) { fetchImportDetail().catch(() => {}).finally(scheduleImportPoll); }
});

async function handleImportPage(res, job) {
  if (res.job) importJob = res.job;
  if (res.item) {
    const index = importItems.findIndex(item => item.item_id === res.item.item_id);
    if (index >= 0) importItems[index] = res.item; else importItems.push(res.item);
  }
  renderImportPanel();
  if (res.ok && res.page_result) {
    toast("已导入：" + (res.item?.source_label || "扫描页"));
    const okCount = res.job.succeeded_count || 0, pageId = res.page_result.page_id;
    if (okCount <= 5 || S.view === "graph" || okCount % 3 === 0 || res.done) flushBookKnowledge(job.book_id, pageId);
    else knowledgeDirty = true;
    if (S.bookId === job.book_id) {
      await refreshCurrentBook();
      if (S.bookId === job.book_id && !S.pageId && pageId) await selectPage(pageId);
    }
  } else if (!res.ok) toast("导入页失败：" + (res.error || "请查看明细"));
}
async function runImportLoop() {
  if (!importJob || importRunning) return;
  const job = importJob;
  if (isHeldByOtherTab(job.job_id) || readLease(job.job_id)?.tabId !== IMPORT_TAB_ID) { scheduleImportPoll(); return; }
  pauseRequested = false; importRunning = true; startLeaseHeartbeat(job.job_id); renderImportPanel();
  try {
    while (!pauseRequested && !isHeldByOtherTab(job.job_id) && readLease(job.job_id)?.tabId === IMPORT_TAB_ID) {
      const res = await post(importPath(job) + "/next", {});
      await handleImportPage(res, job);
      if (res.done || !["ready", "running"].includes(res.job.status)) break;
    }
  } catch (error) {
    toast("整书导入已停止：" + error.message);
    try { await fetchImportDetail(job); } catch (_) { /* 保留当前显示，稍后可继续。 */ }
  } finally {
    importRunning = false; releaseLease(job.job_id);
    if (pauseRequested) { try { await fetchImportDetail(job); } catch (_) { /* 稍后可通过同步恢复状态。 */ } }
    try {
      if (knowledgeDirty) await flushPendingImportKnowledge(job.book_id);
      else if (importJob?.job_id === job.job_id && ["completed", "completed_with_errors", "cancelled"].includes(importJob.status)) await refreshBooks();
    } catch (error) { toast("刷新书目失败：" + error.message); }
    renderImportPanel(); scheduleImportPoll();
  }
}
async function importAction(action) {
  if (!importJob || importBusy || isHeldByOtherTab(importJob.job_id)) return;
  const job = importJob, starting = action === "resume" || action === "retry_failed";
  if (starting && !acquireLease(job.job_id)) { renderImportPanel(); scheduleImportPoll(); return; }
  if (!starting) pauseRequested = true;
  importBusy = true; renderImportPanel();
  try {
    const data = await api(importPath(job), { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action }) });
    setImportDetail(data);
    if (!starting) {
      releaseLease(job.job_id); await flushPendingImportKnowledge(job.book_id);
      if (action === "cancel") toast("已取消整书导入并清理临时文件");
    }
  } catch (error) {
    if (starting) releaseLease(job.job_id);
    else { releaseLease(job.job_id); try { await flushPendingImportKnowledge(job.book_id); } catch (_) {} }
    toast("导入操作失败：" + error.message);
  } finally { importBusy = false; renderImportPanel(); }
  if (starting && readLease(job.job_id)?.tabId === IMPORT_TAB_ID) await runImportLoop();
  else scheduleImportPoll();
}
async function retryImportItem(item) {
  if (!importJob || importBusy || importRunning || importHasProcessing()) return;
  const job = importJob;
  if (!acquireLease(job.job_id)) { renderImportPanel(); scheduleImportPoll(); return; }
  importBusy = true; startLeaseHeartbeat(job.job_id); renderImportPanel();
  try {
    if (isHeldByOtherTab(job.job_id)) return;
    const res = await post(importPath(job) + "/items/" + encodeURIComponent(item.item_id) + "/process", {});
    await handleImportPage(res, job);
    await fetchImportDetail(job);
    if (knowledgeDirty) await flushPendingImportKnowledge(job.book_id);
    else await refreshBooks();
  } catch (error) { toast("重试失败：" + error.message); try { await fetchImportDetail(job); } catch (_) {} }
  finally { importBusy = false; releaseLease(job.job_id); renderImportPanel(); scheduleImportPoll(); }
}
$("btnImportPause").onclick = () => importAction("pause");
$("btnImportResume").onclick = () => importAction("resume");
$("btnImportRetryFailed").onclick = () => importAction("retry_failed");
$("btnImportCancel").onclick = () => importAction("cancel");
$("btnImportDismiss").onclick = () => { $("bookImportPanel").hidden = true; };
$("btnImportToggleDetails").onclick = () => {
  const expanded = $("importDetailsBody").hidden; $("importDetailsBody").hidden = !expanded;
  $("btnImportToggleDetails").setAttribute("aria-expanded", String(expanded));
  $("btnImportToggleDetails").textContent = expanded ? "收起明细 ▴" : "展开明细 ▾";
};
$("importStartSubmit").onclick = async () => {
  if (!importStageData || $("importStartSubmit").disabled) return;
  if (importRunning || importBusy) { $("importStep2Error").textContent = "当前已有导入任务，请先暂停或等待完成"; return; }
  const existing = $("importModeExisting").checked;
  const bookId = existing ? $("importTargetBookSelect").value : "";
  if (existing && !bookId) { $("importStep2Error").textContent = "请选择要追加的书籍"; return; }
  $("importStartSubmit").disabled = true; $("importStep2Error").textContent = "";
  try {
    const res = await post("/api/books/import/start", {
      stage_id: importStageData.stage_id, book_id: bookId,
      title: existing ? "" : $("importTitle").value.trim(), author: $("importAuthor").value.trim(),
      dynasty: $("importDynasty").value.trim(), description: $("importDescription").value.trim(),
      page_range: $("importPageRange").value.trim(), dpi: Number($("importDpi").value),
      whole_book: true, auto_extract: false
    });
    closeImportWizard();
    try { await refreshBooks(); } catch (error) { toast("刷新书目失败：" + error.message); }
    if (S.bookId !== res.book.book_id) {
      try { await switchBook(res.book.book_id, { selectFirst: true }); } catch (error) { toast("切换书籍失败：" + error.message); }
    }
    ++importSelectionTicket; setImportDetail(res);
    if (acquireLease(res.job.job_id)) runImportLoop(); else { renderImportPanel(); scheduleImportPoll(); }
  } catch (error) { $("importStep2Error").textContent = "启动导入失败：" + error.message; }
  finally { $("importStartSubmit").disabled = false; }
};
window.addEventListener("workbench:book-selected", async e => {
  const bookId = e.detail?.bookId, ticket = ++importSelectionTicket;
  if (importRunning || importBusy) return;
  if (!bookId) { $("bookImportPanel").hidden = true; return; }
  try {
    const list = await api("/api/books/" + encodeURIComponent(bookId) + "/imports");
    if (ticket !== importSelectionTicket || importRunning || importBusy || S.bookId !== bookId) return;
    const job = (list.jobs || []).find(item => ["ready", "running", "paused", "completed_with_errors"].includes(item.status));
    if (!job) { clearTimeout(importPoll); importJob = null; importItems = []; $("bookImportPanel").hidden = true; return; }
    const detail = await api(importPath(job));
    if (ticket !== importSelectionTicket || importRunning || importBusy || S.bookId !== bookId) return;
    setImportDetail(detail); scheduleImportPoll();
  } catch (error) { if (ticket === importSelectionTicket) toast("恢复导入进度失败：" + error.message); }
});

window.addEventListener("DOMContentLoaded", async () => {
  await boot();
  await window.WorkbenchHistory?.ready();
}, {once:true});
