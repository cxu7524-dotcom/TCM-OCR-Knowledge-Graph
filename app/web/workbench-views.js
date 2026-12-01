"use strict";

function drawKGCanvas() {
  const cv = $("kgCanvas");
  const dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth || 860, H = cv.clientHeight || 560;
  cv.width = W * dpr; cv.height = H * dpr;
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  ctx.save();
  ctx.translate(S.kgTransform.x, S.kgTransform.y);
  ctx.scale(S.kgTransform.k, S.kgTransform.k);

  const byId = new Map(S.kgNodes.map(n => [n.id, n]));

  S.kgLinks.forEach(l => {
    const a = byId.get(l.source), b = byId.get(l.target);
    if (!a || !b) return;
    const active = S.kgSelected && (S.kgSelected.id === a.id || S.kgSelected.id === b.id);
    ctx.strokeStyle = active ? "#a63620" : "rgba(105, 86, 60, .35)";
    ctx.lineWidth = active ? 2 : 1.1;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();

    const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
    ctx.fillStyle = active ? "#7f2513" : "#6c5d4b";
    ctx.font = "10.5px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(l.relation, mx, my - 4);
  });

  S.kgNodes.forEach(nd => {
    const r = (nd.type === "方剂" ? 15 : 10) + Math.min(5, nd.weight);
    const isSel = S.kgSelected && S.kgSelected.id === nd.id;
    ctx.beginPath();
    ctx.arc(nd.x, nd.y, r, 0, Math.PI * 2);
    ctx.fillStyle = KG_COLORS[nd.type] || "#64748b";
    ctx.fill();
    ctx.lineWidth = isSel ? 3.5 : 2;
    ctx.strokeStyle = isSel ? "#fbbf24" : "#fffdf8";
    ctx.stroke();

    const label = nd.label.length > 10 ? nd.label.slice(0, 9) + "…" : nd.label;
    ctx.fillStyle = "#221c17";
    ctx.font = (nd.type === "方剂" ? "bold 12.5px " : "11.5px ") + "sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(label, nd.x, nd.y + r + 14);
  });

  ctx.restore();
}

// 图谱画布点击、拖拽与缩放交互
(function initKGInteraction() {
  const cv = $("kgCanvas");
  let draggingNode = null, panning = false, lastX = 0, lastY = 0, moved = false;

  function toWorld(clientX, clientY) {
    const rect = cv.getBoundingClientRect();
    return {
      x: (clientX - rect.left - S.kgTransform.x) / S.kgTransform.k,
      y: (clientY - rect.top - S.kgTransform.y) / S.kgTransform.k
    };
  }

  cv.addEventListener("mousedown", e => {
    const pt = toWorld(e.clientX, e.clientY);
    moved = false; lastX = e.clientX; lastY = e.clientY;
    draggingNode = S.kgNodes.find(n => Math.hypot(n.x - pt.x, n.y - pt.y) < 18) || null;
    if (!draggingNode) panning = true;
  });

  window.addEventListener("mousemove", e => {
    if (!draggingNode && !panning) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    if (Math.hypot(dx, dy) > 2) moved = true;
    lastX = e.clientX; lastY = e.clientY;
    if (draggingNode) {
      draggingNode.x += dx / S.kgTransform.k;
      draggingNode.y += dy / S.kgTransform.k;
    } else if (panning) {
      S.kgTransform.x += dx;
      S.kgTransform.y += dy;
    }
    drawKGCanvas();
  });

  window.addEventListener("mouseup", e => {
    if (!moved && e.target === cv) {
      const pt = toWorld(e.clientX, e.clientY);
      const hit = S.kgNodes.find(n => Math.hypot(n.x - pt.x, n.y - pt.y) < 20) || null;
      S.kgSelected = hit;
      drawKGCanvas();
      if (hit) showKGNodeDetail(hit);
    }
    draggingNode = null; panning = false;
  });

  cv.addEventListener("wheel", e => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.1 : 0.9;
    S.kgTransform.k = Math.max(0.55, Math.min(2.2, S.kgTransform.k * factor));
    drawKGCanvas();
  }, { passive: false });
})();

const FB_FEATS = [
  { key: "qa", name: "智能问答", sub: "三档模式 · 语音 · 出处" },
  { key: "upload", name: "上传古籍页", sub: "选图 / 拖拽 / 进度" },
  { key: "ocr", name: "识别与方剂表", sub: "文字框 / 方表 / 待核" },
  { key: "graph", name: "图谱可视化", sub: "节点 / 关系 / 定位" },
  { key: "chat", name: "研习聊天室", sub: "主题房 / @古籍问答助手" },
  { key: "other", name: "其他建议", sub: "布局、投影对比度等" }
];
const FB_TAGS = [
  "答案有出处，好核对", "跨页跳转很直观", "古籍排版还原得好", "图谱关系看得懂", "专家自查很有亮点",
  "答案偏长，想再精简", "识别偶有错字或待核", "字号/对比度可再调大", "入口还能更顺手"
];
const FB_STAR_WORD = ["请点选星级", "1 分 · 很差", "2 分 · 一般", "3 分 · 还行", "4 分 · 满意", "5 分 · 很满意"];
const FB = { feat: "ocr", rating: 0, tags: [], list: [] };

function fbInit() {
  try {
    const saved = JSON.parse(localStorage.getItem("tcm.workbench.feedback") || "[]");
    if (Array.isArray(saved)) FB.list = saved;
  } catch (e) {}

  $("fbFeats").innerHTML = FB_FEATS.map(f => `<button type="button" class="fb-feat ${f.key === FB.feat ? "sel" : ""}" data-k="${f.key}">${esc(f.name)}<small>${esc(f.sub)}</small></button>`).join("");
  $("fbFeats").querySelectorAll(".fb-feat").forEach(b => {
    b.onclick = () => {
      FB.feat = b.dataset.k;
      $("fbFeats").querySelectorAll(".fb-feat").forEach(x => x.classList.toggle("sel", x === b));
    };
  });

  const paintStars = () => {
    $("fbStars").querySelectorAll(".fb-star").forEach(s => s.classList.toggle("on", +s.dataset.v <= FB.rating));
    $("fbStarHint").textContent = FB_STAR_WORD[FB.rating] || "";
  };
  $("fbStars").querySelectorAll(".fb-star").forEach(s => { s.onclick = () => { FB.rating = +s.dataset.v; paintStars(); }; });
  paintStars();

  $("fbTags").innerHTML = FB_TAGS.map((t, i) => `<button type="button" class="fb-tag" data-i="${i}">${esc(t)}</button>`).join("");
  $("fbTags").querySelectorAll(".fb-tag").forEach(b => {
    b.onclick = () => {
      const t = FB_TAGS[+b.dataset.i];
      if (FB.tags.includes(t)) FB.tags = FB.tags.filter(x => x !== t);
      else if (FB.tags.length < 4) FB.tags.push(t);
      else { toast("最多选择 4 个快捷标签"); return; }
      b.classList.toggle("sel", FB.tags.includes(t));
    };
  });

  $("fbText").oninput = () => { $("fbCharCnt").textContent = $("fbText").value.length; };
  const openFb = () => { $("fbMask").hidden = false; fbShowTab("form"); fbRenderHist(); };
  const closeFb = () => { $("fbMask").hidden = true; };
  $("btnFeedback").onclick = openFb;
  $("btnFbClose").onclick = closeFb;
  $("btnFbCancel").onclick = closeFb;
  $("fbMask").onclick = e => { if (e.target === $("fbMask")) closeFb(); };
  $("btnFbTabForm").onclick = () => fbShowTab("form");
  $("btnFbTabHist").onclick = () => fbShowTab("hist");

  $("btnFbSubmit").onclick = () => {
    if (!FB.rating) { toast("请先点选评分星级"); return; }
    const featName = FB_FEATS.find(f => f.key === FB.feat)?.name || "其他";
    FB.list.unshift({
      time: new Date().toLocaleString("zh-CN", { hour12: false }),
      feat: featName,
      rating: FB.rating,
      tags: [...FB.tags],
      text: $("fbText").value.trim() || "（未填写补充文字）",
      view: VIEW_NAMES[S.view] || "古籍识别"
    });
    try { localStorage.setItem("tcm.workbench.feedback", JSON.stringify(FB.list.slice(0, 20))); } catch (e) {}
    FB.tags = [];
    $("fbTags").querySelectorAll(".fb-tag").forEach(b => b.classList.remove("sel"));
    $("fbText").value = ""; $("fbCharCnt").textContent = "0";
    fbRenderHist();
    fbShowTab("hist");
    toast("感谢反馈！已保存到本机记录");
  };
  fbRenderHist();
}

function fbShowTab(tab) {
  $("fbFormView").hidden = tab !== "form";
  $("fbHistView").hidden = tab !== "hist";
  $("btnFbTabForm").classList.toggle("active", tab === "form");
  $("btnFbTabHist").classList.toggle("active", tab === "hist");
  $("btnFbSubmit").style.display = tab === "form" ? "" : "none";
}

function fbRenderHist() {
  $("fbHistCnt").textContent = FB.list.length;
  $("fbHistList").innerHTML = FB.list.length ? FB.list.map((it, i) => `
    <div class="fb-hist-card">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <b>#${FB.list.length - i} · ${esc(it.feat)} · ${"★".repeat(it.rating)}</b>
        <span style="font-size:11px;color:var(--muted-solid)">${esc(it.time)}（来自${esc(it.view)}）</span>
      </div>
      ${it.tags.length ? `<div style="margin:4px 0;display:flex;gap:4px;flex-wrap:wrap">${it.tags.map(t => `<span class="badge red">${esc(t)}</span>`).join("")}</div>` : ""}
      <div style="color:var(--ink-soft)">${esc(it.text)}</div>
    </div>`).join("") : `<div style="padding:24px;text-align:center;color:var(--muted-solid)">暂无提交记录</div>`;
}


const KG_COLORS = {
  "方剂": "#a63620", "药材": "#265954", "剂量": "#704ab5", "主治": "#b45309",
  "功效": "#0e7490", "性味": "#8c5f27", "实体": "#64748b"
};
const GRAPH_LIMIT = 160;
let graphRun = 0;
let graphData = null;
let bookGraph = null;
let bookGraphData = null;
let bookGraphGeneration = null;
let graphSearchMapping = null;

async function loadBookGraph(bookId, ticket) {
  const host = $("bookGraphExplorer");
  if (!bookId) {
    bookGraph?.destroy();
    bookGraph = bookGraphData = bookGraphGeneration = null;
    $("btnKgJson").disabled = true;
    host.textContent = "请先选择书籍。";
    return;
  }
  const revision = knowledgeGeneration.get(bookId) || 0;
  const generation = bookId + ":" + revision;
  if (bookGraph && generation === bookGraphGeneration) {
    $("btnKgJson").disabled = false;
    return;
  }
  bookGraph?.destroy();
  bookGraph = bookGraphData = bookGraphGeneration = null;
  $("btnKgJson").disabled = true;
  host.textContent = "正在读取全书图谱…";
  const current = () => ticket === graphRun && S.view === "graph" && S.kgScope === "book" && S.bookId === bookId;
  try {
    graphSearchMapping ||= api("/api/knowledge/search-mapping").catch(error => {
      graphSearchMapping = null;
      throw error;
    });
    const [data, mapping] = await Promise.all([requestKnowledge(bookId, revision), graphSearchMapping]);
    if (!current() || !data) return;
    host.replaceChildren();
    bookGraph = KnowledgeExplorer.mount(host, data, {
      mapping,
      readScan: async id => {
        const page = await readPage(id);
        const raw = page.result?.page || {};
        return {image: page.imageUrl, width: raw.width, height: raw.height};
      },
      openFull: source => jumpToCitation({...source, book_id: bookId})
    });
    bookGraphData = data.graph;
    bookGraphGeneration = generation;
    $("btnKgJson").disabled = false;
  } catch (error) {
    if (current()) host.textContent = "全书图谱读取失败：" + error.message;
  }
}

async function loadGraph() {
  const ticket = ++graphRun, scope = S.kgScope, bookId = S.bookId, pageId = S.pageId;
  const bookScope = scope === "book";
  $("viewGraph").classList.toggle("is-book-explorer", bookScope);
  $("bookGraphExplorer").hidden = !bookScope;
  $("kgTitle").textContent = ({cur: "当前页知识图谱", book: "当前书籍知识图谱", all: "全库知识图谱"})[scope];
  if (bookScope) { await loadBookGraph(bookId, ticket); return; }
  const params = scope === "all" ? { scope: "all" } : { page_id: pageId };
  $("kgStatsBox").textContent = "正在读取图谱…";
  $("kgRelBadges").replaceChildren(); $("kgNodeDetail").textContent = "";
  $("btnKgJson").disabled = $("btnKgPng").disabled = true;
  S.kgFocus = null;
  $("kgQuery").value = "";
  $("kgSuggest").hidden = true;
  $("kgSearchStatus").textContent = "输入方剂或药材名，定位画布节点；不在默认画布范围内也会被拉入。";
  graphData = null; S.kgNodes = []; S.kgLinks = []; S.kgSelected = null; drawKGCanvas();
  if (scope === "cur" && !pageId) {
    $("kgStatsBox").textContent = "请先选择书页。"; return;
  }
  try {
    const data = await api(query("/api/graph", params));
    if (scope === "cur" && (data.links || []).some(link => !Array.isArray(link.evidences))) {
      const page = await readPage(pageId);
      const labels = new Map((data.nodes || []).map(n => [n.id, n.label]));
      for (const link of data.links || []) {
        if (Array.isArray(link.evidences)) continue;
        const matches = page.triples.filter(t => t.head === labels.get(link.source) && t.tail === labels.get(link.target) && t.relation === link.relation && (!link.entry_id || t.entry_id === link.entry_id) && (link.qualifier || "") === (t.qualifier || ""));
        link.evidences = matches.map(t => ({ ...t, page_id: pageId }));
      }
    }
    if (ticket !== graphRun || S.view !== "graph" || scope !== S.kgScope || bookId !== S.bookId || (scope === "cur" && pageId !== S.pageId)) return;
    graphData = { ...data, nodes: (data.nodes || []).map(n => ({...n, weight: Number(n.weight || n.value) || 1})),
      links: (data.links || []).map(l => ({...l, page_id: l.page_id || (scope === "cur" ? pageId : "")})),
      page_ids: data.page_ids || (pageId && scope === "cur" ? [pageId] : []), errors: [] };
    renderGraph();
  } catch (error) { if (ticket === graphRun && S.view === "graph") $("kgStatsBox").textContent = "图谱读取失败：" + error.message; }
}

function renderGraph() {
  if (!graphData) return;
  const { nodes, links, page_ids: ids, errors } = graphData;
  const filter = $("kgTypeFilter").value;
  const focus = new Set(nodes.filter(n => !filter || n.type === filter).map(n => n.id));
  const visible = new Set(focus);
  if (filter) links.forEach(link => {
    if (focus.has(link.source) || focus.has(link.target)) {
      visible.add(link.source);
      visible.add(link.target);
    }
  });
  const focusId = S.kgFocus;
  const neighborIds = new Set();
  if (focusId) {
    links.forEach(link => {
      if (link.source === focusId) neighborIds.add(link.target);
      if (link.target === focusId) neighborIds.add(link.source);
    });
  }
  const rank = node => node.id === focusId ? 0 : neighborIds.has(node.id) ? 1 : 2;
  const filtered = nodes.filter(n => visible.has(n.id))
    .sort((a, b) => rank(a) - rank(b) ||
      Number(focus.has(b.id)) - Number(focus.has(a.id)) || b.weight - a.weight);
  const canvasNodes = filtered.slice(0, GRAPH_LIMIT).map(node => ({ ...node }));
  if (focusId && !canvasNodes.some(n => n.id === focusId)) {
    const target = filtered.find(n => n.id === focusId);
    if (target) {
      canvasNodes.unshift({ ...target });
      if (canvasNodes.length > GRAPH_LIMIT) canvasNodes.length = GRAPH_LIMIT;
    }
  }
  const canvasIds = new Set(canvasNodes.map(n => n.id));
  const layoutLinks = links.filter(link => canvasIds.has(link.source) && canvasIds.has(link.target) &&
    (!filter || focus.has(link.source) || focus.has(link.target)));
  const canvasLinks = [];
  const seen = new Set();
  for (const link of layoutLinks) {
    const key = JSON.stringify([link.source, link.relation, link.target]);
    if (!seen.has(key)) canvasLinks.push(link);
    seen.add(key);
  }
  const counts = new Map();
  links.forEach(link => counts.set(link.relation, (counts.get(link.relation) || 0) + 1));
  $("kgStatsBox").textContent = [
    ids.length ? (S.kgScope === "all" ? ids.length + " 页" : ids[0]) : "没有入库页",
    nodes.length + " 个节点 · " + links.length + " 条关系",
    filtered.length > GRAPH_LIMIT ? "画布显示前 " + GRAPH_LIMIT + " 个节点，可用类型筛选或导出完整 JSON。" : "",
    errors.length ? errors.length + " 页读取失败：" + errors[0] : "",
    ids.length && !nodes.length && !errors.length ? "暂无可展示的图谱关系。" : ""
  ].filter(Boolean).join(" · ");
  $("kgRelBadges").innerHTML = [...counts].map(([name, count]) =>
    '<span class="badge ok">' + esc(name) + " × " + count + "</span>").join("");
  $("kgLegend").innerHTML = [...new Set(canvasNodes.map(n => n.type))].map(type =>
    '<span><i style="background:' + (KG_COLORS[type] || KG_COLORS["实体"]) + '"></i>' + esc(type) + "</span>").join("");
  $("kgNodeDetail").textContent = canvasNodes.length ? "选择节点查看关联关系和原文出处。" : "暂无可选节点。";
  $("btnKgJson").disabled = !nodes.length;
  $("btnKgPng").disabled = !canvasNodes.length;
  S.kgNodes = canvasNodes;
  S.kgLinks = canvasLinks;
  S.kgSelected = null;
  S.kgTransform = { x: 0, y: 0, k: 1 };
  layoutGraph(canvasNodes, canvasLinks);
  drawKGCanvas();
  if ($("kgQuery").value.trim()) renderKGSuggestions();
}

function layoutGraph(nodes, links) {
  const canvas = $("kgCanvas");
  const width = canvas.clientWidth || 860, height = canvas.clientHeight || 560;
  const byId = new Map(nodes.map((node, i) => {
    const angle = i * 2.39996;
    const radius = Math.min(width, height) * (.12 + .28 * Math.sqrt(i / nodes.length));
    node.x = width / 2 + Math.cos(angle) * radius;
    node.y = height / 2 + Math.sin(angle) * radius;
    node.vx = node.vy = 0;
    return [node.id, node];
  }));
  for (let step = 0; step < 105; step++) {
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i], b = nodes[j];
        const dx = a.x - b.x, dy = a.y - b.y;
        const d2 = dx * dx + dy * dy + 1;
        const force = 3100 / (d2 * Math.sqrt(d2));
        a.vx += force * dx;
        a.vy += force * dy;
        b.vx -= force * dx;
        b.vy -= force * dy;
      }
    }
    links.forEach(link => {
      const a = byId.get(link.source), b = byId.get(link.target);
      const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1;
      const force = (d - 100) * .02 / d;
      a.vx += dx * force;
      a.vy += dy * force;
      b.vx -= dx * force;
      b.vy -= dy * force;
    });
    nodes.forEach(node => {
      node.vx = (node.vx + (width / 2 - node.x) * .009) * .78;
      node.vy = (node.vy + (height / 2 - node.y) * .009) * .78;
      node.x = Math.max(35, Math.min(width - 35, node.x + node.vx));
      node.y = Math.max(30, Math.min(height - 30, node.y + node.vy));
    });
  }
}

function showKGNodeDetail(node) {
  const labels = new Map(graphData.nodes.map(n => [n.id, n.label]));
  const related = graphData.links.filter(link => link.source === node.id || link.target === node.id);
  $("kgNodeDetail").innerHTML = "<b>" + esc(node.label) + '</b> <span class="badge">' + esc(node.type) + "</span>" +
    '<p>别名：' + esc((node.aliases || []).join('、') || '—') + '；页码：' + esc((node.page_nos || []).join('、') || '—') + '</p>' + evidenceHTML(node.evidences) +
    related.map(link => '<p>' + esc(labels.get(link.source)) + ' → ' + esc(link.relation) + ' → ' + esc(labels.get(link.target)) +
      (link.qualifier ? '（限定：' + esc(link.qualifier) + '）' : '') + (link.processing ? '（炮制：' + esc(link.processing) + '）' : '') +
      '；页码：' + esc((link.page_nos || []).join('、') || link.page_id || '—') + evidenceHTML(link.evidences?.length ? link.evidences : (link.page_id ? [{page_id: link.page_id}] : [])) + '</p>').join('');
}

function kgNorm(value) {
  return String(value == null ? "" : value).toLowerCase()
    .replace(/[\s·,，。；;：:（）()【】\[\]]/g, "");
}

function kgMatchedNodes(query) {
  if (!graphData || !Array.isArray(graphData.nodes)) return [];
  const q = kgNorm(query);
  if (!q) return [];
  const typeRank = node => node.type === "方剂" ? 0 : node.type === "药材" ? 1 : 2;
  return graphData.nodes.filter(node => kgNorm(node.label).includes(q))
    .sort((a, b) => Number(kgNorm(a.label) === q) - Number(kgNorm(b.label) === q) ||
      typeRank(a) - typeRank(b) || String(a.label).localeCompare(String(b.label), "zh"));
}

function renderKGSuggestions() {
  const box = $("kgSuggest"), status = $("kgSearchStatus");
  if (!graphData || !Array.isArray(graphData.nodes)) {
    box.hidden = true;
    status.textContent = "图谱正在读取，请稍候再搜索。";
    return;
  }
  const raw = $("kgQuery").value.trim();
  const matches = kgMatchedNodes(raw);
  if (!raw) {
    box.hidden = true;
    status.textContent = "输入方剂或药材名，定位画布节点；不在默认画布范围内也会被拉入。";
    return;
  }
  if (!matches.length) {
    box.hidden = true;
    status.textContent = "没有找到「" + raw + "」；可换用药材名、方剂名或其中两个字。";
    return;
  }
  box.hidden = false;
  box.innerHTML = matches.slice(0, 8).map(node =>
    '<button type="button" data-node="' + esc(node.id) + '">' +
    '<span>' + esc(node.label) + '</span><span class="badge">' + esc(node.type) + "</span></button>"
  ).join("");
  status.textContent = "找到 " + matches.length + " 个节点，点击候选或按回车定位。";
}

function locateKGNode(id) {
  if (!graphData || !Array.isArray(graphData.nodes) || !graphData.nodes.length) {
    toast("图谱还在读取，请稍候再定位");
    return;
  }
  const target = graphData.nodes.find(node => node.id === id);
  if (!target) {
    toast("未找到该图谱节点");
    return;
  }
  const typeFilter = $("kgTypeFilter");
  if (typeFilter.value && typeFilter.value !== target.type) typeFilter.value = "";
  S.kgFocus = id;
  renderGraph();
  const node = S.kgNodes.find(item => item.id === id);
  if (!node) {
    toast("节点已匹配，但当前画布未显示；请点「重置视图」后重试");
    return;
  }
  S.kgSelected = node;
  const canvas = $("kgCanvas");
  const k = Math.max(1.15, S.kgTransform.k || 1);
  S.kgTransform = {
    x: canvas.clientWidth / 2 - node.x * k,
    y: canvas.clientHeight / 2 - node.y * k,
    k
  };
  drawKGCanvas();
  showKGNodeDetail(node);
  $("kgSuggest").hidden = true;
  $("kgSearchStatus").textContent = "已定位「" + node.label + "」，直接相连的边已用朱色突出。";
}

function locateKGByQuery() {
  const raw = $("kgQuery").value.trim();
  if (!raw) {
    renderKGSuggestions();
    return;
  }
  const matches = kgMatchedNodes(raw);
  if (!matches.length) {
    renderKGSuggestions();
    toast("没有找到「" + raw + "」");
    return;
  }
  const exact = matches.find(node => kgNorm(node.label) === kgNorm(raw));
  locateKGNode((exact || matches[0]).id);
}

for (const [id, scope] of [["btnKgScopeCur", "cur"], ["btnKgScopeBook", "book"], ["btnKgScopeAll", "all"]]) {
  $(id).onclick = () => {
    S.kgScope = scope;
    for (const [other, value] of [["btnKgScopeCur", "cur"], ["btnKgScopeBook", "book"], ["btnKgScopeAll", "all"]]) $(other).classList.toggle("active", value === scope);
    loadGraph();
  };
}

$("kgTypeFilter").onchange = renderGraph;
$("btnKgReset").onclick = renderGraph;
$("btnKgJson").onclick = () => {
  const graph = S.kgScope === "book" ? bookGraphData : graphData;
  if (graph) downloadJSON("古籍知识图谱.json", graph);
};
$("btnKgPng").onclick = () => {
  const link = document.createElement("a");
  link.href = $("kgCanvas").toDataURL("image/png");
  link.download = "古籍知识图谱.png";
  link.click();
};

$("kgQuery").addEventListener("input", renderKGSuggestions);
$("kgQuery").addEventListener("keydown", event => {
  if (event.key === "Enter") {
    event.preventDefault();
    locateKGByQuery();
  } else if (event.key === "Escape") {
    $("kgQuery").value = "";
    $("kgSuggest").hidden = true;
    $("kgSearchStatus").textContent = "输入方剂或药材名，定位画布节点；不在默认画布范围内也会被拉入。";
  }
});
$("kgLocate").onclick = locateKGByQuery;
$("kgSuggest").onclick = event => {
  const button = event.target.closest("[data-node]");
  if (button) locateKGNode(button.dataset.node);
};
window.addEventListener("resize", () => { if (S.view === "graph") drawKGCanvas(); });

const QA_MODES = {
  fast: { label: "极速", note: "优先返回已检索到的古籍原文摘录。" },
  standard: { label: "标准", note: "结合检索结果组织答案，保留原文出处。" },
  expert: { label: "专家", note: "生成模型可用时扩大检索范围并执行逐句自查。" }
};
const SESSION_KEY = "tcm.workbench.sessions";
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
const drawerQA = { turns: [] };
const pendingQA = new Set();

function newSession() {
  return { id: String(Date.now()) + "-" + Math.random().toString(36).slice(2), turns: [] };
}
function rememberSession(item) {
  sessions = [item, ...sessions.filter(s => s.id !== item.id)].slice(0, 8);
  try { localStorage.setItem(SESSION_KEY, JSON.stringify(sessions.map(s => ({ ...s, turns: s.turns.filter(t => t.answer) })))); } catch {}
}
function answerSources(answer) {
  if (answer.sources?.length) return answer.sources;
  return (answer.evidences || []).map((source, i) => ({ ...source, index: i + 1 }));
}

function renderAnswer(answer) {
  const sources = answerSources(answer);
  const indices = new Map(sources.map((s, i) => [Number(s.index) || i + 1, i]));
  const text = esc(answer.text || "").replace(/\[(\d+)\]/g, (raw, value) =>
    indices.has(+value)
      ? '<button type="button" class="loc-link" data-source="' + indices.get(+value) + '">' + raw + "</button>"
      : raw);
  const check = answer.retrieval?.self_check;
  const stats = [
    answer.refused ? "已拒答" : "",
    ({
      stub: "原文摘录", boundary: "诊疗安全边界", graph: "图谱检索", rag: "语义检索",
      "rag-open": "常识补充"
    })[answer.backend] || answer.backend,
    Number.isFinite(answer.elapsed) ? answer.elapsed + " 秒" : "",
    check?.marked ? "自查标出 " + check.marked + " 句未获原文支持"
      : check?.ran ? "已执行自查 · " + (check.cited || 0) + " 句有原文依据" : ""
  ].filter(Boolean);
  return (stats.length ? '<div class="local-note">' + esc(stats.join(" · ")) + "</div>" : "") +
    '<div class="answer-text">' + text + "</div>" +
    (sources.length ? '<div class="src-list">' + sources.map((source, i) =>
      '<button type="button" class="src-card" data-source="' + i + '"' + (source.page_id ? "" : " disabled") +
      "><b>[" + esc(source.index || i + 1) + "] " + esc([source.label || [source.book, source.page_id].filter(Boolean).join(" · "),
        source.line_span || source.line_id || source.line].filter(Boolean).join(" · ")) +
      '</b><span class="src-card-quote">' + esc(source.quote) + "</span></button>").join("") +
      "</div>" : "");
}

function renderConversation(stream, item) {
  const html = item.turns.map((turn, i) => '<div class="msg user"><div class="avatar">問</div>' +
    '<div class="bubble">' + esc(turn.question) + "</div></div>" + (turn.answer
    ? '<div class="msg ai" data-turn="' + i + '"><div class="avatar">醫</div><div class="bubble ' +
      (turn.answer.refused ? "refused" : "") + '">' + renderAnswer(turn.answer) + "</div></div>"
    : '<div class="msg ai"><div class="avatar">醫</div><div class="bubble">' +
      esc(turn.error || "正在检索古籍…") + "</div></div>")).join("");
  stream.innerHTML = html || '<p class="local-note">提问后可点击引用或出处卡片核对原文。</p>';
  stream.scrollTop = stream.scrollHeight;
  stream.onclick = e => {
    const button = e.target.closest("[data-source]");
    if (!button) return;
    const turn = item.turns[+button.closest("[data-turn]").dataset.turn];
    jumpToCitation(answerSources(turn.answer)[+button.dataset.source]);
  };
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

function renderSmartQA() {
  const list = $("sqHistList");
  $("sqHistCnt").textContent = sessions.length;
  list.innerHTML = sessions.map((item, i) => {
    const title = item.turns[0]?.question || "新对话";
    return '<button type="button" class="btn xs session-button ' + (item === session ? "active" : "") +
      '" data-session="' + i + '">' + esc(title) + "</button>";
  }).join("") || '<p class="local-note">暂无对话记录。</p>';
  $("btnSqExport").disabled = !session.turns.some(t => t.answer);
  $("btnSqSend").disabled = pendingQA.has(session);
  $("sqScope").querySelector('[value="current"]').disabled = !curPage().id;
  $("sqScope").querySelector('[value="book"]').disabled = !S.bookId;
  if ((!curPage().id && $("sqScope").value === "current") ||
      (!S.bookId && $("sqScope").value === "book")) $("sqScope").value = "library";
  const pick = $("sqPagePick"), currentId = curPage().id || "";
  const pages = (smartQaPages || S.pages || []).filter(page => page.page_id);
  pick.innerHTML = '<option value="">不指定页 · 全库</option>' + pages.map(page =>
    '<option value="' + esc(page.page_id) + '">' + esc(displayName(page)) + "</option>").join("");
  if (currentId && !pages.some(page => page.page_id === currentId)) {
    pick.innerHTML += '<option value="' + esc(currentId) + '">' + esc(currentId) + "</option>";
  }
  pick.value = currentId;
  $("sqPageBadge").textContent = ({library: "全库", book: "当前书籍", current: "已指定"})[$("sqScope").value];
  renderConversation($("sqStream"), session);
}

function setMode(mode) {
  qaMode = mode;
  $("sqCurModeChip").textContent = "当前：" + QA_MODES[mode].label;
  $("sqModeNote").textContent = QA_MODES[mode].note;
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
};
$("btnSqNew").onclick = () => {
  session = newSession();
  $("sqInput").value = "";
  renderSmartQA();
  $("sqInput").focus();
};

$("sqScope").onchange = () => renderSmartQA();

$("sqPagePick").onchange = async () => {
  const id = $("sqPagePick").value;
  if (!id) {
    await selectPage("");
    $("sqScope").value = "library";
    renderSmartQA();
    return;
  }
  const page = (smartQaPages || S.pages).find(item => item.page_id === id);
  const bookId = page?.book_id || "";
  if (page && bookId !== S.bookId && !await switchBook(bookId, { selectFirst: false })) return;
  if (!await selectPage(id)) return;
  $("sqScope").value = "current";
  renderSmartQA();
  $("sqInput").focus();
};
$("btnSqExport").onclick = () => {
  const text = session.turns.filter(t => t.answer).map(t =>
    "## " + t.question + "\n\n" + t.answer.text + "\n\n" +
    answerSources(t.answer).map((s, i) => "- [" + (s.index || i + 1) + "] " + [
      s.book, s.page_id, s.line_span || s.line_id, s.quote
    ].filter(Boolean).join(" · ")).join("\n")).join("\n\n");
  downloadFile("古籍问答.md", "# 古籍问答\n\n" + text, "text/markdown;charset=utf-8");
};

async function askQuestion(question, smart) {
  question = question.trim();
  if (!question) return;
  const item = smart ? session : drawerQA;
  if (pendingQA.has(item)) return;
  const pageId = curPage().id;
  // 智能问答按「检索范围」；右侧可溯源问答抽屉保持原来的当前页语义。
  const currentOnly = smart ? $("sqScope").value === "current" : Boolean(pageId);
  const bookOnly = smart && $("sqScope").value === "book";
  if (currentOnly && !pageId) return toast("请先选择古籍页。");
  const history = item.turns.filter(t => t.answer).slice(-3).flatMap(t => [
    { role: "user", content: t.question }, { role: "assistant", content: t.answer.text }
  ]);
  const turn = { question };
  item.turns.push(turn);
  pendingQA.add(item);
  const refresh = () => {
    if (smart) renderSmartQA();
    else {
      $("btnSendQA").disabled = pendingQA.has(item);
      renderConversation($("qaStream"), item);
    }
  };
  const input = $(smart ? "sqInput" : "qaInput");
  input.value = "";
  refresh();
  try {
    turn.answer = await post("/api/qa", {
      question, history, mode: smart ? qaMode : "standard",
      scope: bookOnly ? "book" : currentOnly ? "page" : "library",
      ...(bookOnly ? { book_id: S.bookId } : currentOnly ? { page_id: pageId } : {})
    });
    if (smart) rememberSession(item);
  } catch (error) {
    turn.error = "问答失败：" + error.message;
  } finally {
    pendingQA.delete(item);
    refresh();
  }
}

function bindSend(input, button, action) {
  $(button).onclick = () => action($(input).value);
  $(input).onkeydown = e => {
    if (e.key === "Enter" && !e.isComposing) {
      e.preventDefault();
      $(button).click();
    }
  };
}
bindSend("qaInput", "btnSendQA", question => askQuestion(question, false));
bindSend("sqInput", "btnSqSend", question => askQuestion(question, true));

function initQuestions() {
  renderConversation($("qaStream"), drawerQA);
  setMode(qaMode);
  renderSmartQA();
  api("/api/meta").then(data => {
    for (const [id, smart] of [["qaPresetList", false], ["sqPresetList", true]]) {
      const questions = (data.questions || []).filter(item => item.q);
      $(id).innerHTML = questions.slice(0, 6).map(({ q, expect }, i) =>
        '<button type="button" title="' + esc(q) + '" class="qchip ' + (expect === "refuse" ? "refuse" : "") +
        '" data-question="' + i + '">' + esc(q) + "</button>").join("");
      $(id).onclick = e => {
        const button = e.target.closest("[data-question]");
        if (button) askQuestion(questions[+button.dataset.question].q, smart);
      };
    }
  }).catch(() => {
    for (const id of ["qaPresetList", "sqPresetList"]) $(id).textContent = "示例问题暂不可用。";
  });
  api("/api/llm").then(data => {
    $("sqModelBadge").textContent = data.ready ? data.model : "模型未就绪";
    $("sqModelBadge").title = data.note || "";
  }).catch(() => { $("sqModelBadge").textContent = "模型状态未知"; });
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
  async function startLocal(ticket) {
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
        data.append("lang", { "zh-CN": "zh", "yue-Hant-HK": "yue", "en-US": "en" }[$(language).value]);
        try {
          const result = await api("/api/asr", { method: "POST", body: data });
          if (ticket === generation && result.text) $(input).value = result.text;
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
    if (!SpeechRecognition) return startLocal(ticket);
    const speech = new SpeechRecognition();
    recognition = speech;
    speech.lang = $(language).value;
    speech.onstart = () => { $(note).textContent = "正在聆听，再点麦克风结束。"; };
    speech.onresult = e => { if (ticket === generation) $(input).value = e.results[0][0].transcript; };
    let fallback = false;
    speech.onerror = e => {
      if (ticket !== generation) return;
      if (e.error === "network" || e.error === "service-not-allowed") {
        fallback = true;
        recognition = null;
        startLocal(ticket);
      } else if (e.error !== "aborted") toast("语音识别失败：" + e.error);
    };
    speech.onend = () => {
      if (recognition === speech) recognition = null;
      if (!fallback && ticket === generation) reset();
    };
    try { speech.start(); }
    catch { recognition = null; startLocal(ticket); }
  };
  $(cancel).onclick = () => {
    generation++;
    recognition?.abort();
    recognition = null;
    stopLocal(true);
    reset();
  };
}

bindVoice({ button: "btnMic", input: "qaInput", language: "voiceLang", bar: "voiceBar", note: "voiceStatusTxt", cancel: "btnCancelVoice" });
bindVoice({ button: "btnSqMic", input: "sqInput", language: "sqVoiceLang", bar: "sqVoiceBar", note: "sqVoiceTxt", cancel: "btnSqCancelVoice" });


const GUEST_KEY = "tcm.guest.current";
function guestId() {
  try {
    const existing = localStorage.getItem(GUEST_KEY);
    if (/^\d{5}$/.test(existing || "")) return existing;
  } catch {}
  const id = String(10000 + Math.floor(Math.random() * 90000));
  saveGuest(id);
  return id;
}
function saveGuest(id) {
  try { localStorage.setItem(GUEST_KEY, id); } catch {}
}
const CR = {
  id: guestId(), room: "", rooms: [], messages: [], cursor: 0, reply: null,
  selection: 0, invites: new Map(), pending: false, notice: ""
};

function renderRooms() {
  const selected = CR.rooms.find(room => room.id === CR.room);
  $("crGuestName").textContent = "游客" + CR.id;
  $("crRoomTitle").textContent = selected?.name || "古籍研习聊天室";
  $("crRoomKind").textContent = selected ? (selected.kind === "official" ? "官方" : "自建") : "";
  $("crManage").href = CR.room ? query("/lounge", { room: CR.room }) : "/lounge";
  const unread = CR.rooms.reduce((n, room) => n + (room.id === CR.room ? 0 : room.unread || 0), 0);
  $("navChatCnt").textContent = unread;
  $("navChatCnt").hidden = !unread;
  for (const [kind, list, count] of [
    ["official", "crOfficialList", "crOfficialCnt"], ["guest", "crGuestList", "crGuestCnt"]
  ]) {
    const rooms = CR.rooms.filter(room => room.kind === kind);
    $(count).textContent = rooms.length;
    $(list).innerHTML = rooms.map(room => '<button type="button" class="cr-room-item ' +
      (CR.room === room.id ? "cur" : "") + '" data-room="' + esc(room.id) + '"><span class="cr-room-top">' +
      esc(room.name) + (room.unread && room.id !== CR.room ? ' <span class="badge red">' + room.unread + "</span>" : "") +
      '</span><span class="cr-room-desc">' + esc(room.desc || room.topic) + "</span></button>").join("") ||
      '<p class="local-note">暂无房间</p>';
  }
  $("btnCrSend").disabled = !selected || CR.pending;
  $("btnCrAskBot").disabled = !selected || CR.pending;
  $("btnCrExport").disabled = !selected;
}

function selectRoom(id) {
  CR.selection++;
  CR.room = id;
  syncAddress();
  CR.messages = [];
  CR.cursor = 0;
  CR.reply = null;
  $("crSearch").value = "";
  $("crNoticeTxt").textContent = "正在读取房间公告…";
  $("btnCrEditNotice").hidden = true;
  $("crMemberList").replaceChildren();
  $("crStatus").textContent = "";
  $("crMemberCnt").textContent = "0 在线";
  renderChatReply();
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
  const filter = $("crSearch").value.trim().toLowerCase();
  const messages = CR.messages.filter(msg => !filter ||
    (String(msg.text || "") + " " + (msg.q || "")).toLowerCase().includes(filter));
  stream.innerHTML = messages.map(msg => {
    const bot = msg.kind === "qa";
    const answer = { text: msg.text, refused: msg.refused, sources: msg.cites || [] };
    const clock = msg.at ? new Date(msg.at * 1000).toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" }) : "";
    return '<article class="cr-msg ' + (msg.id === CR.id ? "me" : "") + '" data-seq="' + esc(msg.seq) + '">' +
      '<div class="avatar">' + (bot ? "醫" : "客") + '</div><div class="cr-body"><div class="cr-msg-hd"><b>' +
      esc(bot ? "古籍问答助手" : msg.name) + "</b><span>" + esc(clock) +
      '</span><button type="button" class="btn xs" data-reply>引用</button></div><div class="cr-bubble">' +
      (msg.reply ? '<p class="local-note">引用 ' + esc(msg.reply_name) + " · " + esc(msg.reply_text) + "</p>" : "") +
      (bot ? "<b>" + esc(msg.q) + "</b>" + renderAnswer(answer) : '<div class="answer-text">' + esc(msg.text) + "</div>") +
      "</div></div></article>";
  }).join("") || '<p class="local-note">' + (filter ? "没有匹配的消息" : "暂无消息") + "</p>";
  if (scroll || bottom) stream.scrollTop = stream.scrollHeight;
}

$("crStream").onclick = e => {
  const article = e.target.closest("[data-seq]");
  if (!article) return;
  const msg = CR.messages.find(row => row.seq === +article.dataset.seq);
  if (!msg) return;
  const cite = e.target.closest("[data-source]");
  if (cite) jumpToCitation(msg.cites?.[+cite.dataset.source]);
  if (e.target.closest("[data-reply]")) {
    CR.reply = msg;
    renderChatReply();
    $("crInput").focus();
  }
};
$("crSearch").oninput = () => renderChatMessages(false);

function renderChatReply() {
  $("crReplyBar").classList.toggle("show", Boolean(CR.reply));
  $("crReplyTxt").textContent = CR.reply ? "引用：" + String(CR.reply.q || CR.reply.text).slice(0, 80) : "";
}
$("btnCrCancelReply").onclick = () => { CR.reply = null; renderChatReply(); };

function renderInvites() {
  $("crInvites").innerHTML = [...CR.invites.values()].map(invite =>
    '<div class="local-note"><b>' + esc(invite.name) + "</b> 邀请你加入 " + esc(invite.room_name) +
    '<div><button type="button" class="btn xs" data-action="accept" data-invite="' + esc(invite.id) +
    '">加入</button> <button type="button" class="btn xs" data-action="decline" data-invite="' + esc(invite.id) +
    '">拒绝</button></div></div>').join("");
}
$("crInvites").onclick = async e => {
  const button = e.target.closest("[data-invite]");
  const invite = CR.invites.get(button?.dataset.invite);
  if (!invite) return;
  button.disabled = true;
  try {
    await post("/api/chat/invite/respond", { id: invite.id, me: CR.id, action: button.dataset.action });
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
      CR.messages = [...CR.messages, ...snapshot.messages].slice(-250);
      renderChatMessages(false);
    }
    CR.notice = notice.text || "";
    $("crNoticeTxt").textContent = CR.notice ? "公告：" + CR.notice : "暂无房间公告";
    $("btnCrEditNotice").hidden = !notice.can_manage;
    $("crMemberCnt").textContent = snapshot.online + " 在线";
    $("crMemberList").innerHTML = (snapshot.members || []).map(member =>
      '<div class="cr-member"><span>' + esc(member.name) + '</span> <span class="badge ' +
      (member.online ? "ok" : "") + '">' + (member.online ? "在线" : "离线") + "</span></div>").join("");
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
  const room = CR.room;
  const selection = CR.selection;
  CR.pending = true;
  renderRooms();
  try {
    const identity = { room, id: CR.id };
    if (ask) await post("/api/chat/ask", { ...identity, question: text, mode: "fast" });
    else await post("/api/chat/send", { ...identity, text, reply: CR.reply?.seq });
    if (selection === CR.selection) {
      $("crInput").value = "";
      CR.reply = null;
      renderChatReply();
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
    $("crInput").value = "@古籍问答助手 ";
    return $("crInput").focus();
  }
  sendChat($("crInput").value, true);
};
$("btnCrExport").onclick = () => {
  if (CR.room) location.assign(query("/api/chat/export", { room: CR.room, id: CR.id }));
};
$("btnCrRename").onclick = () => {
  const id = prompt("输入要使用的五位游客编码", CR.id)?.trim();
  if (!id || id === CR.id) return;
  if (!/^\d{5}$/.test(id)) return toast("游客编码须为五位数字。");
  CR.id = id;
  saveGuest(id);
  CR.invites.clear();
  renderInvites();
  selectRoom(CR.room);
  refreshChat();
};
$("btnCrNewRoom").onclick = async () => {
  const name = prompt("新房间名称（2–20 字）")?.trim();
  if (!name) return;
  $("btnCrNewRoom").disabled = true;
  try {
    const { room } = await post("/api/rooms", { name, owner: CR.id });
    selectRoom(room.id);
    refreshChat();
  } catch (error) {
    toast("创建房间失败：" + error.message);
  } finally {
    $("btnCrNewRoom").disabled = false;
  }
};
$("btnCrEditNotice").onclick = async () => {
  const text = prompt("房间公告（留空可撤下）", CR.notice);
  if (text == null || !CR.room) return;
  try {
    await post("/api/chat/notice", { room: CR.room, id: CR.id, text: text.trim() });
    refreshChat();
  } catch (error) {
    toast("公告保存失败：" + error.message);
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
    switchStructTab(demo);
    $("viewRecognize").querySelector(".col-struct").scrollIntoView({ block: "nearest" });
  } else if (demo === "citation" || demo === "refusal") {
    switchView("recognize");
    setQAOpen(true);
    $("qaInput").value = demo === "citation" ? question : "这个方子能治好我的失眠吗？该吃多少？";
    $("qaInput").focus();
  } else if (demo === "expert") {
    switchView("smartqa");
    setMode("expert");
    $("sqInput").value = question;
    $("sqInput").focus();
  } else if (demo === "chat") {
    CR.room = CR.room || "o-peiwu";
    switchView("chat");
    $("crInput").value = "@古籍问答助手 " + question;
    $("crInput").focus();
  }
};

boot();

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
function fieldHTML(label, field) {
  field = field || {};
  return '<div><b>' + esc(label) + '：</b>' + esc(field.value || '—') + (field.status ? '（' + esc(field.status) + '）' : '') + evidenceHTML(field.evidences) + '</div>';
}
function compositionHTML(rows) {
  return (rows || []).map(row => '<div class="audit-card" data-composition-row>' +
    fieldHTML('药材', row.herb) + fieldHTML('剂量', row.dose) + fieldHTML('炮制', row.processing) +
    (row.qualifier ? '<div>限定：' + esc(row.qualifier) + evidenceHTML(row.qualifier_evidences) + '</div>' : '') + '</div>').join('') || '<p class="local-note">暂无配伍</p>';
}
function differenceHTML(diff) {
  const sets = diff.compositions || (diff.rows ? [diff.rows] : []);
  return '<details data-knowledge-difference><summary>' + esc((diff.formula_name || '') + ' 配伍差异 · ' + (diff.type || '')) + '</summary>' +
    sets.map((rows, i) => '<div><b>记录 ' + (i + 1) + '</b>' + compositionHTML(rows) + '</div>').join('') + evidenceHTML(diff.evidences) + '</details>';
}
function renderKnowledge(data) {
  const term = $('knowledgeFilter').value.trim().toLocaleLowerCase();
  const match = text => !term || String(text || '').toLocaleLowerCase().includes(term);
  const formulas = (data.formulas || []).filter(group => match([group.name, ...(group.aliases || []), ...(group.entries || []).flatMap(e => (e.composition || []).map(r => r.herb?.value))].join(' ')));
  const entities = (data.entities || []).filter(item => match([item.name, ...(item.aliases || [])].join(' ')));
  const unresolved = data.unresolved || {};
  $('knowledgeStatus').textContent = (data.book?.title || '当前书籍') + ' · 方剂 ' + (data.formulas || []).length + ' 组 · 实体 ' + (data.entities || []).length + ' 项';
  $('knowledgeContent').innerHTML = '<h3>方剂</h3>' + (formulas.map(group => '<details data-formula-group><summary>' + esc(group.name || '未命名方剂') + ' · 别名：' + esc((group.aliases || []).join('、') || '—') + ' · ' + (group.entries || []).length + ' 条' + (group.has_conflict ? ' · 存在差异' : '') + '</summary>' +
    (group.entries || []).map(entry => '<details data-formula-entry><summary>' + esc((entry.name?.value || group.name || '未命名') + ' · 第 ' + (entry.page_no ?? '?') + ' 页 · ' + (entry.status || '')) + '</summary>' + fieldHTML('方名', entry.name) + evidenceHTML(entry.evidences) + compositionHTML(entry.composition) +
      (entry.facts || []).map(f => '<div><b>' + esc(f.relation) + '：</b>' + esc(f.value) + (f.qualifier ? '（' + esc(f.qualifier) + '）' : '') + evidenceHTML(f.evidences) + evidenceHTML(f.subject_evidences) + evidenceHTML(f.condition_evidences) + '</div>').join('') + '</details>').join('') +
    (group.differences || []).map(differenceHTML).join('') + '</details>').join('') || '<p>没有匹配的方剂。</p>') +
    '<h3>实体</h3>' + (entities.map(item => '<details data-knowledge-entity><summary>' + esc(item.name + ' · ' + item.type + ' · 别名：' + (item.aliases || []).join('、')) + '</summary>' + evidenceHTML(item.evidences) + '</details>').join('') || '<p>没有匹配的实体。</p>') +
    '<h3>待核查</h3>' + (unresolved.audits || []).map(item => '<div class="audit-card" data-knowledge-audit><b>' + esc([item.relation, item.tail, item.reason].filter(Boolean).join(' · ') || '待核查') + '</b><div>' + esc(item.quote || '') + '</div>' + evidenceHTML(item.evidences) + '</div>').join('') +
    (unresolved.formula_differences || []).map(differenceHTML).join('') + (unresolved.graph_conflicts || []).map(item => '<div class="audit-card" data-graph-conflict>' + esc([item.head, item.relation, item.tails, item.qualifier].filter(Boolean).join(' · ')) + evidenceHTML(item.evidences) + compositionHTML(item.rows) + '</div>').join('') +
    '<h3>疑似续方</h3>' + ((data.cross_page_hints || []).map(hint => '<div class="audit-card" data-cross-page-hint><b>疑似续方</b> ' + esc((hint.reasons || []).join('；')) + '<div>前页：' + evidenceHTML(hint.previous_evidences) + '</div><div>后页：' + evidenceHTML(hint.next_evidences) + '</div></div>').join('') || '<p>暂无疑似续方。</p>');
}
async function loadKnowledge(id = S.bookId) {
  if (!id) { $('knowledgeStatus').textContent = '请选择书籍以查看全书知识。'; $('knowledgeContent').replaceChildren(); return; }
  const generation = knowledgeGeneration.get(id) || 0;
  if (knowledgeCache.has(id)) { if (S.bookId === id && !$("bookKnowledge").hidden) renderKnowledge(knowledgeCache.get(id)); return; }
  if (S.bookId === id && !$('bookKnowledge').hidden) { $('knowledgeStatus').textContent = '正在读取全书知识…'; $('knowledgeContent').replaceChildren(); }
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
  $('modePage').classList.toggle('active', !book); $('modeBook').classList.toggle('active', book);
  if (book) loadKnowledge();
}
$('modePage').onclick = () => setKnowledgeMode(false);
$('modeBook').onclick = () => setKnowledgeMode(true);
$('knowledgeFilter').oninput = () => { const data = knowledgeCache.get(S.bookId); if (data) renderKnowledge(data); };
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
$('knowledgeGraph').onclick = () => { $('btnGraphReturnKnowledge').hidden = false; S.kgScope = 'book'; for (const [id, scope] of [['btnKgScopeCur', 'cur'], ['btnKgScopeBook', 'book'], ['btnKgScopeAll', 'all']]) $(id).classList.toggle('active', scope === 'book'); switchView('graph'); };
$('btnGraphReturnKnowledge').onclick = () => { switchView('recognize'); setKnowledgeMode(true); };
window.addEventListener('workbench:book-selected', () => { if (!$('bookKnowledge').hidden) loadKnowledge(); });
window.addEventListener('workbench:book-changed', e => {
  const id = e.detail?.bookId || '';
  knowledgeGeneration.set(id, (knowledgeGeneration.get(id) || 0) + 1); knowledgeCache.delete(id);
  if (id && !e.detail?.deleted) loadKnowledge(id);
  else if (S.bookId === id && !$('bookKnowledge').hidden) { $('knowledgeStatus').textContent = '该书籍已删除。'; $('knowledgeContent').replaceChildren(); }
  if (S.view === 'graph' && (S.kgScope === 'all' || S.bookId === id)) loadGraph();
});
