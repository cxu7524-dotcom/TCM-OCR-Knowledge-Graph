// 识别工作台。宽度只决定分栏，工具密度和书架高度独立调整。
(() => {
  const root = document.getElementById("viewRecognize");
  if (!root) return;
  const shell = root.closest(".app-shell");
  const panels = { scan: $("scanPane"), results: $("resultsPane") };
  const keys = Object.keys(panels);
  const names = { scan: "古籍原图", results: "识别结果"};
  const wide = matchMedia("(width > 760px)");
  const optional = matchMedia("(760px < width <= 1050px)");
  const large = matchMedia("(width >= 1800px)");
  const ordinary = matchMedia("(width >= 1440px)");
  const state = () => large.matches ? "large" : ordinary.matches ? "standard" :
    optional.matches ? "split" : wide.matches ? "compact" : "single";
  const storageKey = "tcm.recognize.layout.v2";
  let order = [...keys], sizes = {}, deckAbove = false, stripRatio = null;
  let splitPair = false, single = "scan", focus = false, autoShare = null;
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey) || localStorage.getItem("tcm.recognize.layout.v1"));
    if (Array.isArray(saved?.order) && saved.order.length === 2 && keys.every(k => saved.order.includes(k))) {
      order = saved.order;
      deckAbove = saved.deckAbove === true;
      splitPair = saved.splitPair === true;
      if (Number.isFinite(saved.stripRatio) && saved.stripRatio >= 0 && saved.stripRatio <= .55) stripRatio = saved.stripRatio;
      for (const mode of ["split", "compact", "standard", "large"]) {
        const widths = saved.sizes?.[mode] || saved.sizes?.pair;
        if (keys.every(k => Number.isFinite(widths?.[k]) && widths[k] > 0 && widths[k] < 100000))
          sizes[mode] = {scan: widths.scan, results: widths.results};
      }
    }
  } catch {}
  function save() {
    try { localStorage.setItem(storageKey, JSON.stringify({order, sizes, deckAbove, stripRatio, splitPair})); } catch {}
  }

  const splitters = Array.from({ length: Math.max(0, keys.length - 1) }, (_, index) => {
    const el = document.createElement("div");
    el.className = "pane-split";
    el.tabIndex = 0;
    el.setAttribute("role", "separator");
    el.setAttribute("aria-orientation", "vertical");
    el.title = "左右拖动调整宽度，双击恢复默认宽度";
    el.addEventListener("pointerdown", e => start(e, { index, ...measure(index) }));
    el.addEventListener("dblclick", resetWidths);
    el.addEventListener("keydown", e => {
      if (e.key === "Enter") return resetWidths();
      const amount = { ArrowLeft: -20, ArrowRight: 20, Home: -Infinity, End: Infinity }[e.key];
      if (amount === undefined) return;
      e.preventDefault();
      resize(measure(index), amount);
      save();
    });
    return el;
  });

  function measure(index) {
    const shown = order;
    const left = shown[index], right = shown[index + 1];
    const widths = Object.fromEntries(shown.map(k => [k, panels[k].getBoundingClientRect().width]));
    const min = k => parseFloat(getComputedStyle(panels[k]).minWidth) || 0;
    return { left, right, widths, lower: min(left) - widths[left], upper: widths[right] - min(right) };
  }
  function applyWidths(widths = sizes[state()]) {
    const share = ordinary.matches ? (autoShare ?? 50) : 50;
    root.style.setProperty("--scan-weight", share);
    root.style.setProperty("--result-weight", 100 - share);
    for (const k of keys) {
      panels[k].classList.toggle("pane-sized", !!widths?.[k]);
      panels[k].style.setProperty("--pane-weight", widths?.[k] || "");
    }
  }
  function resize(data, delta) {
    const { left, right, widths, lower, upper } = data;
    const shift = Math.min(upper, Math.max(lower, delta));
    sizes[state()] = { ...widths, [left]: widths[left] + shift, [right]: widths[right] - shift };
    applyWidths();
  }
  function resetWidths() {
    delete sizes[state()];
    autoShare = null;
    adaptToPage();
    applyWidths();
    save();
  }
  function layout() {
    const shown = order;
    splitters.forEach((bar, i) => {
      bar.hidden = !shown[i + 1];
      if (!bar.hidden) {
        panels[shown[i]].after(bar);
        bar.setAttribute("aria-label", names[shown[i]] + "与" + names[shown[i + 1]] + "的宽度");
        bar.setAttribute("aria-controls", panels[shown[i]].id);
      }
    });
    applyWidths();
  }
  function arrange() {
    // 同步 DOM 顺序，使键盘焦点也按新的阅读顺序移动。
    for (const k of order) root.append(panels[k]);
    layout();
  }
  function swap(a, b) {
    order = order.map(k => k === a ? b : k === b ? a : k);
    arrange();
    save();
    panels[a].querySelector(".pane-grip")?.focus({ preventScroll: true });
  }
  function describeWidths() {
    if (!wide.matches || shell.dataset.pane || !root.clientWidth) return;
    splitters.forEach((bar, i) => {
      if (bar.hidden) return;
      const { left, right, widths, lower, upper } = measure(i);
      const total = widths[left] + widths[right];
      if (!total) return;
      const percent = delta => Math.round(100 * (widths[left] + delta) / total);
      bar.setAttribute("aria-valuemin", percent(lower));
      bar.setAttribute("aria-valuemax", percent(upper));
      bar.setAttribute("aria-valuenow", percent(0));
    });
  }

  const reader = document.getElementById("scanReader");
  const deck = document.getElementById("scanDeck");
  const divider = document.getElementById("scanSplit");
  const shelf = document.getElementById("scanShelf");
  const hasScanDeck = Boolean(reader && deck && divider && shelf);
  const card = reader?.parentElement;
  const fixedRows = hasScanDeck
    ? [...reader.children, ...deck.children, divider].filter(el => !el.classList.contains("scan-canvas") && el !== shelf)
    : [];
  const rowSpace = () => card.clientHeight - fixedRows.reduce((h, el) => h + el.offsetHeight, 0);
  const maxStrip = space => Math.max(0, Math.floor(Math.min(space * .55, space - 205)));
  function fitRows() {
    if (!hasScanDeck || !card.clientHeight) return;
    const space = rowSpace();
    const limit = maxStrip(space);
    // 缩略图只占可分配空间，短屏优先保留原图和所有操作按钮。
    const auto = card.clientHeight < 850 || document.documentElement.dataset.density === "compact" ? 0 :
      card.clientHeight >= 1150 ? 99 : 50;
    const wanted = stripRatio === null ? auto : Math.round(stripRatio * space);
    const height = limit < 50 || wanted < 25 ? 0 : Math.max(50, Math.min(limit, wanted));
    shelf.style.setProperty("--strip-height", height + "px");
    shelf.classList.toggle("strip-hidden", !height);
    divider.setAttribute("aria-valuemin", "0");
    divider.setAttribute("aria-valuemax", String(limit));
    divider.setAttribute("aria-valuenow", String(height));
    divider.setAttribute("aria-valuetext", height ? "缩略图区 " + height + " 像素" : "缩略图已收起");
  }
  function sizeRows(px) {
    if (!hasScanDeck) return;
    const space = rowSpace();
    stripRatio = space > 0 ? Math.max(0, Math.min(px, maxStrip(space))) / space : 0;
    fitRows();
  }
  function placeRows() {
    if (!hasScanDeck) return;
    deck.classList.toggle("above", deckAbove);
    if (deckAbove) card.prepend(deck, divider);
    else card.append(divider, deck);
    fitRows();
  }
  function swapRows() {
    if (!hasScanDeck) return;
    deckAbove = !deckAbove;
    placeRows();
    save();
  }
  function resetHeight() {
    if (!hasScanDeck) return;
    stripRatio = null;
    fitRows();
    save();
  }
  if (hasScanDeck) {
    const rowObserver = new ResizeObserver(fitRows);
    for (const el of [card, ...fixedRows]) rowObserver.observe(el);
    placeRows();
    const currentHeight = () => Number(divider.getAttribute("aria-valuenow"));
    divider.addEventListener("pointerdown", e => start(e, { vertical: true, height: currentHeight(), ratio: stripRatio }));
    divider.addEventListener("dblclick", resetHeight);
    divider.addEventListener("keydown", e => {
      if (e.key === "Enter") return resetHeight();
      const step = deckAbove ? 49 : -49;
      const delta = { ArrowUp: -step, ArrowDown: step, Home: -Infinity, End: Infinity }[e.key];
      if (delta === undefined) return;
      e.preventDefault();
      sizeRows(currentHeight() + delta);
      save();
    });
  }

  const options = document.getElementById("paneOptions");
  const preview = document.createElement("div");
  preview.className = "pane-preview";
  preview.hidden = true;
  document.body.append(preview);
  function showOptions(key) {
    if (!options) return;
    options.querySelector("h2").textContent = (key === "deck" ? "选页与上传" : names[key]) + " · 布局";
    const form = options.querySelector("form");
    form.replaceChildren();
    function action(label, run) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "btn";
      button.textContent = label;
      button.onclick = () => { options.close(); run(); };
      form.append(button);
    }
    if (hasScanDeck && (key === "scan" || key === "deck")) {
      action("将选页与上传区移至原图" + (deckAbove ? "下方" : "上方"), swapRows);
      action("恢复自动高度", resetHeight);
    }
    if (key !== "deck") {
      for (const other of order) {
        if (other !== key) action("与「" + names[other] + "」交换位置", () => swap(key, other));
      }
    }
    action("恢复默认布局", () => {
      restore();
      (key === "deck" ? deck?.querySelector(".deck-grip") : panels[key]?.querySelector(".pane-grip"))?.focus();
    });
    options.showModal();
  }
  if (options) options.querySelector("header button").onclick = () => options.close();

  let drag = null, suppressClick = false;
  function start(event, data) {
    if (drag || !event.isPrimary || event.button !== 0) return;
    // 阻止跨过扫描图时触发浏览器原生拖图，保留手柄的键盘焦点。
    event.preventDefault();
    const el = event.currentTarget;
    el.focus({ preventScroll: true });
    suppressClick = false;
    drag = { ...data, el, x: event.clientX, y: event.clientY, id: event.pointerId, original: sizes[state()] };
    el.setPointerCapture(event.pointerId);
  }
  function move(event) {
    if (!drag || drag.id !== event.pointerId) return;
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(dx, dy) < 4) return;
    drag.moved = true;
    root.classList.add("pane-dragging");
    root.style.setProperty("--pane-cursor", drag.key ? "grabbing" : drag.vertical ? "row-resize" : "col-resize");
    drag.el.classList.add("moving");
    if (drag.vertical) return sizeRows(drag.height + (deckAbove ? dy : -dy));
    if (!drag.key) return resize(drag, dx);

    const hit = document.elementFromPoint(event.clientX, event.clientY);
    const fromDeck = drag.key === "deck";
    const rowTarget = hasScanDeck ? (fromDeck ? reader : deck) : null;
    drag.swapRows = Boolean(rowTarget) && (fromDeck || drag.key === "scan") && rowTarget.contains(hit);
    if (rowTarget) rowTarget.classList.toggle("row-target", drag.swapRows);
    if (!fromDeck) panels[drag.key].classList.toggle("pane-origin", !drag.swapRows);
    drag.target = !fromDeck && order.find(k => k !== drag.key && panels[k].contains(hit));
    for (const k of keys) panels[k].classList.toggle("pane-drop", k === drag.target);
    preview.textContent = drag.target ? "松开与「" + names[drag.target] + "」交换" : "拖至其他区域交换位置";
    if (drag.swapRows) preview.textContent = "松开交换上下位置";
    else if (fromDeck) preview.textContent = "拖至原图区域交换位置";
    preview.hidden = false;
    preview.style.left = Math.min(innerWidth - preview.offsetWidth - 6, event.clientX + 12) + "px";
    preview.style.top = Math.max(4, event.clientY - 45) + "px";
  }
  function finish(commit) {
    if (!drag) return;
    const { el, key, target, moved, original, id, vertical, ratio, swapRows: switchRows } = drag;
    drag = null;
    if (el.hasPointerCapture(id)) el.releasePointerCapture(id);
    root.classList.remove("pane-dragging");
    el.classList.remove("moving");
    reader?.classList.remove("row-target");
    deck?.classList.remove("row-target");
    preview.hidden = true;
    for (const pane of Object.values(panels)) pane.classList.remove("pane-drop", "pane-origin");
    suppressClick = moved || !commit;
    if (!moved) return;
    if (vertical) {
      if (commit) save();
      else { stripRatio = ratio; fitRows(); }
    } else if (key) {
      if (commit && switchRows) swapRows();
      else if (commit && target) swap(key, target);
    } else if (commit) save();
    else {
      sizes[state()] = original;
      applyWidths();
    }
  }
  for (const key of [...keys, ...(hasScanDeck ? ["deck"] : [])]) {
    const grip = key === "deck" ? deck.querySelector(".deck-grip") : panels[key].querySelector(".pane-grip");
    if (!grip) continue;
    if (key !== "deck") grip.title = "拖动交换位置，点击调整或恢复布局";
    grip.setAttribute("aria-label", "移动" + (names[key] || "选页与上传区") + "或设置布局");
    grip.setAttribute("aria-haspopup", "dialog");
    grip.addEventListener("pointerdown", event => start(event, { key }));
    grip.addEventListener("click", event => {
      if (!event.detail || !suppressClick) showOptions(key);
    });
  }
  root.addEventListener("pointermove", move);
  root.addEventListener("pointerup", event => {
    if (event.pointerId !== drag?.id) return;
    finish(true);
  });
  for (const type of ["pointercancel", "lostpointercapture"]) {
    root.addEventListener(type, event => { if (drag?.id === event.pointerId) finish(false); });
  }
  window.addEventListener("blur", () => finish(false));
  window.addEventListener("resize", () => finish(false));
  document.addEventListener("keydown", e => { if (e.key === "Escape") finish(false); });
  // Only the first usable page determines automatic proportions. Consecutive pages stay steady.
  function adaptToPage() {
    const p = curPage();
    if (autoShare !== null || !p.id) return;
    const ratio = p.width / p.height;
    autoShare = ratio <= .8 ? 42 : ratio > 1.1 ? 60 : 50;
    applyWidths();
  }
  function refreshPanes() {
    const active = focus || !wide.matches || (optional.matches && !splitPair) ? single : "pair";
    const before = shell.dataset.pane || "pair";
    if (active === "pair") delete shell.dataset.pane;
    else shell.dataset.pane = active;
    shell.toggleAttribute("data-focus", focus);
    shell.toggleAttribute("data-optional-pair", optional.matches);
    for (const button of $("paneSwitcher").querySelectorAll("[data-pane]"))
      button.setAttribute("aria-pressed", String(button.dataset.pane === active));
    for (const button of document.querySelectorAll("[data-layout]"))
      button.disabled = button.dataset.layout !== "auto" && !wide.matches;
    if (active === "results") setScanShelf(false);
    applyWidths();
    fitRows();
    if (before !== active) {
      // A hidden panel cannot receive scrollIntoView until it has a layout box.
      requestAnimationFrame(() => {
        if (before === "results") root.querySelector("#bboxLayer .sel, #bboxLayer .chosen, #citationBbox")?.scrollIntoView({block:"nearest",inline:"nearest"});
        if (before === "scan") root.querySelector("#lineList .sel, #lineList .chosen")?.scrollIntoView({block:"nearest"});
      });
    }
  }
  function restore() {
    order = [...keys];
    sizes = {};
    deckAbove = splitPair = focus = false;
    stripRatio = autoShare = null;
    single = "scan";
    adaptToPage();
    placeRows();
    arrange();
    refreshPanes();
    save();
  }
  function showPane(key, immersive = false) {
    if (key === "pair" && !wide.matches) return;
    if (key !== "pair") single = key;
    if (optional.matches && !immersive) splitPair = key === "pair";
    focus = immersive;
    refreshPanes();
    if (!focus) save();
  }
  $("resetPanes").onclick = restore;
  $("leaveFocus").onclick = () => { focus = false; refreshPanes(); };
  $("paneSwitcher").addEventListener("click", event => {
    const key = event.target.dataset.pane;
    if (key) showPane(key, key !== "pair" && focus);
  });
  $("paneLayout").addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    const choice = button.dataset.layout;
    if (button.dataset.focus) showPane(button.dataset.focus, true);
    if (choice === "auto") {
      if (optional.matches) splitPair = false;
      focus = false;
      resetWidths();
      refreshPanes();
    } else if (choice) {
      sizes[state()] = {scan: Number(choice), results: 100 - Number(choice)};
      showPane("pair");
    }
  });
  for (const breakpoint of [wide, optional, ordinary, large]) breakpoint.addEventListener("change", refreshPanes);
  new MutationObserver(() => {
    if (!root.classList.contains("active") && focus) { focus = false; refreshPanes(); }
  }).observe(root, {attributes: true, attributeFilter: ["class"]});
  new MutationObserver(fitRows).observe(document.documentElement, {attributes:true,attributeFilter:["data-density"]});

  // Page numbers in bound books may have gaps. Loose scans use their library order.
  const index = () => S.pages.findIndex(page => page.page_id === S.pageId);
  function syncPages() {
    adaptToPage();
    const i = index(), total = S.pages.length;
    const number = S.bookId && S.pages[i]?.page_no || i + 1;
    $("pagePosition").textContent = i < 0 ? "未选页" : S.bookId ? "第 " + number + " 页" : number + " / " + total;
    $("switchPage").textContent = $("pagePosition").textContent;
    $("pagePosition").title = S.bookId ? "跳到书中页号，共 " + total + " 页" : "按散页顺序跳转";
    $("pagePosition").disabled = !total;
    $("switchPrev").disabled = $("pagePrev").disabled = i <= 0;
    $("switchNext").disabled = $("pageNext").disabled = i < 0 || i >= total - 1;
    $("jumpNumber").value = i < 0 ? "" : number;
    $("jumpLabel").textContent = S.bookId ? "书中页号" : "散页序号";
  }
  function navigate(page) {
    if (!page || page.page_id === S.pageId) return;
    S.returnOrigin = null;
    setScanShelf(false);
    selectPage(page.page_id);
  }
  $("pagePrev").onclick = $("switchPrev").onclick = () => navigate(S.pages[index() - 1]);
  $("pageNext").onclick = $("switchNext").onclick = () => navigate(S.pages[index() + 1]);
  $("jumpNumber").oninput = e => e.target.setCustomValidity("");
  $("pagePosition").onclick = () => { syncPages(); $("jumpNumber").setCustomValidity(""); $("jumpNumber").select(); };
  $("pageForm").onsubmit = event => {
    event.preventDefault();
    const input = $("jumpNumber");
    const value = input.value.replace(/^0+(?=\d)/, "");
    const page = S.bookId ? S.pages.find(p => String(p.page_no) === value) : S.pages[Number(value) - 1];
    if (!page) {
      input.setCustomValidity("当前书架没有这一页");
      input.reportValidity();
      return;
    }
    $("pageJump").hidePopover();
    navigate(page);
  };
  document.addEventListener("keydown", event => {
    if (S.view !== "recognize" || event.defaultPrevented || document.querySelector("dialog[open], :popover-open")) return;
    if (event.key === "Escape" && focus) { $("leaveFocus").click(); return; }
    if (!event.altKey || event.ctrlKey || event.metaKey || event.target.closest("input,textarea,select,[contenteditable]")) return;
    if (event.key === "1" || event.key === "2") showPane(event.key === "1" ? "scan" : "results", true);
    else if (event.key === "ArrowUp") $("pagePrev").click();
    else if (event.key === "ArrowDown") $("pageNext").click();
    else return;
    event.preventDefault();
  });
  window.recognitionLayout = {
    syncPages,
    reveal(key) {
      if (key !== "results" && key !== "scan") return;
      // Remember the active side when a two-pane window becomes narrow.
      single = key;
      if (shell.dataset.pane && shell.dataset.pane !== key) refreshPanes();
    }
  };
  root.classList.add("panes-ready");
  arrange();
  syncPages();
  refreshPanes();
  const observer = new ResizeObserver(describeWidths);
  for (const pane of Object.values(panels)) observer.observe(pane);
})();
