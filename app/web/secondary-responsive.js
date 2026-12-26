// Keep the original controls and their business handlers when changing layouts.
(() => {
  const byId = id => document.getElementById(id);
  const layout = byId("viewPageLayout");
  if (layout) {
    // One toolbar at desktop widths; the same navigation wraps below on phones.
    byId("btnLayoutBack").before(layout.querySelector(".layout-nav"));
  }

  const source = byId("plainReadingSource");
  if (source) {
    const showFullTitle = () => { source.title = source.textContent; };
    new MutationObserver(showFullTitle).observe(source, { childList: true });
    showFullTitle();
  }
  const view = byId("viewSmartQA");
  if (!view) return;
  const side = view.querySelector(".sq-side");
  const header = view.querySelector(".sq-main .layout-masthead");
  const tools = header.querySelector(".hd-tools");
  const stream = byId("sqStream");
  const presets = byId("sqPresets");
  const scope = byId("sqScope");
  const currentMode = byId("sqCurModeChip");
  side.id = "sqConsole";

  function control(text, name) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "btn xs " + name;
    button.textContent = text;
    button.setAttribute("aria-controls", side.id);
    return button;
  }
  const toggle = control("设置与历史", "sq-console-toggle");
  const close = control("收起", "sq-console-close");
  const examples = control("示例", "sq-console-examples");
  examples.setAttribute("aria-controls", presets.id);
  examples.title = "示例问题";
  examples.onclick = () => { presets.open = !presets.open; };
  presets.addEventListener("toggle", () => examples.setAttribute("aria-expanded", String(presets.open)));
  byId("sqPresetList").addEventListener("click", event => {
    if (event.target.closest("[data-question]") && !examples.hidden) presets.open = false;
  });
  const modeButton = control("", "sq-console-mode");
  modeButton.title = "调整回答模式和联网补充";
  const scopeButton = control("", "sq-console-scope");
  const pageNumber = document.createElement("b");
  const scopeName = document.createElement("span");
  scopeButton.append(scopeName, pageNumber);
  const shortcuts = document.createElement("div");
  shortcuts.className = "sq-shortcuts";
  shortcuts.append(toggle, examples);
  header.prepend(shortcuts);
  modeButton.append(currentMode);
  tools.before(modeButton, scopeButton);
  tools.prepend(byId("btnSqNew"));
  side.querySelector(".card-hd").append(close);
  byId("btnSqExport").title = "导出 Markdown";
  byId("btnSqExport").textContent = "导出";

  // Keep errors visible outside the collapsible panel, next to the composer.
  const note = document.createElement("small");
  note.className = "sq-reference-note";
  note.textContent = "仅供参考、非诊疗建议";
  view.querySelector(".qa-foot").before(byId("sqPageError"));
  view.querySelector(".qa-foot").after(note);

  // A phone uses a transient drawer. Wider windows remember their own preference
  // independently of the laptop layout, even when switching monitors.
  const phone = matchMedia("(max-width: 760px)");
  const laptop = matchMedia("(max-width: 1480px)");
  const storageKey = () => "tcm.qa.sidebar.v1." + (laptop.matches ? "laptop" : "desktop");
  function isOpen() {
    return phone.matches ? side.matches(":popover-open") : !side.hidden;
  }
  function describe() {
    toggle.setAttribute("aria-expanded", String(isOpen()));
    toggle.title = isOpen() ? "收起设置与历史" : "展开设置与历史";
  }
  function adapt() {
    if (side.matches(":popover-open")) side.hidePopover();
    if (phone.matches) {
      side.popover = "auto";
      side.hidden = false;
    } else {
      side.removeAttribute("popover");
      let preference;
      try { preference = localStorage.getItem(storageKey()); } catch {}
      side.hidden = preference === "closed" || (preference !== "open" && laptop.matches);
    }
    describe();
  }
  function openPanel(open, target) {
    if (phone.matches) {
      if (open) side.showPopover({ source: toggle });
      else side.hidePopover();
    } else {
      side.hidden = !open;
      if (!target) {
        try { localStorage.setItem(storageKey(), open ? "open" : "closed"); } catch {}
      }
    }
    describe();
    (open ? target || close : toggle).focus({ preventScroll: true });
    if (open && target) target.scrollIntoView({ block: "nearest" });
  }
  toggle.onclick = () => openPanel(!isOpen());
  close.onclick = () => openPanel(false);
  modeButton.onclick = () => openPanel(true, byId("sqModes").querySelector(".active"));
  scopeButton.onclick = () => openPanel(true, scope);
  byId("sqHistList").addEventListener("click", event => {
    if (phone.matches && event.target.closest("[data-session]")) openPanel(false);
  });
  side.addEventListener("toggle", describe);
  phone.addEventListener("change", adapt);
  laptop.addEventListener("change", adapt);
  adapt();

  // renderSmartQA updates the select options and mode text together. Read the
  // final values after rendering, including when a page switch is rolled back.
  let wasEmpty;
  function refresh() {
    const empty = !!stream.querySelector(".sq-empty");
    if (empty !== wasEmpty) presets.open = empty;
    wasEmpty = empty;
    modeButton.hidden = scope.value === "chat";
    examples.hidden = empty || modeButton.hidden;
    presets.classList.toggle("sq-compact-presets", !empty);
    const bookTitle = byId("topBookSelect").selectedOptions[0]?.textContent;
    let name = scope.selectedOptions[0]?.textContent || "问答范围";
    let page = "";
    if (scope.value === "book" && bookTitle) {
      name = "全书 · " + bookTitle;
    } else if (scope.value === "current") {
      const id = byId("sqPagePick").value;
      const listed = typeof S !== "undefined" && S.pages.find(item => item.page_id === id);
      const match = /^(.*)__p(\d+)$/.exec(id);
      const number = listed?.page_no || match?.[2];
      const title = (listed?.book_id && bookTitle) || match?.[1] || "当前页";
      name = number ? title : id || "请选择古籍页";
      page = number ? "第 " + number + " 页" : "";
      if (byId("sqPageBadge").textContent === "加载中") name = "加载中…";
    }
    scopeName.textContent = name;
    pageNumber.textContent = page;
    scopeButton.title = "切换问答范围 · " + name + " " + page;
  }
  const observer = new MutationObserver(refresh);
  for (const node of [currentMode, stream, byId("topBookSelect")]) {
    observer.observe(node, { childList: true });
  }
  refresh();
})();
