// Vertical density and available width are independent. Shared by both workbenches.
(() => {
  const html = document.documentElement;
  const byId = id => document.getElementById(id);
  const densityKey = "tcm.ui.density.v1", sizeKey = "tcm.ui.ocrSize.v1";
  const read = key => { try { return localStorage.getItem(key); } catch { return null; } };
  const save = (key, value) => { try { localStorage.setItem(key, value); } catch {} };
  const choices = ["compact", "standard", "spacious"];
  const density = byId("uiDensity"), size = byId("readingSize");
  function apply() {
    const preference = read(densityKey);
    const manual = choices.includes(preference);
    html.dataset.density = manual ? preference : innerHeight <= 800 ? "compact" : innerHeight < 950 ? "standard" : "spacious";
    html.dataset.densityMode = manual ? "manual" : "auto";
    if (density) density.value = manual ? preference : "auto";
    if (size) {
      const stored = read(sizeKey);
      size.value = [...size.options].some(o => o.value === stored) ? stored : "16";
      html.style.setProperty("--ocr-size", size.value + "px");
    }
  }
  apply();
  window.addEventListener("resize", apply);
  window.addEventListener("storage", e => {
    if ([densityKey, sizeKey, null].includes(e.key)) apply();
  });
  density?.addEventListener("change", () => { save(densityKey, density.value); apply(); });
  size?.addEventListener("change", () => { save(sizeKey, size.value); apply(); });
  if (!byId("viewRecognize")) return;

  // Native popovers remain above cards with overflow:hidden and support Escape/light dismiss.
  const menus = document.querySelectorAll(".work-pop");
  function position(menu, trigger) {
    if (!trigger?.offsetWidth) return menu.hidePopover();
    const rect = trigger.getBoundingClientRect();
    const left = Math.min(innerWidth - menu.offsetWidth - 8, rect.right - menu.offsetWidth);
    const top = rect.bottom + 6 + menu.offsetHeight < innerHeight ? rect.bottom + 6 : rect.top - menu.offsetHeight - 6;
    menu.style.left = Math.max(8, left) + "px";
    menu.style.top = Math.max(8, top) + "px";
  }
  for (const menu of menus) {
    let opener;
    menu.addEventListener("beforetoggle", event => {
      if (event.newState === "open") opener = event.source || document.activeElement;
    });
    menu.addEventListener("toggle", () => {
      if (menu.matches(":popover-open")) position(menu, opener);
    });
    menu.addEventListener("click", event => {
      if (event.target.closest("button:not(#pageForm button), a, #dropzone")) menu.hidePopover();
    });
    new ResizeObserver(() => {
      if (menu.matches(":popover-open")) position(menu, opener);
    }).observe(menu);
  }
  window.addEventListener("resize", () => {
    for (const menu of menus) if (menu.matches(":popover-open")) menu.hidePopover();
  });
  for (const button of document.querySelectorAll("[data-run]")) {
    button.addEventListener("click", () => byId(button.dataset.run).click());
  }
  const engine = byId("engineStatus");
  function syncEngine() {
    byId("serviceLight").dataset.state = engine.textContent.includes("失败") ? "error" :
      engine.textContent.includes("已连接") ? "connected" : "waiting";
    byId("openTools").title = engine.textContent;
  }
  new MutationObserver(syncEngine).observe(engine, {childList:true, subtree:true});
  syncEngine();
})();
