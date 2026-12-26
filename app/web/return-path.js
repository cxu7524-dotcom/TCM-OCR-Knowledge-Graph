/* A step is a user-initiated change of view, page or record. A render, image
   alignment or background refresh should never create another back step. */
window.WorkbenchHistory = (() => {
  "use strict";
  const get = id => document.getElementById(id);
  const workbench = !!get("viewRecognize");
  const button = get("btnBackStep"), link = get("backLink");
  const initial = history.state?.workbench;
  let ready = false, restoring = false, scheduled = false, origin = null;
  let restoreQueue = Promise.resolve();

  function appPath(raw) {
    if (!raw) return "";
    try {
      const u = new URL(raw, location.href);
      return u.origin === location.origin && ["/", "/collate", "/lounge"].includes(u.pathname)
        ? u.pathname + u.search : "";
    } catch { return ""; }
  }
  function previousPath() {
    if (initial) return appPath(initial.previous);
    // Chromium exposes the actual previous same-origin entry, even after
    // a redirect. On other engines restrict the fallback to our own pages.
    const navigation = window.navigation;
    if (navigation?.currentEntry) {
      return appPath(navigation.entries()[navigation.currentEntry.index - 1]?.url);
    }
    return history.length > 1 ? appPath(document.referrer) : "";
  }
  let previous = previousPath();
  const address = () => location.pathname + location.search;
  const save = (state, path = location.href) => history.replaceState({...history.state, workbench:state}, "", path);
  function showBack() {
    if (button) button.hidden = !!link || (workbench && !previous);
    if (link && previous) {
      link.href = previous;
      link.textContent = "← 返回上一步";
      link.title = "返回进入校勘前的位置";
    }
  }
  function back(event) {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (event.currentTarget === link && (!previous || link.dataset.audit)) return;
    event.preventDefault();
    if (restoring || (workbench && S.view === "layout" && !canLeaveLayoutPage())) return;
    if (previous) history.back();
    else if (!workbench) location.assign("/");
  }
  button?.addEventListener("click", back);
  link?.addEventListener("click", back);
  showBack();
  if (!workbench) {
    save({previous});
    return {
      hasPrevious: () => !!previous,
      offerAudit(page) {
        // Keep the dedicated column-to-pending shortcut. Never replace
        // a book review, graph or layout return with the per-page queue.
        const from = new URL(previous || "/", location.origin);
        if (from.pathname !== "/" || from.searchParams.has("knowledge") || from.searchParams.has("view")) return;
        link.href = "/?" + new URLSearchParams({page, tab:"audit"});
        link.dataset.audit = "1";
        link.textContent = "← 查看本页待核";
        link.title = "查看刚标记的待核列";
        if (button) button.hidden = !previous;
      }
    };
  }

  function snapshot() {
    const {view, bookId, pageId} = S;
    const state = {view, bookId, pageId};
    if (view === "recognize") {
      state.book = !get("bookKnowledge").hidden;
      state.tab = S.structTab;
      state.pane = document.querySelector('[data-pane][aria-pressed="true"]')?.dataset.pane;
      if (state.book) state.semantic = window.SemanticWorkbench?.capture();
      else {
        state.lines = S.selectedLines.slice();
        state.scroll = get("lineList").scrollTop;
      }
    }
    if (view === "graph") Object.assign(state, {
      scope:S.kgScope, item:graphSelection(), grouping:get("kgGrouping").value,
      visibility:get("kgVisibility").value, focus:graphExplorer?.focus?.id
    });
    if (view === "smartqa" && !get("approvedQA").hidden) state.qaBook = get("approvedBook").value;
    else if (view === "smartqa") Object.assign(state, {
      qaSession:session.id, emptySession:!session.turns.length,
      qaScope:get("sqScope").value, qaScroll:get("sqStream").scrollTop
    });
    if (view === "chat") state.room = CR.room;
    if (view === "excerpts") state.topic = excerptTopicId;
    if (view === "layout") {
      state.layoutPage = new URLSearchParams(location.search).get("layoutPage");
      state.layoutTab = layoutWorkspace.tab;
    }
    return state;
  }
  function identity(s) {
    const m = s.semantic;
    return JSON.stringify([s.view, s.bookId, s.pageId, s.book, s.book ? [m?.tab,m?.key,m?.ticket,m?.fid] :
      s.tab, s.scope, s.item, s.qaBook, s.qaSession, s.room, s.topic, s.layoutPage, s.layoutTab]);
  }
  function checkpoint(event) {
    if (!ready || restoring || event.target.closest?.("#btnBackStep")) return;
    // A delegated click can trigger another .click() inside the same action.
    if (!event.isTrusted && origin) return;
    origin = {path:address(), previous, state:snapshot()};
    save(origin);
  }
  for (const type of ["click", "change", "submit"]) document.addEventListener(type, checkpoint, true);

  function changed() {
    if (!ready || restoring || scheduled) return;
    scheduled = true;
    queueMicrotask(() => {
      scheduled = false;
      if (!ready || restoring) return;
      const state = snapshot();
      if (origin && identity(origin.state) !== identity(state)) {
        const path = address();
        save(origin, origin.path);
        previous = origin.path;
        origin = null;
        history.pushState({workbench:{previous, state}}, "", path);
        showBack();
      } else {
        save({previous, state});
      }
    });
  }

  async function restore(entry, mode) {
    const s = entry?.state;
    previous = appPath(entry?.previous);
    showBack();
    if (!s || !Object.hasOwn(VIEW_IDS,s.view)) return;
    const sameBook = S.bookId === s.bookId;
    const column = new URLSearchParams(location.search).get("column");
    // Review list, detail and table all use the same live projection. Restore
    // it synchronously, before fetching any scan. Awaiting selectPage here
    // would first expose the old list and swallow clicks while it loads.
    if (mode === "back" && sameBook && s.view === "recognize" && s.book && s.semantic &&
        window.SemanticWorkbench?.capture()?.job === s.semantic.job) {
      window.SemanticWorkbench.restoreView(s.semantic);
      if (S.pageId !== s.pageId && !s.semantic.key) selectPage(s.pageId);
      if (s.pane && s.pane !== "pair") window.recognitionLayout?.reveal(s.pane);
      return;
    }
    if (!sameBook && !await switchBook(s.bookId, {selectFirst:false})) return;
    if (!sameBook || S.pageId !== s.pageId || (mode === "resume" && curPage().engine === "h1_v2")) {
      await selectPage(s.pageId, {lineIds:column == null ? s.lines : []});
    } else if (column != null && !s.book) window.ColumnEvidence?.restore(column);
    else if (s.lines && (s.lines.length || S.selectedLines.length)) highlightLines(s.lines);
    if (s.view === "recognize") {
      if (S.view !== s.view) switchView(s.view);
      if (s.book !== !get("bookKnowledge").hidden || (s.book && mode !== "initial")) {
        await setKnowledgeMode(s.book);
      }
      if (s.book) window.SemanticWorkbench?.restoreView(s.semantic);
      else {
        switchStructTab(s.tab);
        get("lineList").scrollTop = s.scroll || 0;
      }
      if (s.pane && s.pane !== "pair") window.recognitionLayout?.reveal(s.pane);
    } else if (s.view === "graph") {
      if (s.scope === "semantic") {
        get("kgGrouping").value = s.grouping;
        get("kgVisibility").value = s.visibility;
        window.SemanticGraph.restoreFocus(s.focus);
      }
      if (mode !== "initial" || s.focus) showGraphScope(s.scope,s.item);
    } else if (s.view === "smartqa" && s.qaBook != null) {
      if (get("approvedQA").hidden || get("approvedBook").value !== s.qaBook) await window.ApprovedKnowledge.openQA(s.qaBook);
      else switchView(s.view);
    } else {
      if (s.view === "smartqa") {
        if (!get("approvedQA").hidden) window.ApprovedKnowledge.closeQA();
        const saved = sessions.find(item=>item.id === s.qaSession);
        if (saved) session = saved;
        else if (s.emptySession && s.qaSession !== session.id) session = {id:s.qaSession, turns:[]};
        if (s.qaScope) get("sqScope").value = s.qaScope;
      }
      if (s.view === "excerpts") excerptTopicId = s.topic;
      if (s.view === "chat" && s.room !== CR.room) selectRoom(s.room);
      if (s.view !== "layout" || S.view !== s.view) switchView(s.view);
      if (s.view === "smartqa") get("sqStream").scrollTop = s.qaScroll || 0;
      if (s.view === "layout") {
        if (s.layoutPage && s.layoutPage !== layoutWorkspace.page?.id) await chooseLayoutPage(s.layoutPage);
        if (!s.layoutPage && layoutWorkspace.page) showPageLayout();
        setLayoutTab(s.layoutTab || "desk");
      }
    }
  }
  function navigate(entry, mode) {
    origin = null;
    restoring = true;
    const next = restoreQueue.then(() => restore(entry, mode))
      .catch(error => toast("上一步的位置已变化，请重新选择。" + error.message));
    restoreQueue = next;
    return next.then(() => {
      if (next !== restoreQueue) return;
      ready = true;
      restoring = false;
      syncAddress();
    });
  }
  window.addEventListener("popstate", event => {
    if (ready && event.state?.workbench) navigate(event.state.workbench,"back");
  });
  return {
    changed,
    ready() { return navigate(initial || {previous},"initial"); },
    resume() {
      if (!history.state?.workbench) return false;
      navigate(history.state.workbench,"resume");
      return true;
    }
  };
})();
