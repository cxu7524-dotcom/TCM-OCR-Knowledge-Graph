/* Shared evidence cards and annotation editor for the existing chat views. */
window.CollationDiscussion = (() => {
  const endpoint = "/api/chat/annotations";
  function guestId() {
    const current = window.tcmGuest?.current?.();
    if (current) return current;
    try { return localStorage.getItem("tcm.guest.current") || ""; } catch { return ""; }
  }
  function url(path, params) {
    return path + "?" + new URLSearchParams(params);
  }
  function sourceUrl(source, suggestion) {
    const params = { page_id: source.page_id, block_ref: source.block_ref, source_version: source.content_version };
    if (suggestion) params.suggestion = suggestion;
    return url("/collate", params);
  }
  function roomUrl(room, annotation) {
    return url("/", { view: "chat", room, annotation });
  }
  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }
  function link(text, href) {
    const a = element("a", "", text);
    a.href = href;
    a.target = "_blank";
    a.rel = "noopener";
    return a;
  }
  function citation(source) {
    return [source.title, source.line_id, "正文 v" + source.content_version].filter(Boolean).join(" · ");
  }
  async function request(path, method = "GET", body) {
    const options = body === undefined ? { method } : {
      method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    };
    const response = await fetch(path, options);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const error = new Error(data.detail || (response.status === 404 ? "没有找到批注或接口尚未加载" : "操作失败"));
      error.status = response.status;
      throw error;
    }
    return data;
  }
  function get(id) {
    return request(url(endpoint + "/" + encodeURIComponent(id), { id: guestId() }));
  }
  function card(item, full) {
    const box = element("div", "discussion-evidence" + (full ? "" : " compact"));
    box.append(element("strong", "", "原文批注 · " + item.type_label));
    if (full) {
      box.append(element("small", "", citation(item.source)));
      const quote = element("blockquote");
      const selected = item.source.selected_text;
      const text = item.source.text;
      const offset = selected ? text.indexOf(selected) : -1;
      if (offset < 0) quote.textContent = text;
      else {
        const start = Math.max(0, offset - 30), end = offset + selected.length;
        quote.append((start > 0 ? "…" : "") + text.slice(start, offset),
          element("mark", "", selected), text.slice(end));
      }
      box.append(quote);
    }
    const actions = element("div", "discussion-actions");
    actions.append(link("回到原文", sourceUrl(item.source)));
    const button = element("button", "discussion-link", "查看批注");
    button.type = "button";
    button.dataset.chatAnnotation = item.id;
    actions.append(button);
    box.append(actions);
    return box;
  }

  let dialog;
  let currentRequest = 0;
  function ensureDialog() {
    if (dialog) return dialog;
    dialog = element("dialog", "discussion-dialog");
    dialog.setAttribute("aria-labelledby", "discussionTitle");
    dialog.innerHTML = `
      <div class="discussion-heading">
        <h2 id="discussionTitle">原文批注</h2>
        <button type="button" class="discussion-button" data-close>关闭</button>
      </div>
      <div class="discussion-body">
        <p class="discussion-status" role="status"></p>
        <div data-content></div>
      </div>`;
    dialog.querySelector("[data-close]").onclick = () => dialog.close();
    dialog.addEventListener("close", () => { currentRequest++; });
    document.body.append(dialog);
    return dialog;
  }
  function detailContent(item) {
    const body = element("div", "discussion-detail");
    body.append(element("strong", "", item.type_label + " · " + item.status_label));
    body.append(element("small", "", citation(item.source)));
    body.append(element("blockquote", "", item.source.text));
    if (item.question) body.append(element("p", "discussion-text", item.question));
    if (item.conclusion) {
      body.append(element("strong", "", "讨论结论"));
      body.append(element("p", "discussion-text", item.conclusion));
    }
    if (item.suggested_text) {
      body.append(element("strong", "", "修订建议"));
      body.append(element("p", "discussion-text", item.suggested_text));
    }
    const actions = element("div", "discussion-actions");
    actions.append(link("回到原文", sourceUrl(item.source)));
    if (["review", "resolved"].includes(item.status) && item.suggested_text) {
      actions.append(link("带回校勘复核", sourceUrl(item.source, item.id)));
    }
    if (item.room_available) {
      actions.append(link("邀请同门", url("/lounge", { room: item.room, invite_annotation: item.id })));
    }
    body.append(actions);
    return body;
  }
  function detailForm(item, status, onSave) {
    if (!item.room_available || (item.status === "resolved" && !item.can_resolve)) return null;
    const form = element("form", "discussion-form");
    form.innerHTML = `
      <label>批注状态<select name="status"></select></label>
      <label>讨论结论<textarea name="conclusion" maxlength="600" rows="2"></textarea></label>
      <label>修订建议（填写完整修订文本块，可留空）
        <textarea name="suggested_text" maxlength="2000" rows="3"></textarea>
      </label>
      <button type="submit" class="discussion-button primary">保存到讨论</button>`;
    const fields = form.elements;
    if (item.status !== "resolved") {
      fields.status.add(new Option("待复核", "review"));
    }
    fields.status.add(new Option("待讨论", "discussion"));
    if (item.status === "review" && item.can_resolve) {
      fields.status.add(new Option("已解决", "resolved"));
    }
    fields.conclusion.value = item.conclusion;
    fields.suggested_text.value = item.suggested_text;
    function syncFields() {
      const resolve = fields.status.value === "resolved";
      if (resolve) {
        fields.conclusion.value = item.conclusion;
        fields.suggested_text.value = item.suggested_text;
      }
      fields.conclusion.readOnly = fields.suggested_text.readOnly = resolve;
      fields.conclusion.required = fields.status.value !== "discussion";
    }
    fields.status.onchange = syncFields;
    syncFields();
    form.onsubmit = async event => {
      event.preventDefault();
      const button = form.querySelector("button");
      button.disabled = true;
      status.textContent = "正在保存批注…";
      try {
        const updated = await request(endpoint + "/" + encodeURIComponent(item.id), "PUT", {
          id: guestId(), revision: item.revision, status: fields.status.value,
          conclusion: fields.conclusion.value, suggested_text: fields.suggested_text.value,
        });
        onSave(updated);
      } catch (error) {
        status.textContent = error.message;
        if (error.status === 409) {
          const refresh = element("button", "discussion-link", "查看最新批注");
          refresh.type = "button";
          refresh.onclick = () => open(item.id);
          status.append(" ", refresh);
        }
      } finally {
        button.disabled = false;
      }
    };
    return form;
  }
  async function open(id) {
    if (!/^[0-9a-f]{32}$/.test(id || "")) return;
    const box = ensureDialog(), ticket = ++currentRequest;
    const status = box.querySelector(".discussion-status");
    const content = box.querySelector("[data-content]");
    const render = (item, saved = false) => {
      if (ticket !== currentRequest) return;
      const detail = detailContent(item);
      const form = detailForm(item, status, updated => render(updated, true));
      if (form) detail.append(form);
      content.replaceChildren(detail);
      status.textContent = saved ? "批注已更新" : "";
    };
    content.replaceChildren();
    status.textContent = "正在读取批注…";
    if (!box.open) box.showModal();
    try {
      render(await get(id));
    } catch (error) {
      if (ticket === currentRequest) status.textContent = error.message;
    }
  }

  document.addEventListener("click", event => {
    const trigger = event.target.closest("[data-chat-annotation]");
    if (trigger) open(trigger.dataset.chatAnnotation);
  });
  const annotation = new URLSearchParams(location.search).get("annotation");
  if (annotation) window.addEventListener("DOMContentLoaded", () => open(annotation), { once: true });
  return { card, citation, create: data => request(endpoint, "POST", data), get, guestId, roomUrl };
})();
