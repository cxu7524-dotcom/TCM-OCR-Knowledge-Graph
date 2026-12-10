"use strict";

const chatToolTitles = {
  members: "房内成员", files: "共享文件", notice: "房间公告", edit: "设置公告",
  invite: "邀请成员", audit: "审核邀请", search: "搜索消息"
};
const chatToolDialog = $("crToolDialog");
const chatToolList = $("crToolList");
const chatToolStatus = $("crToolStatus");
let chatTool;

function currentChatTool(tool) {
  return chatTool === tool && chatToolDialog.open && tool.selection === CR.selection;
}

function chatToolTime(seconds) {
  return seconds ? new Date(seconds * 1000).toLocaleString("zh-CN", { hour12: false }) : "";
}

function chatToolEmpty(message) {
  return '<p class="cr-tool-empty">' + esc(message) + '</p>';
}

function chatToolRow(name, meta, actions = "") {
  return '<div class="cr-tool-row"><div><b>' + esc(name) + '</b><small>' +
    esc(meta) + '</small></div>' + (actions ? '<div class="cr-tool-row-actions">' + actions + '</div>' : '') + '</div>';
}

function paintChatNotice(notice) {
  CR.notice = notice;
  $("crNoticeBar").hidden = !notice.text;
  $("crNoticeTxt").textContent = notice.text || "";
  $("crNoticeTxt").title = notice.text || "";
  $("btnCrEditNotice").disabled = !notice.can_manage;
  $("btnCrEditNotice").title = notice.can_manage ? "设置房间公告" : "仅房主或管理员可设置";
}

function refreshChatToolMembers() {
  if (chatTool?.kind !== "members" || !currentChatTool(chatTool)) return;
  chatToolList.innerHTML = CR.members.map(member => {
    const role = { owner: "房主", admin: "管理员" }[member.role] || "成员";
    const name = member.name + (member.id === CR.id ? "（我）" : "");
    const info = ["游客编号 " + member.id, role, member.muted && "禁言中"].filter(Boolean).join(" · ");
    return chatToolRow(name, info, '<span class="badge ' + (member.online ? "ok" : "") + '">' +
      (member.online ? "在线" : "离线") + '</span>');
  }).join("") || chatToolEmpty("暂无成员记录。");
}

function chatToolFileSize(bytes) {
  if (bytes < 1024) return bytes + " B";
  return bytes < 1048576 ? (bytes / 1024).toFixed(1) + " KB" : (bytes / 1048576).toFixed(1) + " MB";
}

async function loadChatToolFiles(tool) {
  const data = await api(query("/api/chat/files", { room: tool.room }));
  if (!currentChatTool(tool)) return;
  $("crToolFileLimits").textContent = data.files.length + " / " + data.max_files +
    " 个文件 · 单个最多 " + chatToolFileSize(data.max_bytes);
  chatToolList.innerHTML = data.files.map(file => {
    const url = query("/api/chat/files/" + encodeURIComponent(file.id), { room: tool.room });
    const meta = [chatToolFileSize(file.size), file.by_name, chatToolTime(file.at)].filter(Boolean).join(" · ");
    const preview = /\.(?:png|jpe?g|gif|webp|bmp|pdf|txt|md|csv|tsv|json|xml|log)$/i.test(file.name)
      ? '<a class="btn xs" target="_blank" rel="noopener" href="' + esc(url + "&inline=1") + '">预览</a>' : "";
    return chatToolRow(file.name, meta, preview + '<a class="btn xs" download href="' + esc(url) + '">下载</a>');
  }).join("") || chatToolEmpty("还没有共享文件。");
}

function chatNoticeEntry(notice) {
  const meta = [notice.by_name, chatToolTime(notice.at)].filter(Boolean).join(" · ");
  return '<article class="cr-tool-entry"><p>' + esc(notice.text) +
    '</p><small>' + esc(meta) + '</small></article>';
}

async function loadChatToolNotice(tool) {
  const notice = await api(query("/api/chat/notice", { room: tool.room, id: tool.guest }));
  if (!currentChatTool(tool)) return;
  paintChatNotice(notice);
  if (tool.kind === "edit" && notice.can_manage) {
    $("crToolNoticeText").value = notice.text;
    $("crToolNoticeForm").hidden = false;
    $("crToolNoticeText").focus();
    return;
  }
  chatToolList.innerHTML = (notice.text ? chatNoticeEntry(notice) : chatToolEmpty("这间房还没有公告。")) +
    (notice.history?.length ? '<details class="cr-tool-history"><summary>查看历史公告</summary>' +
      notice.history.map(chatNoticeEntry).join("") + '</details>' : "");
}

async function loadChatToolInvites(tool) {
  const data = await api(query("/api/chat/invites/sent", { room: tool.room, id: tool.guest }));
  if (!currentChatTool(tool)) return;
  chatToolList.innerHTML = data.invites.map(invite => {
    const state = invite.joined ? (invite.online ? "已进房 · 在线" : "已进房") : invite.status_text;
    const meta = [state, chatToolTime(invite.at)].filter(Boolean).join(" · ");
    const actions = invite.status === "pending" && !invite.joined
      ? '<button type="button" class="btn xs" data-chat-revoke="' + esc(invite.id) + '">撤回</button>' : "";
    return chatToolRow(invite.to_name || ("游客" + invite.to), meta, actions);
  }).join("") || chatToolEmpty("你还没有在这间房发出邀请。");
}

async function openChatTool(kind) {
  if (!CR.room) return;
  const upload = kind === "upload";
  if (upload) kind = "files";
  const tool = chatTool = { kind, room: CR.room, guest: CR.id, selection: CR.selection };
  $("crToolTitle").textContent = chatToolTitles[kind];
  $("crToolRoom").textContent = CR.rooms.find(room => room.id === tool.room)?.name || tool.room;
  $("crToolInviteForm").hidden = kind !== "invite";
  $("crToolSearchForm").hidden = kind !== "search";
  $("crToolNoticeForm").hidden = true;
  $("crToolFileActions").hidden = kind !== "files";
  $("crToolFileLimits").textContent = "";
  $("crToolChooseFiles").disabled = false;
  $("crToolGuest").value = "";
  $("crSearch").value = "";
  chatToolList.replaceChildren();
  chatToolStatus.textContent = "";
  if (!chatToolDialog.open) chatToolDialog.showModal();
  if (upload) $("crToolFiles").click();
  if (kind === "members") return refreshChatToolMembers();
  if (kind === "invite") return $("crToolGuest").focus();
  if (kind === "search") return $("crSearch").focus();

  const load = { files: loadChatToolFiles, notice: loadChatToolNotice, edit: loadChatToolNotice, audit: loadChatToolInvites }[kind];
  chatToolStatus.textContent = "正在读取…";
  try {
    await load(tool);
    if (currentChatTool(tool) && chatToolStatus.textContent === "正在读取…") chatToolStatus.textContent = "";
  } catch (error) {
    if (currentChatTool(tool)) chatToolStatus.textContent = error.message;
  }
}

document.querySelectorAll("[data-chat-tool]").forEach(button => {
  button.onclick = () => openChatTool(button.dataset.chatTool);
});

async function submitChatTool(form, tool, action) {
  if (!tool || !currentChatTool(tool)) return;
  const button = form.querySelector("button[type=submit]");
  if (button.disabled) return;
  button.disabled = true;
  chatToolStatus.textContent = "正在处理…";
  try {
    await action();
  } catch (error) {
    if (currentChatTool(tool)) chatToolStatus.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

$("crToolInviteForm").onsubmit = event => {
  event.preventDefault();
  const tool = chatTool;
  const input = $("crToolGuest");
  submitChatTool(event.currentTarget, tool, async () => {
    const data = await post("/api/chat/invite", { room: tool.room, from: tool.guest, to: input.value.trim() });
    if (!currentChatTool(tool)) return;
    input.value = "";
    chatToolStatus.textContent = "已邀请 " + data.to_name + "，可在「审核邀请」查看进度。";
  });
};

$("crToolNoticeForm").onsubmit = event => {
  event.preventDefault();
  const tool = chatTool;
  submitChatTool(event.currentTarget, tool, async () => {
    const notice = await post("/api/chat/notice", { room: tool.room, id: tool.guest, text: $("crToolNoticeText").value.trim() });
    if (!currentChatTool(tool)) return;
    paintChatNotice({ ...notice, can_manage: true });
    $("crToolNoticeForm").hidden = true;
    chatToolList.innerHTML = notice.text ? chatNoticeEntry(notice) : chatToolEmpty("这间房还没有公告。");
    chatToolStatus.textContent = notice.cleared ? "公告已撤下。" : "公告已保存。";
  });
};

$("crToolChooseFiles").onclick = () => $("crToolFiles").click();
$("crToolFiles").onchange = async event => {
  const tool = chatTool;
  const files = Array.from(event.target.files);
  event.target.value = "";
  if (!currentChatTool(tool) || !files.length || tool.uploading) return;
  tool.uploading = true;
  $("crToolChooseFiles").disabled = true;
  chatToolStatus.textContent = "正在上传 " + files.length + " 个文件…";
  let saved = 0;
  const errors = [];
  try {
    for (const file of files) {
      const body = new FormData();
      body.append("room", tool.room);
      body.append("id", tool.guest);
      body.append("file", file);
      try {
        await api("/api/chat/files", { method: "POST", body });
        saved++;
      } catch (error) {
        errors.push(file.name + "：" + error.message);
      }
    }
    if (!currentChatTool(tool)) return;
    try {
      await loadChatToolFiles(tool);
    } catch (error) {
      errors.push("文件清单刷新失败：" + error.message);
    }
    if (currentChatTool(tool)) chatToolStatus.textContent = ["已上传 " + saved + " 个文件。", ...errors].join("\n");
  } finally {
    tool.uploading = false;
    if (currentChatTool(tool)) $("crToolChooseFiles").disabled = false;
  }
};

$("crToolSearchForm").onsubmit = event => {
  event.preventDefault();
  const tool = chatTool;
  const q = $("crSearch").value.trim();
  if (!q) return;
  submitChatTool(event.currentTarget, tool, async () => {
    const data = await api(query("/api/chat/search", { room: tool.room, q }));
    if (!currentChatTool(tool)) return;
    chatToolStatus.textContent = "找到 " + data.total + " 条消息。";
    chatToolList.innerHTML = data.rows.map(message => {
      const title = [message.name, chatToolTime(message.at)].filter(Boolean).join(" · ");
      const text = [message.q, message.text].filter(Boolean).join(" ");
      const start = text.toLowerCase().indexOf(q.toLowerCase());
      const begin = Math.max(0, start - 30);
      const end = Math.min(text.length, begin + 125);
      const snippet = start < 0 ? esc(text.slice(begin, end)) :
        esc(text.slice(begin, start)) + "<mark>" + esc(text.slice(start, start + q.length)) + "</mark>" +
        esc(text.slice(start + q.length, end));
      return '<button type="button" class="cr-tool-search-result" data-chat-jump="' + esc(message.seq) +
        '"><small>' + esc(title) + '</small><span>' + (begin ? "…" : "") + snippet +
        (end < text.length ? "…" : "") + '</span></button>';
    }).join("") || chatToolEmpty("没有找到匹配的消息。");
  });
};

async function jumpToChatMessage(tool, seq) {
  if (!CR.messages.some(message => message.seq === seq)) {
    const data = await api(query("/api/chat/messages", { room: tool.room, since: 0 }));
    if (!currentChatTool(tool)) return;
    const bySeq = new Map([...data.messages, ...CR.messages].map(message => [message.seq, message]));
    CR.messages = [...bySeq.values()].sort((a, b) => a.seq - b.seq);
  }
  if (!CR.messages.some(message => message.seq === seq)) {
    chatToolStatus.textContent = "这条消息已不在保留的房间记录中。";
    return;
  }
  chatToolDialog.close();
  CR.highlighted = seq;
  renderChatMessages(false);
  const hit = $("crStream").querySelector(".cr-search-hit");
  hit?.scrollIntoView({ block: "center" });
  hit?.querySelector("[data-reply]")?.focus({ preventScroll: true });
}

$("btnCrToggleMembers").onclick = event => {
  const button = event.currentTarget;
  const panel = $("crMemberPanel");
  const collapsed = !panel.hidden;
  panel.hidden = collapsed;
  button.closest(".cr-members").classList.toggle("is-collapsed", collapsed);
  button.setAttribute("aria-expanded", String(!collapsed));
  button.setAttribute("aria-label", collapsed ? "展开房内成员" : "收起房内成员");
};

chatToolList.onclick = async event => {
  const tool = chatTool;
  const button = event.target.closest("[data-chat-jump], [data-chat-revoke]");
  if (!button || !currentChatTool(tool)) return;
  button.disabled = true;
  try {
    if (button.dataset.chatJump) await jumpToChatMessage(tool, Number(button.dataset.chatJump));
    else {
      await post("/api/chat/invites/revoke", { invite: button.dataset.chatRevoke, id: tool.guest });
      if (!currentChatTool(tool)) return;
      await loadChatToolInvites(tool);
      if (currentChatTool(tool)) chatToolStatus.textContent = "邀请已撤回。";
    }
  } catch (error) {
    if (currentChatTool(tool)) chatToolStatus.textContent = error.message;
  } finally {
    button.disabled = false;
  }
};
