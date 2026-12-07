/* ============ 游客身份（与演示台 / 主页同一套，键名与规则一致） ============ */
(function () {
  var CUR = "tcm.guest.current", LIST = "tcm.guest.list", MAX = 12;
  var mem = {}, open = false;
  function rd(k) { try { return localStorage.getItem(k); } catch (e) { return mem.hasOwnProperty(k) ? mem[k] : null; } }
  function wr(k, v) { try { localStorage.setItem(k, v); } catch (e) { mem[k] = v; } }
  function el(id) { return document.getElementById(id); }
  function readList() {
    try {
      var a = JSON.parse(rd(LIST) || "[]");
      if (!Array.isArray(a)) return [];
      return a.filter(function (o) { return o && /^\d{5}$/.test(String(o.id)); });
    } catch (e) { return []; }
  }
  function writeList(l) { wr(LIST, JSON.stringify(l.slice(0, MAX))); }
  function nameOf(id) { return "游客" + id; }
  function newId(list) {
    var used = {};
    list.forEach(function (o) { used[String(o.id)] = 1; });
    for (var i = 0; i < 500; i++) {
      var id = String(10000 + Math.floor(Math.random() * 90000));
      if (!used[id]) return id;
    }
    return String((Date.now() % 90000) + 10000);
  }
  function ensure() {
    var cur = rd(CUR), list = readList();
    if (cur && /^\d{5}$/.test(cur)) {
      if (!list.some(function (o) { return String(o.id) === cur; })) {
        list.unshift({ id: cur, at: Date.now() });
        writeList(list);
      }
      return cur;
    }
    var id = newId(list);
    list.unshift({ id: id, at: Date.now() });
    writeList(list);
    wr(CUR, id);
    return id;
  }
  function ago(ts) {
    var t = Number(ts);
    if (!t) return "最近使用";
    var d = Date.now() - t;
    if (d < 60000) return "刚刚使用";
    if (d < 3600000) return Math.floor(d / 60000) + " 分钟前使用";
    if (d < 86400000) return Math.floor(d / 3600000) + " 小时前使用";
    if (d < 604800000) return Math.floor(d / 86400000) + " 天前使用";
    var dt = new Date(t);
    return (dt.getMonth() + 1) + " 月 " + dt.getDate() + " 日使用";
  }
  function switchTo(raw) {
    var id = String(raw);
    if (!/^\d{5}$/.test(id)) return;
    var list = readList().filter(function (o) { return String(o.id) !== id; });
    list.unshift({ id: id, at: Date.now() });
    writeList(list);
    wr(CUR, id);
    render();
    try { document.dispatchEvent(new CustomEvent("tcm:guest", { detail: { id: id } })); } catch (e) {}
  }
  function create() { switchTo(newId(readList())); }
  /* 在别的标签页换了身份：这边立刻跟上，别再用旧编号发言或发邀请 */
  window.addEventListener("storage", function (e) {
    if (!e || e.key !== CUR || !e.newValue) return;
    var id = String(e.newValue);
    if (!/^\d{5}$/.test(id)) return;
    render();
    try { document.dispatchEvent(new CustomEvent("tcm:guest", { detail: { id: id } })); } catch (err) {}
  });
  function render() {
    var id = ensure(), nm = nameOf(id), i;
    var nodes = document.querySelectorAll("[data-um-name]");
    for (i = 0; i < nodes.length; i++) nodes[i].textContent = nm;
    var btn = el("umBtn");
    if (btn) {
      btn.title = "当前身份：" + nm + "（点开可查看或切换）";
      btn.setAttribute("aria-label", "当前身份 " + nm + "，点开可查看或切换");
    }
    var box = el("umList");
    if (box) {
      var currentDelete = el("umDeleteCurrent"), records = readList();
      if (currentDelete) {
        currentDelete.dataset.deleteGuest = id;
        currentDelete.setAttribute("aria-label", "删除当前游客的本机记录 " + id);
        records = records.filter(function (record) { return String(record.id) !== id; });
      }
      box.innerHTML = records.map(function (o) {
        var oid = String(o.id), on = oid === id;
        return '<div class="um-row"><button class="um-item' + (on ? " on" : "") + '" type="button" data-id="' + oid + '"' +
          (on ? ' aria-current="true"' : "") + '>' +
          '<span class="um-avatar sm" aria-hidden="true"></span>' +
          '<span class="um-item-tx"><b>' + nameOf(oid) + '</b><small>' + (on ? "正在使用 · " : "") + ago(o.at) + '</small></span>' +
          '<span class="um-item-go">' + (on ? "当前" : "切换") + '</span></button>' +
          (box.hasAttribute("data-delete-guests") ?
            '<button class="um-delete" type="button" data-delete-guest="' + oid +
            '" aria-label="删除本机游客记录 ' + oid + '">删除</button>' : "") + '</div>';
      }).join("") || (currentDelete ? '<p class="um-empty">暂无其他游客身份</p>' : "");
    }
  }
  function setOpen(v) {
    open = !!v;
    var panel = el("umPanel"), btn = el("umBtn");
    if (!panel || !btn) return;
    panel.hidden = !open;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      render();
      el("umClose")?.focus();
    }
  }
  function init() {
    var btn = el("umBtn"), panel = el("umPanel");
    ensure(); render();
    if (!btn || !panel) return;
    btn.addEventListener("click", function (ev) { ev.stopPropagation(); setOpen(!open); });
    var x = el("umClose"); if (x) x.addEventListener("click", function () { setOpen(false); btn.focus(); });
    var n = el("umNew"); if (n) n.addEventListener("click", function () { create(); });
    panel.addEventListener("click", function (ev) {
      var remove = ev.target.closest("[data-delete-guest]");
      if (remove) {
        ev.stopPropagation();
        var id = remove.dataset.deleteGuest;
        var list = readList();
        if (!confirm("删除本机的游客" + id + "记录？")) return;
        var kept = list.filter(function (record) { return String(record.id) !== id; });
        writeList(kept);
        if (rd(CUR) === id) switchTo(kept.length ? kept[0].id : newId(list));
        else render();
        el("umNew")?.focus();
        return;
      }
      var item = ev.target.closest(".um-item");
      if (!item) return;
      if (item.classList.contains("on")) { setOpen(false); btn.focus(); return; }
      switchTo(item.dataset.id);
      setOpen(false);
      btn.focus();
    });
    document.addEventListener("click", function (ev) {
      if (open && !ev.target.closest("#umWrap")) setOpen(false);
    });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && open) { setOpen(false); btn.focus(); }
    });
    window.addEventListener("storage", function (ev) {
      if (!ev.key || ev.key === CUR || ev.key === LIST) render();
    });
    window.tcmGuest = {
      current: function () { return ensure(); },
      name: function () { return nameOf(ensure()); },
      list: readList,
      switchTo: switchTo,
      create: create,
      open: function () { setOpen(true); }
    };
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
