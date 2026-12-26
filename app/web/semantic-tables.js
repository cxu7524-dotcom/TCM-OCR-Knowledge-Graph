/* Formula cards use the review projection's fact keys, including shared scopes.
 * Browser storage holds display preferences only. Search text stays in memory. */
window.SemanticTables = (() => {
  "use strict";
  const labels = {
    located:"已定位的机器候选，尚未核实", verified:"已核实", published:"已批准发布",
    image_checked:"已按原图确认，未定位到共同引文，未发布",
    scope:"共享剂量待核对范围与全部成员", conflict:"存在冲突或范围不完整，请复核",
    absent:"原文未载", pending:"尚未查实", unresolved:"查看药名原文并复核剂量", omitted:"未列入当前筛选"
  };
  const visible = (status, filter) => filter === "all" || status === "published" ||
    (filter === "verified" && ["verified","image_checked"].includes(status));
  const positive = state => ["located", "verified", "published"].includes(state);
  const fieldStatus = field => field.text_verified && field.semantic_verified ?
    (field.publish_approved ? "published" : "verified") : "located";
  let lastSearch;

  function pages(numbers) {
    const spans = [];
    for (const n of numbers) {
      const last = spans.at(-1);
      if (last && last[1]+1 === n) last[1] = n;
      else spans.push([n,n]);
    }
    return "第 " + spans.map(([a,b]) => a === b ? a : a+"～"+b).join("、") + " 页";
  }

  function render(host, state, {openField, previewImage, openGraph, openTickets, addRow, confirmFormula}) {
    const {tables, facts, job} = state.current;
    const prefKey = "tcm.tables." + state.book_id + "." + job.job_id;
    let pref = {};
    try { pref = JSON.parse(sessionStorage.getItem(prefKey)) || {}; } catch {}
    let filter = ["verified","published"].includes(pref.filter) ? pref.filter : "all";
    const closed = new Set(Array.isArray(pref.closed) ? pref.closed : []);
    const save = () => {
      try { sessionStorage.setItem(prefKey, JSON.stringify({filter, closed:Array.from(closed)})); } catch {}
    };
    if (lastSearch?.book !== prefKey) lastSearch = {book:prefKey, text:""};
    host.innerHTML = `
      <section class="sem-tables" aria-label="方剂总表">
        <div class="sem-toolbar sem-table-controls">
          <input type="search" id="semTableSearch" aria-label="搜索方剂名称或药材"
            placeholder="搜索方剂名称或药材" autocomplete="off" maxlength="120">
          <select id="semTableFilter" aria-label="筛选核实状态">
            <option value="all">全部候选</option>
            <option value="verified">仅看已核实</option>
            <option value="published">仅看已发布</option>
          </select>
          <button class="btn xs" type="button" data-tables="expand">展开全部</button>
          <button class="btn xs" type="button" data-tables="collapse">收起全部</button>
        </div>
        <div class="sem-table-key"></div>
        <div class="sem-table-count" role="status"></div>
        <div class="sem-table-list"></div>
      </section>`;
    const root = host.querySelector(".sem-tables");
    const input = root.querySelector("#semTableSearch");
    const chooser = root.querySelector("#semTableFilter");
    const list = root.querySelector(".sem-table-list");
    input.value = lastSearch.text;
    chooser.value = filter;

    function field(key, status, extra = "", owner = "") {
      const fact = facts[key];
      if (!visible(status, filter)) status = "omitted";
      // Keep the proposed amount visible even when the common quotation needs repair.
      // Never expose it under a stricter filter or after rejection.
      const shared = fact?.kind === "shared" && status !== "omitted" &&
        fact.decision !== "reject" && !!fact.value;
      const correction = fact?.ocr_marker && status !== "omitted" && fact.decision !== "reject";
      const cancelled = status === "unresolved" && facts[fact?.scope_id]?.ocr_marker &&
        facts[fact.scope_id].decision === "reject";
      const value = correction ? fact.marker + fact.value : positive(status) || shared ? fact.value :
        fact?.confirmed_reviews && ["conflict","scope","pending","unresolved"].includes(status) ? "已确认复核" :
        ({absent:"—", pending:"○", unresolved:"尚未查实", omitted:"·", scope:"核范围", conflict:"复核"})[status];
      const candidate = (shared || correction) && !fact.semantic_verified && !fact.publish_approved && !fact.image_review;
      const group = !candidate ? "" : !shared ? "范围未定" : "共享组 "+(fact.group_number||fact.trace?.number||1);
      const note = candidate && (fact.decision === "defer" ? "已暂缓" :
        fact.confirm_mode==="image" && fact.can_confirm_group ? "待核图" :
        fact.confirmed_reviews ? "已确认复核" : correction ? "名→各 · 高风险待核" : fact.scope_caution ? "优先核对" : "待核");
      const editableDose = fact?.kind==="dose" && !fact.scope_id && filter==="all" && ["unresolved","absent"].includes(status);
      const desc = [fact?.label || "炮制", value, labels[status], group, note,
        correction ? "OCR 原字为「名」，点击核对或取消改正" : "",
        cancelled ? "已保留原字「名」，点击可恢复改正" : "",
        editableDose ? "可对照原文补录剂量" : "",
        candidate && (fact.blocked || fact.trace?.boundary),
        !key && status === "pending" ? "从药名核对原图" : "",
        fact?.manual && positive(status) ? "人工修订" : ""].filter(Boolean).join(" · ");
      const attrs = `class="sem-value ${extra}${shared ? " sem-shared-dose" : ""}" data-table-state="${status}" title="${esc(desc)}"
        aria-label="${esc(desc)}"`;
      if (!editableDose && owner && ((!key && status === "pending") ||
          (status === "unresolved" && !fact?.evidence.length && !fact?.context?.length))) {
        return `<button type="button" ${attrs} data-table-image="${esc(owner)}">${esc(value)}</button>`;
      }
      if (!key || status === "absent" && !editableDose || status === "omitted") {
        return `<span ${attrs}>${value}</span>`;
      }
      return `<button type="button" ${attrs} data-table-field="${esc(cancelled ? fact.scope_id : key)}">${esc(value)}` +
        (group ? `<small class="sem-shared">${esc(group)} · ${note}</small>` : "") +
        "</button>";
    }

    function line(row, index, variantColumn) {
      const {fields, states} = row;
      const qualifiers = ["condition","operation"].filter(k => fields[k] && visible(states[k], filter));
      const info = qualifiers.map(k => field(fields[k], states[k])).join(" ");
      return `<tr>
        <td>${index+1}</td>
        <th scope="row">${field(fields.owner, states.owner)}</th>
        <td>${field(fields.dose, states.dose, "", fields.owner)}</td>
        <td>${field(fields.processing, states.processing, "", fields.owner)}</td>
        ${variantColumn ? "<td>" + (row.variant ? info || "归属另核" : "") + "</td>" : ""}
        <td><button class="sem-table-link" type="button" data-table-image="${esc(fields.owner)}"
          aria-label="${esc(facts[fields.owner].value)} · 查看原图">查看原图</button></td>
      </tr>`;
    }

    function card(form, rows, number) {
      const name = facts[form.title].value;
      const grouped = new Map();
      const sources = [form.title];
      for (const k of form.attributes) {
        const f = facts[k];
        const status = fieldStatus(f);
        if (!visible(status, filter)) continue;
        if (!grouped.has(f.label)) grouped.set(f.label, []);
        grouped.get(f.label).push(field(k, status));
        sources.push(k);
      }
      for (const row of rows) {
        for (const [kind, key] of Object.entries(row.fields)) {
          if (visible(row.states[kind], filter) && positive(row.states[kind])) sources.push(key);
        }
      }
      const pageNos = filter === "all" ? form.pages :
        [...new Set(sources.flatMap(k => facts[k].evidence.map(e => e.page_no)))].sort((a,b) => a-b);
      const base = rows.filter(r => !r.variant);
      const variants = rows.filter(r => r.variant);
      const hasVariants = variants.length > 0;
      const attrs = Array.from(grouped, ([label, cells]) =>
        `<div><dt>${esc(label)}</dt><dd>${cells.join("　")}</dd></div>`).join("");
      const folded = closed.has(form.id);
      const mentions = filter === "all" ? form.mentions || [] : [];
      const confirmable = filter === "all" && form.confirmable?.some(key=>!facts[key].publish_approved);
      return `<article class="sem-formula">
        <header>
          <div class="sem-formula-heading">
            <span class="sem-formula-index">${String(number).padStart(2,"0")}</span>
            <h3>${field(form.title,form.state,"sem-formula-name")}</h3>
            <span class="sem-formula-size">${rows.length} 味</span>
            ${form.pending && filter === "all" ? `<button class="sem-table-link sem-review-link" type="button"
              data-table-review="${esc(form.id)}">待复核 ${form.pending}</button>` : ""}
            <button class="sem-table-link sem-fold" type="button" data-table-fold="${esc(form.id)}"
              aria-expanded="${!folded}">${folded ? "展开" : "收起"}</button>
          </div>
          <div class="sem-formula-source">《${esc(state.title)}》 · ${esc(pages(pageNos))}</div>
        </header>
        <div class="sem-formula-body" ${folded ? "hidden" : ""}>
          <div class="sem-formula-actions">
            <button class="sem-table-link" type="button" data-table-field="${esc(form.title)}">查看原文</button>
            <button class="sem-table-link" type="button" data-table-image="${esc(form.title)}">定位原图</button>
            <button class="sem-table-link" type="button" data-table-graph="${esc(form.id)}">本方图谱</button>
            ${filter==="all"?`<button class="sem-table-link" type="button" data-add-row="${esc(form.title)}">增补药味</button>`:""}
            ${confirmable?`<button class="sem-table-link" type="button" data-confirm-formula="${esc(form.title)}">确认本方可核实字段</button>`:""}
          </div>
          <div class="sem-table-wrap">
            <table class="sem-formula-table" aria-label="${esc(name)} · 药味记录">
              <thead><tr><th scope="col">序号</th><th scope="col">药材</th><th scope="col">剂量</th>
                <th scope="col">炮制方法</th>${hasVariants ? '<th scope="col">条件 / 加减</th>' : ""}
                <th scope="col">原文证据</th></tr></thead>
              <tbody>
                ${base.map((r,i) => line(r,i,hasVariants)).join("")}
                ${hasVariants ? '<tr class="sem-variant"><th colspan="6">另列药味 · 不计入基础组成</th></tr>' : ""}
                ${variants.map((r,i) => line(r,i+base.length,true)).join("")}
                ${rows.length ? "" : '<tr><td colspan="5">暂无符合当前范围的药味。</td></tr>'}
              </tbody>
            </table>
          </div>
          ${mentions.length?`<div class="sem-mentions"><b>制法或服法提及 · 归属待核</b>
            <div>${mentions.map(x=>field(x.owner,"located")).join("　")}</div>
            <small>另列候选，暂不计入基本组成。点击药名核对归属。</small></div>`:""}
          ${attrs ? `<dl class="sem-formula-attrs">${attrs}</dl>` : ""}
        </div>
      </article>`;
    }

    function draw() {
      const query = input.value.trim().toLocaleLowerCase();
      const match = key => [facts[key].value,facts[key].canonical].some(v=>v?.toLocaleLowerCase().includes(query));
      const cards = [];
      let herbs = 0;
      tables.formulas.forEach((form, i) => {
        if (!visible(form.state, filter)) return;
        const rows = form.rows.filter(r => visible(r.states.owner, filter));
        if (query && !match(form.title) && !rows.some(r => match(r.fields.owner)) &&
            !(filter==="all" && form.mentions?.some(r=>match(r.owner)))) return;
        cards.push(card(form, rows, i+1));
        herbs += rows.length;
      });
      root.querySelector(".sem-table-key").innerHTML = filter === "all" ?
        '<span class="sem-candidate-key">虚线为已定位候选，尚未核实</span>　核 已核实　发 已发布　○ 待查　— 原文未载' :
        '仅列' + (filter === "published" ? "已批准发布" : "已核实") + '的字段，未列项以「·」表示，不能据此推断完整处方。';
      root.querySelector(".sem-table-count").textContent = query || filter !== "all" ?
        `筛选结果　${cards.length} 首方剂　${herbs} 条药味记录` : "";
      list.innerHTML = cards.join("") || (query ? "<p>未找到匹配方名或药材，请尝试原文字形。</p>" :
        filter === "all" ? '<p>暂无可可靠归属的方剂。请查看待复核线索。</p>' :
          "<p>暂无符合条件的方剂。</p>");
    }
    function fold(button, close) {
      const id = button.dataset.tableFold;
      if (close) closed.add(id); else closed.delete(id);
      button.setAttribute("aria-expanded", String(!close));
      button.textContent = close ? "展开" : "收起";
      button.closest("article").querySelector(".sem-formula-body").hidden = close;
    }
    input.oninput = () => { lastSearch.text = input.value; draw(); };
    chooser.onchange = () => { filter = chooser.value; save(); draw(); };
    root.onclick = e => {
      const button = e.target.closest("button");
      if (!button || !root.contains(button)) return;
      const d = button.dataset;
      if (d.tableImage) return previewImage(d.tableImage);
      if (d.tableField) return openField(d.tableField);
      if (d.tableGraph) return openGraph(d.tableGraph);
      if (d.addRow) return addRow(d.addRow);
      if (d.confirmFormula) return confirmFormula(d.confirmFormula);
      if (d.tableReview) return openTickets(d.tableReview);
      if (d.tableFold) fold(button, !closed.has(d.tableFold));
      if (d.tables) list.querySelectorAll("[data-table-fold]").forEach(b => fold(b,d.tables === "collapse"));
      save();
    };
    draw();
  }
  return {render};
})();
