"use strict";

// Citations use parent lines and Unicode code-point ranges. A column ID in the
// URL is only a navigation hint, never authority for a text change.
window.ColumnEvidence = (() => {
  let page, expanded = false, anchor = null, selected = [], matches = [], review = null;
  const chars = s => Array.from(String(s ?? ""));
  const compact = s => chars(s).filter(c => !/\s/u.test(c)).join("");
  const text = c => c.display_text ?? c.fragments.map(f => f.text).join("");
  const rect = b => b && [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]];
  const list = p => p?.column_alignment?.columns || [];
  const candidate = c => c.review_required && c.original_quad && c.original_range &&
    !c.alignment_reasons?.includes("outside_image");
  const label = c => (c.side === "right" ? "右" : c.side === "left" ? "左" : "") +
    (c.physical_column_index ? String(c.physical_column_index).padStart(2, "0") : "半叶");
  const why = {
    image_unavailable: "原图缺失或摘要不符", edited_text: "正文已校勘，旧映射失效", missing_record: "原始记录缺失",
    conflict_P2: "缺栏探测与实测栏框的定位不一致", unknown_relation: "原始方向标记无法核实",
    invalid_geometry: "几何证据不足", raw_block_mismatch: "原始区间不符", missing_column: "疑似漏检栏",
    ambiguous_path: "栏边界有歧义", unmatched_ink: "墨迹未配文", unmatched_text: "文字未定位",
    possible_merged_text: "可能有合栏", unlikely_group: "栏长或方向不符", overlap_or_width: "框重叠或宽度异常",
    outside_image: "超出原图",
    incomplete_or_empty: "文字识别不完整或为空",
    frame_unreliable_full_half: "版框不可靠，保留完整半叶",
    body_insufficient_character_structure: "正文缺少可确认的字形结构"
  };
  const reasons = c => (c.alignment_reasons || [c.review_reason || c.decision_reason || "请核图"]).map(k => why[k] || k).join("、");
  const isH1 = p => p?.engine === "h1_v2";
  const valid = p => isH1(p) && p.column_alignment?.content_version === p.content_version &&
    p.column_alignment?.page_id === p.id && list(p).length > 0;

  function find(s, q) {
    const letters = chars(s), keys = letters.map((_,i) => i).filter(i => !/\s/u.test(letters[i]));
    const needle = chars(compact(q)), hits = [];
    if (needle.length) for (let i=0; i<=keys.length-needle.length; ++i) {
      if (needle.every((c,j) => c === letters[keys[i+j]])) hits.push([keys[i],keys[i+needle.length-1]+1]);
    }
    return hits;
  }
  function resolve(block, index, range, quote, stale) {
    const s = chars(block.text);
    const exact = Array.isArray(range) && range.length === 2 && range.every(Number.isInteger) &&
      range[0]>=0 && range[0]<range[1] && range[1]<=s.length &&
      (!quote || compact(s.slice(...range).join("")) === compact(quote));
    const hits = !stale && range == null ? find(block.text,quote) : [];
    const charRange = stale ? null : exact ? range : hits.length === 1 ? hits[0] : null;
    return {found:true, index, block, charRange, exact:!!charRange && exact,
      note:charRange ? "" : "引用版本、区间或同名原文无法唯一核对，仅定位半叶"};
  }
  function scan(p) {
    if (page !== p) {
      page = p; expanded = false; selected = []; anchor = review = null; matches = [];
    }
    if (expanded) draw();
  }
  function poly(q, cls, attr="", title="") {
    if (!Array.isArray(q) || q.length!==4 || !q.every(pair => pair.length===2 && pair.every(Number.isFinite))) return "";
    return '<polygon class="' + cls + '" points="' + q.map(pt => pt.join(",")).join(" ") + '" ' + attr +
      '><title>' + esc(title) + '</title></polygon>';
  }
  function draw() {
    const layer = $("bboxLayer");
    layer.querySelector(".column-overlay")?.remove();
    if (!isH1(page)) return;
    const focus = new Set();
    let body = "";
    if (expanded) {
      layer.replaceChildren();
      list(page).forEach((c,i) => {
        if (c.location_level!=="column" && c.alignment_status!=="empty" && !candidate(c)) return;
        body += poly(c.original_quad, "lane " + (candidate(c) ? "uncertain " : c.alignment_status==="empty" ? "empty " : "") +
          (selected.includes(c) ? "chosen" : ""), 'data-lane="'+i+'"', label(c)+" "+text(c));
      });
      for (const c of selected) if (c.review_required && !candidate(c)) focus.add(c.line_id);
      if (!selected.length && !review) S.selectedLines.forEach(id => focus.add(id));
      for (const id of focus) body += poly(rect(page.blocks.find(b => b.line_id===id)?.bbox), "focus");
    }
    if (review) body += poly(review.original_quad || rect(review.source_bbox), "focus");
    if (body) layer.insertAdjacentHTML("beforeend", '<svg class="column-overlay" viewBox="0 0 '+
      Number(page.width)+' '+Number(page.height)+'" preserveAspectRatio="none">'+body+'</svg>');
  }
  function reset() {
    $("collateColumn").hidden = true;
    if (!isH1(page)) return;
    selected = []; review = null; matches = [];
    document.querySelectorAll("#lineList [data-lane].chosen").forEach(el => {
      el.classList.remove("chosen"); el.setAttribute("aria-pressed","false");
    });
    $("citationBbox")?.remove();
    draw();
  }
  function message(value) { $("columnMessage").textContent = value; }
  function showBoxes() {
    if (S.diagnostics) $("btnDiagnostics").click();
    if (!S.showBoxes) $("btnToggleBoxes").click();
  }
  function select(rows, ranges=[], fromScan=false) {
    showBoxes();
    highlightLines(rows.filter(c=>text(c)).map(c=>c.line_id),{scan:false});
    selected = rows; matches = ranges;
    $("collateColumn").hidden = !activeColumn();
    draw();
    const fallback = rows.some(c=>c.review_required);
    const tags = rows.map(label).join("、");
    message(fallback ? tags+" · 定位存疑 · "+rows.filter(c=>c.review_required).map(reasons).join("、") :
      tags + (rows.every(c=>!text(c)) ? " · 空栏" : " · 实验定位，可能错栏，请核图"));
    $("footQuote").textContent = rows.map(c=>label(c)+" "+text(c)).join("  ");
    $("footMeta").textContent = rows.some(c=>c.review_required && !candidate(c)) ? "仅定位半叶" :
      tags + (fallback ? " · 候选栏框" : "");
    $("btnPlainReading").title = "今译沿用原始正文块";
    $("btnPlainReading").textContent = "翻译所在块";
    if (!fromScan && S.zoom>100) $("bboxLayer").querySelector(".focus,.chosen")?.scrollIntoView({block:"nearest",inline:"nearest"});
    rowsView();
    if (S.structTab==="text") $("lineList").querySelector(".chosen")?.scrollIntoView({block:"nearest"});
  }
  function pick(e, fromScan) {
    const el = e.target.closest("[data-lane]");
    if (!el || !expanded) return false;
    const i = Number(el.dataset.lane), cols = list(page);
    let rows = [cols[i]];
    if (fromScan) {
      switchStructTab("text");
      $("lineSearch").value = "";
    }
    if ((e.shiftKey || S.rangeMode) && anchor!=null) {
      rows = cols.slice(Math.min(i,anchor), Math.max(i,anchor)+1);
      if (new Set(rows.map(c=>c.parent_block_ref)).size>1 && page.column_alignment.body_barriers?.length) {
        toast("半叶间有待审屏障，请分别选取"); return true;
      }
      S.rangeMode = false;
    } else {
      anchor = i;
      S.lineAnchor = cols[i].line_id;
    }
    const hit = matches.filter(r => touches(cols[i],r));
    if (hit.length===1 && rows.length===1 && $("lineSearch").value && !S.rangeMode && !e.shiftKey) {
      if (trace(hit)) return true;
    }
    select(rows,[],fromScan);
    return true;
  }
  function touches(c,r) {
    return c.line_id===r.line_id && c.source_ranges.some(([a,b])=>a<r.end && b>r.start);
  }
  // Read-only lookup for the book table. Do not enter column mode or select
  // a text row. A name can occur repeatedly, so only its parent offsets count.
  function sourceColumn(p, e) {
    if (!valid(p)) return null;
    const hits = list(p).filter(c => c.parent_block_ref === e.block_ref && touches(c,e));
    if (hits.length !== 1) return null;
    const c = hits[0];
    if ((e.column_id && e.column_id !== c.column_id) || c.merged_columns ||
        !c.physical_column_index || !validBox(c.original_bbox) ||
        !(c.location_level === "column" || candidate(c))) return null;
    const covered = chars(e.quote).every((ch,i) => /\s/u.test(ch) ||
      c.source_ranges.some(([a,b]) => a <= e.start+i && e.start+i < b));
    return covered ? c : null;
  }
  function trace(ranges) {
    if (!expanded || !ranges.length || !valid(page)) return false;
    const rows = list(page).filter(c=>ranges.some(r=>touches(c,r)));
    if (!rows.length || rows.some(c=>c.location_level!=="column") ||
        ranges.some(r=>!rows.some(c=>touches(c,r)))) {
      message("未能核实全部区间，仅定位半叶"); return false;
    }
    select(rows,ranges);
    return true;
  }
  function excerpt(p) {
    if (!expanded || page!==p || !selected.length) return null;
    const ranges=[], parts=[];
    for (const c of selected) {
      if (!text(c)) continue;
      const b = p.blocks.find(b=>b.block_ref===c.parent_block_ref);
      if (!b) return null;
      const start = c.source_ranges[0]?.[0] ?? 0, end = c.source_ranges.at(-1)?.[1] ?? chars(b.text).length;
      ranges.push({block_ref:b.block_ref, char_range:[start,end],content_version:p.content_version});
      parts.push(chars(b.text).slice(start,end).join(""));
    }
    return {text:parts.join("\n"), ranges};
  }
  function rowsView() {
    const q = $("lineSearch").value.trim(), cols=list(page);
    const rows = cols.map((c,i)=>{
      const hits = matches.filter(r=>touches(c,r));
      if (q && !hits.length && !label(c).includes(q) && !c.column_id.toLowerCase().includes(q.toLowerCase()) &&
          !compact(text(c)).includes(compact(q))) return "";
      const body = c.fragments.map(f=>'<span>'+chars(f.text).map((ch,j)=>
        hits.some(r=>r.start<=f.start+j && f.start+j<r.end) ? "<mark>"+esc(ch)+"</mark>" : esc(ch)).join("")+"</span>").join("") ||
        esc(c.display_text || (c.review_required ? "墨迹未配文" : "空栏"));
      const on = selected.includes(c);
      return '<button type="button" class="column-row '+(on?"chosen ":"")+(c.review_required?"uncertain":"")+
        '" data-lane="'+i+'" aria-pressed="'+on+'"><b>'+label(c)+'</b><span>'+body+
        (c.review_required?'<small>定位存疑 · '+esc(reasons(c))+'</small>':"")+'</span><small title="识别置信度">未提供</small></button>';
    });
    for (const b of page.blocks) if (!cols.some(c=>c.parent_block_ref===b.block_ref)) {
      rows.push('<button type="button" class="line-row" data-line="'+esc(b.line_id)+'">原始块 · '+esc(b.text)+'</button>');
    }
    $("lineList").innerHTML = rows.join("") + margins(page, q) || '<p class="local-note">没有匹配的文字</p>';
  }
  // 眉批是附文，不能作为正文块参与选段、校勘或方剂提取。
  function margins(p, query) {
    if (!isH1(p)) return "";
    const detail = p.layout?.detail || {};
    const rows = Array.isArray(detail.raw_regions) ?
      detail.raw_regions.filter(r => r?.region_type === "top_margin") : [];
    // 兼容只保留已采信附文汇总的历史页。存在区域记录时，以每侧的采信标记为准。
    const accepted = rows.length ? rows.filter(r => r.accepted_for_associated_text === true &&
      r.evidence_state === "verified" && r.recognition_scheduled !== false) :
      [{parsed_text:detail.top_margin_verified}];
    const needle = compact(query).toLowerCase();
    const notes = accepted.sort((a,b) => a.reading_order - b.reading_order ||
        Number(b.side === "right") - Number(a.side === "right"))
      .map(r => {
        const value = typeof r.parsed_text === "string" ? r.parsed_text.trim() : "";
        if (!/\p{L}/u.test(value) || !compact(value).toLowerCase().includes(needle)) return "";
        const side = r.side === "right" ? "右" : r.side === "left" ? "左" : "";
        return '<p>' + (side ? '<b class="line-ord">'+side+'半叶</b>' : "") +
          '<span class="line-txt">'+esc(value)+'</span></p>';
      }).join("");
    return notes ? '<section class="margin-notes"><h3>天头及眉批</h3>'+notes+'</section>' : "";
  }
  function render(p) {
    const bar=$("columnToolbar");
    bar.hidden=!isH1(p);
    $("btnPlainReading").textContent = "翻译选段";
    $("btnPlainReading").removeAttribute("title");
    if (bar.hidden) return false;
    const usable = valid(p) && list(p).some(c=>c.original_range && c.fragments.length);
    if (!usable) expanded=false;
    $("viewColumns").disabled=!usable;
    $("viewColumns").setAttribute("aria-pressed",String(expanded));
    $("viewContinuous").setAttribute("aria-pressed",String(!expanded));
    $("cntText").textContent = expanded ? list(p).length : p.blocks.length;
    message(!usable ? "缺少可靠栏位，保留半叶" : expanded ? "实验定位，可能错栏 · "+p.column_alignment.review_count+" 项待核" : "原始正文块 · 栏位可另行核对");
    const q = $("lineSearch").value.trim();
    if (!expanded) return false;
    const prior = !q && selected.length === 1 ? activeColumn() : null;
    highlightLines([],{scan:false});
    if (prior) {
      select([prior]);
      return true;
    }
    matches = q ? p.blocks.flatMap(b=>find(b.text,q).map(([start,end])=>({line_id:b.line_id,start,end}))) : [];
    if (matches.length===1) {
      if (trace(matches)) return true;
      const target = list(p).filter(c=>touches(c,matches[0]));
      if (target.length) {
        select(target,matches);
        return true;
      }
    }
    if (matches.length>1) message("共 "+matches.length+" 处，请点选对应栏");
    rowsView();
    return true;
  }
  const saving = new WeakSet();
  function items(p) {
    if (!isH1(p)) return [];
    const detail = p.layout?.detail || {};
    return (p.result?.ocr_review_items || []).flatMap(item=>{
      const col = item.source === "columns";
      const r = col ? valid(p) && list(p)[item.index] : detail[item.source]?.[item.index];
      // 旧版返回的天头待核和已处理项也不计入普通用户的校核列表。
      if (!r || item.source === "top_margin_pending" || r.region_type === "top_margin") return [];
      const group = col ? "物理栏定位" : "正文识别";
      return [{item, group, r}];
    });
  }
  function auditCard({item,group,r}) {
    const side = r.side==="right" ? "右 · " : r.side==="left" ? "左 · " : "";
    const title = side + (r.column_id || group);
    const value = r.column_id ? text(r) || "墨迹未配文" : r.parsed_text || "空读";
    const action = (status, label, hint) => '<button type="button" class="btn xs '+(status==="confirmed"?"qing":"")+
      '" data-review-decision="'+status+'" title="'+hint+'"'+(saving.has(item)?" disabled":"")+'>'+label+'</button>';
    const buttons = item.status==="pending" ?
      action("confirmed","确认",item.can_locate ? "确认文字与此栏对应" : "标记为已核对，保留原文与原定位")+
      action("dismissed","删除待核","仅移出待核列表，保留原图和正文，可在已处理记录中恢复") :
      '<span>'+(item.status==="confirmed"?"已确认":"已删除待核")+'</span>'+action("pending","恢复待核","重新放回待核列表");
    return '<article class="column-audit-card" data-review-key="'+esc(item.key)+'">'+
      '<button type="button" class="column-audit" data-review-area title="在原图中定位"><b>'+esc(title)+'</b>'+
      '<span>'+esc(value)+'</span><small>'+esc(reasons(r))+'</small></button>'+
      '<div class="column-audit-actions">'+buttons+'</div></article>';
  }
  function audit(p) {
    const all=items(p), pending=all.filter(({item})=>item.status==="pending");
    let html="";
    for (const group of ["正文识别","物理栏定位"]) {
      const cards=pending.filter(row=>row.group===group);
      if (cards.length) html+='<h3 class="audit-group-title">'+group+"待核（"+cards.length+"）</h3>"+cards.map(auditCard).join("");
    }
    const done=all.filter(({item})=>item.status!=="pending");
    const open=$("auditList").querySelector(".column-audit-history[open]") ? " open" : "";
    const history=done.length ? '<details class="column-audit-history"'+open+'><summary>已处理的识别待核（'+done.length+'）</summary>'+
      done.map(auditCard).join("")+'</details>' : "";
    return {count:pending.length,html,history};
  }
  async function decide(p, {item, r}, status, card) {
    if (saving.has(item)) return;
    saving.add(item);
    card.querySelectorAll("[data-review-decision]").forEach(b=>{b.disabled=true;});
    try {
      const saved = await api(ocrPath(p.id)+"/review", {
        method:"PUT", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({key:item.key,status,expected_revision:item.revision,base_version:p.content_version})
      });
      if (curPage() !== p) return;
      item.status=saved.item.status;
      item.revision=saved.item.revision;
      if (saved.column) {
        Object.assign(r, saved.column);
        p.column_alignment.review_count = items(p).filter(row=>row.item.source==="columns" && row.item.status==="pending").length;
        renderTextTab();
        draw();
      }
      toast(status==="pending" ? "已恢复待核" : status==="confirmed" ? "已确认" : "已删除待核，可在已处理记录中恢复");
    } catch (error) {
      if (curPage()===p) toast(error.message);
    } finally {
      saving.delete(item);
      if (curPage()===p) renderAuditTab();
    }
  }
  function toggle(on) {
    expanded=on; anchor=null; S.lineAnchor=""; S.rangeMode=false;
    highlightLines([],{scan:false});
    $("lineSearch").value="";
    if (!on) {
      const url = new URL(location.href);
      url.searchParams.delete("column");
      history.replaceState(history.state, "", url);
    }
    renderScan(); renderTextTab();
  }
  function activeColumn() {
    return expanded && selected.length === 1 && selected[0].original_range ? selected[0] : null;
  }
  function restore(id) {
    if (!valid(page) || $("viewColumns").disabled) return;
    toggle(true);
    const i = list(page).findIndex(c => c.column_id === id && c.original_range);
    if (i < 0) return;
    anchor = i;
    S.lineAnchor = list(page)[i].line_id;
    select([list(page)[i]]);
  }
  document.getElementById("collateColumn").onclick=()=>$("btnCollatePage").click();
  document.getElementById("viewColumns").onclick=()=>toggle(true);
  document.getElementById("viewContinuous").onclick=()=>toggle(false);
  document.getElementById("auditList").addEventListener("click",e=>{
    const card=e.target.closest(".column-audit-card[data-review-key]");
    if (!card) return;
    const row=items(page).find(({item})=>item.key===card.dataset.reviewKey);
    if (!row) return;
    const action=e.target.closest("[data-review-decision]");
    if (action) return decide(page,row,action.dataset.reviewDecision,card);
    if (!e.target.closest("[data-review-area]")) return;
    const {r,group}=row;
    showBoxes();
    highlightLines([]);
    const measured=r.original_quad?.length===4 && !r.alignment_reasons?.includes("outside_image");
    review = measured ? r : {source_bbox:r.parent_bbox || r.source_bbox};
    draw();
    $("footQuote").textContent=group+" · "+(r.column_id ? text(r) : r.parsed_text || "空读")+" · "+reasons(r);
    $("footMeta").textContent=r.column_id ? (measured ? "栏位 "+r.column_id : "仅定位半叶") : "未并入正文";
    $("bboxLayer").querySelector(".focus")?.scrollIntoView({block:"nearest",inline:"nearest"});
  });
  return {render, scan, reset, resetAnchor:()=>{anchor=null;}, resolve, pick, trace, sourceColumn, audit, margins, excerpt, find,
    restore, collateParams:()=>expanded ? {column:activeColumn()?.column_id || ""} : {}};
})();
