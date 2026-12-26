/* Project versioned, half-open Unicode ranges on the existing workbench scan.
 * No guessed character boxes. A range on a different scan is a separate jump. */
window.SemanticEvidence = (() => {
  "use strict";
  const levels={column:"列范围",segment:"分段范围",block:"正文块范围",half:"半叶范围",unavailable:"暂无可靠图框"};
  let navigation=0;
  function clear(){
    ++navigation;
    $("semOverlay")?.remove();
    $("semScanLabel")?.remove();
  }
  function locate(blocks,e){
    const block=blocks.find(b=>b.block_ref===e.block_ref);
    if(!block||Array.from(block.text).slice(e.start,e.end).join("")!==e.quote)
      throw Error("引文已发生变化，请刷新核对当前版本。");
    return block;
  }
  function describe(ev){
    return Array.from(new Set(ev.map(e=>{
      const side=e.side==="right"?"右半叶":e.side==="left"?"左半叶":"";
      const level=side&&e.precision==="half"?"":" · "+(levels[e.precision]||levels.unavailable);
      return "第 "+e.page_no+" 页"+side+level;
    }))).join(" / ");
  }
  function context(page,ev){
    const byBlock=new Map();
    for(const e of ev){
      const b=locate(page.blocks,e);
      if(!byBlock.has(b)) byBlock.set(b,[]);
      byBlock.get(b).push(e);
    }
    let html="";
    for(const [b,list] of byBlock){
      const chars=Array.from(b.text);
      const intervals=[];
      for(const e of list.slice().sort((a,b)=>a.start-b.start)){
        const a=Math.max(0,e.start-24),z=Math.min(chars.length,e.end+24);
        if(intervals.length&&intervals.at(-1)[1]>=a) intervals.at(-1)[1]=Math.max(z,intervals.at(-1)[1]);
        else intervals.push([a,z]);
      }
      for(const [a,z] of intervals){
        let text=a?"…":"",inside=false;
        for(let i=a;i<z;i++){
          const selected=list.some(e=>i>=e.start&&i<e.end);
          if(selected!==inside){text+=selected?"<mark>":"</mark>";inside=selected;}
          text+=esc(chars[i]);
        }
        html+='<p class="sem-quote">'+text+(inside?"</mark>":"")+(z<chars.length?"…":"")+'</p>';
      }
    }
    return html;
  }
  function previewBox(page,e){
    const column=window.ColumnEvidence?.sourceColumn(page,e);
    if(!column)return e;
    // Use current geometry for display only. A provisional match never
    // upgrades the precision of the stored quotation or its review status.
    return {...e,bbox:column.original_bbox,quad:column.original_quad,
      column_id:column.column_id,precision:column.review_required?"candidate":"column"};
  }
  function showPreviewLabel(ev){
    const labels=ev.map(e=>{
      const number=/^([LR])(\d+)$/.exec(e.column_id||"");
      const name=number?(number[1]==="R"?"右":"左")+"半叶第 "+Number(number[2])+" 栏":"所在栏";
      if(e.precision==="candidate")return name+"（栏位待核）";
      if(e.precision==="column")return name;
      if(e.precision==="half")return "仅定位到半叶";
      return levels[e.precision]||levels.unavailable;
    });
    const label=document.createElement("span");
    label.id="semScanLabel";
    label.setAttribute("role","status");
    label.textContent=" · "+ev.map(e=>e.quote).join("")+" · "+[...new Set(labels)].join("、");
    $("scanTitle").append(label);
  }
  function draw(page,ev,preview){
    $("semOverlay")?.remove();
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.id="semOverlay";
    if(preview)svg.classList.add("sem-preview");
    svg.setAttribute("viewBox",[0,0,page.width,page.height].join(" "));
    svg.setAttribute("preserveAspectRatio","none");
    for(const e of ev){
      if(!validBox(e.bbox))continue;
      const [l,t,r,b]=e.bbox;
      const shape=Array.isArray(e.quad)&&e.quad.length===4?e.quad:[[l,t],[r,t],[r,b],[l,b]];
      if(!shape.every(pt=>Array.isArray(pt)&&pt.length===2&&pt.every(Number.isFinite)))continue;
      const poly=document.createElementNS(svg.namespaceURI,"polygon");
      poly.setAttribute("points",shape.map(pt=>pt.join(",")).join(" "));
      poly.setAttribute("class",e.precision==="candidate"?"candidate":
        ["column","segment"].includes(e.precision)?"measured":"coarse");
      svg.append(poly);
    }
    if(!svg.childElementCount)return false;
    $("scanStage").append(svg);
    if(preview)showPreviewLabel(ev);
    requestAnimationFrame(()=>{
      if(!svg.isConnected)return;
      const viewport=$("scanViewport");
      const box=svg.firstChild.getBoundingClientRect(),rect=viewport.getBoundingClientRect();
      viewport.scrollLeft+=box.left+box.width/2-rect.left-rect.width/2;
      viewport.scrollTop+=box.top+box.height/2-rect.top-rect.height/2;
      rememberScanAnchor();
    });
    return true;
  }
  async function show(ev,pid,bookId,{preview=false}={}){
    clear();
    const ticket=navigation;
    const active=ev.filter(e=>e.page_id===pid);
    if(!active.length||S.bookId!==bookId)throw Error("无法确认所选书页。");
    const loaded=curPage().id===pid&&curPage().content_version===active[0].content_version;
    const opened=loaded||await selectPage(pid);
    if(ticket!==navigation||S.pageId!==pid||S.bookId!==bookId)return;
    if(!opened)throw Error("无法打开目标页面。");
    const p=curPage();
    for(const e of active){
      if(p.content_version!==e.content_version||p.book_id!==bookId)throw Error("原文版本已变，需重新生成。");
      const image=p.column_alignment?.image_sha256;
      if(preview&&image&&e.image_version&&image!==e.image_version)throw Error("原图已变，请刷新后重新定位。");
      locate(p.blocks,e);
    }
    if(S.diagnostics)$("btnDiagnostics").click();
    if(preview)highlightLines([],{scan:false});
    const html=preview?"":context(p,active);
    const hasImage=Boolean(p.imageUrl&&$("scanImg").getAttribute("src"));
    let ready=hasImage;
    if(hasImage) try{await $("scanImg").decode();}catch{ready=false;}
    if(ticket!==navigation||S.pageId!==pid||S.bookId!==bookId||curPage()!==p)return;
    if(ready&&($("scanImg").naturalWidth!==p.width||$("scanImg").naturalHeight!==p.height))ready=false;
    const boxes=preview?active.map(e=>previewBox(p,e)):active;
    const marked=ready&&draw(p,boxes,preview);
    return {html,ready,marked,label:describe(active),page:p};
  }
  function selection(textarea,block){
    const text=block.text, a=textarea.selectionStart,z=textarea.selectionEnd;
    if(a===z)throw Error("请先在正文中选择修订后的连续字串。");
    const index=pos=>Array.from(text.match(/\r\n|[\s\S]/g)?.slice(0,pos).join("")||"").length;
    const start=index(a),end=index(z);
    return {block_ref:block.block_ref,start,end,quote:Array.from(text).slice(start,end).join("")};
  }
  return {clear,show,describe,selection};
})();
