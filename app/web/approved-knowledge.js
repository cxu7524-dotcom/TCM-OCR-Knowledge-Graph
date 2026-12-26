/* Approved data has its own read boundary. Do not read the ordinary graph,
 * conversation history, OCR search or QA cache in this mode. */
window.ApprovedKnowledge = (() => {
  "use strict";
  const path=id=>"/api/books/"+encodeURIComponent(id)+"/approved";
  const tableCell=v=>v?'<button class="sem-field done" data-fact="'+esc(v.id)+'">'+
    esc(v.value)+'</button>':'<span title="该项未发布">·</span>';
  let graph=null, qa=null, qaEpoch=0, watchBusy=false;
  async function download(id,onlyGraph=false){
    try{
      const data=await api(path(id));
      downloadJSON(onlyGraph?"已审核图谱.json":"已审核方剂及图谱.json",onlyGraph?data.graph:data);
    }catch(e){toast("无法导出当前知识。"+e.message);}
  }
  async function show(state,host){
    host.textContent="正在核对审批与当前正文…";
    const id=state.book_id;
    try{
      const data=await api(path(id));
      if(!host.isConnected||S.bookId!==id)return;
      if(state.version!==data.version){window.SemanticWorkbench.enter();return;}
      host.innerHTML='<div class="sem-toolbar"><b>'+esc(data.graph.badge)+'</b>'+
        '<button id="approvedGraph" class="btn xs qing">查看已审核图谱</button>'+
        '<button id="openApprovedQA" class="btn xs qing">已审核知识问答</button>'+
        '<button id="approvedExport" class="btn xs">导出 JSON</button></div>'+
        '<p class="local-note">仅列当前已批准项目，「·」表示未发布。点选字段可查看审批及出处，不能据此推断完整处方。</p>'+
        (data.formulas.map(f=>'<div class="sem-heading"><strong>'+tableCell(f.title)+'</strong>'+
          '<span>第 '+f.title.evidence[0].page_no+' 页 · 已发布 '+f.rows.length+' 味</span></div>'+
          (f.rows.length?'<div class="sem-table-wrap"><table class="sem-table"><thead><tr><th>关系</th><th>药材</th>'+
            '<th>剂量</th><th>炮制</th><th>条件 / 加减</th></tr></thead><tbody>'+
            f.rows.map(r=>'<tr><td>'+esc(r.relation)+'</td><td>'+tableCell(r.herb)+'</td><td>'+tableCell(r.dose)+
              (r.dose?.members?'<small>共享 '+r.dose.members.length+' 味</small>':'')+'</td><td>'+tableCell(r.processing)+
              '</td><td>'+[r.condition,r.operation].filter(Boolean).map(tableCell).join(" ")+'</td></tr>').join("")+
            '</tbody></table></div>':'<p>暂无已批准的药味。</p>')+
          f.attributes.map(a=>'<div class="sem-attrs">'+esc(a.label)+"　"+tableCell(a)+'</div>').join("")).join("")||
          '<p>暂无已发布方剂。核实方题和药味后，请分别批准发布。</p>');
      $("approvedGraph").onclick=()=>showGraphScope("approved",id);
      $("openApprovedQA").onclick=()=>openQA(id);
      $("approvedExport").onclick=()=>download(id);
    }catch(e){host.textContent=e.message;}
  }
  function questions(data){
    const list=[];
    for(const f of data.formulas){
      if(f.rows.some(r=>r.relation==="组成"))list.push(f.name+"由哪些药材组成？");
      for(const r of f.rows){
        if(r.relation!=="组成")continue;
        if(r.dose)list.push(f.name+"中的"+r.herb.value+"剂量是多少？");
        if(r.processing)list.push(f.name+"中的"+r.herb.value+"如何炮制？");
      }
      if(f.attributes.some(a=>a.label==="主治"))list.push(f.name+"的主治是什么？");
      list.push(f.name+"出自哪一页？");
    }
    return [...new Set(list)].slice(0,6);
  }
  async function openQA(id,keep=false){
    if(S.view!=="smartqa")switchView("smartqa");
    const ticket=++qaEpoch, old=qa;
    qa=null;
    $("viewSmartQA").classList.add("approved-mode");
    $("approvedQA").hidden=false;
    $("btnApprovedQA").setAttribute("aria-pressed","true");
    $("approvedBook").innerHTML=S.books.map(b=>'<option value="'+esc(b.book_id)+'">'+esc(b.title)+'</option>').join("");
    $("approvedBook").value=id||S.bookId||S.books[0]?.book_id||"";
    id=$("approvedBook").value;
    syncAddress();
    $("approvedQuestions").replaceChildren();
    $("approvedNote").textContent="只查询本书已批准关系，不读取原文检索、普通问答历史或联网结果。";
    $("approvedStream").textContent=id?"核对当前审批版本…":"请先选择书籍。";
    $("approvedSubmit").disabled=true;
    if(!keep)$("approvedInput").value="";
    if(!id)return;
    try{
      const result=await api(path(id));
      if(ticket!==qaEpoch)return;
      qa={id,version:result.version};
      $("approvedNote").textContent=result.graph.badge+" · 仅读取本书当前批准的关系。无依据时停止作答。";
      $("approvedQuestions").innerHTML=questions(result).map(q=>'<button class="btn xs" type="button">'+esc(q)+'</button>').join("");
      $("approvedSubmit").disabled=false;
      $("approvedStream").textContent="可查询组成、剂量、炮制、主治和出处。仅供古籍核对。";
      if(keep&&old?.id===id&&old.question){
        $("approvedInput").value=old.question;
        await ask();
      }
    }catch(e){if(ticket===qaEpoch)$("approvedStream").textContent=e.message;}
  }
  function closeQA(){
    qa=null;++qaEpoch;
    $("viewSmartQA").classList.remove("approved-mode");
    $("approvedQA").hidden=true;
    $("btnApprovedQA").setAttribute("aria-pressed","false");
    $("approvedStream").replaceChildren();
    $("approvedQuestions").replaceChildren();
    $("approvedInput").value="";
    syncAddress();
  }

  async function ask(){
    if(!qa)return;
    const question=$("approvedInput").value.trim(),id=qa.id,stream=$("approvedStream");
    if(!question||$("approvedSubmit").disabled)return;
    const ticket=++qaEpoch;
    $("approvedSubmit").disabled=true;
    stream.textContent="按当前审批记录查询…";
    try{
      const result=await post("/api/qa",{scope:"approved",book_id:id,question});
      if(ticket!==qaEpoch)return;
      if(result.source!=="approved")throw Error("未取得有效审批来源。");
      qa={id,version:result.version,question};
      stream.innerHTML='<div class="approved-question">'+esc(question)+'</div>'+
        '<section class="approved-response"><b>'+(result.answered?"已批准知识 · "+(result.test_only?"测试审批":"已核实"):"暂无依据")+
        '</b><p id="approvedAnswer">'+esc(result.answer)+'</p>'+
        result.evidence.map((e,i)=>'<button class="approved-cite" type="button" data-ref="'+i+'">'+
          '<b>'+esc(e.field)+'　「'+esc(e.quote)+'」</b><span>第 '+e.page_no+' 页 · '+esc(e.formula)+
          ' · '+esc(e.status)+'　查看原图 →</span></button>').join("")+'</section>';
      stream.querySelectorAll("[data-ref]").forEach(btn=>{
        const ref=result.evidence[+btn.dataset.ref];
        btn.onclick=()=>window.SemanticWorkbench.trace(id,ref.subject,"问答",ref.approval_id);
      });
    }catch(e){if(ticket===qaEpoch)stream.textContent=e.message;}
    finally{if(ticket===qaEpoch)$("approvedSubmit").disabled=false;}
  }
  function watchGraph(data){graph={id:data.book.book_id,version:data.version};}
  async function check(){
    if(watchBusy||document.hidden)return;
    const target=S.view==="smartqa"&&qa?qa:S.view==="graph"&&S.kgScope==="approved"?graph:
      window.SemanticWorkbench?.watch();
    if(!target)return;
    watchBusy=true;
    try{
      const latest=await api(path(target.id)+"/version").catch(()=>null);
      if(latest?.version===target.version)return;
      if(target===qa&&S.view==="smartqa")await openQA(qa.id,true);
      if(target===graph&&S.view==="graph"&&S.kgScope==="approved"){graph=null;await loadGraph();}
      if(target.epoch!==undefined&&target.epoch===window.SemanticWorkbench?.watch()?.epoch){
        window.SemanticWorkbench.enter();
      }
    }finally{watchBusy=false;}
  }
  $("btnApprovedQA").onclick=()=>!$("approvedQA").hidden?closeQA():openQA(S.bookId);
  $("approvedBack").onclick=closeQA;
  $("approvedReturnBook").onclick=async()=>{
    const id=$("approvedBook").value;
    if(id&&id!==S.bookId&&!await switchBook(id))return;
    switchView("recognize");
    await setKnowledgeMode(true);
  };
  $("approvedBook").onchange=()=>openQA($("approvedBook").value);
  $("approvedQuestions").onclick=e=>{
    const btn=e.target.closest("button");if(!btn)return;
    $("approvedInput").value=btn.textContent;ask();
  };
  $("approvedAsk").onsubmit=e=>{e.preventDefault();ask();};
  window.addEventListener("semantic:changed",check);
  window.addEventListener("focus",check);
  document.addEventListener("visibilitychange",check);
  window.setInterval(check,5000);
  function back(source){
    if(source==="图谱")showGraphScope("approved",S.bookId);
    if(source==="问答")openQA(S.bookId,true);
  }
  return {show,download,watchGraph,back,check,openQA,closeQA};
})();
