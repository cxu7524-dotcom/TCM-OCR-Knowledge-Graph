/* The semantic graph never reads the history graph or the approved QA payload. */
window.SemanticGraph = (() => {
  "use strict";
  let shown=null, focusId="", checking=false;
  const path=id=>"/api/books/"+encodeURIComponent(id)+"/semantic";
  const active=()=>S.view==="graph"&&S.kgScope==="semantic";
  function reset(){
    shown=null;
    $("kgHeld").hidden=true;
  }
  async function request(id){
    const data=await api(query(path(id)+"/graph", {
      mode:$("kgGrouping").value, visibility:$("kgVisibility").value
    }));
    if(data.source!=="semantic"||data.graph?.source!=="semantic"||
       data.book?.book_id!==id||data.graph.version!==data.version)throw Error("当前抽取版本不一致，请重新构建。");
    return data;
  }
  function describe(data){
    shown=data;
    const g=data.graph, stats=g.stats;
    const alert=data.reviews?.high?" · "+data.reviews.high+" 项高风险待核":"";
    const mentions=(stats.relations["制法提及"]||0)+(stats.relations["服法提及"]||0);
    $("graphExtractionBanner").textContent=g.badge+" · "+stats.node_count+" 节点 · "+stats.edge_count+
      " 关系"+(mentions?" · "+mentions+" 处制法或服法提及另列":"")+alert+
      (g.mode==="canonical"?" · 各方剂量按出处分别保留":"");
    const held=$("kgHeld");
    held.hidden=!g.held.length;
    held.textContent=g.held.length+" 组剂量未连边";
    held.title=g.held.map(x=>x.reason).join("\n");
  }
  function open(id,fid=""){
    focusId=fid;
    $("kgGrouping").value="occurrence";
    $("kgVisibility").value="all";
    showGraphScope("semantic",id);
  }
  function focus(explorer){
    const node=focusId&&explorer.model.byId.get(focusId);
    focusId="";
    if(node){
      explorer.jump(node);
      explorer.toggleFocus(node);
    }
  }
  function remember(explorer){
    const node=explorer?.focus;
    focusId=node?.type==="方劑"?node.id:"";
  }
  function rebuild(){
    remember(graphExplorer);
    return loadGraph();
  }
  async function check(){
    if(!active()||!shown||checking||document.hidden)return;
    checking=true;
    const ref=shown;
    try{
      const version=await api(path(ref.book.book_id)+"/version");
      if(active()&&ref===shown&&version.version!==ref.version)await rebuild();
    }catch{
      if(active()&&ref===shown)await rebuild();
    }finally{checking=false;}
  }
  async function download(id){
    const previous=shown;
    if(!active()||!previous||previous.book.book_id!==id)return;
    try{
      const fresh=await request(id);
      if(!active()||shown!==previous)return;
      if(previous.version!==fresh.version){
        await rebuild(); toast("内容已变化，图谱已更新。请核对后重新导出。");return;
      }
      downloadJSON("当前抽取图谱-"+(fresh.graph.mode==="canonical"?"同名聚合":"原文实例")+".json",fresh.graph);
    }catch(e){
      if(e.code==="semantic_version_changed"&&active()&&shown===previous){
        await rebuild();toast("内容已变化。请核对最新图谱后重新导出。");return;
      }
      toast(e.message);
    }
  }
  $("btnKgSemantic").onclick=()=>{
    const id=["book","approved","semantic"].includes(S.kgScope)?graphSelection():S.bookId||S.kgBookId;
    if(id)open(id);else openGraphPicker("semantic");
  };
  $("kgGrouping").onchange=$("kgVisibility").onchange=()=>{syncAddress();rebuild();};
  $("kgRebuild").onclick=async()=>{
    if(!active())return;
    const button=$("kgRebuild");
    button.disabled=true;button.textContent="正在构建…";
    try{
      await rebuild();
      if(active()&&shown?.graph.job_id)toast("已按最新抽取和复核记录重新构建图谱。");
    }finally{button.disabled=false;button.textContent="重新构建图谱";}
  };
  $("kgHeld").onclick=()=>{if(shown)window.SemanticWorkbench.openHeld(shown.book.book_id);};
  window.addEventListener("focus",check);
  const revisions=typeof BroadcastChannel==="function"?new BroadcastChannel("tcm.semantic.revision"):null;
  revisions?.addEventListener("message",e=>{
    if(e.data?.bookId===shown?.book?.book_id)check();
  });
  window.addEventListener("semantic:changed",e=>{
    revisions?.postMessage({bookId:e.detail?.bookId});
    check();
  });
  document.addEventListener("visibilitychange",check);
  setInterval(check,5000);
  function restoreFocus(id){focusId=id||"";}
  return {request,reset,describe,open,focus,remember,restoreFocus,download};
})();
