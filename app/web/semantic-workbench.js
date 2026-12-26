/* Book workspace. A cloud grant belongs only to this click, book and source version. */
(() => {
  "use strict";
  let data, epoch=0, timer, sending=false, requested=null, consent=null;
  const url=(suffix,id=S.bookId)=>"/api/books/"+encodeURIComponent(id)+suffix;
  const command=(path,body,method="POST")=>api(path,{method,headers:{
    "Content-Type":"application/json","X-Workbench-Action":"semantic"
  },body:body==null?undefined:JSON.stringify(body)});
  const fault=e=>{ $("semError").textContent=e?.message||String(e||""); };
  const active=()=>!$("bookKnowledge").hidden && S.view==="recognize";
  const pending=m=>m.review_counts?.pending??m.tickets.filter(t=>!t.resolved).length;
  const cloudStatus=()=>({
    offline:"当前处于离线模式，可复用本机已有结果。",
    missing_key:"尚未配置可用的 DeepSeek 服务，可复用本机已有结果。"
  }[data?.cloud_status]||"如需发送正文至云端，将先请你确认。");
  function describeJob(job){
    if(!job)return cloudStatus();
    const events=job.attempts||[];
    const calls=job.live?events.filter(t=>t.request_id&&!t.cache_hit&&
      !["missing_or_corrupt_receipt","ledger_mismatch","in_flight","orphan_receipt"].includes(t.status)).length:0;
    const hits=events.filter(t=>t.request_id&&t.cache_hit).length;
    const mode=[calls?"在线请求 "+calls+" 次":"",hits?"复用已有结果 "+hits+" 次":""].filter(Boolean).join(" · ");
    const miss=job.failures?.includes("offline_cache_miss");
    const phase={
      reading:"正在读取全书正文",
      collecting:(job.live?"正在识别方剂和药材":"正在核对已有分析结果")+
        (job.windows?" · 共 "+job.windows+" 个语义窗口":""),
      validating:"正在校验原文证据",
      organizing:"正在整理方剂表"
    };
    const label={
      running:phase[job.phase]||"正在核对正文和原图",
      complete:"生成完成",
      partial:job.failures?.length?"部分窗口未完成":"部分成功",
      needs_consent:"等待确认云端分析",
      blocked:"当前无法在线分析",
      failed:miss?"上次仅查找了本机已有结果": "生成未完成",
      interrupted:"上次任务中断，可重试",
      stale:"生成期间正文已变化，请重新生成"
    }[job.status];
    const message=job.message||(miss?cloudStatus():job.status==="failed"?"请稍后重试。":"");
    const retained=data.current&&data.current.job.job_id!==job.job_id;
    return [label,mode&&job.status!=="running"?"上次任务 "+mode:mode,message,
      retained?"当前仍显示原有效结果。":""].filter(Boolean).join(" · ");
  }
  function showState(){
    const job=data?.last_job, model=data?.current, busy=sending||job?.status==="running";
    $("semGenerate").disabled=busy||!data||!data.page_count;
    $("semGenerate").textContent=busy?"处理中…":model||data?.stale?"重新生成":"生成全书知识库";
    $("semBook").textContent=data?[data.test_only?"隔离测试库":"",data.title,data.page_count+" 页"].filter(Boolean).join(" · "):"";
    $("semHint").hidden=!!model;
    $("semGraph").hidden=$("semQA").hidden=!model;
    $("bookSources").hidden=!data?.page_count;
    const status=!data?"":!data.page_count?"请先上传扫描页并完成识别。":
      data.stale&&job?.stamp!==data.source_stamp?"正文、图像或页序已变化，旧审批已失效。请重新生成。":
      describeJob(job);
    const legacy=model&&(!model.dose_marker_review||!model.review_actions?.includes("confirm_review")||(!model.review_counts&&!model.graph_stats));
    $("semStatus").textContent=legacy?
      "当前服务仍在使用旧版复核规则。请先保存工作，重启操作台并刷新页面，即可使用新版复核和图谱。"+status:status;
    $("semStatus").classList.toggle("sem-alert",!!legacy||!!data?.stale||["failed","partial","blocked","interrupted"].includes(job?.status));
  }
  function clearIntent(){
    requested=consent=null;
    if($("semConsent").open)$("semConsent").close("cancel");
  }
  function askConsent(){
    const job=data.last_job;
    if(!requested||job?.status==="running")return;
    const attempt=requested;
    requested=null;
    if(job?.status!=="needs_consent"||attempt.id!==S.bookId||attempt.stamp!==data.source_stamp||
       attempt.job!==job.job_id||attempt.stamp!==job.stamp)return;
    consent=attempt;
    $("semConsentText").textContent="将使用 DeepSeek 对《"+data.title+"》的 "+data.page_count+" 页正文进行语义分析。";
    $("semConsent").returnValue="cancel";
    $("semConsent").showModal();
  }
  async function load(reset=false){
    const id=S.bookId, ticket=++epoch;
    const position=reset&&active()&&data?.book_id===id?$("bookKnowledge").scrollTop:undefined;
    clearTimeout(timer);
    if(reset){
      if(active()&&data?.current)remember();
      data=null;evidence.clear();
      $("semContent").replaceChildren();fault("");showState();
      $("semControls").hidden=false;
    }
    if (!active()) {evidence.clear();return;}
    if (!id) {showState();$("semStatus").textContent="请先从书架选择书籍。";return;}
    if (!data) $("semStatus").textContent="正在读取本书知识与审核记录…";
    try {
      const result=await api(url("/semantic",id));
      if (id!==S.bookId||ticket!==epoch||!active()) return;
      if(data?.version!==result.version)ui.seen.clear();
      updateBookExtractControls({stats:{page_count:result.page_count}});
      const skipPaint=!reset&&!ui.key&&data?.current&&data.version===result.version;
      data=result;
      if(!skipPaint)render(position);
      showState();
      if (data.last_job?.status==="running") timer=setTimeout(()=>load(),1300);
      else askConsent();
    } catch(e){
      if (id===S.bookId&&ticket===epoch){
        data=null;evidence.clear();showState();$("semContent").replaceChildren();
        $("semControls").hidden=false;fault(e);
      }
    }
  }
  async function generate(id,stamp,live=false){
    if(sending||data?.book_id!==id||S.bookId!==id||data.source_stamp!==stamp||!active())return;
    clearIntent();sending=true;fault("");showState();
    $("semStatus").textContent=live?"正在提交本次授权…":"正在读取全书正文…";
    try{
      const result=await command(url("/extract",id),{whole_book:true,engine:"deepseek_primary",prompt:"p1",
        allow_cloud:live,public_text:live,source_stamp:stamp});
      if(id===S.bookId&&active()){
        if(!live&&result.reused!=="saved")requested={id,stamp,job:result.job.job_id};
        await load();
        if(result.reused==="saved")toast("已读取当前版本的有效结果，没有发起新请求。");
      }
    }catch(e){if(id===S.bookId){fault(e);await load();}}
    finally{sending=false;showState();}
  }
  $("semConsent").onclose=()=>{
    const target=consent;
    consent=null;
    if(!target)return;
    if($("semConsent").returnValue==="confirm"){
      if(target.stamp!==data?.source_stamp||target.job!==data?.last_job?.job_id||target.id!==S.bookId) {
        fault("书籍、正文或生成任务已变化，请重新生成。");return;
      }
      generate(target.id,target.stamp,true);
    }else $("semStatus").textContent="已取消本次云端分析，未发送正文。";
  };
  $("semGenerate").onclick=()=>{if(data)generate(data.book_id,data.source_stamp);};
  $("semRefresh").onclick=()=>load(true);
  function enter(){
    clearIntent();
    if(ui.book!==S.bookId)ui.key="";
    return load(true);
  }
  window.addEventListener("workbench:book-selected",enter);
  window.addEventListener("workbench:book-changed",e=>{
    if(e.detail?.bookId===S.bookId&&active())enter();
  });
  function pageChanged(pid){
    if(!ui.key){
      // Manual paging (including reloading this page) ends a table preview.
      if($("semOverlay"))evidence.clear();
      return;
    }
    if(ui.pid===pid)return;
    evidence.clear();
    Object.assign(ui,{key:"",origin:"",ticket:"",pid:""});
    ui.seen.clear();
    if(active()&&data?.book_id===S.bookId)render();
  }
  function watch(){
    return active()&&data?.book_id===S.bookId&&!sending&&data?.last_job?.status!=="running"
      ? {id:data.book_id,version:data.version,epoch}:null;
  }
  function viewChanged(){
    if(!active()){
      clearIntent();
      clearTimeout(timer);
      ++epoch;
      return;
    }
    // Restoring the book directly from a citation calls enter() synchronously.
    const ticket=epoch;
    queueMicrotask(()=>{if(ticket===epoch&&active())load();});
  }
  window.SemanticWorkbench={enter,pageChanged,watch,viewChanged};
  const evidence=window.SemanticEvidence;
  const actions={text:"确认文字",semantic:"确认归属",publish:"批准发布",revoke:"撤销发布",
    reject:"驳回",defer:"暂缓",correct:"修订",scope:"调整成员",
    confirm_group:"确认本组",confirm_formula_groups:"确认本方共享剂量",
    confirm_field:"核实文字与归属",confirm_formula:"核实本方",add_row:"增补药味",add_attribute:"增补属性",
    add_processing:"增补炮制",delete_row:"移除药味",restore:"恢复",canonical:"规范药名",
    confirm_review:"确认复核",reopen_review:"撤销复核确认",
    image:"按原图确认本组",reset_image:"撤销核图确认"};
  const ui={book:"",bucket:"pending",tab:"formula",fid:"",key:"",ticket:"",filter:"all",scroll:0,pid:"",seen:new Set()};
  const val=f=>f.value||f.hint||"未定位";
  const facts=()=>data.current.facts;
  const current=()=>data?.current;
  const status=f=>f.image_review?"已核图 · 未发布":f.publish_approved?"已批准发布":f.semantic_verified?
    (f.kind==="shared"?"已确认 · 未发布":"语义已核实"):
    f.text_verified?"字形已核实":f.decision==="reject"?(f.ocr_marker?"已保留原字「名」":"已驳回"):f.decision==="defer"?"已暂缓":
    f.confirmed_reviews?"已确认复核 · 未发布":f.scope_caution||f.ocr_marker?"高风险 · 可确认":
    f.manual?"已修订 · 待核":f.blocked?"待复核":"待核";
  const tone=f=>f.publish_approved?"done":f.image_review||f.semantic_verified||f.text_verified?"checked":"pending";
  const badge=f=>'<span class="sem-badge '+tone(f)+'">'+status(f)+'</span>';
  function field(key,display){
    const f=facts()[key];
    if(!f)return "—";
    return '<button type="button" class="sem-field '+tone(f)+'" data-fact="'+esc(key)+'" title="'+
      esc(f.label+" · "+status(f)+" · "+(evidence.describe(f.evidence)||"无引文"))+'">'+esc(display||val(f))+'</button>';
  }
  const memberNames=ids=>ids.map(m=>val(facts()[m+"/owner"])).join("、");
  const groupLabel=f=>memberNames(f.members);
  const sharedValue=f=>val(f).startsWith(f.marker||"")?val(f):f.marker+val(f);
  function traceLabel(f){
    const state=f.publish_approved?"已批准发布":f.semantic_verified?"已核范围 · 未发布":"候选 · "+status(f);
    return "共享组 "+(f.group_number||f.trace.number)+(f.manual?" · 已调整":"")+" · "+state;
  }
  const pages=ev=>Array.from(new Set(ev.map(e=>e.page_id)));
  const bucketOf=t=>t.bucket||(t.resolved?"resolved":t.deferred?"deferred":t.high?"high":"medium");
  const isPending=t=>["high","medium"].includes(bucketOf(t));
  function ticketList(){
    const tickets=current().tickets;
    const buckets=[["pending","待复核"],["high","高风险"],["medium","建议复核"],["optional","可选核图"],
      ["deferred","已暂缓"],["resolved","已处理"]];
    const kinds=[["all","全部类别"],["title_boundary","方题边界"],["shared_dose","共享剂量"],
      ["held","未连边的共享剂量"],["ingredient","药味归属及字段"],["dose","剂量"],["processing","炮制"],
      ["attribute","主治与功效等属性"],["source_check","原图与列定位"],["coverage","窗口遗漏"],
      ["unassigned_amount","未分配剂量"],["owner_candidate","跨窗归属"],["other","未定位与其他"]];
    const accept=(t,key)=>key==="all"||key===t.kind||
      (key==="held"&&t.kind==="shared_dose"&&t.keys.some(k=>facts()[k]?.graph_hold))||
      (["dose","processing"].includes(key)&&t.keys.some(k=>facts()[k]?.kind===key))||
      (key==="other"&&(!kinds.some(([k])=>k===t.kind)||t.keys.some(k=>!facts()[k]?.evidence.length)));
    const inBucket=(t,name)=>name==="pending"?isPending(t):bucketOf(t)===name;
    const byForm=tickets.filter(t=>!ui.fid||t.formula_id===ui.fid);
    const selected=byForm.filter(t=>inBucket(t,ui.bucket));
    const filtered=selected.filter(t=>accept(t,ui.filter)).sort((a,b)=>Number(b.high)-Number(a.high)||b.count-a.count);
    const formLabel=f=>val(facts()[f.title])+" · "+(evidence.describe(facts()[f.title].evidence)||"未定位");
    const help={
      pending:"优先核对归属、剂量冲突及可能漏抽的正文。常规核图另列，不影响查看图谱。",
      high:"可能导致归属错误或遗漏。点击查看涉及的字段和扫描页。",
      medium:"请对照原图确认范围、引文或列位置。",
      optional:"已定位的候选可随时核图。缺少逐字置信度不代表已经人工核实。",
      deferred:"可打开条目，选择恢复后继续核实。",
      resolved:"已核实、已按原图确认或已驳回的项目。发布状态独立记录。"
    };
    return '<details class="sem-priority"><summary>风险等级如何判定？</summary>'+
      '<p><b>高风险</b>　剂量前的「名」自动改读为「各」、正文可能漏抽，药味归属、共享范围或剂量相互冲突，或原文残损、缺少可靠图框。</p>'+
      '<p><b>建议复核</b>　列对齐存疑、OCR 置信度低于 0.9、引文待核对、剂量待分配或按连续药味推断了共享范围等。</p>'+
      '<p><b>可选核图</b>　只有逐字置信度缺失等提示，或成员及引文已定位、暂无冲突。</p>'+
      '<p>等级只影响排查顺序。确认复核会保存人工记录，不修改原文，也不自动批准发布。需要改字时再选原文校勘。</p></details>'+
      '<div class="sem-risk-tabs" aria-label="复核分级">'+buckets.map(([k,label])=>
        '<button class="sem-risk-filter" data-risk-bucket="'+k+'" aria-pressed="'+(ui.bucket===k)+'">'+
          label+' <b>'+byForm.filter(t=>inBucket(t,k)).length+'</b></button>').join("")+'</div>'+
      '<p class="local-note">'+help[ui.bucket]+' 风险只提示优先级，均可直接确认，校勘可选。</p>'+
      '<div class="sem-toolbar"><select aria-label="选择方剂" id="semRiskFormula"><option value="">全部方剂</option>'+
      current().formulas.map((f,i)=>'<option value="'+esc(f.id)+'" '+(f.id===ui.fid?"selected":"")+'>'+
        (i+1)+' · '+esc(formLabel(f))+'</option>').join("")+'</select><select id="semRisk" aria-label="复核范围">'+
      kinds.map(([k,label])=>'<option value="'+k+'" '+(k===ui.filter?"selected":"")+'>'+label+' ('+
        selected.filter(t=>accept(t,k)).length+')</option>').join("")+'</select><span>共 '+filtered.length+' 项</span></div>'+
      (filtered.map(t=>{
        const f=facts()[t.keys[0]], h=facts()[t.formula_id+"/title"];
        const desc=f.kind==="shared"?groupLabel(f)+" · "+sharedValue(f):t.kind==="source_check"?
          t.keys.slice(0,6).map(k=>val(facts()[k])).join("、")+(t.keys.length>6?"…":""):f.ocr_marker?sharedValue(f):val(f);
        const quote=t.evidence.slice(0,4).map(e=>e.quote).join(" · ").slice(0,140);
        const level=t.level||bucketOf(t);
        return '<div class="sem-check-row"><button class="sem-ticket" data-level="'+esc(level)+'" data-ticket="'+esc(t.id)+'"><span><b>'+
          esc(t.label)+'</b>　'+esc(h?val(h):"全书正文")+'</span><strong>'+
          esc(t.confirmed_review?"已确认复核":{high:"高风险",medium:"建议复核",optional:"可选核图"}[level]||"复核")+
          ' · '+t.count+(f.kind==="shared"?" 味":" 项")+'</strong><span>'+esc(desc)+'</span>'+
          (f.trace?'<small>'+esc(traceLabel(f)+"　"+f.trace.boundary)+'</small>':"")+
          '<small>'+esc([...new Set(t.reasons)].filter(r=>r!==f.trace?.boundary).join(" / "))+'</small><small>'+
          esc((evidence.describe(t.evidence)||"暂无可靠定位")+(quote?"　「"+quote+"」":""))+'</small></button>'+
          reviewButton(t,f)+ '</div>';
      }).join("")||'<p>当前筛选下没有工单。</p>');
  }
  function action(key,disabled=false,primary=false,label=actions[key]){
    return '<button class="btn xs '+(primary?"primary":"")+'" type="button" data-command="'+key+'" '+
      (disabled?"disabled":"")+'>'+esc(label)+'</button>';
  }
  function reviewButton(t,f,detail=false){
    if(!t||!t.level||t.resolved&&!t.confirmed_review)return "";
    const group=!t.confirmed_review&&f.kind==="shared"&&f.can_confirm_group;
    const command=t.confirmed_review?"reopen_review":group?"confirm_group":"confirm_review";
    if(!group&&!current()?.review_actions?.includes(command))
      return '<small class="sem-alert">请先保存工作，重启操作台并刷新页面，即可直接确认。</small>';
    const name=t.confirmed_review?"撤销确认":group?(f.ocr_marker?"确认「各」及本组":"确认本组"):"确认复核";
    const note=t.confirmed_review?"恢复此复核项":group?"确认下列全部成员及共享剂量，不发布":"记录本项已人工复核，不改原文，不自动发布";
    if(detail&&group)return "";
    return '<button type="button" class="btn xs '+(t.confirmed_review?"":"qing")+'" data-review-action="'+command+
      '" data-check-id="'+esc(t.id)+'" data-subject="'+esc(f.id)+'" title="'+esc(note)+'" '+(sending?"disabled":"")+'>'+name+'</button>';
  }
  function markerReview(f){
    if(!f.ocr_marker)return "";
    const original=f.evidence.map(e=>e.quote).join("").replace(/\s/g,"");
    if(f.decision==="reject")return '<p class="local-note">已取消改正，保留「'+esc(original)+'」。'+
      (f.trace?"本组推断的剂量关系已撤回。":"")+'</p>';
    return '<div class="sem-toolbar sem-alert"><b>OCR 原文「'+esc(original)+'」 → 按「'+
      esc(original.replace("名","各"))+'」读取</b>'+
      (f.decision==="pending"?action("reject",sending,false,"取消改正，保留「名」"):"")+'</div>';
  }
  function sharedReview(f, ticket){
    if(f.kind!=="shared"||f.decision!=="pending")return "";
    const image=f.confirm_mode==="image";
    const quote=f.evidence.map(e=>e.quote).join("");
    const scope='<p class="sem-scope">'+(quote&&!image?'共同原文「'+esc(quote)+'」':
      (f.image_review?'已按原图确认，共同引文尚未定位。':'共同引文尚未定位，请核对原图。'))+
      '<br>成员范围　'+esc(groupLabel(f))+'（'+f.members.length+' 味）</p>';
    if(f.image_review||f.semantic_verified&&!f.can_confirm_group)return scope;
    // Priority never sends a reviewer to collation. If the literal or
    // membership is incomplete, record the human decision independently.
    const groups=Object.values(facts()).filter(g=>g.kind==="shared"&&g.formula_id===f.formula_id&&
      g.can_confirm_group&&!g.scope_caution&&!g.ocr_marker&&g.confirm_mode!=="image"&&g.decision==="pending");
    const multiple=groups.length>1&&groups.includes(f);
    const note=!f.can_confirm_group?(f.confirm_blocked||f.blocked||"共同引文尚未定位。")+
      (ticket?.confirmed_review?" 已记录人工确认。":" 可以直接确认复核。")+" 原文冲突保留，不自动分配剂量或发布。":
      f.ocr_marker?"确认后保留「各」及本组剂量。若原字确为「名」，取消改正即可撤回本组剂量。原始 OCR 记录保留。":
      f.scope_caution?f.scope_caution+" 不修改原文，不发布。":
      image?"请核对原图中的成员和剂量。确认后保存为人工核图记录，补齐共同引文前不能发布。":
      "同时核实方名、药名和共享剂量的文字与归属。发布需另行操作。";
    return scope+'<div class="sem-batch"><div class="sem-toolbar">'+
      (f.can_confirm_group?action("confirm_group",sending,true,(f.ocr_marker?"确认「各」及本组":"一键确认本组")+"（"+f.members.length+" 味）"):reviewButton(ticket,f,true))+
      (multiple?action("confirm_formula_groups",sending,false,"确认本方可核实的 "+groups.length+" 组"):"")+
      '</div><div class="sem-batch-note">'+esc(note)+'</div>'+
      (f.can_confirm_group?'<div class="sem-batch-loading" role="status">正在加载原图…</div>':"")+
      (multiple?'<details><summary>本方可一起确认的共享剂量</summary><ul>'+
        groups.map(g=>'<li>'+esc(sharedValue(g)+"　"+groupLabel(g))+'</li>').join("")+'</ul></details>':"")+
      '</div>';
  }
  function scopeEditor(f){
    if(f.kind!=="shared"||!f.trace)return "";
    const {eligible,boundary,inferred,fixed,declared_count}=f.trace;
    const span=f.trace.merged_windows?"相邻片段重复引用同一处剂量，按完整名单合并为 "+eligible.length+" 味。":
      f.trace.source_declaration?"抽取结果未列出共同剂量，已按原文定位。":
      declared_count?"模型列出末尾 "+declared_count+" 味，原文连续范围共 "+eligible.length+" 味。":"";
    const summary='<p class="sem-trace">'+(f.semantic_verified?"":'<b>'+esc(traceLabel(f))+'</b><br>')+
      (f.manual?"原始追溯依据":inferred?"按原文向前追溯":"原文范围核对")+"　"+esc(span+boundary)+'</p>';
    if(fixed||f.blocked||eligible.length<=2)return summary;
    const options=eligible.slice(0,-1).map((id,i)=>'<option value="'+i+'" '+
      (f.members[0]===id?"selected":"")+'>'+(i+1)+' · '+esc(val(facts()[id+"/owner"]))+'</option>').join("");
    return summary+'<details id="semScopeEdit"><summary>调整成员</summary>'+
      '<div class="sem-toolbar"><label for="semScopeStart">起始药味</label>'+
      '<select id="semScopeStart">'+options+'</select><span>连续至末味，至少保留 2 味</span></div>'+
      '<div id="semScopePreview" aria-live="polite"></div>'+
      '<p class="local-note">保存后本组已有核实和发布将撤回，需重新核对。</p>'+
      '<div class="sem-toolbar"><input id="semScopeNote" class="sem-input" maxlength="500" required '+
      'aria-label="调整理由" placeholder="填写调整理由">'+
      '<button type="button" class="btn xs qing" id="semScopeSave" data-command="scope" disabled>保存调整</button></div></details>';
  }
  function previewScope(){
    const f=facts()[ui.key], ids=f.trace.eligible;
    const first=Number($("semScopeStart").value);
    const members=ids.slice(first), excluded=ids.slice(0,first);
    const note=$("semScopeNote").value.trim();
    $("semScopePreview").textContent="组内 "+members.length+" 味　"+memberNames(members)+
      "\n组外 "+excluded.length+" 味　"+(excluded.length?memberNames(excluded):"无");
    $("semScopeSave").disabled=sending||!note||members.length<2||members[0]===f.members[0];
    return {members,note};
  }
  function locations(f){
    if(f.evidence.length)return [...f.evidence,...(f.scope||[])];
    const related=[...(f.context||[]),...(f.scope||[])];
    return related.length||!f.occurrence_id?related:facts()[f.occurrence_id+"/owner"]?.evidence||[];
  }
  async function showImage(f){
    const proof=locations(f), available=pages(proof);
    if(!available.length){evidence.clear();return;}
    const pid=available.includes(ui.pid)?ui.pid:available[0];
    ui.pid=pid;
    const box=$("semExcerpt"), target=$("semEvidence");
    try {
      const result=await evidence.show(proof,pid,S.bookId);
      if(!result||!target?.isConnected)return;
      const label=f.confirm_mode==="image"?"药名所在原图 · 请核实共同剂量":
        f.evidence.length?"原文证据":"关联片段 · 字段尚未定位，不能凭此批准";
      box.innerHTML='<div class="sem-heading"><b>'+label+'</b><span>'+esc(result.label)+'</span></div>'+
        result.html+(result.ready?"":'<p class="sem-alert">当前无法核对原图，仅显示文字。</p>');
      const loading=target.querySelector(".sem-batch-loading");
      if(loading)loading.textContent=result.ready?"":"原图未加载，请点击“定位原图”重试。";
      if(result.ready)ui.seen.add(pid);
      if(result.ready&&f.can_confirm_group&&!sending)
        target.querySelectorAll(".sem-batch [data-command]").forEach(b=>b.disabled=false);
      if(available.every(id=>ui.seen.has(id))&&result.ready&&!f.blocked&&!sending)
        target.querySelectorAll('[data-command="text"],[data-command="confirm_field"]').forEach(b=>b.disabled=false);
      if($("semEditSource")){
        const b=result.page.blocks.find(b=>b.block_ref===proof.find(e=>e.page_id===pid).block_ref);
        $("semEditSource").value=b?.text||"";
        $("semEditSource").dataset.ref=b?.block_ref||"";
        $("semEditSource").dataset.pid=pid;
      }
    }catch(e){
      if(box.isConnected)box.textContent=e.message;
      const loading=target.querySelector(".sem-batch-loading");
      if(loading)loading.textContent="原图加载失败，请点击“定位原图”重试。";
    }
  }
  function detail(f){
    const related=current().tickets.filter(t=>t.keys.includes(f.id));
    const ticket=related.find(t=>t.id===ui.ticket)||
      related.find(t=>!t.resolved)||related.find(t=>t.confirmed_review);
    const h=facts()[f.formula_id+"/title"], proof=locations(f);
    const ps=pages(proof);
    const reasons=[...new Set([...f.risks,...(ticket?.reasons||[]),f.blocked]
      .filter(r=>r&&r!==f.trace?.boundary&&!(f.unscored_ocr&&r==="OCR 字形需核图")))];
    const deps=f.dependencies.map(k=>facts()[k]);
    const requires=deps.filter(d=>!d.publish_approved);
    const waiting=deps.filter(d=>!d.semantic_verified&&(f.kind!=="shared"||d.kind==="title"));
    let next="";
    if(f.ocr_marker&&f.decision==="reject")next="恢复改正后，本组将重新列入高风险待核。";
    else if(f.image_review)next="本组已按原图确认。需要正式发布时再补充文字引文。";
    else if(f.confirm_mode==="image"&&f.can_confirm_group)next="请在上方确认本组，也可以从下方逐味核对药名。";
    else if(f.blocked)next=f.kind==="shared"?"":"复核可直接确认。缺少证据的内容不会自动写入已审核图谱。";
    else if(!f.text_verified)next=f.can_confirm_group?"也可用下方按钮逐项确认。":
      "可对照原图核实文字和归属，确认正确后无需校勘。";
    else if(!f.semantic_verified)next=waiting.length?"先核实前置字段的语义。":
      f.kind==="shared"?"请核对范围词、共同剂量和下列全部成员。":"请确认原文边界及其所属关系。";
    else if(!f.publish_approved)next=requires.length?"发布前请先批准下列依赖。":"仅发布当前已核实的字段。";
    const available=!sending;
    const owner=f.occurrence_id&&facts()[f.occurrence_id+"/owner"];
    return '<section id="semEvidence"><div class="sem-toolbar"><button class="btn xs" data-back="1">← 返回'+
      tabNames[ui.tab]+'</button>'+
      (ui.origin?'<button class="btn xs qing" data-return="1">返回'+esc(ui.origin)+'</button>':"")+
      '<span>'+esc([h&&val(h),owner&&owner!==f&&val(owner),f.label].filter(Boolean).join(" / "))+'</span></div>'+
      (ticket&&ui.ticket===ticket.id?'<div class="sem-toolbar"><b>'+esc(ticket.label)+' · 影响 '+ticket.count+' 项</b> '+
        ticket.keys.map(k=>field(k,facts()[k].label+" "+val(facts()[k]))).join(" ")+'</div>':"")+
      '<div class="sem-heading"><strong>'+esc(f.label+"　"+(f.ocr_marker?sharedValue(f):val(f)))+'</strong>'+badge(f)+'</div>'+
      (f.added?'<p class="local-note">人工补录 · 由原文定位</p>':f.manual&&f.kind!=="shared"?
        '<p class="local-note">人工修订 · 原候选「'+esc(f.original||"未定位")+'」</p>':"")+
      (f.canonical?'<p class="local-note">规范药名　'+esc(f.canonical)+'</p>':"")+
      (ticket?.level?'<div class="sem-review-choice" data-priority="'+esc(ticket.level)+'"><div><b>'+
        esc({high:"高风险 · 优先核对",medium:"建议复核",optional:"可选核图"}[ticket.level])+'</b>　'+
        esc(ticket.confirmed_review?"已确认复核，未因此发布。":ticket.resolved?"已处理。":
          "可直接确认。只有原文字形需要修改时才需校勘。")+'</div>'+
        (f.kind!=="shared"||f.decision!=="pending"?reviewButton(ticket,f,true):"")+'</div>':"")+
      markerReview(f)+sharedReview(f,ticket)+(f.decision==="pending"?scopeEditor(f):"")+
      '<div class="sem-toolbar">'+ps.map(id=>'<button class="btn xs '+(id===ui.pid?"qing":"")+'" data-scan="'+
        esc(id)+'">第 '+proof.find(e=>e.page_id===id).page_no+' 页</button>').join("")+
      (ps.length?'<button class="btn xs qing" data-locate="1">定位原图</button>':'')+
      '<button class="btn xs" data-collate="1">原文校勘（可选）</button></div>'+
      '<div id="semExcerpt">'+(ps.length?"正在核对引文…":"暂无可定位的原文或图框，仍可确认本条复核。")+'</div>'+
      (f.kind==="shared"&&(f.semantic_verified||f.blocked||f.ocr_marker)||f.ocr_marker&&f.decision==="reject"?"":'<div class="'+(f.semantic_verified?"local-note":"sem-alert")+'">'+
      (f.semantic_verified?"已核实 · 原始风险　":"")+esc(reasons.join(" / ")||
        (f.unscored_ocr?"本项未提供逐字置信度，可按需核图。":"机器候选，可对照原图核实。"))+'</div>')+
      (f.confirm_mode==="image"?"":'<div class="sem-steps">'+["文字","归属","发布"].map((s,i)=>'<span class="'+
        ([f.text_verified,f.semantic_verified,f.publish_approved][i]?"ok":"")+'">'+(i+1)+" "+s+'</span>').join("")+'</div>')+
      '<div>'+esc(next)+'</div>'+
      (deps.length?'<div class="sem-toolbar">关联字段 '+deps.map(d=>field(d.id,val(d)+" · "+status(d))).join(" ")+'</div>':"")+
      '<div class="sem-toolbar">'+
        (f.decision!=="pending"?action("restore",!available,true,f.ocr_marker&&f.decision==="reject"?"恢复改正为「各」":"恢复"):owner&&owner!==f&&owner.decision==="reject"?
          field(owner.id,"先恢复药味 "+val(owner)):
          (f.kind!=="shared"&&!f.blocked&&!f.publish_approved?action("confirm_field",sending,true,"确认正确"):"")+
          (f.image_review?action("reset_image",!available):f.confirm_mode==="image"||f.kind==="shared"&&f.blocked?"":
            !f.text_verified?action("text",true):!f.semantic_verified?action("semantic",!available||!!f.blocked||!!waiting.length):
            !f.publish_approved?action("publish",!available||!!requires.length):action("revoke",!available))+
          action("defer",!available)+(f.ocr_marker?"":action(f.kind==="owner"?"delete_row":"reject",!available)))+'</div>'+
      (f.decision==="pending"&&owner?.decision!=="reject"?editPanel(f):
        '<p class="local-note">恢复后重新核实，原发布权限不会自动恢复。</p>')+
      '<div id="semActionError" class="sem-alert" role="alert"></div></section>';
  }
  function editPanel(f){
    if(f.kind==="issue"||f.kind==="shared"||f.scope_id||f.ocr_marker)return "";
    const form=current().formulas?.find(t=>t.id===f.formula_id);
    const row=form?.rows.find(r=>r.id===f.occurrence_id);
    const title=f.kind==="title", owner=f.kind==="owner";
    const attrs=["主治","功效","别名","制法","服法","禁忌","方歌","评注","引用","其他"];
    return '<details id="semEdit" class="sem-editor"><summary>'+
      (title?"补录药味、属性或修订方题":owner?"修订药名或补录炮制":"修订字段引文")+'</summary>'+
      '<p class="local-note">从本书正文选中连续文字。修订将撤回相关核实和发布。如需更正原文字形，可打开原文校勘。</p>'+
      '<div class="sem-toolbar"><select id="semEditAction" aria-label="编辑操作">'+
        '<option value="correct">修订'+esc(f.label)+'</option>'+
        (title?'<option value="add_row">增补药味</option><option value="add_attribute">增补方剂属性</option>':"")+
        (owner&&row&&!row.fields.processing?'<option value="add_processing">增补炮制</option>':"")+
        '</select><select id="semAttrLabel" aria-label="属性类别" hidden>'+
        attrs.map(k=>'<option>'+k+'</option>').join("")+'</select></div>'+
      '<div class="sem-toolbar"><select id="semEditPage" aria-label="选择原文页"></select>'+
      '<select id="semEditBlock" aria-label="选择本页正文块"></select>'+
      '<button type="button" class="btn xs" data-edit-scan="1">查看此页原图</button></div>'+
      '<textarea id="semEditSource" readonly rows="5" aria-label="选中原文"></textarea>'+
      '<div class="sem-toolbar"><input class="sem-input" id="semEditNote" maxlength="500" placeholder="填写修改理由" aria-label="修改理由">'+
      '<button class="btn xs qing" type="button" data-save-edit="1">保存选中文本</button></div></details>'+
      (owner?'<details class="sem-editor"><summary>规范药名</summary>'+
        '<p class="local-note">规范名只用于同名聚合和搜索。引文及正式发布保留原字。清空可恢复原名。</p>'+
        '<div class="sem-toolbar"><input class="sem-input" id="semCanonical" maxlength="48" aria-label="规范药名" value="'+
        esc(f.canonical||"")+'" placeholder="'+esc(f.value)+'">'+action("canonical",sending,false,"保存规范名")+'</div></details>':"");
  }
  async function setEditBlock(){
    const input=$("semEditSource"),menu=$("semEditPage");
    if(!input||!menu)return;
    const pid=menu.value||input.dataset.pid||ui.pid||S.pageId;
    if(!menu.options.length){
      for(const page of S.pages)if(!page.book_id||page.book_id===S.bookId)
        menu.add(new Option("第 "+page.page_no+" 页",page.page_id));
      if([...menu.options].some(o=>o.value===pid))menu.value=pid;
    }
    const id=menu.value;
    ui.editPage=null;
    input.value="";
    $("semEditBlock").replaceChildren();
    if(!id)return;
    try{
      const page=curPage().id===id?curPage():await readPage(id);
      if(!input.isConnected||menu.value!==id||page.book_id!==S.bookId)return;
      ui.editPage=page;
      const list=page.blocks.filter(b=>b.kind!=="small_column_evidence");
      list.forEach((b,i)=>$("semEditBlock").add(new Option("正文 "+(i+1)+" · "+b.text.slice(0,9),b.block_ref)));
      const selected=list.find(b=>b.block_ref===input.dataset.ref)||list[0];
      if(selected){$("semEditBlock").value=selected.block_ref;editSource();}
    }catch(e){if(input.isConnected)$("semActionError").textContent=e.message;}
  }
  function editSource(){
    const b=ui.editPage?.blocks.find(b=>b.block_ref===$("semEditBlock").value);
    if(!b)return;
    $("semEditSource").value=b.text;
    $("semEditSource").dataset.ref=b.block_ref;
    $("semEditSource").dataset.pid=ui.editPage.id;
  }
  // Image links only move the scan. Keep the existing table DOM (including
  // its scroll containers, filters and folded cards) and review state intact.
  async function previewImage(key){
    if(!active()||!current()||data.book_id!==S.bookId||!Object.hasOwn(facts(),key))return;
    const proof=facts()[key].evidence;
    const pid=proof[0]?.page_id;
    if(!pid){evidence.clear();toast("未找到该条目的原图位置。");return;}
    window.recognitionLayout?.reveal("scan");
    try{
      const result=await evidence.show(proof,pid,S.bookId,{preview:true});
      if(!result)return;
      if(!result.ready)toast("原图加载失败，请重试。");
      else if(!result.marked)toast("已打开原图，暂无可靠的栏位坐标。");
    }catch(e){toast(e.message);}
  }
  function openField(key,ticket=""){
    if(!current()||!Object.hasOwn(facts(),key))return;
    if(!ui.key)ui.scroll=$("bookKnowledge").scrollTop;
    ui.key=key;ui.ticket=ticket;ui.seen.clear();ui.pid=locations(facts()[key])[0]?.page_id||"";
    render(0);
  }
  function confirmShortcut(f,actionName){
    const dialog=$("semShortcut"),model=current();
    const keys=[];
    function visit(key){
      if(keys.includes(key))return;
      facts()[key].dependencies.forEach(visit);
      keys.push(key);
    }
    if(actionName==="confirm_formula"){
      const form=model.tables.formulas.find(x=>x.title===f.id);
      (form?.confirmable||[]).forEach(visit);
    }else visit(f.id);
    if(!keys.length){toast("没有可一并核实的字段，请先处理具体疑点。");return Promise.resolve(null);}
    const todo=keys.filter(k=>!facts()[k].semantic_verified);
    const unpublished=keys.filter(k=>!facts()[k].publish_approved);
    $("semShortcutTitle").textContent=actionName==="confirm_formula"?"核实本方可确认字段":"确认文字与归属";
    $("semShortcutScope").textContent=(actionName==="confirm_formula"?
      "只处理下列已定位字段。冲突、暂缓、证据不足和待核内容保留原状。":"同时核实所需的方题及药味归属。")+
      " 请对照原图核对，确认后记录 "+todo.length+" 项核实。";
    $("semShortcutItems").replaceChildren(...keys.map(k=>{
      const item=document.createElement("li"),x=facts()[k],owner=x.occurrence_id&&facts()[x.occurrence_id+"/owner"];
      item.textContent=[x.label,owner&&x!==owner?val(owner):"",x.kind==="shared"?
        groupLabel(x)+" "+sharedValue(x):val(x),evidence.describe(x.evidence),status(x)].filter(Boolean).join(" · ");
      return item;
    }));
    const publish=$("semPublishTogether"),ok=$("semShortcutConfirm");
    publish.checked=false;publish.disabled=!unpublished.length;
    const update=()=>{
      ok.disabled=!todo.length&&!publish.checked;
      ok.textContent=publish.checked?"确认并发布 "+unpublished.length+" 项":"确认核实";
    };
    publish.onchange=update;update();
    $("semShortcutCancel").onclick=()=>dialog.close("cancel");
    return new Promise(resolve=>{
      dialog.returnValue="cancel";
      dialog.onclose=()=>resolve(dialog.returnValue==="confirm"?
        {also_publish:publish.checked}:null);
      dialog.showModal();
    });
  }
  async function decide(action,key=ui.key,ticketId=""){
    if(sending||data?.book_id!==S.bookId)return;
    const model=current(),f=facts()[key],id=data.book_id;
    if(!f)return;
    const request={job_id:model.job.job_id,source_version:model.source_version,revision:model.job.revision,
      dependency_version:f.dependency_version,request_id:crypto.randomUUID(),action,subject:f.id,members:f.members};
    if(action==="confirm_review"||action==="reopen_review")request.ticket_id=ticketId;
    if(action==="confirm_formula"||action==="confirm_field"){
      const choice=await confirmShortcut(f,action);
      if(!choice)return;
      if(model!==current()||S.bookId!==id||!active()){toast("内容已变化，请刷新后再核实。");return;}
      Object.assign(request,choice);
    }
    if(action==="scope"){
      if(!$("semScopeStart"))return;
      Object.assign(request,previewScope());
      if($("semScopeSave").disabled||!confirm("确定将"+sharedValue(f)+"的共享范围调整为"+
        memberNames(request.members)+"？本组已有核实和发布将撤回。"))return;
    }
    if(action==="canonical"){
      request.canonical=$("semCanonical").value.trim();
      request.note=request.canonical?"增改规范药名":"恢复原名聚合";
    }
    try{
      fault("");
      if(["correct","add_row","add_attribute","add_processing"].includes(action)){
        const el=$("semEditSource"), b=ui.editPage?.blocks.find(b=>b.block_ref===el.dataset.ref);
        if(!b||el.dataset.pid!==ui.editPage.id||ui.editPage.book_id!==id)throw Error("请重新选择正文块。");
        request.edit={page_id:el.dataset.pid,...evidence.selection(el,b)};
        request.note=$("semEditNote").value.trim();
        if(action==="add_attribute")request.label=$("semAttrLabel").value;
        if(!request.note)throw Error("请填写修改理由。");
      }
      if(action==="delete_row"&&!confirm("从本方移除「"+val(f)+"」及关联关系？历史记录保留，可在审核记录中恢复。"))return;
      if(f.ocr_marker&&action==="reject"){
        request.note="取消自动改正，保留原字「名」";
        if(!confirm(f.trace?"保留原字「名」并撤回本组 "+f.members.length+" 味的共享剂量及相关发布？其他组保持不变。":
          "取消此处自动改正并保留原字「名」？"))return;
      }else if(f.ocr_marker&&action==="restore"&&f.decision==="reject"){
        request.note="恢复自动改正「名 → 各」，重新待核";
      }else if(["revoke","reject","defer","correct"].includes(action)&&
        !confirm("确定"+actions[action]+"「"+val(f)+"」？本项及依赖它的发布将撤回。"))return;
      if(action==="publish"&&!confirm((data.test_only?"隔离库测试审批。":"")+
        "批准发布"+f.label+"「"+val(f)+"」"+(f.members.length?"，对应 "+groupLabel(f):"")+"？"))return;
      sending=true;
      document.querySelectorAll("[data-command],[data-review-action]").forEach(b=>b.disabled=true);
      const result=await command(url("/semantic/review",id),request);
      if(S.bookId!==id)return;
      const saved=f.ocr_marker&&request.note&&["reject","restore"].includes(action)?request.note:
        action==="confirm_group"&&f.confirm_mode==="image"?"已按原图确认本组，未发布":
        action==="confirm_review"?"已记录复核确认，未改动原文或自动发布":
        action==="confirm_group"?"已确认本组 "+f.members.length+" 味药材的共享剂量":
        action==="confirm_formula_groups"?"已确认本方全部可核的共享剂量":actions[action]+"已保存";
      toast(saved+(result.invalidated?.length?"，已撤回 "+result.invalidated.length+" 项依赖":""));
      window.dispatchEvent(new CustomEvent("semantic:changed",{detail:{bookId:id}}));
      if(result.added){ui.key=result.added;ui.ticket="";ui.pid=request.edit.page_id;}
      ui.seen.clear();
    }catch(e){
      if(S.bookId===id){
        toast(e.message);fault(e);
        if($("semActionError"))$("semActionError").textContent=e.message;
      }
    }finally{
      const submitted=sending;
      sending=false;
      if(S.bookId===id&&submitted)await load();else showState();
    }
  }

  function history(){
    return current().audit.slice().reverse().map(e=>{
      const f=facts()[e.subject];
      return '<div class="sem-record">'+field(e.subject,f.label+" · "+val(f))+"　"+esc(actions[e.action])+
        (e.ticket?"　"+esc(e.ticket.label)+" · "+e.ticket.keys.length+" 个关联字段":"")+
        (e.addition?"　"+field(e.addition.id,e.addition.label+" "+e.addition.value):"")+
        (e.action==="canonical"?"　"+esc(e.before.canonical||e.before.value)+" → "+esc(e.after.canonical||e.after.value):"")+
        (e.action==="correct"?"　"+esc(e.before.value)+" → "+esc(e.after.value):"")+
        (e.action==="scope"?'<div>'+esc(memberNames(e.before.members))+" → "+esc(memberNames(e.after.members))+'</div>':"")+
        '<div class="local-note">'+esc(e.operator)+"　"+esc(new Date(e.time).toLocaleString())+
        (e.note?"　"+esc(e.note):"")+'</div></div>';
    }).join("")||'<p>本版本暂无审核记录。</p>';
  }
  function entities(){
    const list=new Map(), labels=new Set();
    function index(key,label){
      const f=facts()[key];
      if(!f?.value||!f.evidence.length||f.decision!=="pending")return;
      const merged=ui.canonical&&f.kind==="owner";
      const name=f.ocr_marker?sharedValue(f):merged&&f.canonical||f.value,slug=merged?"herb:"+name:key;
      if(merged)label="药材";
      if(!list.has(slug))list.set(slug,{name,label,keys:[]});
      labels.add(label);
      if(!list.get(slug).keys.includes(key))list.get(slug).keys.push(key);
    }
    for(const form of current().tables.formulas){
      index(form.title,"方剂");
      for(const r of form.rows){
        index(r.fields.owner,r.variant?"加减药味":"药味");
        for(const [name,k] of Object.entries(r.fields)){
          if(name!=="owner"&&["located","verified","published","scope"].includes(r.states[name])&&!facts()[k].graph_hold)
            index(k,facts()[k].label);
        }
      }
      for(const mention of form.mentions||[])index(mention.owner,mention.zone+"提及 · 归属待核");
      form.attributes.forEach(k=>index(k,facts()[k].label));
    }
    return '<div class="sem-toolbar"><button type="button" class="btn xs qing" data-open-graph="1">当前抽取图谱</button>'+
      '<span id="semEntityCount" role="status">'+list.size+' 个实体</span>'+
      '<label><input type="checkbox" id="semCanonicalMode" '+(ui.canonical?"checked":"")+'> 按规范名汇总药味</label></div>'+
      '<p class="local-note">每个出处保留独立字段。制法、服法提及只关联原文段落，不计入基本组成。</p>'+
      '<div class="sem-toolbar"><input id="semEntitySearch" class="sem-input" type="search" placeholder="查找实体或规范名" aria-label="查找实体">'+
      '<select id="semEntityType" aria-label="实体类型"><option value="">全部类型</option>'+
      [...labels].map(label=>'<option>'+esc(label)+'</option>').join("")+'</select></div>'+
      [...list.values()].map(({name,label,keys})=>
        '<details class="sem-record" data-entity-id="'+esc(keys[0])+'" data-label="'+esc(label)+'" data-entity="'+
        esc([name,...keys.flatMap(k=>[facts()[k].value,facts()[k].canonical])].join(" "))+'"><summary>'+esc(name)+
        '　'+esc(label)+' · '+keys.length+' 处</summary>'+
        keys.map(k=>{
          const f=facts()[k], title=facts()[f.formula_id+"/title"];
          const context=f.kind==="owner"&&label==="药材"?
            current().tables.formulas.find(form=>form.id===f.formula_id)?.mentions?.find(x=>x.owner===k):null;
          return '<div>'+field(k,[title&&title!==f&&val(title),name!==val(f)&&val(f),
            context?context.zone+"提及 · 归属待核":f.variant&&f.kind==="owner"?"加减药味":"",
            f.canonical&&f.canonical!==name&&"规范名 "+f.canonical,
            f.kind==="shared"&&groupLabel(f),evidence.describe(f.evidence),status(f)].filter(Boolean).join(" · "))+'</div>';
        }).join("")+'</details>').join("");
  }
  function filterEntities(){
    const term=$("semEntitySearch").value.trim().toLocaleLowerCase(),label=$("semEntityType").value;
    let visible=0;
    $("semBody").querySelectorAll("[data-entity]").forEach(row=>{
      row.hidden=(!!label&&row.dataset.label!==label)||!row.dataset.entity.toLocaleLowerCase().includes(term);
      if(!row.hidden)visible++;
    });
    $("semEntityCount").textContent=visible+" 个实体";
  }

  const tabNames={formula:"方剂总表",tickets:"待复核",entities:"实体总表",approved:"已发布",audit:"审核记录"};
  // A history entry carries only display state. Always read facts and review decisions anew.
  function capture(){
    if(!active()||!ui.job||!current()||ui.book!==S.bookId||ui.job!==current().job.job_id)return null;
    const {book,job,tab,bucket,filter,fid,key,pid,ticket,scroll,origin,canonical}=ui;
    const saved={book,job,tab,bucket,filter,fid,key,pid,ticket,scroll,origin,canonical,position:$("bookKnowledge").scrollTop};
    if($("semTableSearch"))Object.assign(saved,{search:$("semTableSearch").value,mode:$("semTableFilter").value});
    if($("semEntitySearch"))Object.assign(saved,{term:$("semEntitySearch").value,type:$("semEntityType").value,
      expanded:Array.from($("semBody").querySelectorAll("details[data-entity][open]"),d=>d.dataset.entityId)});
    return saved;
  }
  function remember(){
    const saved=capture();
    if(!saved)return;
    try {
      sessionStorage.setItem("semanticView/"+ui.job,JSON.stringify(saved));
    }catch{}
  }
  function restore(job,saved){
    if(!saved)try{saved=JSON.parse(sessionStorage.getItem("semanticView/"+job));}catch{}
    const tab=Object.hasOwn(tabNames,saved?.tab)?saved.tab:"formula";
    const key=Object.hasOwn(facts(),saved?.key)?saved.key:"";
    Object.assign(ui,{book:S.bookId,job,key,tab,origin:key?saved.origin||"":"",canonical:!!saved?.canonical,
      filter:saved?.filter||"all",fid:saved?.fid||"",
      bucket:["pending","high","medium","optional","resolved","deferred"].includes(saved?.bucket)?saved.bucket:"pending",
      ticket:key?saved.ticket:"",pid:key?saved.pid:"",scroll:Number(saved?.scroll)||0});
    ui.seen.clear();
    return Number(saved?.position)||0;
  }
  function restoreView(saved){
    if(!saved||!active()||saved.book!==S.bookId||saved.job!==current()?.job.job_id)return;
    const position=restore(saved.job,saved);
    render(position);
    if($("semTableSearch")&&saved.search!=null){
      $("semTableFilter").value=saved.mode||"all";
      $("semTableFilter").dispatchEvent(new Event("change"));
      $("semTableSearch").value=saved.search;
      $("semTableSearch").dispatchEvent(new Event("input"));
    }
    if($("semEntitySearch")){
      $("semEntitySearch").value=saved.term||"";
      $("semEntityType").value=saved.type||"";
      filterEntities();
      const expanded=new Set(saved.expanded);
      $("semBody").querySelectorAll("details[data-entity]").forEach(d=>d.open=expanded.has(d.dataset.entityId));
    }
    $("bookKnowledge").scrollTop=position;
    remember();
  }
  Object.assign(window.SemanticWorkbench,{capture,restoreView});
  function render(position){
    const host=$("semContent"),model=current();
    evidence.clear();
    if(!model){
      host.replaceChildren();
      $("semControls").hidden=false;
      $("knowledgeArchive").hidden=false;
      return;
    }
    if(ui.book!==S.bookId||ui.job!==model.job.job_id)position=restore(model.job.job_id);
    const f=facts()[ui.key];
    $("semControls").hidden=$("knowledgeArchive").hidden=!!f;
    showState();
    if(f){
      host.innerHTML=detail(f);
      if($("semScopeEdit"))previewScope();
      showImage(f).then(()=>{if($("semEdit")&&ui.key===f.id)setEditBlock();});
    }else{
      const count=Object.values(facts()).filter(f=>f.publish_approved).length;
      const summary=model.tables;
      host.innerHTML='<div class="sem-summary"><span>已识别 <b>'+summary.count+'</b> 首方剂</span>'+
        '<span>共 <b>'+summary.herbs+'</b> 条药味记录</span>'+
        (summary.mentions?'<span>另有 <b>'+summary.mentions+'</b> 处制法或服法提及</span>':"")+
        (model.graph_stats?'<button type="button" data-open-graph="1"><b>'+model.graph_stats.edge_count+'</b> 条图谱关系</button>':"")+
        '<button data-open-review type="button" aria-label="查看复核项">待复核 <b>'+pending(model)+'</b> 项 →</button>'+
        (model.review_counts?'<button data-optional type="button">可选核图 <b>'+model.review_counts.optional+'</b> 项</button>':"")+'</div>'+
        '<div class="sem-tabs">'+Object.entries(tabNames).map(([k,s])=>'<button data-sem-tab="'+k+
        '" aria-pressed="'+(k===ui.tab)+'">'+s+(k==="approved"?" "+count:"")+'</button>').join("")+'</div>'+
        '<div id="semBody">'+(ui.tab==="tickets"?ticketList():ui.tab==="entities"?entities():
          ui.tab==="audit"?history():"")+'</div>';
      const body=$("semBody");
      if(ui.tab==="formula")window.SemanticTables.render(body,data,{openField,previewImage,openGraph,openTickets,
        confirmFormula:key=>decide("confirm_formula",key), addRow:key=>{
          openField(key);
          if($("semEdit")){
            $("semEdit").open=true;$("semEditAction").value="add_row";
            $("semEdit").scrollIntoView({block:"nearest"});
          }
        }});
      if(ui.tab==="approved")window.ApprovedKnowledge.show(data,body).then(()=>{
        if(body.isConnected&&position!=null)$("bookKnowledge").scrollTop=position;
      });
    }
    if(position!=null)$("bookKnowledge").scrollTop=position;
    remember();
    window.WorkbenchHistory?.changed();
  }
  function switchTab(tab){
    ui.tab=tab;ui.key=ui.ticket=ui.origin="";
    render(0);
  }
  function openTickets(fid="",bucket="pending",filter="all"){
    ui.fid=fid;ui.bucket=bucket;ui.filter=filter;switchTab("tickets");
  }
  function openGraph(fid=""){
    remember();
    window.SemanticGraph.open(data.book_id,fid);
  }
  $("semGraph").onclick=()=>openGraph();
  $("semQA").onclick=()=>{remember();window.ApprovedKnowledge.openQA(data.book_id);};
  window.addEventListener("pagehide",remember);
  $("semContent").oninput=e=>{
    if(e.target.id==="semScopeNote")return previewScope();
    if(e.target.id==="semEntitySearch")filterEntities();
  };
  $("semContent").onchange=e=>{
    if(e.target.id==="semRiskFormula"){ui.fid=e.target.value;render();}
    if(e.target.id==="semRisk"){ui.filter=e.target.value;render();}
    if(e.target.id==="semEditPage")setEditBlock();
    if(e.target.id==="semEditBlock")editSource();
    if(e.target.id==="semEditAction")$("semAttrLabel").hidden=e.target.value!=="add_attribute";
    if(e.target.id==="semEntityType")filterEntities();
    if(e.target.id==="semCanonicalMode"){
      const term=$("semEntitySearch").value, type=$("semEntityType").value;
      ui.canonical=e.target.checked;render();
      $("semEntitySearch").value=term;
      if([...$("semEntityType").options].some(o=>o.value===type))$("semEntityType").value=type;
      filterEntities();
    }
    if(e.target.id==="semScopeStart")previewScope();
  };
  $("semContent").onclick=async e=>{
    const btn=e.target.closest("button");
    if(!btn||sending||!current())return;
    const d=btn.dataset;
    if(d.semTab) d.semTab==="tickets"?openTickets():switchTab(d.semTab);
    if(d.openReview!==undefined)openTickets();
    if(d.optional!==undefined)openTickets("","optional");
    if(d.openGraph)openGraph();
    if(d.riskBucket){ui.bucket=d.riskBucket;ui.filter="all";render();}
    if(d.fact)openField(d.fact,ui.ticket);
    if(d.ticket){
      const t=current().tickets.find(t=>t.id===d.ticket);
      const first=t.keys.find(k=>facts()[k]?.kind===ui.filter)||
        t.keys.find(k=>!facts()[k].semantic_verified&&facts()[k].decision==="pending")||t.keys[0];
      openField(first,t.id);
    }
    if(d.reviewAction&&!btn.disabled)await decide(d.reviewAction,d.subject,d.checkId);
    if(d.back){ui.key=ui.origin=ui.ticket="";render(ui.scroll);}
    if(d.scan||d.locate){ui.pid=d.scan||ui.pid;render();window.recognitionLayout?.reveal("scan");}
    if(d.command&&!btn.disabled)await decide(d.command);
    if(d.saveEdit&&!btn.disabled)await decide($("semEditAction").value);
    if(d.editScan&&ui.editPage){
      ui.pid=ui.editPage.id;evidence.clear();window.recognitionLayout?.reveal("scan");
      await selectPage(ui.pid);
    }
    if(d.collate){
      if(ui.pid&&ui.pid!==S.pageId){toast("请先定位目标页。");return;}
      $("btnCollatePage").click();
    }
    if(d.return){
      if(ui.origin==="抽取图谱")showGraphScope("semantic",S.bookId);
      else window.ApprovedKnowledge?.back(ui.origin);
    }
  };
  async function trace(id,key,origin,approvalId){
    if(S.bookId!==id&&!await switchBook(id))return;
    switchView("recognize");
    await setKnowledgeMode(true);
    if(!current()||data.book_id!==id||!facts()[key]?.publish_approved||
       (approvalId&&facts()[key].approval!==approvalId)){
      toast("出处已失效，请重新查询。");return;
    }
    ui.origin=origin;
    ui.tab="approved";
    openField(key);
  }
  window.SemanticWorkbench.trace=trace;
  window.SemanticWorkbench.traceCurrent=async(id,key,version)=>{
    if(S.bookId!==id&&!await switchBook(id))return;
    switchView("recognize");
    await setKnowledgeMode(true);
    if(!current()||data.book_id!==id||data.version!==version||!facts()[key]){
      toast("抽取或审核记录已更新，请重新选择出处。");return;
    }
    ui.origin="抽取图谱";ui.tab="formula";openField(key);
  };
  window.SemanticWorkbench.openHeld=async id=>{
    if(S.bookId!==id&&!await switchBook(id))return;
    switchView("recognize");await setKnowledgeMode(true);
    if(current()&&data.book_id===id)openTickets("","pending","held");
  };
})();
