// Invoked only by check_semantic_graph.py on its ephemeral, isolated database.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
let chromium;
try { ({chromium} = require("playwright")); } catch { ({chromium} = require("playwright-core")); }
const [base, book, first, out] = process.argv.slice(2);
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
const api="/api/books/"+encodeURIComponent(book);
const entry=base+"/?page="+encodeURIComponent(first)+"&knowledge="+encodeURIComponent(book);
const report={};
(async()=>{
  const browser=await chromium.launch({headless:true, executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH||undefined});
  const context=await browser.newContext({viewport:{width:1520,height:930},acceptDownloads:true});
  const page=await context.newPage();
  const errors=[];
  const check=async(name, value=true)=>{report[name]=value;console.log(name,JSON.stringify(value));};
  page.on("pageerror",e=>{errors.push(e.stack);console.error("JS",e.stack);});
  page.on("dialog",d=>d.accept());
  page.on("response",r=>{
    if(r.status()>=400 && r.url().includes("/api/"))console.error(r.status(),r.url());
  });
  await page.context().route("**/*",route=>{
    const u=new URL(route.request().url());
    return u.origin===base?route.continue():route.abort();
  });
  page.setDefaultTimeout(13000);
  const find=s=>page.locator(s).first();
  const click=s=>find(s).click();
  const visible=s=>find(s).waitFor({state:"visible"});
  const snap=async name=>{
    await page.evaluate(()=>document.fonts.ready);
    await page.screenshot({path:path.join(out,name+".png"),animations:"disabled"});
  };
  const data=async suffix=>{
    const r=await page.request.get(base+api+suffix);
    if(!r.ok())throw Error(suffix+" "+r.status()+" "+await r.text());
    assert.equal(r.headers()["cache-control"],"no-store");
    return r.json();
  };
  async function readGraph(action,scope="semantic"){
    const end=api+(scope==="semantic"?"/semantic/graph":"/approved");
    const [r]=await Promise.all([page.waitForResponse(r=>new URL(r.url()).pathname===end),action()]);
    assert.equal(r.status(),200);
    assert.equal(r.headers()["cache-control"],"no-store");
    const result=await r.json();
    await visible("#graphExplorer[aria-busy=false]");
    assert.equal(result.graph.source,scope);
    assert.doesNotMatch(await find("#graphExplorer").innerText(),/图谱读取失败/);
    return result.graph;
  }
  async function review(act){
    const [resp,state]=await Promise.all([
      page.waitForResponse(r=>r.url().endsWith(api+"/semantic/review")),
      page.waitForResponse(r=>r.url().endsWith(api+"/semantic")),act()]);
    if(!resp.ok())throw Error("Failed to save: "+await resp.text());
    const m=(await state.json()).current;
    await page.waitForFunction(()=>!document.getElementById("semError").textContent);
    return m;
  }
  try{
    const state=await data("/semantic");
    assert.ok(state.test_only&&!state.live_enabled && state.current,"isolated, offline book required");
    const m=state.current,t=m.tables,counts=m.review_counts;
    await check("initial",{herbs:t.herbs,formulas:t.count,mentions:t.mentions,counts});
    await page.goto(entry);
    await visible("#semTableSearch");
    assert.equal(await page.locator(".sem-formula").count(),t.count);
    await snap("01-formulas");
    await click("[data-open-review]");
    assert.equal(await page.locator(".sem-ticket").count(), counts.pending);
    for(const bucket of ["optional","high","medium","pending"]){
      await click("[data-risk-bucket="+bucket+"]");
      assert.equal(await page.locator(".sem-ticket").count(),counts[bucket]);
    }
    await page.selectOption("#semRisk","coverage");
    assert.equal(await page.locator(".sem-ticket").count(),m.tickets.filter(x=>x.kind==="coverage"&&["high","medium"].includes(x.bucket)).length);
    await snap("02-risks");
    await click("[data-sem-tab=entities]");
    await visible("#semEntitySearch");
    const entities=await page.locator(".sem-record").count();
    await page.check("#semCanonicalMode");
    const namedEntities=await page.locator(".sem-record").count();
    await check("entities",{original:entities,merged:namedEntities});
    const graph=await readGraph(()=>click("#semGraph"));
    assert.equal(graph.visibility,"all");
    assert.equal(graph.mode,"occurrence");
    assert.equal(graph.stats.edge_count,m.graph_stats.edge_count);
    assert.equal(graph.stats.node_count,graph.nodes.length);
    await check("graph",graph.stats);
    await snap("03-graph");
    const merged=await readGraph(()=>page.selectOption("#kgGrouping","canonical"));
    assert.equal(merged.mode,"canonical");
    assert.equal(entities,graph.nodes.length);
    assert.equal(namedEntities,merged.nodes.length);
    assert.equal(merged.links.length,graph.links.length);
    assert.ok(merged.nodes.length<=graph.nodes.length);
    const [download]=await Promise.all([page.waitForEvent("download"),click("#btnKgJson")]);
    const json=JSON.parse(fs.readFileSync(await download.path(),"utf8"));
    assert.equal(json.version,graph.version);
    assert.equal(json.mode,"canonical");
    assert.equal(json.links.length,merged.links.length);
    await check("export",{mode:json.mode,nodes:json.nodes.length,links:json.links.length});
    const filtered=await readGraph(()=>page.selectOption("#kgVisibility","clear"));
    assert.ok(filtered.links.every(e=>!["shared_candidate","review"].includes(e.state)));
    const verified=await readGraph(()=>page.selectOption("#kgVisibility","verified"));
    assert.equal(verified.nodes.length,0);
    const approved=await readGraph(()=>click("#btnKgApproved"),"approved");
    assert.equal(approved.nodes.length,0);
    await check("filters",{clear:filtered.links.length,verified:verified.links.length,approved:approved.links.length});
    const again=await readGraph(()=>click("#btnKgSemantic"));
    const rebuilt=await readGraph(()=>click("#kgRebuild"));
    assert.equal(rebuilt.version,again.version);
    assert.equal(rebuilt.links.length,graph.links.length);
    if(rebuilt.held.length){
      await click("#kgHeld");
      await visible("#semRisk");
      assert.equal(await page.inputValue("#semRisk"),"held");
      await check("held",{groups:rebuilt.held.length,items:await page.locator(".sem-ticket").count()});
    }else await click("#btnGraphReturnKnowledge");
    await click("[data-sem-tab=formula]");
    const firstForm=t.formulas[0], group=graph.links.find(e=>e.state==="shared_candidate");
    const formGraph=await readGraph(()=>click("[data-table-graph]"));
    assert.equal(formGraph.version,graph.version);
    await visible("#graphExplorer .kgx-link");
    const localEdges=graph.links.filter(e=>e.entry_id===firstForm.id);
    const focused=await page.evaluate(()=>graphExplorer.visibleEdges.map(e=>e.id));
    assert.deepEqual(focused.sort(),localEdges.map(e=>e.id).sort());
    await check("localFormula",localEdges.length);
    await readGraph(()=>page.selectOption("#kgGrouping","canonical"));
    assert.deepEqual((await page.evaluate(()=>graphExplorer.visibleEdges.map(e=>e.id))).sort(),focused);
    await readGraph(()=>page.selectOption("#kgGrouping","occurrence"));
    if(localEdges.some(e=>e.state==="shared_candidate"))
      await page.getByRole("button",{name:/共享范围候选.*核对共享范围/}).first().waitFor();
    await snap("04-focus");
    await page.getByRole("button",{name:"核对或编辑",exact:true}).first().click();
    await visible("#semEvidence");
    await visible("#semOverlay polygon, #semOverlay rect");
    assert.ok(await find("#semExcerpt").innerText());
    await snap("05-evidence");
    const traceBack=await readGraph(()=>click("[data-return]"));
    assert.equal(traceBack.version,graph.version);
    await click("#btnGraphReturnKnowledge");
    await visible("#semEvidence, [data-sem-tab=formula]");
    if(await find("#semEvidence").isVisible())await click("[data-back]");
    await click("[data-sem-tab=formula]");
    await check("trace",firstForm.rows.length);
    if(group){
      if(group.entry_id===firstForm.id){
        await readGraph(()=>click("[data-table-graph]"));
        await page.getByRole("button",{name:/共享范围候选.*核对共享范围/}).first().click();
      }else await click('[data-table-field="'+group.subject+'"]');
      await visible('[data-command="confirm_group"]:enabled');
      await snap("06-group");
      const next=await review(()=>click('[data-command="confirm_group"]'));
      assert.ok(next.facts[group.subject].semantic_verified);
      assert.ok(!next.facts[group.subject].publish_approved);
      const back=await find("[data-return]").isVisible();
      if(!back)await click("[data-back]");
      const after=await readGraph(()=>click(back?"[data-return]":"#semGraph"));
      assert.notEqual(after.version,graph.version);
      const members=after.links.filter(e=>e.subject===group.subject);
      assert.equal(members.length,group.shared_members.length);
      assert.ok(members.every(e=>e.state==="verified"));
      await snap("09-confirmed");
      assert.equal((await data("/approved")).graph.links.length,0);
      await check("confirmedGroup",{verified:members.length,pending:next.review_counts.pending});
      await click("#btnGraphReturnKnowledge");
      await visible("#semEvidence, [data-sem-tab=formula]");
      if(await find("#semEvidence").isVisible())await click("[data-back]");
      await click("[data-sem-tab=formula]");
    }
    await visible("[data-confirm-formula]");
    await click("[data-confirm-formula]");
    await visible("#semShortcut[open]");
    assert.equal(await page.isChecked("#semPublishTogether"),false);
    const total=await page.locator("#semShortcutItems li").count();
    assert.ok(total);
    await snap("07-batch");
    const afterBatch=await review(()=>click("#semShortcutConfirm"));
    assert.ok(Object.values(afterBatch.facts).every(f=>!f.publish_approved));
    await check("batch",{fields:total,revision:afterBatch.job.revision});
    const field=firstForm.rows[0].fields.owner, raw=m.facts[field].value;
    const canonical=raw+"测试";
    await click('[data-table-field="'+field+'"]');
    await click("details:has(#semCanonical)>summary");
    await page.fill("#semCanonical",canonical);
    const renamed=await review(()=>click('[data-command=canonical]'));
    assert.equal(renamed.facts[field].value,raw);
    assert.equal(renamed.facts[field].canonical,canonical);
    await click("[data-back]");
    const rawGraph=await readGraph(()=>click("#semGraph"));
    const named=await readGraph(()=>page.selectOption("#kgGrouping","canonical"));
    assert.ok(rawGraph.nodes.some(n=>n.subject===field&&n.label===raw));
    assert.ok(named.nodes.some(n=>n.label===canonical&&n.raw_ocr_values.includes(raw)));
    await check("canonical",true);
    const observer=await context.newPage();
    observer.on("pageerror",e=>errors.push(e.stack));
    const updates=[];
    observer.on("response",async r=>{
      const url=new URL(r.url());
      if(!url.pathname.startsWith(api+"/semantic/"))return;
      const result=await r.json().catch(()=>({}));
      updates.push([r.status(),url.pathname.split("/").pop(),result.version?.slice(0,8),
        result.graph?.revision,result.graph?.stats.edge_count,result.detail]);
    });
    await observer.goto(page.url());
    await observer.waitForFunction(()=>typeof graphData!=="undefined"&&graphData?.mode==="canonical");
    // Force one read/write race even when the machine is too fast to see it natively.
    await observer.route("**/semantic/graph?**",route=>route.fulfill({status:409,
      json:{code:"semantic_version_changed",detail:"并发修改"}}),{times:1});
    await page.bringToFront();
    await click("#btnGraphReturnKnowledge");
    await click("[data-sem-tab=formula]");
    const direct=firstForm.rows.find(r=>r.states.dose==="located"&&
      m.facts[r.fields.dose].kind==="dose" && m.facts[r.fields.owner].evidence.length===1&&
      m.facts[r.fields.dose].evidence.length===1);
    if(direct){
      const owner=direct.fields.owner;
      const ownerProof=m.facts[owner].evidence[0],doseProof=m.facts[direct.fields.dose].evidence[0];
      await click('[data-table-field="'+owner+'"]');
      await visible("[data-command=confirm_field]:enabled");
      await click("[data-command=confirm_field]");
      await visible("#semShortcut[open]");
      assert.ok(!await page.isChecked("#semPublishTogether"));
      await page.check("#semPublishTogether");
      const published=await review(()=>click("#semShortcutConfirm"));
      assert.ok(published.facts[owner].publish_approved);
      assert.ok((await data("/approved")).graph.links.length>0);
      await visible("[data-command=revoke]");
      const removed=await review(()=>click("[data-command=delete_row]"));
      assert.equal(removed.tables.herbs,t.herbs-1);
      assert.equal((await data("/approved")).graph.links.length,0);
      await observer.bringToFront();
      try{
        await observer.waitForFunction(id=>graphData?.links&&!graphData.links.some(e=>e.occurrence_id===id),direct.id,{timeout:18000});
      }catch(e){
        console.error("Observer",updates,errors,await observer.evaluate(()=>[document.hidden,S.view,S.kgScope,
          graphData?.revision,document.querySelector("#graphExplorer").innerText.slice(0,80)]));
        throw e;
      }
      assert.ok(updates.some(r=>r[0]===409));
      await check("secondTabUpdated",{recoveredFromConflict:true,revision:removed.job.revision});
      await page.bringToFront();
      await visible("[data-command=restore]");
      await click("[data-back]");
      await click('[data-add-row="'+firstForm.title+'"]');
      async function selectProof(proof){
        await visible("#semEditPage");
        await page.waitForFunction(id=>Array.from(document.querySelector("#semEditPage").options).some(o=>o.value===id),proof.page_id);
        await page.selectOption("#semEditPage",proof.page_id);
        await page.selectOption("#semEditBlock",proof.block_ref);
        await page.waitForFunction(e=>document.querySelector("#semEditSource").dataset.ref===e.block_ref&&
          document.querySelector("#semEditSource").dataset.pid===e.page_id,proof);
        await page.fill("#semEditNote","隔离测试，按同一原文重新定位");
        await page.locator("#semEditSource").evaluate((el,e)=>{
          const chars=Array.from(el.value);
          if(chars.slice(e.start,e.end).join("")!==e.quote)throw Error("Source mismatch");
          el.focus();
          el.setSelectionRange(chars.slice(0,e.start).join("").length,chars.slice(0,e.end).join("").length);
        },proof);
      }
      await selectProof(ownerProof);
      await snap("10-edit");
      const added=await review(()=>click("[data-save-edit]"));
      assert.equal(added.tables.herbs,t.herbs);
      const addedSubject=added.audit.at(-1).addition.id;
      assert.equal(added.facts[addedSubject].value,ownerProof.quote);
      const row=added.tables.formulas[0].rows.find(r=>r.fields.owner===addedSubject);
      assert.ok(row);
      await visible("details:has(#semCanonical)>summary");
      await click("[data-back]");
      await click('[data-table-field="'+row.fields.dose+'"]');
      await click("#semEdit>summary");
      await selectProof(doseProof);
      const corrected=await review(()=>click("[data-save-edit]"));
      assert.equal(corrected.facts[row.fields.dose].value,doseProof.quote);
      const updated=(await data("/semantic/graph")).graph;
      assert.equal(updated.links.filter(e=>e.occurrence_id===row.id).length,2);
      assert.ok(!updated.links.some(e=>e.occurrence_id===direct.id));
      assert.equal((await data("/approved")).graph.links.length,0);
      await click("[data-back]");
      await click('[data-table-field="'+addedSubject+'"]');
      await review(()=>click("[data-command=delete_row]"));
      await visible("[data-command=restore]");
      await click("[data-back]");
      await click("[data-sem-tab=audit]");
      await click('[data-fact="'+owner+'"]');
      const restored=await review(()=>click("[data-command=restore]"));
      assert.equal(restored.tables.herbs,t.herbs);
      assert.ok(!restored.facts[owner].publish_approved);
      assert.equal(restored.graph_stats.edge_count,graph.links.length);
      await check("sourceEdits",{remove:removed.tables.herbs,add:added.tables.herbs,
        editLinks:updated.links.length,restore:restored.tables.herbs,restoreLinks:restored.graph_stats.edge_count});
      await click("[data-back]");
      await click("[data-sem-tab=formula]");
    }
    await observer.close();
    await page.setViewportSize({width:390,height:844});
    if(!await find("#semContent").isVisible())await click('[data-pane=results]');
    await visible("#semContent");
    await snap("08-narrow");
    await check("viewport",await page.evaluate(()=>({width:innerWidth,document:document.documentElement.scrollWidth,
      panel:document.querySelector("#bookKnowledge").clientWidth,content:document.querySelector("#bookKnowledge").scrollWidth})));
    await readGraph(()=>click('.topbar [data-view=graph]'));
    await visible("#btnKgJson");
    await snap("11-narrow-graph");
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.equal(await page.inputValue("#kgVisibility"),"all");
    // An older local Python process may still be serving the updated static files.
    await page.setViewportSize({width:1440,height:900});
    const old=structuredClone(state);
    delete old.current.review_counts;
    delete old.current.graph_stats;
    await page.route("**/semantic",route=>route.fulfill({json:old}));
    await page.route("**/semantic/graph?**",route=>route.fulfill({status:404,json:{detail:"Not Found"}}));
    await page.goto(entry);
    await visible("#semTableSearch");
    assert.match(await find("#semStatus").innerText(),/旧版复核规则/);
    await click("#semGraph");
    await page.waitForFunction(()=>document.getElementById("graphExplorer").textContent.includes("重启操作台"));
    await check("legacyServiceHint");
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(out,"browser-report.json"),JSON.stringify(report,null,2));
    console.log("PASS");
  }catch(e){
    await snap("failure").catch(()=>{});
    console.error("State",page.url(),await page.evaluate(()=>["semError","semStatus","semActionError","semExcerpt","graphExtractionBanner","graphExplorer"].map(id=>id+" "+document.getElementById(id)?.textContent.trim().slice(0,125))));
    throw e;
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
