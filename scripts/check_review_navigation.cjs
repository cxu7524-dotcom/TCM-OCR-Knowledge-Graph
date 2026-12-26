// Run via check_semantic_graph.py BOOK --checks review. Requires a disposable
// copy of the ten-page 奇效良方 fixture, never an interactive user's service.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
let chromium;
try { ({chromium} = require("playwright")); } catch { ({chromium} = require("playwright-core")); }
const [base, book, first, out, mode] = process.argv.slice(2);
const snapshot = mode === "snapshot";
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
const api = base + "/api/books/" + encodeURIComponent(book);
const entry = base + "/?" + new URLSearchParams({page:first,knowledge:book});

async function run() {
  const browser = await chromium.launch({executablePath:process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || undefined});
  const page = await browser.newPage({viewport:{width:1660,height:snapshot ? 1140 : 1000}});
  const errors = [], report = {};
  const check = (name, value=true) => { report[name]=value; console.log(name, JSON.stringify(value)); };
  page.setDefaultTimeout(15000);
  page.on("pageerror", error => {errors.push(error.message);console.error(error.stack);});
  await page.route("**/*", route => {
    const req = route.request();
    return new URL(req.url()).origin===base && (!snapshot || req.method()==="GET") ? route.continue() : route.abort();
  });
  const el = s => page.locator(s).first();
  const click = s => el(s).click();
  const visible = s => el(s).waitFor({state:"visible"});
  const snap = name => page.screenshot({path:path.join(out,name+".png"),animations:"disabled"});
  const read = async suffix => {
    const r = await page.request.get(api+suffix);
    assert.ok(r.ok(),suffix+" failed: "+r.status());
    return r.json();
  };
  async function decide(selector) {
    const [r, refreshed] = await Promise.all([
      page.waitForResponse(r=>r.url()===api+"/semantic/review"),
      page.waitForResponse(r=>r.url()===api+"/semantic"),
      click(selector)
    ]);
    if(!r.ok()) throw Error(await r.text());
    const next = (await refreshed.json()).current;
    await page.waitForFunction(()=>!document.querySelector("#semError").textContent);
    return next;
  }
  const back = async selector => {
    await click("#btnBackStep");
    await visible(selector);
  };
  try {
    const state = await read("/semantic");
    assert.ok((snapshot || state.test_only) && !state.live_enabled && state.current,"isolated offline db required");
    const m = state.current;
    check("baseline",{revision:m.job.revision,formulas:m.tables.count,herbs:m.tables.herbs,
      reviews:m.review_counts,graph:m.graph_stats});
    assert.equal(m.audit.length,m.job.revision);
    const formula = m.tables.formulas.find(f => m.facts[f.title].value==="參蓍散");
    assert.ok(formula,"requires the 21-formula receipt");
    const doses = formula.rows.map(r=>m.facts[r.fields.dose]);
    assert.deepEqual(doses.map(d=>d.value),[...Array(7).fill("半錢"),...Array(13).fill("八分"),"一錢"]);
    assert.deepEqual([doses[0],doses[7]].map(d=>[d.trace.declared_count,d.members.length]),[[3,7],[4,13]]);
    const pill = m.tables.formulas.find(f=>m.facts[f.title].value==="阿膠丸");
    const reading = m.facts[pill.rows[0].fields.dose];
    const second = m.facts[pill.rows[7].fields.dose];
    assert.deepEqual(pill.rows.map(r=>r.fields.dose),[...Array(7).fill(reading.id),...Array(4).fill(second.id)]);
    assert.equal(reading.ocr_marker,"名");
    assert.equal(reading.marker+reading.value,"各一兩");
    assert.equal(reading.original.replace(/\s/g,""),"名一兩");
    assert.equal(m.tickets.filter(x=>x.keys.includes(reading.id)&&x.level==="high").length,1);
    // With real history the 14-member group may already be confirmed.
    const damaged = snapshot && reading.can_confirm_group ? reading :
      Object.values(m.facts).find(f=>f.scope_caution && f.members.length===14);
    const t = m.tickets.find(t=>t.keys.includes(damaged.id));
    assert.ok(t.bucket==="high" && damaged.can_confirm_group && !damaged.semantic_verified);
    const noProof = m.tickets.find(t=>t.bucket==="high" && !m.facts[t.keys[0]].can_confirm_group && !t.evidence.length) ||
      m.tickets.find(t=>t.bucket==="high" && !m.facts[t.keys[0]].can_confirm_group);
    assert.ok(noProof);
    await page.goto(entry);
    await visible("#semTableSearch");
    await page.waitForFunction(()=>window.history.state?.workbench?.state?.semantic?.job);
    await page.fill("#semTableSearch","阿膠丸");
    const marked = '[data-table-field="'+reading.id+'"]';
    assert.equal(await page.locator(marked).count(),7);
    assert.match(await el(marked).innerText(),/各一兩.*高风险待核/s);
    await snap("00-marker-table");
    await click(marked);
    await visible('#semEvidence [data-command="reject"]:enabled');
    await visible("#semOverlay polygon, #semOverlay rect");
    assert.match(await el("#semEvidence").innerText(),/名一兩.*各一兩/s);
    await snap("00-marker-detail");
    await back("#semTableSearch");
    await page.fill("#semTableSearch","參蓍散");
    const table = page.locator(".sem-formula").filter({hasText:"參蓍散"}).first();
    const cells = await table.locator("tbody tr > :nth-child(3)").allInnerTexts();
    assert.equal(cells.length,21);
    assert.ok(cells.every((text,i)=>text.includes(doses[i].value)));
    check("scope", {half:7,eight:13,single:1,pending:formula.pending});
    await table.locator("[data-table-image]").first().click();
    await visible("#semOverlay polygon, #semOverlay rect");
    await table.evaluate(e=>e.scrollIntoView({block:"center"}));
    await snap("01-shared-doses");
    await click('[data-table-graph="'+formula.id+'"]');
    await visible("#graphExplorer .kgx-link");
    assert.equal(await page.evaluate(()=>graphExplorer.focus?.id),formula.id);
    await page.getByRole("button",{name:"核对或编辑",exact:true}).first().click();
    await visible("#semEvidence");
    await back("#viewGraph.active #graphExplorer .kgx-link");
    await page.waitForFunction(id=>graphExplorer?.focus?.id===id,formula.id);
    await back("#viewRecognize.active #semTableSearch");
    await page.waitForFunction(()=>document.querySelector("#semTableSearch")?.value==="參蓍散");
    check("focusAndSearch");
    await click("[data-open-review]");
    for(const bucket of ["optional","medium","high"]){
      await click('[data-risk-bucket="'+bucket+'"]');
      const choices = page.locator(".sem-check-row [data-review-action]:enabled");
      assert.equal(await choices.count(),m.review_counts[bucket],bucket+" must allow direct confirmation");
    }
    await click(".sem-priority summary");
    await el(".sem-priority").evaluate(e=>e.scrollIntoView({block:"start"}));
    await snap("02-priorities");
    const chosen = '[data-ticket="'+t.id+'"]';
    await el(chosen).scrollIntoViewIfNeeded();
    const top = await page.locator("#bookKnowledge").evaluate(e=>e.scrollTop);
    await click(chosen);
    await visible('#semEvidence [data-command="confirm_group"]:enabled');
    await visible("#semOverlay polygon, #semOverlay rect");
    await snap("03-high-group");
    assert.doesNotMatch(await el("#semEvidence").innerText(),/先校勘|必须校勘|须复核/);
    const source = new URL(page.url()).searchParams.get("page");
    await click("[data-collate]");
    await visible("#blockList .blk");
    assert.equal(new URL(page.url()).searchParams.get("page_id"),source);
    assert.match(await el("#backLink").innerText(),/返回上一步/);
    await page.locator("#blockList .blk").nth(2).locator(".lid").click();
    await page.reload();
    await visible("#blockList .blk");
    await snap("04-collate-back");
    await click("#backLink");
    await visible('#semEvidence [data-command="confirm_group"]:enabled');
    await page.waitForFunction(key=>window.SemanticWorkbench.capture()?.key===key,damaged.id);
    assert.equal(new URL(page.url()).searchParams.get("knowledge"),book);
    await back(chosen);
    await visible('[data-risk-bucket=high][aria-pressed=true]');
    assert.ok(Math.abs(await el("#bookKnowledge").evaluate(e=>e.scrollTop)-top)<8,"restore queue scroll");
    check("collationReturn",{page:source,memberCount:damaged.members.length});
    if (snapshot) {
      const after = (await read("/semantic")).current;
      assert.deepEqual(after.audit, m.audit);
      assert.deepEqual(after.review_counts, m.review_counts);
      assert.deepEqual(after.graph_stats, m.graph_stats);
      assert.deepEqual(errors,[]);
      check("unchanged",after.audit.length);
      fs.writeFileSync(path.join(out,"snapshot.json"),JSON.stringify(report,null,2)+"\n");
      return;
    }
    const button = '[data-check-id="'+noProof.id+'"]';
    const confirmed = await decide(button);
    const done = confirmed.tickets.find(item=>item.id===noProof.id);
    assert.ok(done.confirmed_review && done.bucket==="resolved");
    assert.equal(confirmed.review_counts.pending,m.review_counts.pending-1);
    assert.equal(confirmed.graph_stats.edge_count,m.graph_stats.edge_count);
    await click("[data-risk-bucket=resolved]");
    await visible(button);
    const reopened = await decide(button);
    assert.equal(reopened.review_counts.pending,m.review_counts.pending);
    check("reopenHigh",noProof.kind);
    await click("[data-risk-bucket=high]");
    await click(chosen);
    const verified = await decide('[data-command="confirm_group"]');
    assert.ok(verified.facts[damaged.id].semantic_verified && !verified.facts[damaged.id].publish_approved);
    const graph = (await read("/semantic/graph")).graph;
    const links = graph.links.filter(e=>e.subject===damaged.id);
    assert.equal(links.length,14);
    assert.ok(links.every(e=>e.state==="verified"));
    assert.equal((await read("/approved")).graph.links.length,0);
    check("highGroup",{verified:links.length,published:0});
    await snap("05-confirmed-group");
    await back("[data-risk-bucket=high][aria-pressed=true]");
    await click("[data-sem-tab=entities]");
    await page.fill("#semEntitySearch","人參");
    await click(".sem-record:not([hidden]) summary");
    await click(".sem-record[open] [data-fact]");
    await visible("#semEvidence");
    await page.goBack();
    await visible(".sem-record[open]");
    assert.equal(await el("#semEntitySearch").inputValue(),"人參");
    assert.equal(await page.locator(".sem-record[open]").count(),1,"restore exactly the selected occurrence");
    await page.goForward();
    await visible("#semEvidence");
    await back(".sem-record[open]");
    check("entityReturn");
    await click("#btnExcerpts");
    await visible("#viewExcerpts.active");
    await click("#btnReadingView");
    await visible("#viewPlainReading.active");
    await click("#btnReadingLayout");
    await visible("#viewPageLayout.active");
    await click("#btnLayoutArchive");
    await visible("#pageLayoutArchive");
    await back("#pageLayoutDesk");
    await back("#viewPlainReading.active");
    await back("#viewExcerpts.active");
    await back("#viewRecognize.active .sem-record[open]");
    await click(".topbar [data-view=smartqa]");
    await click(".topbar [data-view=chat]");
    await visible("#viewChat.active");
    await back("#viewSmartQA.active");
    await back("#viewRecognize.active .sem-record[open]");
    check("viewHistory");
    // Use a locally seeded answer, without sending a question or opening a cloud session.
    await page.evaluate(page_id=>{
      const item={id:"fixture-history",turns:[{question:"核对上一条出处",answer:{
        text:"出处 [L1]",sources:[{cited:true,index:1,page_id,label:"历史记录的出处",quote:"原文"}]}}]};
      rememberSession(item);
      rememberSession({id:"fixture-newer",turns:[{question:"较新的记录",answer:{text:"另一轮答复"}}]});
    },first);
    await click(".topbar [data-view=smartqa]");
    await page.getByRole("button",{name:"核对上一条出处"}).first().click();
    await click('#sqStream a[href^="/collate?"]');
    await visible("#blockList .blk");
    assert.equal(new URL(page.url()).searchParams.get("page_id"),first);
    await click("#backLink");
    await visible('#viewSmartQA.active #sqStream a[href^="/collate?"]');
    assert.equal(await page.evaluate(()=>session.id),"fixture-history");
    await click("#btnSqNew");
    await back('#sqStream a[href^="/collate?"]');
    check("qaSources");
    await click("#btnBackStep");
    await page.waitForFunction(()=>session.id!=="fixture-history");
    await back("#viewRecognize.active .sem-record[open]");
    assert.equal(await el("#semEntitySearch").inputValue(),"人參");
    check("qaReturnToBook");
    await click("[data-sem-tab=formula]");
    await page.fill("#semTableSearch","阿膠丸");
    await click(marked);
    const cancel = '#semEvidence [data-command="reject"]';
    const restore = '#semEvidence [data-command="restore"]';
    assert.match(await el(cancel).innerText(),/取消改正.*名/);
    page.once("dialog",dialog=>dialog.accept());
    const reverted = await decide(cancel);
    assert.equal(reverted.facts[reading.id].marker,"名");
    await visible(restore);
    await page.reload();
    await visible(restore);
    const remaining = (await read("/semantic/graph")).graph.links;
    assert.equal(remaining.filter(e=>e.subject===reading.id).length,0);
    assert.equal(remaining.filter(e=>e.subject===second.id).length,4);
    await click("#semEvidence [data-back]");
    await visible(marked);
    assert.ok((await page.locator(marked).allInnerTexts()).every(text=>text==="尚未查实"));
    await click(marked);
    const restored = await decide(restore);
    assert.equal(restored.facts[reading.id].risk_level,"high");
    await visible(cancel);
    const accepted = await decide('#semEvidence [data-command="confirm_group"]');
    assert.ok(accepted.facts[reading.id].semantic_verified && !accepted.facts[reading.id].publish_approved);
    const checkedEdges = (await read("/semantic/graph")).graph.links.filter(e=>e.subject===reading.id);
    assert.equal(checkedEdges.length,7);
    assert.ok(checkedEdges.every(e=>e.state==="verified"&&e.marker==="各"&&e.quote===reading.original));
    check("markerCorrection",{cancelled:7,untouched:4,restored:7,verified:7});
    await click("#semEvidence [data-back]");
    await click("[data-sem-tab=tickets]");
    await click("[data-risk-bucket=high]");
    for(const width of [390,320]) {
      await page.setViewportSize({width,height:844});
      await visible("#btnBackStep");
      await visible(".sem-check-row");
      await el(".sem-check-row").evaluate(e=>e.scrollIntoView({block:"start"}));
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      assert.ok(await el("#bookKnowledge").evaluate(e=>e.scrollWidth<=e.clientWidth+1));
      await snap("06-mobile-"+width);
    }
    check("mobile");
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(out,"review.json"),JSON.stringify(report,null,2)+"\n");
  } catch(error) {
    console.error(page.url(),await page.evaluate(()=>JSON.stringify(history.state?.workbench).slice(0,650)).catch(()=>""));
    await snap("failed").catch(()=>{});
    throw error;
  } finally { await browser.close(); }
}
run().catch(error=>{console.error(error);process.exitCode=1;});
