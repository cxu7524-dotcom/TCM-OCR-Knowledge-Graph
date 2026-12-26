// Offline browser regression for image links in the whole-book formula table.
// Run with Playwright installed: node scripts/check_semantic_scan.cjs
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const book = {book_id:"demo",title:"核图测试"};
const pages = [1,2,3].map(n=>({book_id:"demo",page_id:"p"+n,page_no:n,image_url:"/p"+n+".svg"}));
const half = [120,80,800,940];
const columns = [0,1].map(i=>{
  const x = 700-180*i;
  return {column_id:"R0"+(i+1),physical_column_index:i+1,line_id:"line",parent_block_ref:"body",
    original_range:[i*3,i*3+3],source_ranges:[[i*3,i*3+3]],fragments:[{}],side:"right",
    location_level:i?"half":"column",review_required:!!i,alignment_reasons:i?["ambiguous_path"]:[],
    original_bbox:[x,100,x+60,910],original_quad:[[x,100],[x+60,100],[x+60,910],[x,910]]};
});
const facts = {};
const formulas = Array.from({length:6},(_,i)=>{
  const id="f"+i, title=id+"/title";
  facts[title]={id:title,kind:"title",value:"雲散"+i,evidence:[]};
  const rows=[0,1,2,3].map(j=>{
    const owner=id+"/h"+j+"/owner", col=columns[j%2], start=j%2*3+1;
    const evidence={...pages[j===2?1:0],content_version:1,image_version:"scan",block_ref:"body",
      line_id:"line",column_id:col.column_id,start,end:start+2,quote:j===3?"旧字":"甘草",
      precision:col.location_level,bbox:col.review_required?half:col.original_bbox};
    facts[owner]={id:owner,formula_id:id,kind:"owner",label:"药味",value:"甘草",dependencies:[],risks:[],
      decision:"pending",evidence:[evidence]};
    return {fields:{owner},states:{owner:"verified",dose:"absent",processing:"absent"}};
  });
  return {id,title,rows,pages:[1,2],state:"verified",attributes:[]};
});
const model = {book_id:"demo",title:book.title,page_count:3,version:"v",
  current:{job:{job_id:"j"},tickets:[],facts,tables:{formulas,count:6,herbs:24}}};

async function fixture(route) {
  const {hostname,pathname:p} = new URL(route.request().url());
  if(hostname!=="workbench.test")return route.abort();
  if(p==="/"||/^\/static\/[\w.-]+\.(js|css)$/.test(p))
    return route.fulfill({path:path.join(__dirname,"../app/web",p==="/"?"index.html":path.basename(p))});
  if(p.endsWith(".svg"))return route.fulfill({contentType:"image/svg+xml",
    body:'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="1000"><rect width="900" height="1000" fill="white"/></svg>'});
  if(p.endsWith("/ocr")){
    const page=pages.find(x=>x.page_id===p.split("/")[3]);
    return route.fulfill({json:{page:{...page,engine:"h1_v2",width:900,height:1000},content_version:1,
      blocks:[{block_ref:"body",line_id:"line",text:"𠀀甘草乙甘草",bbox:half}],image_url:page.image_url,
      column_alignment:{page_id:page.page_id,content_version:1,image_sha256:"scan",columns}}});
  }
  const replies={"/api/pages":{pages},"/api/books":{books:[book]},"/api/books/demo":{book,pages},
    "/api/books/demo/semantic":model,"/api/books/demo/approved/version":{version:"v"},
    "/api/rooms":{official:[]},"/api/chat/messages":{messages:[],members:[],online:0}};
  return route.fulfill({json:replies[p]||{}});
}

async function main(){
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM_PATH||undefined});
  try{
    const page=await browser.newPage({viewport:{width:1680,height:850}});
    page.setDefaultTimeout(5000);
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.route("**/*",fixture);
    await page.goto("http://workbench.test/?page=p3&knowledge=demo");
    await page.fill("#semTableSearch","甘草");
    await page.selectOption("#semTableFilter","verified");
    await page.click('[data-table-fold="f0"]');
    const link=j=>page.locator('[data-table-image="f2/h'+j+'/owner"]');
    await link(0).evaluate(b=>b.scrollIntoView({block:"center"}));
    const snapshot=()=>page.evaluate(()=>({
      scroll:document.querySelector("#bookKnowledge").scrollTop,search:document.querySelector("#semTableSearch").value,
      filter:document.querySelector("#semTableFilter").value,fold:document.querySelector("[data-table-fold]").ariaExpanded,
      same:window.table===document.querySelector(".sem-tables"),review:!!document.querySelector("#semEvidence")
    }));
    await page.evaluate(()=>{window.table=document.querySelector(".sem-tables");});
    const before=await snapshot();
    assert.ok(before.scroll>0);
    await link(0).click();
    const mark=page.locator("#semOverlay polygon");
    await mark.waitFor();
    assert.equal(await mark.getAttribute("points"),"700,100 760,100 760,910 700,910");
    assert.equal(await mark.evaluate(p=>getComputedStyle(p).stroke),"rgb(210, 27, 19)");
    assert.equal(new URL(page.url()).searchParams.get("page"),"p1");
    assert.deepEqual(await snapshot(),before);
    // Same page, repeated name, distinct occurrence after a supplementary codepoint.
    await link(1).click();
    await page.waitForSelector("#semOverlay .candidate");
    assert.equal(await mark.getAttribute("points"),"520,100 580,100 580,910 520,910");
    assert.match(await page.innerText("#scanTitle"),/待核/);
    assert.deepEqual(await snapshot(),before);
    // A stale quotation may not leave the previous red column in place.
    await link(3).click();
    await page.waitForSelector("#toast.show");
    assert.equal(await mark.count(),0);
    assert.deepEqual(await snapshot(),before);

    // Deliberately finish the first OCR request last.
    let unblock;
    const blocked=new Promise(resolve=>{unblock=resolve;});
    await page.route("**/p2/ocr",async route=>{await blocked;await route.fallback();},{times:1});
    const pending=page.waitForResponse("**/p2/ocr");
    await link(2).click();
    await link(0).click();
    await mark.waitFor();
    unblock();
    await pending;
    assert.equal(new URL(page.url()).searchParams.get("page"),"p1");
    assert.deepEqual(await snapshot(),before);
    assert.equal(await page.locator("#semOverlay .measured").count(),1);
    const shelfItem=page.locator('#scanFilmstrip [data-page="p1"]');
    if(!await shelfItem.isVisible())await page.click('#toggleShelf');
    await shelfItem.click();
    assert.equal(await mark.count(),0);
    await link(0).click();
    await mark.waitFor();
    await page.click('#pageNext');
    await page.waitForFunction(()=>document.querySelector('#scanTitle').textContent.includes('第 2 页'));
    assert.equal(await mark.count(),0);
    assert.deepEqual(await snapshot(),before);
    await page.click('[data-table-field="f2/h0/owner"]');
    await page.waitForSelector("#semEvidence .sem-quote");
    assert.equal(await page.locator("#semOverlay.sem-preview").count(),0);
    assert.deepEqual(errors,[]);
    console.log("Passed: cross-page and same-page highlights, provisional columns, stale evidence, rapid clicks, table state, manual navigation and review.");
  }finally{await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
