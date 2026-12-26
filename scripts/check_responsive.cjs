// Run "node scripts/check_responsive.cjs" with Playwright and Chromium installed.
// Optional CHROMIUM_PATH selects an executable. UI_SHOTS sets a PNG output directory.
// All requests are fulfilled in memory, including the project's synthetic OCR example.
// No application server, accounts, models, or changes to the local library are needed.
const { chromium } = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const web = path.join(__dirname, '../app/web');
const samples = path.join(__dirname, '../data/samples/synthetic');
const sample = JSON.parse(fs.readFileSync(path.join(samples,'pages.jsonl'),'utf8').split('\n')[0]);
const sizes = [[1366,650],[1280,600],[1536,864],[1920,1080],[2560,1440],[1440,780],
  [1280,720],[1440,900],[1920,800],[1100,700],[1050,800],[960,1000],[768,1024],[390,844],[320,640]];
const pages = Array.from({length: 4}, (_,i) => ({page_id: '卷一·古籍阅读测试·第' + (i+1) + '页', page_no:i+1}));
const book = {book_id:'test-book',title:'本草綱目校注本·附卷首序例及历代各家考证（长书名布局测试）'};
const bound = [1,3,8].map(page_no=>({page_no,book_id:book.book_id,page_id:'BOOK__p'+page_no}));
const blocks = Array.from({length: 22}, (_,i) => ({line_id:'L' + (i+1), block_ref:'L'+(i+1),
  reading_order:i+1, text:'本草綱目卷首序例　凡讀古書，當考其文字之異同。', conf:.98,
  bbox:[680-30*i,60,704-30*i,920]}));
async function fixture(route) {
  const url = new URL(route.request().url());
  const name = decodeURIComponent(url.pathname);
  if (url.hostname !== 'workbench.test') return route.abort();
  if (name === '/test.png') return route.fulfill({path:path.join(samples,'pages',path.basename(sample.image))});
  if (name === '/' || name === '/collate' || /^\/static\/[\w.-]+\.(css|js)$/.test(name)) {
    const file = name === '/' ? 'index.html' : name === '/collate' ? 'collate.html' : path.basename(name);
    return route.fulfill({path:path.join(web,file)});
  }
  let json = {};
  if (name === '/api/pages') json = {pages:route.request().frame().url().includes('/collate') ?
    [1,2,3].map(i=>({page_id:sample.page_id.slice(0,-1)+i,page_no:i})) : pages};
  if (name === '/api/books') json = {books:[{book_id:'other',title:'另一册'},book]};
  if (name === '/api/books/import/stage') json = {
    stage_id:'stage-test',filename:'续页.zip',source_kind:'zip',total_source_pages:2,suggested_title:'续页'
  };
  if (name === '/api/books/test-book') json = {book,pages:bound};
  if (name.endsWith('/graph')) json = {graph:{nodes:[],edges:[],page_ids:[]}};
  if (name === '/api/rooms') json = {official:[{id:'local',name:'测试房间'}]};
  if (name === '/api/chat/messages') json = {messages:[],seq:0,total:0,members:[],online:0};
  if (name.endsWith('/collation')) json = {
    page_id:sample.page_id, content_version:1, labels:{title:'古籍校勘 · 第 1 页',book:'古籍校勘',page_label:'第 1 页'},
    counts:{locatable:sample.blocks.length,blocks:sample.blocks.length},
    blocks:sample.blocks.map(b=>({...b,text_original:b.text,locatable:true,conf:.95})),
    image:{url:'/test.png',width:sample.width,height:sample.height}
  };
  if (name.endsWith('/ocr')) {
    const page_id = name.split('/')[3];
    json = {page:{page_id,width:720,height:1000,blocks}, blocks, tables:[], entities:[], triples:[]};
    if (page_id === pages[2].page_id || page_id === sample.page_id) json = {page:{...sample,page_id},image_url:'/test.png'};
  }
  return route.fulfill({json});
}
const settle = page => page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => r()))));
async function metrics(page) {
  return page.evaluate(() => {
    const el = id => document.querySelector(id);
    const box = id => el(id).getBoundingClientRect();
    const visible = id => Math.round(Math.max(0,Math.min(innerHeight,box(id).bottom) - Math.max(0,box(id).top)));
    const excess = id => el(id).scrollHeight - el(id).clientHeight;
    return {header:Math.round(box('.topbar').height),scan:visible('#scanViewport'),text:visible('#lineList'),
      overflow:Math.max(excess('.app-shell'),excess('#viewRecognize'),excess('html')),
      clipped:[...document.querySelectorAll('.topbar,.main-nav,.scan-actions,.card-hd,#knowledgeModeTabs,.struct-tabs,#pane-text .pane-toolbar,#paneSwitcher')]
        .filter(e=> e.clientWidth && e.scrollWidth > e.clientWidth + 2).map(e=>e.id||e.className)};
  });
}
async function checkImportTarget(page,bookId){
  await page.click('#showUpload');
  await page.click('#dropzoneImportBook');
  await page.setInputFiles('#importFileInput',{name:'续页.zip',mimeType:'application/zip',buffer:Buffer.from('fixture')});
  await page.waitForSelector('#importStep2');
  assert.equal(await page.isChecked('#importModeExisting'),Boolean(bookId));
  assert.equal(await page.isVisible('#importNewBookFields'),!bookId);
  if (bookId) {
    assert.equal(await page.inputValue('#importTargetBookSelect'),bookId);
    await page.check('#importModeNew');
    assert.ok(await page.isVisible('#importNewBookFields'));
  }
  await page.click('#importDialogCancel');
}
async function exercise(page,dir){
  const el = selector => page.locator(selector);
  const click = selector => el(selector).click();
  const resize = async (width,height) => { await page.setViewportSize({width,height}); await settle(page); };
  const shot = async name => {if (dir) await page.screenshot({path:path.join(dir,name+'.png')});};
  await resize(1366,650);
  await click('#pageNext');
  assert.equal(await el('#pagePosition').textContent(),'2 / 4');
  await page.keyboard.press('Alt+ArrowUp');
  assert.equal(await el('#pagePosition').textContent(),'1 / 4');
  await click('#pagePosition');
  await el('#jumpNumber').fill('3');
  await el('#jumpNumber').press('Enter');
  await page.waitForFunction(()=>document.querySelector('#scanImg').naturalWidth === 900);
  assert.equal(await el('#pagePosition').textContent(),'3 / 4');
  await settle(page);
  await shot('sample');
  const scan = (await metrics(page)).scan;
  assert.ok(scan >= 650*.75, 'image viewport too short: '+scan);
  await click('#btnExcerptRange');
  await click('#lineList [data-line=L01]');
  await click('#lineList [data-line=L03]');
  assert.equal(await el('#lineList .sel').count(),3);
  await shot('selection');
  await click('#askSelection');
  assert.equal(await el('#sqScope').inputValue(),'current');
  assert.match(await el('#sqInput').inputValue(),/L01.*L02.*L03/);
  await click('[data-view=recognize]');
  await click('#clearSelection');
  await click('#btnZoomIn');
  await click('#btnZoomIn');
  await click('#lineList [data-line=L03]');
  await click('#scanPane .layout-trigger');
  await click('[data-layout="65"]');
  const share = () => el('#scanPane').evaluate(p=>p.offsetWidth/innerWidth);
  assert.ok((await share())>.60);
  await click('#scanPane .layout-trigger');
  await click('[data-focus=results]');
  assert.equal(await el('.topbar').isVisible(),false);
  await page.keyboard.press('Escape');
  assert.ok(await el('#scanPane').isVisible());
  assert.equal(await el('#zoomLabel').textContent(),'140%');
  await click('#scopeLabel');
  await click('#modeBook');
  assert.ok(await el('#bookKnowledge').isVisible());
  await click('#scopeLabel');
  await click('#modePage');
  await click('#openTools');
  await el('#uiDensity').selectOption('spacious');
  await el('#readingSize').selectOption('20');
  await page.keyboard.press('Escape');
  assert.equal(await el('.line-txt').first().evaluate(e=>getComputedStyle(e).fontSize),'20px');
  await resize(960,700);
  await click('#paneSwitcher [data-pane=results]');
  await click('#paneSwitcher [data-pane=pair]');
  assert.ok(await el('#scanPane').isVisible() && await el('#resultsPane').isVisible());
  await el('.pane-split').press('End');
  assert.deepEqual((await metrics(page)).clipped,[]);
  await el('.pane-split').press('Home');
  assert.deepEqual((await metrics(page)).clipped,[]);
  await resize(390,844);
  await click('#paneSwitcher [data-pane=results]');
  assert.equal(await el('#lineList .sel').count(),1);
  await shot('phone-results');
  await click('#resultsPane .layout-trigger');
  assert.ok(await el('#paneLayout').isVisible());
  await page.keyboard.press('Escape');
  await click('#pageTools');
  assert.ok(await el('#btnCollatePageAction').isVisible());
  await page.keyboard.press('Escape');
  await click('#paneSwitcher [data-pane=scan]');
  assert.equal(await el('#bboxLayer .sel').count(),1);
  await click('#btnZoomFit');
  await click('#toggleShelf');
  await click('#closeShelf');
  await click('#showUpload');
  assert.ok(await el('#dropzone').isVisible());
  await page.keyboard.press('Escape');
  await shot('phone-scan');
  await resize(1366,650);
  assert.ok((await share())>.60);
  await page.reload();
  await page.waitForSelector('#lineList .line-row');
  assert.ok((await share())>.60);
  assert.equal(await el('html').getAttribute('data-density'),'spacious');
  await click('#openTools');
  await el('#uiDensity').selectOption('auto');
  await el('#readingSize').selectOption('16');
  await page.keyboard.press('Escape');
  await click('#scanPane .layout-trigger');
  await click('#resetPanes');
  await resize(1536,864);
  await settle(page);
  await shot('sample-large');
  await checkImportTarget(page,'');
  await click('#btnLib');
  await el('#topBookSelect').selectOption('test-book');
  await page.waitForFunction(()=>document.querySelector('#pagePosition').textContent === '第 1 页');
  await page.keyboard.press('Escape');
  await click('#pageNext');
  assert.equal(await el('#pagePosition').textContent(),'第 3 页');
  await click('#pagePosition');
  await el('#jumpNumber').fill('8');
  await el('#jumpNumber').press('Enter');
  assert.equal(await el('#pagePosition').textContent(),'第 8 页');
  assert.ok(await el('#pageNext').isDisabled());
  await checkImportTarget(page,book.book_id);
  assert.equal(await el('.stab[data-tab=table]').isVisible(),false);
  for (const [width,height] of [[1500,900],[1051,650],[900,700],[761,768],[390,844],[320,600]]) {
    await resize(width,height);
    assert.deepEqual((await metrics(page)).clipped,[]);
    await click('#btnLib');
    assert.ok(await el('#libPop').evaluate(e=>e.scrollWidth <= e.clientWidth+2),'library overflow '+width);
    await page.keyboard.press('Escape');
  }
  console.log('Reading, paging, popovers, selection, scope, shortcuts, split, focus and persistence passed.');
  for(const view of ['smartqa','graph','chat','reading','layout','excerpts','recognize']) {
    await page.evaluate(view=>switchView(view), view);
    await settle(page);
    for(const [w,h] of [[1366,650],[960,768],[390,844],[320,640]]){
      await resize(w,h);
      const bad = await page.evaluate(() => [...document.querySelectorAll('.topbar,.view-page.active,.app-shell')]
        .filter(e=>e.scrollWidth>e.clientWidth+2).map(e=>e.id || e.className));
      assert.deepEqual(bad,[],view+' overflow '+w+' '+bad);
      if (w===1366 || w===390) await shot(view+'-'+w);
    }
  }
  console.log('Main view switches and long book titles passed.');
  await resize(1366,650);
  await page.goto('http://workbench.test/collate?page_id='+sample.page_id);
  await page.waitForSelector('#blockList .blk-summary');
  await page.waitForFunction(()=>document.querySelector('#pageImg').naturalWidth === 900);
  if (dir) await page.waitForSelector('.toast.show',{state:'hidden',timeout:7000});
  for(const [width,height] of [[1366,650],[1280,600],[1100,700],[1920,1080],[390,844],[320,640]]){
    await resize(width,height);
    const sizes = await page.evaluate(()=>Object.fromEntries(['#viewport','#blockList','#textColumn'].map(sel=>{
      const el = document.querySelector(sel);
      return [sel, [el.clientHeight,el.scrollWidth-el.clientWidth]];
    })));
    console.log('collation',width,JSON.stringify(sizes));
    assert.ok(sizes['#textColumn'][1] <= 1);
    if (width > 1080) assert.ok(sizes['#blockList'][0]>=height*.7);
    await shot('collate-'+width);
  }
  await resize(1366,650);
  await click('#filterToggle');
  assert.ok(await el('#filters').isVisible());
  await click('#filters [data-f=all]');
  await click('#filterToggle');
  await click('#btnZoomIn');
  const zoom = await el('#zoomLabel').textContent();
  await el('#blockList .blk-summary').nth(1).click();
  await el('#blockList textarea.txt:visible').first().fill('仅在浏览器内编辑');
  await resize(390,844);
  await click('.tabs [data-tab=str]');
  assert.ok(await el('#structureBody').isVisible());
  await click('.tabs [data-tab=img]');
  await resize(1366,650);
  assert.equal(await el('#zoomLabel').textContent(),zoom);
  assert.equal(await el('#blockList textarea.txt:visible').first().inputValue(),'仅在浏览器内编辑');
  console.log('Collation, filters, zoom, visible structure and unsaved draft passed.');
}
async function main(){
  const baseline = process.argv.includes('--baseline');
  const dir = process.env.UI_SHOTS;
  if (dir) fs.mkdirSync(dir,{recursive:true});
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(4000);
    const errors = [];
    page.on('pageerror', e=>{ console.error(e.message); errors.push(e.message); });
    await page.route('**/*',fixture);
    await page.goto('http://workbench.test/');
    await page.waitForSelector('#lineList .line-row',{state:'attached'});
    for(const [width,height] of sizes){
      await page.setViewportSize({width,height});
      await settle(page);
      const data = await metrics(page);
      if (!baseline && width <= 1050) {
        await page.click('#paneSwitcher [data-pane=results]');
        await settle(page);
        const results = await metrics(page);
        assert.deepEqual(results.clipped,[], 'Results overflow '+width+': '+results.clipped);
        assert.ok(results.text > height*.5, 'Results not accessible');
        data.text = results.text;
        await page.click('#paneSwitcher [data-pane=scan]');
      }
      console.log(width+'x'+height,JSON.stringify(data));
      if (!baseline) {
        assert.deepEqual(data.clipped,[]);
        assert.ok(data.overflow<=1);
        if (width > 1050) assert.ok(data.text>=height*.70 && data.scan>=height*.75);
      }
      if (dir) await page.screenshot({path:path.join(dir,width+'x'+height+'.png')});
    }
    if (baseline) return;
    await exercise(page,dir);
    assert.deepEqual(errors,[]);
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
