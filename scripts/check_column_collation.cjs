// Launch via check_column_collation.py, which creates a throwaway local database.
let chromium;
try { ({chromium} = require("playwright")); } catch { ({chromium} = require("playwright-core")); }
const assert = require('node:assert/strict');
const origin = process.argv[2];
assert.match(origin || '', /^http:\/\/127\.0\.0\.1:\d+$/, 'Run check_column_collation.py');
const read = async (page, id = 'test') => (await page.request.get(origin + '/api/pages/' + id + '/ocr')).json();
const pendingCount = (page, n) => page.waitForFunction(n =>
  document.querySelector('#cntAudit')?.textContent === String(n), n);

async function exercise(page) {
  const el = selector => page.locator(selector);
  const lane = '#lineList [data-lane="1"]';
  const edit = '.blk.sel textarea.txt';
  const original = '𠀀甲乙丙丁子\n甲乙丙丁子丑\n二三四五六七';
  const revised = '增𠀀甲\n乙丙丁子丑';
  const before = await read(page);
  assert.equal(before.blocks[0].text, original);
  if (process.argv.includes('--editor-only')) {
    await page.goto(origin + '/collate?page_id=test&column=R02');
  } else {
    await page.goto(origin + '/?page=test');
    await page.click('#viewColumns');
    await page.click(lane);
    assert.equal(await el(lane).getAttribute('aria-pressed'), 'true');
    await page.click('#btnCollatePage');
    await page.waitForURL(url => url.pathname === '/collate');
  }
  assert.equal(new URL(page.url()).searchParams.get('column'), 'R02');
  await el(edit).waitFor();
  assert.equal(await el('#blockList .blk').count(), 3);
  assert.match(await el('.blk.sel .lid').innerText(), /R02/);
  assert.equal(await el(edit).inputValue(), '甲乙丙丁子丑');
  await el(edit).fill(revised);
  await page.click('#btnDraft');
  await page.waitForFunction(() => document.querySelector('#crumbDraft').textContent.includes('已保存'));
  assert.equal((await read(page)).blocks[0].text, original);
  await page.reload();
  assert.equal(await el(edit).inputValue(), revised);
  await page.click('#btnConfirm');
  await page.click('#btnDoConfirm');
  await page.waitForFunction(() => document.querySelector('#verBadge').textContent.includes('v2'));
  assert.match(await el('.blk.sel .lid').innerText(), /R02/);
  assert.equal(await el(edit).inputValue(), revised);

  const after = await read(page);
  assert.equal(after.blocks[0].text_original, original);
  assert.equal(after.blocks[0].text, original.replace('甲乙丙丁子丑', revised));
  assert.deepEqual(after.column_alignment.columns.map(c => c.original_quad),
    before.column_alignment.columns.map(c => c.original_quad));
  await page.click('.blk.sel .checked');
  await el('.blk.sel .flag .ok').waitFor();
  await page.reload();
  await el('.blk.sel .flag .ok').waitFor();
  assert.match(await el('.blk.sel .lid').innerText(), /R02/);
  assert.equal(await el('#blockList .flag .ok').count(), 1);
  assert.match(await el('#reviewProgressText').textContent(), /1\s*\/\s*3/);
  console.log('R02 edit, draft, reload, confirmation, geometry, and single-column review passed.');
  if (process.argv.includes('--editor-only')) return;
  await page.click('#backLink');
  await el(lane + '.chosen').waitFor();
  assert.equal(await el('#lineList [data-lane]').count(), 3);
  assert.ok((await el(lane + ' > span').textContent()).includes(revised.replace('\n', '')));
  await el('#bboxLayer [data-lane="1"].chosen').waitFor();
  console.log('Return selection passed.');
}

async function checkNarrowScreen(page) {
  await page.setViewportSize({width:390, height:844});
  await page.click('#paneSwitcher [data-pane="results"]');
  await page.click('#lineList [data-lane="2"]');
  await page.click('#collateColumn');
  await page.locator('.blk.sel textarea.txt').waitFor();
  assert.match(await page.locator('.blk.sel .lid').innerText(), /R03/);
  const revised = '二三五六七';
  await page.locator('.blk.sel textarea.txt').fill(revised);
  await page.click('#btnConfirm');
  await page.click('#btnDoConfirm');
  await page.waitForFunction(() => document.querySelector('#verBadge').textContent.includes('v3'));
  assert.match(await page.locator('.blk.sel .lid').innerText(), /R03/);
  assert.match(await page.locator('#reviewProgressText').textContent(), /1\s*\/\s*3/);
  await page.goBack();
  assert.equal(await page.locator('#lineList [data-lane="2"].chosen > span').textContent(), revised);
  await page.click('#collateColumn');
  await page.click('.blk.sel .mark');
  await page.locator('.blk.sel .flag .pd').waitFor();
  await page.click('#backLink');
  const pending = page.locator('#auditList .audit-review-link').filter({hasText:'R03'});
  await pending.waitFor();
  assert.equal(await page.locator('#cntAudit').textContent(), '1');
  await pending.click();
  assert.equal(await page.locator('.blk.sel textarea.txt').inputValue(), revised);
  await page.goBack();
  const card = page.locator('#auditList .column-audit-card').filter({hasText:'R03'});
  await card.locator('[data-mark-status="dismissed"]').click();
  await pendingCount(page, 0);
  await page.reload();
  await page.locator('details.column-audit-history summary').click();
  await card.locator('[data-mark-status="pending"]').click();
  await pendingCount(page, 1);
  await card.locator('[data-mark-status="confirmed"]').click();
  await pendingCount(page, 0);
  await page.locator('details.column-audit-history summary').click();
  assert.match(await card.innerText(), /已确认/);
  await page.setViewportSize({width:1440, height:900});
  console.log('Narrow-screen column shortcut, browser back, and manual pending review passed.');
}

async function reviewActions(page) {
  const count = n => pendingCount(page, n);
  const history = page.locator('details.column-audit-history');
  const card = label => page.locator('#auditList .column-audit-card').filter({hasText:label});
  const decide = (label, status) => card(label).locator('[data-review-decision="' + status + '"]').click();
  const before = await read(page, 'uncertain');
  // Historical top margins remain in raw_regions, not in the pending queue.
  assert.equal(before.ocr_review_items.length,4);
  assert.ok(before.ocr_review_items.every(i=>i.source==="columns"));
  await page.goto(origin + '/?page=uncertain');
  await page.click('#tabBtnAudit');
  await count(4);
  await decide('R02', 'confirmed');
  await count(3);
  await decide('R03', 'dismissed');
  await count(2);
  await page.reload();
  await page.click('#tabBtnAudit');
  await history.locator('summary').click();
  await count(2);
  assert.equal(await history.locator('.column-audit-card').count(), 2);
  const reviewed = await read(page, 'uncertain');
  assert.deepEqual(reviewed.blocks, before.blocks);
  assert.deepEqual(reviewed.page.layout, before.page.layout);
  assert.equal(reviewed.column_alignment.columns[1].location_level, 'column');
  assert.deepEqual(reviewed.ocr_review_items.map(item => item.status).sort(),
    ['confirmed','dismissed','pending','pending']);
  await decide('R03', 'pending');
  await count(3);
  if (!(await history.evaluate(e => e.open))) await history.locator('summary').click();
  await decide('R02', 'pending');
  await count(4);
  const restored = await read(page, 'uncertain');
  assert.ok(restored.ocr_review_items.every(item => item.status === 'pending'));
  assert.deepEqual(restored.column_alignment.columns, before.column_alignment.columns);
  console.log('Review confirmation, dismissal, reload, and recovery passed.');

  // Keep even an uncertain column editable, without silently approving its position.
  await page.goto(origin + '/?page=uncertain&column=R02');
  const lane = '#lineList [data-lane="1"].chosen';
  await page.locator(lane).waitFor();
  await page.locator('#bboxLayer [data-lane="1"].chosen.uncertain').waitFor();
  await page.click('#collateColumn');
  const edit = page.locator('.blk.sel textarea.txt');
  await edit.fill((await edit.inputValue()) + '補字');
  await page.click('#btnConfirm');
  await page.click('#btnDoConfirm');
  await page.waitForFunction(() => document.querySelector('#verBadge').textContent.includes('v2'));
  await page.click('#backLink');
  await page.locator(lane).waitFor();
  assert.match(await page.locator(lane).textContent(), /補字/);
  await page.locator('#bboxLayer [data-lane="1"].chosen.uncertain').waitFor();
  await count(4);
  console.log('An edited, unconfirmed R02 remains selected at its measured position.');
}

async function run() {
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH || undefined});
  try {
    const page = await browser.newPage({viewport:{width:1440, height:900}});
    page.setDefaultTimeout(6000);
    const errors = [];
    page.on('pageerror', e => { console.error(e.stack); errors.push(e.message); });
    page.on('response', r => { if (r.status() >= 400) console.error(r.status(), r.url()); });
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      if (url.pathname.startsWith('/api/') && !/^\/api\/(pages|books)(\/|$)/.test(url.pathname))
        return route.fulfill({json:{}});
      return route.continue();
    });
    try {
      await exercise(page);
      if (!process.argv.includes('--editor-only')) {
        await checkNarrowScreen(page);
        await reviewActions(page);
      }
    } catch (error) {
      console.error(page.url(), (await page.locator('body').innerText()).slice(0, 700));
      throw error;
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
