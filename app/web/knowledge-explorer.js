
(() => {
  'use strict';

  const aliases = new Map(Object.entries({
    '方剂': '方劑', '药材': '中藥', '藥材': '中藥', '中药': '中藥', '症状': '症狀', '病证': '病證', '证候': '病證',
    '脉象': '脈象', '病因病机': '病因病機', '医家': '醫家', '著作': '著作', '剂型用法': '劑型用法', '用法': '劑型用法',
    '度量单位': '度量單位', '剂量': '度量單位', '劑量': '度量單位', '臟腑經絡': '臟腑經絡', '脏腑经络': '臟腑經絡',
    '归经': '歸經', '炮制': '炮製', '出处页': '出處頁', '实体': '實體',
    '醫案/患者': '醫案／患者', '医案/患者': '醫案／患者', '患者': '醫案／患者'
  }));
  const colors = {
    病因病機: ['#a34c29', '#f59260'], 病證: ['#9c352e', '#ff8e7f'], 症狀: ['#945220', '#ffc178'],
    脈象: ['#826015', '#f2d576'], 治法: ['#22716c', '#69d0c2'], 方劑: ['#285e86', '#7bbcf4'],
    中藥: ['#3e6a38', '#89d085'], 劑型用法: ['#586170', '#b9c4d2'], 度量單位: ['#704ab5', '#c1a4f2'],
    主治: ['#a04431', '#ffa08d'], 功效: ['#087b78', '#64d6c8'], 性味: ['#9b621d', '#f3bf68'],
    歸經: ['#395d9d', '#8cb7ff'], 禁忌: ['#a13365', '#f18cb7'], 炮製: ['#835123', '#e8ac70'],
    出處頁: ['#63548c', '#c6afea'], 實體: ['#596485', '#b7c0e3'],
    醫家: ['#70408a', '#cc9ced'], '醫案／患者': ['#963d67', '#eda3c2'], 著作: ['#865336', '#e5b18b']
  };
  const clusters = ['中風', '中寒', '中惡', '暑風', '傷寒'];
  const clusterColors = [['#a14638','#ef8877'],['#376996','#81b7e9'],['#765185','#bc95d8'],['#926325','#e9ba68'],['#3c7466','#7bc7b1']];
  const lanes = ['病因病機', '病證・症狀・脈象', '治法', '方劑', '中藥・劑型用法', '其他考據'];
  const clinicalLane = new Map([
    ['病因病機',0], ['病因',0], ['病機',0], ['病證',1], ['症狀',1], ['脈象',1], ['主治',1],
    ['治法',2], ['功效',2], ['功用',2], ['禁忌',2], ['方劑',3], ['中藥',4], ['劑型用法',4],
    ['度量單位',4], ['性味',4], ['歸經',4], ['炮製',4], ['出處頁',5], ['實體',5]
  ]);
  const relationNames = {
    组成: '組成', 临床表现: '臨床表現', 所属门类: '所屬門類', 主脉: '主脈', 加减自: '加減自',
    加减用: '加減用', 导致: '導致', 传变: '傳變', 炮制: '炮製', 论述: '論述'
  };
  const collator = new Intl.Collator('zh-Hant', {numeric: true});
  const compareNames = (a, b) => collator.compare(a.name, b.name);
  const unique = values => [...new Set(values.filter(Boolean))];
  const svgNS = 'http://www.w3.org/2000/svg';
  const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
  const validBox = box => Array.isArray(box) && box.length === 4 && box.every(Number.isFinite) && box[0] >= 0 &&
    box[1] >= 0 && box[2] > box[0] && box[3] > box[1];
  const element = (tag, className, text) => {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text != null) el.textContent = text;
    return el;
  };
  const svg = (tag, attrs, text) => {
    const el = document.createElementNS(svgNS, tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (text != null) el.textContent = text;
    return el;
  };
  function normalizer(mapping) {
    const phrases = Object.keys(mapping).filter(key => key.length > 1).sort((a, b) => b.length - a.length);
    return value => {
      let text = String(value || '').normalize('NFKC').toLocaleLowerCase().trim();
      for (const key of phrases) text = text.replaceAll(key, mapping[key]);
      return Array.from(text, char => mapping[char] ?? char).join('');
    };
  }

  function buildModel(data, mapping, {title, pageLabels}) {
    const norm = normalizer(mapping);
    const graph = data.graph || data;
    const pages = new Map(Object.entries(data.pages || {}).map(([key, page]) =>
      [key, {label: key, note: page.t || page.note, image: page.image, marks: page.marks || []}]));
    const byId = new Map();
    const legacyNodes = new Map(), legacyEdges = new Map();
    const addMembership = (map, key, page) => {
      if (!map.has(key)) map.set(key, []);
      map.get(key).push(page);
    };
    const relationKey = (s, r, t) => JSON.stringify([s, r, t]);
    for (const [page, entry] of Object.entries(data.pages || {})) {
      for (const name of entry.n || []) addMembership(legacyNodes, name, page);
      for (const [s, r, t] of entry.e || []) addMembership(legacyEdges, relationKey(s, r, t), page);
    }
    const measurements = new Set(['錢', '兩', '分', '枚', '鍾', '盞', '升', '合', '寸', '斤', '丸', '匙'].map(norm));
    function addPage(id, number) {
      if (id && !pages.has(id)) pages.set(id, {label: pageLabels?.get(id) || (number > 0 ? '第 ' + number + ' 頁' : id), marks: []});
    }
    function sources(raw) {
      const items = Array.isArray(raw.evidences) ? [...raw.evidences] : [];
      if (raw.page && !items.length) items.push({page_id: raw.page, quote: raw.evidence || ''});
      if (!items.length) (raw.page_ids || []).forEach((id, index) =>
        items.push({page_id: id, page_no: raw.page_nos?.[index]}));
      const seen = new Set();
      return items.filter(item => item && item.page_id).filter(item => {
        addPage(item.page_id, item.page_no);
        const key = JSON.stringify(item);
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
    }
    for (const raw of graph.nodes) {
      const name = String(raw.name || raw.label || raw.id);
      const typeName = String(raw.type || '實體');
      let type = aliases.get(typeName) || typeName;
      if (['刘姓男子', '子妇', '子婦'].map(norm).includes(norm(name)) && type === '醫家') type = '醫案／患者';
      if (measurements.has(norm(name)) && ['劑量', '度量單位', '實體', '实体'].includes(type)) type = '度量單位';
      const names = Array.isArray(raw.aliases) ? raw.aliases : [raw.alias || ''];
      const spellings = new Map();
      const searchAliases = unique(names.flatMap(value => String(value).split(/[、，,；;／/]+/)).map(value => value.trim()));
      for (const variant of searchAliases) {
        const key = norm(variant);
        if (key && key !== norm(name) && !spellings.has(key)) spellings.set(key, variant);
      }
      const node = {id: String(raw.id), name, type, aliases: [...spellings.values()], note: raw.note || '',
        curated: !!raw.curated, curation_ids: unique(raw.curation_ids || []), raw_ocr_values: unique(raw.raw_ocr_values || []),
        sources: sources(raw), pages: legacyNodes.get(name) || raw.page_ids || [], edges: [], x: 0, y: 0, vx: 0, vy: 0, pinned: false, cluster: -1};
      node.key = norm(name);
      node.extra = norm([node.id, ...searchAliases, node.note].join(' '));
      byId.set(node.id, node);
    }
    const edges = [];
    for (const raw of graph.edges || graph.links) {
      const s = byId.get(String(raw.source)), t = byId.get(String(raw.target));
      if (!s || !t) continue;
      const rel = raw.rel || raw.relation || '關聯';
      const quote = raw.evidence || raw.ev || raw.quote || '';
      const pageIds = legacyEdges.get(relationKey(s.name, rel, t.name)) || raw.page_ids || [];
      const records = raw.records || [];
      const recordDoses = records.filter(record => record.dose?.value && record.dose.status === '已識別');
      const parenthetical = quote.match(/[（(]([^）)]+)[）)]/)?.[1].split(/[，,；;]/)[0] || '';
      const legacyDose = rel === '組成' && /[一二三四五六七八九十百半兩两0-9][斤兩两錢钱分厘毫枚鍾钟盞盏升合寸丸匙]/.test(parenthetical)
        ? parenthetical : '';
      const edge = {id: String(raw.id ?? 'link-' + edges.length), s, t, rel: relationNames[rel] || rel, quote,
        curated: !!raw.curated, curation_ids: unique(raw.curation_ids || []), raw_ocr_values: unique(raw.raw_ocr_values || []),
        sources: sources({...raw, page_ids: pageIds, evidences: [...(raw.evidences || []),
          ...recordDoses.flatMap(record => record.dose.evidences || []).filter(evidence => evidence.quote)]}),
        pages: pageIds,
        doses: unique([...recordDoses.map(record => record.dose.value), legacyDose]),
        conditions: unique([raw.qualifier, ...records.map(record => record.qualifier)]),
        processing: raw.processing || '', offset: 0};
      s.edges.push(edge);
      if (t !== s) t.edges.push(edge);
      edges.push(edge);
    }
    const nodes = [...byId.values()];
    const pairs = new Map();
    for (const edge of edges) {
      const key = JSON.stringify([edge.s.id, edge.t.id].sort());
      if (!pairs.has(key)) pairs.set(key, []);
      pairs.get(key).push(edge);
    }
    for (const group of pairs.values()) group.forEach((edge, index) => {
      edge.offset = (index - (group.length - 1) / 2) * 17 * (edge.s.id < edge.t.id ? 1 : -1);
    });
    const roots = clusters.map(name => nodes.find(node => node.key === norm(name) && node.type === '病證'));
    roots.forEach((node, index) => { if (node) node.cluster = index; });
    const votes = new Map(nodes.map(node => [node, roots.map(() => 0)]));
    for (const edge of edges) if (edge.rel === '所屬門類') {
      const root = edge.t.cluster >= 0 ? edge.t : edge.s;
      const member = root === edge.t ? edge.s : edge.t;
      if (roots.includes(root)) votes.get(member)[root.cluster] += 8;
    }
    for (const node of nodes) if (node.cluster < 0) {
      const scores = votes.get(node);
      if (Math.max(...scores) > 0) node.cluster = scores.indexOf(Math.max(...scores));
    }
    for (const node of nodes) if (node.cluster < 0) {
      for (const edge of node.edges) {
        const neighbor = edge.s === node ? edge.t : edge.s;
        if (neighbor.cluster >= 0 && (roots.includes(neighbor) || votes.get(neighbor)[neighbor.cluster] >= 8)) {
          votes.get(node)[neighbor.cluster]++;
        }
      }
      for (const source of node.sources) {
        const page = /^p(\d+)$/.exec(source.page_id);
        if (data.pages && page) {
          const n = Number(page[1]);
          const chapters = n <= 43 ? [0] : n === 44 ? [1] : n === 45 ? [1, 2] : n === 46 ? [2, 3] : [4];
          for (const index of chapters) votes.get(node)[index] += .5 / chapters.length;
        }
      }
      const scores = votes.get(node);
      const max = Math.max(...scores);
      if (max > 0 && scores.filter(score => score === max).length === 1) node.cluster = scores.indexOf(max);
    }
    for (const node of nodes) {
      const relatedFormulas = new Set(node.edges.map(edge => edge.s === node ? edge.t : edge.s)
        .filter(neighbor => neighbor.type === '方劑'));
      node.hub = ['度量單位','劑型用法','炮制','炮製'].includes(node.type) ||
        (node.type === '中藥' && (relatedFormulas.size >= 5 ||
          ['甘草', '炙甘草', '生薑', '薑', '大棗'].map(norm).includes(node.key)));
    }
    const marks = new Map();
    for (const owner of [...edges, ...nodes]) {
      for (const source of owner.sources) if (validBox(source.bbox)) {
        if (!marks.has(source.page_id)) marks.set(source.page_id, []);
        marks.get(source.page_id).push({bbox: source.bbox, quote: source.quote, owner});
      }
    }
    for (const id of graph.page_ids || []) addPage(id);
    return {nodes, byId, edges, pages, marks, norm, roots,
      title: title || data.book?.title || [data.meta?.book, data.meta?.juan].filter(Boolean).join(' · ') || '知識圖譜'};
  }

  function trace(node, pool, hops, protectedHubs, chain = false) {
    const nodes = new Set([node]), edges = new Set(), distances = new Map([[node, 0]]);
    const queue = [node];
    for (const current of queue) {
      const depth = distances.get(current);
      if (depth >= hops || (protectedHubs && current !== node && current.hub)) continue;
      for (const edge of current.edges) {
        if (!pool.has(edge) || (chain && edge.rel === '所屬門類')) continue;
        const next = current === edge.s ? edge.t : edge.s;
        edges.add(edge);
        nodes.add(next);
        if (!distances.has(next)) {
          distances.set(next, depth + 1);
          queue.push(next);
        }
      }
    }
    return {nodes, edges};
  }

  function pathBetween(a, b, pool) {
    const steps = new Map([[a, null]]), queue = [a];
    for (const current of queue) {
      if (current === b) break;
      for (const edge of current.edges) {
        if (!pool.has(edge)) continue;
        const next = current === edge.s ? edge.t : edge.s;
        if (steps.has(next)) continue;
        steps.set(next, {previous: current, edge});
        queue.push(next);
      }
    }
    if (!steps.has(b)) return null;
    const nodes = [b], edges = [];
    for (let step = steps.get(b); step; step = steps.get(step.previous)) {
      nodes.push(step.previous);
      edges.push(step.edge);
    }
    return {nodes: nodes.reverse(), edges: edges.reverse()};
  }

  function inferRemovedIngredients(formula, pool, norm) {
    if (formula.edges.some(edge => edge.s === formula && edge.rel === '組成')) return [];
    const lineages = formula.edges.filter(edge => edge.s === formula && edge.rel === '加減自' &&
      edge.t.type === '方劑' && pool.has(edge));
    if (lineages.length !== 1) return [];
    const origin = lineages[0];
    const text = origin.quote || origin.sources.find(source => source.quote)?.quote || '';
    const removal = /^[去除]([\p{Script=Han}]+(?:[、，,][\p{Script=Han}]+)*)[。.]?$/u.exec(text.trim());
    if (!removal) return [];
    const parentIngredients = origin.t.edges.filter(edge => edge.s === origin.t && edge.rel === '組成' && pool.has(edge));
    const ingredientsToRemove = new Set();
    for (const name of removal[1].split(/[、，,]/).map(norm)) {
      const found = unique(parentIngredients.map(edge => edge.t).filter(herb =>
        [herb.name, ...herb.aliases].map(norm).some(label =>
          label === name || label.replace(/^[生制炙炒酒煨炮煅]/, '') === name)));
      if (found.length !== 1) return [];
      ingredientsToRemove.add(found[0]);
    }
    return parentIngredients.filter(edge => !ingredientsToRemove.has(edge.t)).map(edge => ({
      id: 'inferred-' + origin.id + '-' + edge.id, s: formula, t: edge.t, rel: '組成', inferred: true,
      quote: '據' + origin.t.name + '減味推得。加減記載「' + text + '」；母方配伍「' +
        (edge.quote || edge.sources.find(source => source.quote)?.quote || edge.t.name) + '」。',
      sources: [...origin.sources, ...edge.sources], doses: [], conditions: [], offset: 0, processing: ''
    }));
  }

  function comparisons(a, b, pool, norm) {
    const groups = [[], [], []], both = [a, b];
    const entries = new Map();
    for (const [index, formula] of both.entries()) for (const edge of [...formula.edges, ...inferRemovedIngredients(formula, pool, norm)]) {
      if ((!edge.inferred && !pool.has(edge)) || edge.s !== formula || !['組成','主治'].includes(edge.rel)) continue;
      const key = edge.rel + '\u001f' + norm(edge.t.name);
      if (!entries.has(key)) entries.set(key, {node: edge.t, nodes: [], rel: edge.rel, sides: [[], []]});
      const item = entries.get(key);
      item.sides[index].push(edge);
      if (!item.nodes.includes(edge.t)) item.nodes.push(edge.t);
    }
    entries.forEach(item => groups[item.sides[0].length ? (item.sides[1].length ? 1 : 0) : 2].push(item));
    groups.forEach(group => group.sort((x, y) => x.rel === y.rel ? compareNames(x.node, y.node) : x.rel === '組成' ? -1 : 1));
    return groups;
  }


  function lineage(pool) {
    const relations = [...pool].filter(edge => ['加減自', '加減用', '所本'].includes(edge.rel) &&
      (edge.s.type === '方劑' || edge.t.type === '方劑'));
    const nodes = unique(relations.flatMap(edge => [edge.s, edge.t]));
    const family = relations.filter(edge => edge.s.type === '方劑' && edge.t.type === '方劑')
      .map(edge => ({edge, from: edge.rel === '加減用' ? edge.s : edge.t, to: edge.rel === '加減用' ? edge.t : edge.s}));
    const children = new Map(nodes.map(node => [node, []]));
    for (const {from, to} of family) children.get(from).push(to);
    const reachable = new Map(nodes.map(node => {
      const visited = new Set([node]), queue = [node];
      for (const next of queue) for (const child of children.get(next)) if (!visited.has(child)) {
        visited.add(child);
        queue.push(child);
      }
      return [node, visited];
    }));
    const group = new Map();
    for (const node of nodes) if (!group.has(node)) {
      for (const other of reachable.get(node)) if (reachable.get(other).has(node)) group.set(other, node);
    }
    const ranks = new Map(nodes.map(node => [group.get(node), 1]));
    for (let i = 0; i < ranks.size; i++) {
      let changed = false;
      for (const {from, to} of family) {
        const a = group.get(from), b = group.get(to);
        if (a !== b && ranks.get(b) <= ranks.get(a)) {
          ranks.set(b, ranks.get(a) + 1);
          changed = true;
        }
      }
      if (!changed) break;
    }
    const last = Math.max(1, ...ranks.values());
    const columns = new Map(nodes.map(node => {
      if (node.type === '方劑') return [node, ranks.get(group.get(node))];
      const asSource = relations.some(edge => edge.rel === '所本' && (edge.s === node || edge.t === node));
      return [node, asSource ? 0 : last + 1];
    }));
    return {nodes, edges: relations, family, columns, last};
  }

  function anchors(nodes) {
    const counts = clusters.map((_, i) => nodes.filter(node => node.cluster === i).length);
    const largest = Math.max(...counts);
    const spacing = Math.max(365, Math.sqrt(largest) * 47);
    return clusters.map((label, index) => {
      const angle = -Math.PI / 2 + index * 2 * Math.PI / clusters.length;
      return {label, x: Math.cos(angle) * spacing, y: Math.sin(angle) * spacing * .73,
        rx: 102 + Math.sqrt(counts[index]) * 17, ry: 86 + Math.sqrt(counts[index]) * 13,
        count: counts[index], color: clusterColors[index]};
    }).filter(anchor => anchor.count > 0);
  }

  function hash(id) {
    let result = 0;
    for (const char of id) result = (Math.imul(31, result) + char.codePointAt(0)) >>> 0;
    return result / 4294967296;
  }

  function boundsOf(nodes, guides = []) {
    if (!nodes.length) return {x: -160, y: -95, w: 320, h: 190};
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const node of nodes) {
      x0 = Math.min(x0, node.x - node.r);
      x1 = Math.max(x1, node.x + Math.min(235, node.name.length * 14) + node.r);
      y0 = Math.min(y0, node.y - node.r);
      y1 = Math.max(y1, node.y + node.r);
    }
    for (const guide of guides) {
      const {x, y, w, h} = guide;
      x0 = Math.min(x0, x); x1 = Math.max(x1, x + w);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y + h);
    }
    return {x: x0 - 42, y: y0 - 42, w: Math.max(160, x1 - x0 + 84), h: Math.max(115, y1 - y0 + 84)};
  }

  function geometry(edge, reverse) {
    const s = reverse ? edge.t : edge.s, t = reverse ? edge.s : edge.t;
    const offset = reverse ? -edge.offset : edge.offset;
    const dx = t.x - s.x, dy = t.y - s.y, length = Math.hypot(dx, dy) || 1;
    if (s === t) {
      const spread = 32 + Math.abs(offset);
      return {a: [s.x + s.r, s.y], c: [s.x + spread, s.y - spread], b: [s.x, s.y - s.r]};
    }
    const cx = (s.x + t.x) / 2 - dy * offset / length;
    const cy = (s.y + t.y) / 2 + dx * offset / length;
    const start = Math.atan2(cy - s.y, cx - s.x), end = Math.atan2(t.y - cy, t.x - cx);
    return {a: [s.x + Math.cos(start) * s.r, s.y + Math.sin(start) * s.r], c: [cx, cy],
      b: [t.x - Math.cos(end) * (t.r + 2), t.y - Math.sin(end) * (t.r + 2)]};
  }

  function quadratic({a, c, b}, t) {
    const u = 1 - t;
    return [u*u*a[0] + 2*u*t*c[0] + t*t*b[0], u*u*a[1] + 2*u*t*c[1] + t*t*b[1]];
  }

  function distanceToLine(px, py, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const t = clamp(((px - a[0])*dx + (py - a[1])*dy) / (dx*dx + dy*dy || 1), 0, 1);
    return Math.hypot(px - a[0] - t*dx, py - a[1] - t*dy);
  }

  class Explorer {
    constructor(root, data, options) {
      this.root = root;
      this.options = options;
      this.model = buildModel(data, options.mapping || {}, options);
      this.scopeLabel = options.scopeLabel || '全卷';
      this.types = [...new Set(this.model.nodes.map(node => node.type))];
      this.relations = [...new Set(this.model.edges.map(edge => edge.rel))];
      this.activeTypes = new Set(this.types.filter(type => type !== '度量單位'));
      this.activeRels = new Set(this.relations);
      this.history = [];
      this.cursor = -1;
      this.camera = {x: 0, y: 0, k: 1};
      this.mode = 'graph';
      this.selected = null;
      this.focus = null;
      this.scanRequest = 0;
      this.centerVotes = anchors(this.model.nodes);
      this.stageTitle = [this.model.title, '知識圖譜'].join(' · ');
      this.mount();
      this.resetPositions();
      this.update();
    }

    mount() {
      this.root.classList.add('kgx');
      try { this.root.dataset.theme = localStorage.getItem('knowledge-explorer-theme') === 'night' ? 'night' : 'day'; }
      catch { this.root.dataset.theme = 'day'; }
      this.root.innerHTML = `
        <header class="kgx-header">
          <div class="kgx-title"><h1 data-ref="title"></h1><button type="button" data-ref="theme">夜間墨硯</button></div>
          <div class="kgx-toolbar">
            <div class="kgx-search"><input data-ref="search" aria-label="搜尋實體" placeholder="搜尋實體、別名或編號" autocomplete="off" aria-expanded="false" role="combobox" aria-autocomplete="list"><div class="kgx-results" data-ref="results" role="listbox" hidden></div></div>
            <div class="kgx-pages" data-ref="pageFilter" role="group" aria-label="翻閱葉碼">
              <button type="button" data-ref="prevPage" aria-label="上一葉" title="上一葉">‹</button>
              <select aria-label="選擇葉碼" data-ref="page"><option value="">全卷</option></select>
              <button type="button" data-ref="nextPage" aria-label="下一葉" title="下一葉">›</button>
            </div>
            <select aria-label="圖譜視角" data-ref="mode"><option value="graph">知識圖譜</option><option value="compare">方劑對比</option><option value="path">最短語義路徑</option><option value="lineage">方劑源流</option></select>
            <select aria-label="圖譜佈局" data-ref="layout"><option value="force">力導向</option><option value="lr">辨證泳道（左 → 右）</option><option value="tb">辨證泳道（上 ↓ 下）</option></select>
            <label data-ref="chainLabel"><input type="checkbox" data-ref="chain">辨證全鏈</label>
            <select aria-label="追蹤跳數" data-ref="hops" hidden><option value="1">1 跳</option><option value="2">2 跳</option><option value="3" selected>3 跳</option></select>
            <label data-ref="hubLabel" hidden><input type="checkbox" data-ref="hubs" checked>阻隔通用樞紐</label>
            <details class="kgx-tools" data-ref="filters"><summary>篩選</summary><div>
              <strong>實體類型</strong><div class="kgx-chips" data-ref="types"></div>
              <strong>關係類型</strong><div class="kgx-chips" data-ref="relations"></div>
              <div class="kgx-actions">
                <button type="button" data-ref="allRels">全選</button><button type="button" data-ref="noRels">清空</button>
                <button type="button" data-ref="clinicalRels">辨證診療</button><button type="button" data-ref="formulaRels">方藥配伍</button>
              </div>
              <label><input type="checkbox" data-ref="labels">顯示關係標籤</label>
            </div></details>
            <button type="button" data-ref="png">PNG</button><button type="button" data-ref="svg">SVG</button>
            <button type="button" data-ref="reset">重置</button>
          </div>
          <div class="kgx-toolbar" data-ref="pairBar" hidden>
            <label>甲 <input data-ref="a" list="kgx-entities" aria-label="甲端實體" autocomplete="off"></label>
            <label>乙 <input data-ref="b" list="kgx-entities" aria-label="乙端實體" autocomplete="off"></label>
            <datalist id="kgx-entities" data-ref="entities"></datalist>
            <button type="button" data-ref="run">查看結果</button>
            <button type="button" data-ref="swap">交換甲乙</button>
          </div>
          <p class="kgx-status" data-ref="status" role="status"></p>
        </header>
        <div class="kgx-body">
          <div class="kgx-stage" data-ref="stage">
            <canvas class="kgx-canvas" data-ref="canvas" tabindex="0" aria-label="知識圖譜畫布，使用搜尋或側欄按鈕可選取圖上實體"></canvas>
            <div class="kgx-tooltip" data-ref="tip" role="tooltip" hidden></div>
            <div class="kgx-zoom">
              <button type="button" data-ref="zin" aria-label="放大">＋</button><button type="button" data-ref="zout" aria-label="縮小">−</button>
              <button type="button" data-ref="fit">全覽</button><button type="button" data-ref="pause">暫停</button>
            </div>
            <canvas class="kgx-map" data-ref="map" width="300" height="184" aria-label="小地圖，點擊移動畫布"></canvas>
          </div>
          <div class="kgx-side-wrap"><aside class="kgx-side">
            <div class="kgx-nav">
              <button type="button" data-ref="back" aria-label="返回上一節點">← 後退</button><button type="button" data-ref="forward" aria-label="前往下一節點">前進 →</button>
              <button type="button" data-ref="detailsTab" aria-pressed="true">圖譜詳情</button><button type="button" data-ref="scanTab" aria-pressed="false">古籍原圖</button>
            </div>
            <div class="kgx-detail" data-ref="detail"></div><div class="kgx-scan" data-ref="scan" hidden></div>
          </aside></div>
        </div>`;
      this.refs = Object.fromEntries([...this.root.querySelectorAll('[data-ref]')].map(el => [el.dataset.ref, el]));
      const r = this.refs;
      Explorer.serial = (Explorer.serial || 0) + 1;
      r.entities.id += '-' + Explorer.serial;
      r.a.setAttribute('list', r.entities.id); r.b.setAttribute('list', r.entities.id);
      r.title.textContent = this.stageTitle;
      r.pageFilter.hidden = this.options.showPageFilter === false;
      r.page.options[0].textContent = this.scopeLabel;
      r.theme.textContent = this.night ? '日間宣紙' : '夜間墨硯';
      this.ctx = r.canvas.getContext('2d');
      this.mctx = r.map.getContext('2d');
      [...this.model.pages].sort((a, b) => collator.compare(a[1].label, b[1].label)).forEach(([key, page]) => {
        const option = element('option', '', page.label); option.value = key; r.page.append(option);
      });
      const token = type => this.nodeColor({type});
      const makeChips = (parent, values, active, color) => {
        parent.replaceChildren(...values.map(value => {
          const btn = this.button(value, () => {
            if (active.has(value)) active.delete(value);
            else active.add(value);
            this.update();
          });
          btn.dataset.filter = value;
          if (color) btn.style.setProperty('--kg-dot', color(value));
          return btn;
        }));
      };
      makeChips(r.types, this.types, this.activeTypes, token);
      makeChips(r.relations, this.relations, this.activeRels);
      this.bind();
      this.showScanMessage('點選實體或關係的頁碼查閱掃描原圖。');
      this.resize = new ResizeObserver(() => {
        const width = r.stage.clientWidth, height = r.stage.clientHeight;
        if (!width || !height || this.width === width && this.height === height) return;
        this.width = width; this.height = height;
        this.dpr = window.devicePixelRatio || 1;
        r.canvas.width = Math.round(width * this.dpr); r.canvas.height = Math.round(height * this.dpr);
        this.fit();
      });
      this.resize.observe(r.stage);
    }

    get night() { return this.root.dataset.theme === 'night'; }
    get layout() { return this.refs.layout.value; }
    get isForce() { return this.mode === 'graph' && this.layout === 'force'; }
    get isPair() { return this.mode === 'compare' || this.mode === 'path'; }
    get scope() { return this.refs.page.value; }

    destroy() {
      this.resize.disconnect();
      cancelAnimationFrame(this.frame);
      this.scanRequest++;
      this.root.replaceChildren();
    }

    button(label, action, className = '') {
      const btn = element('button', className, label);
      btn.type = 'button';
      btn.addEventListener('click', action);
      return btn;
    }

    nodeColor(node) { return (colors[node.type] || ['#596485', '#b7c0e3'])[Number(this.night)]; }
    palette() {
      const style = getComputedStyle(this.root);
      return Object.fromEntries(['canvas', 'ink', 'muted', 'rule', 'accent', 'blue', 'panel', 'grid']
        .map(key => [key, style.getPropertyValue('--kg-' + key).trim()]));
    }


    bind() {
      const r = this.refs;
      r.theme.onclick = () => {
        this.root.dataset.theme = this.night ? 'day' : 'night';
        try { localStorage.setItem('knowledge-explorer-theme', this.root.dataset.theme); } catch {}
        r.theme.textContent = this.night ? '日間宣紙' : '夜間墨硯';
        for (const button of r.types.children) button.style.setProperty('--kg-dot', this.nodeColor({type: button.dataset.filter}));
        this.draw();
      };
      r.mode.onchange = () => {
        const wasForce = this.isForce;
        this.mode = r.mode.value;
        if (this.isForce && !wasForce) this.resetPositions();
        this.pair = null;
        r.a.value = ''; r.b.value = '';
        this.pairOptions();
        this.update();
        if (this.isPair) r.a.focus();
      };
      r.layout.onchange = () => { if (this.isForce) this.resetPositions(); this.update(); };
      for (const ref of ['page', 'chain', 'hops', 'hubs']) r[ref].onchange = () => this.update();
      r.labels.onchange = () => this.draw();
      const chooseRelations = relations => {
        this.activeRels.clear();
        relations.filter(rel => this.relations.includes(rel)).forEach(rel => this.activeRels.add(rel));
        this.update();
      };
      r.allRels.onclick = () => chooseRelations(this.relations);
      r.noRels.onclick = () => chooseRelations([]);
      r.clinicalRels.onclick = () => chooseRelations(['臨床表現','治以','主治','用方','導致','功用','主脈','傳變','禁忌']);
      r.formulaRels.onclick = () => chooseRelations(['組成','加減自','加減用','炮製','用法','劑量','剂量','所本']);
      const changePage = offset => { r.page.selectedIndex += offset; this.update(); };
      r.prevPage.onclick = () => changePage(-1);
      r.nextPage.onclick = () => changePage(1);
      r.run.onclick = () => this.runPair();
      r.swap.onclick = () => { [r.a.value, r.b.value] = [r.b.value, r.a.value]; this.runPair(); };
      for (const input of [r.a, r.b]) input.onkeydown = event => { if (event.key === 'Enter') this.runPair(); };
      r.reset.onclick = () => {
        r.mode.value = 'graph'; r.page.value = ''; r.layout.value = 'force'; r.chain.checked = false;
        r.hops.value = '3'; r.hubs.checked = true; r.labels.checked = false;
        r.search.value = ''; this.hideResults();
        r.filters.open = false;
        this.mode = 'graph'; this.history = []; this.cursor = -1; this.pair = null; this.selected = null;
        this.focus = null; this.hover = null; this.paused = false; this.note = '';
        this.activeTypes.clear(); this.types.filter(type => type !== '度量單位').forEach(type => this.activeTypes.add(type));
        this.relations.forEach(rel => this.activeRels.add(rel));
        this.showScanMessage('點選實體或關係的頁碼查閱掃描原圖。'); this.showSide(false);
        this.resetPositions(); this.update();
      };
      r.back.onclick = () => this.stepHistory(-1);
      r.forward.onclick = () => this.stepHistory(1);
      r.detailsTab.onclick = () => this.showSide(false);
      r.scanTab.onclick = () => this.showSide(true);
      r.zin.onclick = () => this.zoom(1.25);
      r.zout.onclick = () => this.zoom(.8);
      r.fit.onclick = () => this.fit();
      r.pause.onclick = () => {
        this.paused = !this.paused;
        r.pause.textContent = this.paused ? '繼續' : '暫停';
        this.animate();
      };
      r.png.onclick = () => this.exportGraph('png');
      r.svg.onclick = () => this.exportGraph('svg');

      r.search.oninput = () => this.search();
      r.search.onblur = event => { if (!r.results.contains(event.relatedTarget)) this.hideResults(); };
      r.search.onfocus = () => { if (r.search.value) this.search(); };
      r.search.onkeydown = event => {
        const items = [...r.results.children].filter(el => el.tagName === 'BUTTON');
        if (event.key === 'Escape') this.hideResults();
        if (event.key === 'Enter' && items.length) { event.preventDefault(); items[0].click(); }
        if (event.key === 'ArrowDown' && items.length) { event.preventDefault(); items[0].focus(); }
      };
      r.results.onkeydown = event => {
        const el = document.activeElement;
        if (event.key === 'Escape') { r.search.focus(); this.hideResults(); }
        if (event.key === 'ArrowDown') { event.preventDefault(); el.nextElementSibling?.focus(); }
        if (event.key === 'ArrowUp') { event.preventDefault(); (el.previousElementSibling || r.search).focus(); }
      };
      r.results.onfocusout = event => {
        if (event.relatedTarget !== r.search && !r.results.contains(event.relatedTarget)) this.hideResults();
      };

      const canvas = r.canvas;
      canvas.addEventListener('pointerdown', event => {
        if (event.button !== 0) return;
        const [x, y] = this.pointer(event);
        this.gesture = {node: this.hit(x, y, true), x, y, camera: {...this.camera}, moved: false};
        canvas.setPointerCapture(event.pointerId);
        canvas.classList.add('is-dragging');
      });
      canvas.addEventListener('pointermove', event => {
        const [x, y] = this.pointer(event);
        if (!this.gesture) {
          this.hover = this.hit(x, y);
          canvas.style.cursor = this.hover ? 'pointer' : 'grab';
          this.tooltip(this.hover, x, y);
          this.draw();
          return;
        }
        const {node, x: startX, y: startY, camera} = this.gesture;
        if (Math.hypot(x - startX, y - startY) > 4) this.gesture.moved = true;
        if (!this.gesture.moved) return;
        this.tooltip(null);
        if (node && this.isForce) {
          [node.x, node.y] = this.world(x, y);
          node.vx = 0; node.vy = 0; node.pinned = true;
        } else {
          this.camera.x = camera.x + x - startX; this.camera.y = camera.y + y - startY;
        }
        this.draw();
      });
      const release = event => {
        const gesture = this.gesture;
        this.gesture = null;
        canvas.classList.remove('is-dragging');
        if (!gesture || gesture.moved || event.type === 'pointercancel') return;
        const target = this.hit(...this.pointer(event));
        if (target?.s) this.selectEdge(target);
        else if (target) this.selectNode(target);
        else {
          this.selected = null;
          this.updateView(false);
          this.renderDetails();
        }
      };
      canvas.addEventListener('pointerup', release);
      canvas.addEventListener('pointercancel', release);
      canvas.addEventListener('pointerleave', () => { this.hover = null; this.tooltip(null); this.draw(); });
      canvas.addEventListener('dblclick', event => {
        const node = this.hit(...this.pointer(event), true);
        if (node && this.mode === 'graph') this.toggleFocus(node);
      });
      canvas.addEventListener('wheel', event => {
        event.preventDefault();
        this.zoom(event.deltaY < 0 ? 1.15 : .87, ...this.pointer(event));
      }, {passive: false});
      canvas.addEventListener('keydown', event => {
        if (event.key === '+' || event.key === '=') this.zoom(1.25);
        if (event.key === '-') this.zoom(.8);
        if (event.key === '0') this.fit();
      });
      const mapPan = event => {
        if (!this.mapViewport) return;
        const rect = r.map.getBoundingClientRect();
        const {k, x, y} = this.mapViewport;
        const [px, py] = [(event.clientX - rect.left) * r.map.width / rect.width, (event.clientY - rect.top) * r.map.height / rect.height];
        this.camera.x = this.width / 2 - (px - x) / k * this.camera.k;
        this.camera.y = this.height / 2 - (py - y) / k * this.camera.k;
        this.draw();
      };
      r.map.onpointerdown = event => { r.map.setPointerCapture(event.pointerId); mapPan(event); };
      r.map.onpointermove = event => { if (r.map.hasPointerCapture(event.pointerId)) mapPan(event); };
    }

    search() {
      const r = this.refs, term = this.model.norm(r.search.value);
      if (!term) { this.hideResults(); return; }
      const ranked = this.model.nodes.map(node =>
        [node, node.key === term ? 0 : node.key.startsWith(term) ? 1 : node.key.includes(term) ? 2 : node.extra.includes(term) ? 3 : 4]);
      const items = ranked.filter(([, rank]) => rank < 4).sort((a, b) => a[1] - b[1] || compareNames(a[0], b[0])).slice(0, 15);
      r.results.replaceChildren(...items.map(([node]) => {
        const button = this.button(node.name, () => {
          r.search.value = '';
          this.hideResults();
          if (this.isPair && ![...this.pairNames.values()].includes(node)) {
            this.note = '方劑對比請選擇方劑。'; this.status(); return;
          }
          this.jump(node);
        });
        button.append(element('small', 'kgx-muted', node.type));
        return button;
      }));
      if (!items.length) r.results.append(element('div', 'kgx-muted', '沒有符合的實體'));
      r.results.hidden = false; r.search.setAttribute('aria-expanded', 'true');
    }

    hideResults() {
      this.refs.results.hidden = true;
      this.refs.search.setAttribute('aria-expanded', 'false');
    }

    pairOptions() {
      const eligible = this.model.nodes.filter(node => this.mode !== 'compare' || node.type === '方劑');
      const frequencies = new Map();
      eligible.forEach(node => frequencies.set(node.key, (frequencies.get(node.key) || 0) + 1));
      this.pairNames = new Map(eligible.sort(compareNames).map(node =>
        [frequencies.get(node.key) > 1 ? node.name + ' · ' + node.type + ' · ' + node.id : node.name, node]));
      this.refs.entities.replaceChildren(...[...this.pairNames].map(([name, node]) => {
        const option = element('option'); option.value = name; option.label = node.type; return option;
      }));
    }

    runPair() {
      const find = input => {
        const term = this.model.norm(input.value);
        const nodes = [...this.pairNames.values()];
        const direct = this.pairNames.get(input.value.trim()) || nodes.find(node => node.id === input.value.trim());
        if (direct) return direct;
        const matches = nodes.filter(node => [node.key, ...node.aliases.map(this.model.norm)].includes(term));
        return matches.length === 1 ? matches[0] : null;
      };
      const a = find(this.refs.a), b = find(this.refs.b);
      if (!a || !b || a === b) {
        this.note = '請從建議清單選擇兩個不同的' + (this.mode === 'compare' ? '方劑。' : '實體。');
        this.status();
        return;
      }
      this.pair = [a, b];
      this.selected = null;
      this.showSide(false);
      this.update();
    }

    jump(node, history = true) {
      if (!this.isPair && this.mode !== 'graph' && !this.visibleNodes.includes(node)) {
        this.refs.mode.value = 'graph'; this.mode = 'graph';
      }
      if (this.isPair && history && !this.visibleNodes.includes(node)) {
        const value = [...this.pairNames].find(([, item]) => item === node)?.[0];
        if (value) {
          const input = !this.refs.a.value || this.refs.b.value ? this.refs.a : this.refs.b;
          if (input === this.refs.a && this.refs.b.value) this.refs.b.value = '';
          input.value = value;
          if (this.refs.a.value && this.refs.b.value) this.runPair();
          else this.refs.b.focus();
          return;
        }
      }
      this.activeTypes.add(node.type);
      if (this.scope && !this.onPage(node)) this.refs.page.value = '';
      if (this.focus && !this.visibleNodes.includes(node)) this.focus = null;
      this.selectNode(node, history, true);
      if (this.visibleNodes.includes(node) && this.width) {
        if (!this.focus && !(this.refs.chain.checked && !this.isForce)) {
          const k = clamp(Math.max(this.camera.k, .95), .04, 6);
          this.camera = {x: this.width / 2 - node.x * k, y: this.height / 2 - node.y * k, k};
        }
        this.draw();
      }
    }

    selectNode(node, history = true, fit = false) {
      if (history && this.history[this.cursor] !== node.id) {
        this.history.splice(this.cursor + 1);
        this.history.push(node.id);
        this.cursor = this.history.length - 1;
      }
      this.selected = node;
      this.showSide(false);
      this.update(fit || (this.mode === 'graph' && this.refs.chain.checked && !this.isForce));
    }

    selectEdge(edge) {
      this.selected = edge;
      this.showSide(false);
      this.draw();
      this.renderDetails();
    }

    stepHistory(direction) {
      const onNode = this.selected === this.model.byId.get(this.history[this.cursor]);
      const target = this.cursor + (direction < 0 && !onNode ? 0 : direction);
      if (target < 0 || target >= this.history.length) return;
      this.cursor = target;
      if (this.isPair && !this.visibleNodes.includes(this.model.byId.get(this.history[target]))) {
        this.refs.mode.value = 'graph'; this.mode = 'graph';
      }
      this.jump(this.model.byId.get(this.history[target]), false);
    }

    toggleFocus(node) {
      this.focus = this.focus === node ? null : node;
      this.update();
    }

    onPage(item) {
      return item.pages.includes(this.scope) || item.sources.some(source => source.page_id === this.scope);
    }

    base() {
      const nodes = this.model.nodes.filter(node => this.activeTypes.has(node.type) && (!this.scope || this.onPage(node)));
      const nodeSet = new Set(nodes);
      const edges = this.model.edges.filter(edge => this.activeRels.has(edge.rel) && (!this.scope || this.onPage(edge)));
      for (const edge of edges) for (const node of [edge.s, edge.t]) if (this.activeTypes.has(node.type) && !nodeSet.has(node)) {
        nodeSet.add(node); nodes.push(node);
      }
      return {nodes, edges: new Set(edges.filter(edge => nodeSet.has(edge.s) && nodeSet.has(edge.t)))};
    }

    update(fit = true) {
      this.note = '';
      this.updateView(fit);
      this.renderDetails();
    }

    updateView(fit) {
      const r = this.refs;
      this.hover = null;
      this.tooltip(null);
      r.pairBar.hidden = !this.isPair;
      r.prevPage.hidden = r.nextPage.hidden = r.page.options.length <= 1;
      r.prevPage.disabled = r.page.selectedIndex === 0;
      r.nextPage.disabled = r.page.selectedIndex >= r.page.options.length - 1;
      r.layout.hidden = this.mode !== 'graph';
      r.chainLabel.hidden = this.mode !== 'graph';
      r.hops.hidden = r.hubLabel.hidden = this.mode !== 'graph' || !r.chain.checked;
      r.pause.hidden = !this.isForce;
      r.pause.textContent = this.paused ? '繼續' : '暫停';
      for (const [el, active] of [[r.types, this.activeTypes], [r.relations, this.activeRels]]) {
        for (const button of el.children) button.setAttribute('aria-pressed', active.has(button.dataset.filter));
      }
      const base = this.base();
      const selectedNode = this.selected && !this.selected.s ? this.selected : null;
      if (this.selected && (this.selected.s ? !base.edges.has(this.selected) : !base.nodes.includes(selectedNode))) this.selected = null;
      if (this.focus && !base.nodes.includes(this.focus)) this.focus = null;
      this.baseNodes = base.nodes;
      this.baseEdges = base.edges;
      this.visibleNodes = base.nodes;
      this.visibleEdges = [...base.edges];
      this.emphasis = null;
      this.reverse = new Set();
      this.contextEdges = new Set();
      this.guides = [];
      this.groups = null;
      this.path = null;
      this.lineage = null;
      this.activeAnchors = [];
      this.sideColors = new Map();
      if (this.mode === 'graph') {
        const focus = this.focus || selectedNode || this.lastTraceRoot;
        const root = this.focus || (r.chain.checked ? focus : null);
        if (!r.chain.checked) this.lastTraceRoot = null;
        if (root && base.nodes.includes(root)) {
          this.lastTraceRoot = root;
          const result = trace(root, base.edges, r.chain.checked ? Number(r.hops.value) : 1,
            r.chain.checked && r.hubs.checked, r.chain.checked);
          if (this.focus || !this.isForce) {
            this.visibleNodes = [...result.nodes];
            this.visibleEdges = [...result.edges];
          } else this.emphasis = result;
        } else if (selectedNode && base.nodes.includes(selectedNode)) {
          this.emphasis = trace(selectedNode, base.edges, 1, false);
        }
        if (!this.isForce) this.arrangeClinical();
        else if (!this.scope && !this.focus) this.activeAnchors = this.centerVotes;
      } else if (this.mode === 'lineage') {
        this.lineage = lineage(base.edges);
        this.visibleNodes = this.lineage.nodes;
        this.visibleEdges = this.lineage.edges;
        this.arrangeLineage();
      } else {
        this.visibleNodes = []; this.visibleEdges = [];
        if (this.pair) {
          const [a, b] = this.pair;
          if (this.mode === 'compare') this.arrangeComparison(a, b, base.edges);
          else this.arrangePath(a, b, base.edges);
        }
      }
      if (this.selected && (this.selected.s ? !this.visibleEdges.includes(this.selected) : !this.visibleNodes.includes(this.selected))) this.selected = null;
      const counts = new Map(this.visibleNodes.map(node => [node, 0]));
      for (const edge of this.visibleEdges) {
        counts.set(edge.s, counts.get(edge.s) + 1); counts.set(edge.t, counts.get(edge.t) + 1);
      }
      for (const node of this.visibleNodes) {
        node.degree = counts.get(node);
        node.r = this.isForce ? clamp(4.1 + Math.sqrt(node.degree) * 1.1, 4, 13) : 6.5;
        if (this.lineage && node.type !== '方劑') node.r = 5;
      }
      this.heat = this.isForce && fit ? .84 : this.heat;
      this.status();
      r.png.disabled = r.svg.disabled = !this.visibleNodes.length;
      if (fit && this.width) this.fit();
      else this.draw();
      this.animate();
    }

    status() {
      const context = this.scope ? this.model.pages.get(this.scope) : null;
      const count = this.visibleNodes.length + ' 實體 · ' + this.visibleEdges.length + ' 關係';
      const focus = this.focus && this.mode === 'graph' ? '局部子圖 · ' + this.focus.name : '';
      const order = this.mode === 'graph' && !this.isForce ? '箭頭依辨證順序排列，原關係方向見詳情' : '';
      this.refs.status.textContent = this.note || [context?.note || context?.label || this.scopeLabel, count, focus, order].filter(Boolean).join('　｜　');
    }


    resetPositions() {
      const anchorFor = new Map(this.centerVotes.map(anchor => [anchor.label, anchor]));
      this.model.nodes.forEach((node, index) => {
        const anchor = anchorFor.get(clusters[node.cluster]);
        const angle = index * 2.399963;
        const radius = .28 + .74 * Math.sqrt(hash(node.id + 'radius'));
        const spread = Math.max(165, Math.sqrt(this.model.nodes.length) * 11);
        node.x = (anchor?.x || 0) + Math.cos(angle) * (anchor?.rx || spread) * radius;
        node.y = (anchor?.y || 0) + Math.sin(angle) * (anchor?.ry || spread) * radius;
        node.vx = 0; node.vy = 0; node.pinned = false;
      });
    }

    arrangeClinical() {
      const direction = this.layout;
      const groups = lanes.map((_, i) => this.visibleNodes.filter(node => (clinicalLane.get(node.type) ?? 5) === i));
      const rows = Math.max(4, Math.min(17, Math.max(...groups.map(group => group.length))));
      const stepX = direction === 'tb' ? 149 : 183;
      const stepY = direction === 'tb' ? 39 : 35;
      let offset = 0;
      groups.forEach((group, i) => {
        if (i === 5 && !group.length) return;
        group.sort(compareNames);
        if (direction === 'lr') {
          const columns = Math.max(1, Math.ceil(group.length / rows));
          const width = columns * stepX + 14, height = rows * stepY + 33;
          this.guides.push({x: offset, y: 0, w: width, h: height, label: lanes[i]});
          group.forEach((node, index) => {
            node.x = offset + 25 + Math.floor(index / rows) * stepX;
            node.y = 48 + index % rows * stepY;
          });
          offset += width + 12;
        } else {
          const perRow = Math.max(3, Math.min(8, Math.ceil(Math.sqrt(Math.max(...groups.map(g => g.length))) * 1.3)));
          const width = perRow * stepX + 22, height = 42 + Math.max(1, Math.ceil(group.length / perRow)) * stepY;
          this.guides.push({x: 0, y: offset, w: width, h: height, label: lanes[i]});
          group.forEach((node, index) => {
            node.x = 23 + index % perRow * stepX;
            node.y = offset + 47 + Math.floor(index / perRow) * stepY;
          });
          offset += height + 9;
        }
      });
      for (const edge of this.visibleEdges) {
        const s = clinicalLane.get(edge.s.type), t = clinicalLane.get(edge.t.type);
        if (s != null && t != null && s > t) this.reverse.add(edge);
        if (s == null || t == null || s === t) this.contextEdges.add(edge);
      }
    }

    arrangeLineage() {
      const {nodes, edges, family, columns, last} = this.lineage;
      const count = Math.max(3, ...Array.from({length: last + 2}, (_, i) => nodes.filter(node => columns.get(node) === i).length));
      for (let i = 0; i <= last + 1; i++) {
        const layer = nodes.filter(node => columns.get(node) === i).sort(compareNames);
        if (!layer.length) continue;
        const label = i === 0 ? '醫家・典籍' : i === last + 1 ? '條件加減' : i === 1 ? '母方／有源流記載的方劑' : '衍生方 · 第 ' + (i - 1) + ' 層';
        this.guides.push({x: i * 265, y: 0, w: 252, h: 42 + count * 33, label});
        layer.forEach((node, index) => { node.x = i * 265 + 21; node.y = 44 + 33 * index; });
      }
      for (const {edge, from} of family) if (from !== edge.s) this.reverse.add(edge);
      for (const edge of edges) if (edge.rel === '所本' && edge.s.type === '方劑' && edge.t.type !== '方劑') this.reverse.add(edge);
      if (!nodes.length) this.note = '目前篩選範圍沒有方劑源流關係。';
    }

    arrangeComparison(a, b, pool) {
      const groups = comparisons(a, b, pool, this.model.norm);
      this.groups = groups;
      const max = Math.max(3, ...groups.map(group => group.length));
      const columnWidth = 240;
      this.visibleNodes = [a, b];
      this.visibleEdges = [];
      [a, b].forEach((node, i) => { node.x = i * 2 * columnWidth + 29; node.y = 44; this.sideColors.set(node, i * 2); });
      groups.forEach((group, i) => {
        this.guides.push({x: i * columnWidth, y: 0, w: columnWidth - 10, h: 100 + max * 35,
          label: ['甲方獨有', '兩方共有', '乙方獨有'][i]});
        group.forEach((item, j) => {
          item.nodes.forEach(node => {
            if (!this.visibleNodes.includes(node)) this.visibleNodes.push(node);
            this.sideColors.set(node, i);
            node.x = i * columnWidth + 29;
            node.y = 89 + j * 35;
          });
          this.visibleEdges.push(...item.sides.flat());
        });
      });
      this.visibleEdges = unique(this.visibleEdges);
      this.note = a.name + ' ／ ' + b.name + '　｜　共有 ' + groups[1].length + ' 項 · 甲方獨有 ' + groups[0].length + ' 項 · 乙方獨有 ' + groups[2].length + ' 項';
    }

    arrangePath(a, b, pool) {
      const path = pathBetween(a, b, pool);
      this.path = path;
      if (!path) { this.note = a.name + ' 與 ' + b.name + ' 在目前篩選範圍無相通路徑。'; return; }
      this.visibleNodes = path.nodes;
      this.visibleEdges = path.edges;
      path.nodes.forEach((node, index) => { node.x = index * 185; node.y = 55 + (index % 2) * 55; });
      this.note = a.name + ' ↔ ' + b.name + '　｜　' + path.edges.length + ' 跳';
    }

    animate() {
      if (!this.isForce || this.paused || this.heat < .025 || this.frame) return;
      this.frame = requestAnimationFrame(() => {
        this.frame = null;
        if (!this.isForce || this.paused) return;
        this.forceStep();
        this.draw();
        this.animate();
      });
    }

    forceStep() {
      const nodes = this.visibleNodes, heat = this.heat;
      this.heat *= .977;
      const cell = 155, bins = new Map();
      const key = (x, y) => x + ':' + y;
      for (const node of nodes) {
        const x = Math.floor(node.x / cell), y = Math.floor(node.y / cell);
        const k = key(x, y);
        if (!bins.has(k)) bins.set(k, []);
        bins.get(k).push(node);
      }
      for (const node of nodes) {
        if (node.pinned) continue;
        const x = Math.floor(node.x / cell), y = Math.floor(node.y / cell);
        for (let col = x - 1; col <= x + 1; col++) for (let row = y - 1; row <= y + 1; row++) {
          for (const other of bins.get(key(col, row)) || []) {
            if (other === node) continue;
            let dx = node.x - other.x, dy = node.y - other.y;
            if (!dx && !dy) dx = node.id < other.id ? -1 : 1;
            const d2 = dx*dx + dy*dy;
            if (d2 >= cell*cell) continue;
            const force = Math.min(12, 1850 / Math.max(d2, 1)) * heat / Math.sqrt(d2);
            node.vx += dx * force; node.vy += dy * force;
          }
        }
        const anchor = this.activeAnchors.find(item => item.label === clusters[node.cluster]);
        const gravity = anchor ? .010 : this.activeAnchors.length ? .0018 : .0045;
        node.vx += ((anchor?.x || 0) - node.x) * gravity * heat;
        node.vy += ((anchor?.y || 0) - node.y) * gravity * heat;
      }
      for (const edge of this.visibleEdges) {
        const {s, t} = edge, dx = t.x - s.x, dy = t.y - s.y, distance = Math.hypot(dx, dy) || 1;
        const cross = this.activeAnchors.length && s.cluster >= 0 && t.cluster >= 0 && s.cluster !== t.cluster;
        const target = cross ? 420 : edge.rel === '組成' ? 72 : 105;
        const f = (distance - target) * (cross ? .0017 : .014) * heat / distance;
        if (!s.pinned) { s.vx += dx * f; s.vy += dy * f; }
        if (!t.pinned) { t.vx -= dx * f; t.vy -= dy * f; }
      }
      for (const node of nodes) if (!node.pinned) {
        node.vx = clamp(node.vx * .76, -20, 20); node.vy = clamp(node.vy * .76, -20, 20);
        node.x += node.vx; node.y += node.vy;
      }
    }

    world(x, y) { return [(x - this.camera.x) / this.camera.k, (y - this.camera.y) / this.camera.k]; }

    pointer(event) {
      const rect = this.refs.canvas.getBoundingClientRect();
      return [event.clientX - rect.left, event.clientY - rect.top];
    }

    graphBounds(nodes = this.visibleNodes) {
      const clusterGuides = this.activeAnchors.map(anchor =>
        ({x: anchor.x - anchor.rx, y: anchor.y - anchor.ry, w: anchor.rx * 2, h: anchor.ry * 2}));
      return boundsOf(nodes, [...this.guides, ...clusterGuides]);
    }

    fit() {
      if (!this.width || !this.height) return;
      const {x, y, w, h} = this.graphBounds();
      const k = clamp(Math.min((this.width - 36) / w, (this.height - 28) / h), .035, 2);
      this.camera = {x: this.width / 2 - (x + w / 2) * k, y: this.height / 2 - (y + h / 2) * k, k};
      this.draw();
    }

    zoom(factor, x = this.width / 2, y = this.height / 2) {
      const [wx, wy] = this.world(x, y);
      const k = clamp(this.camera.k * factor, .035, 6);
      this.camera = {x: x - wx * k, y: y - wy * k, k};
      this.draw();
    }

    hit(x, y, onlyNodes = false) {
      const [px, py] = this.world(x, y), k = this.camera.k;
      let closest = null, distance = Infinity;
      for (const node of this.visibleNodes) {
        const d = Math.hypot(px - node.x, py - node.y);
        if (d < distance && d * k <= Math.max(7, node.r * k + 3)) { closest = node; distance = d; }
      }
      if (closest) return closest;
      for (const item of this.labelHits || []) if (px >= item.x && py >= item.y && px <= item.x + item.w && py <= item.y + item.h) return item.node;
      if (onlyNodes) return null;
      distance = 6 / k;
      for (const edge of this.visibleEdges) {
        const geo = geometry(edge, this.reverse.has(edge));
        const [a, c, b] = [geo.a, geo.c, geo.b];
        if (px < Math.min(a[0], b[0], c[0]) - distance || px > Math.max(a[0], b[0], c[0]) + distance ||
          py < Math.min(a[1], b[1], c[1]) - distance || py > Math.max(a[1], b[1], c[1]) + distance) continue;
        let start = a;
        for (let i = 1; i <= 12; i++) {
          const next = quadratic(geo, i / 12), d = distanceToLine(px, py, start, next);
          if (d < distance) { closest = edge; distance = d; }
          start = next;
        }
      }
      return closest;
    }

    tooltip(item, x, y) {
      const tip = this.refs.tip;
      tip.hidden = !item;
      if (!item) return;
      if (item.s) {
        const quote = item.quote || item.sources.find(source => source.quote)?.quote || '';
        tip.textContent = item.s.name + ' → ' + item.rel + ' → ' + item.t.name +
          '\n' + (quote || '暫無引文') + (item.conditions.length ? '\n' + item.conditions.join('；') : '');
      } else tip.textContent = item.name + ' · ' + item.type;
      const width = tip.offsetWidth, height = tip.offsetHeight;
      tip.style.left = clamp(x + 12, 2, Math.max(2, this.width - width - 4)) + 'px';
      tip.style.top = clamp(y - height - 7, 2, Math.max(2, this.height - height - 4)) + 'px';
    }


    paintScene(target, nodes, edges, scale, exporting = false) {
      const p = this.palette(), night = Number(this.night);
      const compact = nodes.length < 65;
      const dimmed = exporting ? null : this.emphasis;
      const selectedEdge = this.selected?.s ? this.selected : null;
      const selectedNode = this.selected && !selectedEdge ? this.selected : null;
      const hoverEdge = this.hover?.s ? this.hover : null;
      const drawText = (label, x, y, fill, size, weight = 400, opacity = 1) =>
        target('text', {x, y, fill, 'font-size': size, 'font-weight': weight, opacity}, label);
      const region = (x, y, w, h, label, tone) => {
        target('rect', {x,y,width:w,height:h,rx:7,fill:tone,stroke:tone,opacity:.12,'stroke-width':1.5});
        drawText(label, x + 13, y + 22, tone, 15, 700);
      };
      if (!exporting || nodes === this.visibleNodes) {
        for (const anchor of this.activeAnchors) {
          const tone = anchor.color[night];
          target('ellipse', {cx:anchor.x,cy:anchor.y,rx:anchor.rx,ry:anchor.ry,fill:tone,stroke:tone,opacity:.095,'stroke-width':2});
          target('ellipse', {cx:anchor.x,cy:anchor.y,rx:anchor.rx,ry:anchor.ry,fill:'none',stroke:tone,opacity:.21,'stroke-width':2});
          drawText(anchor.label, anchor.x - anchor.rx * .72, anchor.y - anchor.ry * .54, tone, 56, 700, .42);
        }
        for (const guide of this.guides) {
          const colors = this.night ? ['#7bbcf4', '#f1c875', '#f29283'] : ['#285f8c', '#8b620e', '#9b3e33'];
          const tone = this.mode === 'compare' ? colors[this.guides.indexOf(guide)] : p.blue;
          region(guide.x, guide.y, guide.w, guide.h, guide.label, tone);
        }
      }
      const alwaysEdgeLabels = this.mode === 'path' || this.mode === 'lineage' && edges.length <= 28;
      const edgeLabels = [];
      for (const edge of edges) {
        const highlight = edge === selectedEdge || edge === hoverEdge;
        const strong = highlight || dimmed?.edges.has(edge);
        const faded = selectedEdge ? !highlight : dimmed ? !strong : false;
        const {a, c, b} = geometry(edge, this.reverse.has(edge));
        const tone = highlight ? p.accent : this.mode === 'compare' ? this.paintNodeColor(edge.t) :
          this.mode === 'path' || strong ? p.blue : p.muted;
        const opacity = faded ? .13 : strong ? .97 : compact ? .57 : this.night ? .35 : .30;
        target('path', {d:'M '+a.join(' ')+' Q '+c.join(' ')+' '+b.join(' '),fill:'none',
          stroke:tone,opacity,'stroke-dasharray':edge.inferred || this.contextEdges.has(edge) ? '5 4' : 'none',
          'stroke-width':highlight ? 3/Math.max(scale,.45) : strong ? 1.8 : 1.15});
        if (strong || !faded && !this.contextEdges.has(edge) && (compact || !this.isForce || scale > .95)) {
          const angle = Math.atan2(b[1]-c[1], b[0]-c[0]), size = strong ? 8 : 6;
          const pivot = (spread) => [b[0]-Math.cos(angle+spread)*size, b[1]-Math.sin(angle+spread)*size];
          target('path', {d:'M '+b.join(' ')+' L '+pivot(.51).join(' ')+' L '+pivot(-.51).join(' ')+' Z',fill:tone,opacity});
        }
        if (highlight || !faded && (alwaysEdgeLabels || this.refs.labels.checked)) {
          const [x, y] = quadratic({a,c,b}, .53);
          const excerpt = this.mode === 'lineage' && ['加減自', '加減用'].includes(edge.rel) ?
            edge.quote || edge.conditions[0] || '' : '';
          const label = excerpt.length > 16 ? excerpt.slice(0, 15) + '…' : excerpt || (edge.inferred ? '組成（推得）' : edge.rel);
          const size = 11, w = this.measureLabel(label, size, 600) + 7;
          edgeLabels.push({x, y, tone, label, size, w});
        }
      }
      for (const item of edgeLabels) {
        target('rect', {x:item.x - item.w / 2,y:item.y - 11,width:item.w,height:15,rx:4,fill:p.canvas,opacity:.93});
        drawText(item.label, item.x - item.w / 2 + 3.5, item.y, item.tone, item.size, 600);
      }
      const placed = [], seenNames = new Set();
      const ordered = [...nodes].sort((a, b) => Number(b === selectedNode) - Number(a === selectedNode) ||
        Number(Boolean(dimmed?.nodes.has(b))) - Number(Boolean(dimmed?.nodes.has(a))) || b.degree - a.degree);
      if (!exporting) this.labelHits = [];
      for (const node of nodes) {
        const active = node === selectedNode || node === this.hover || selectedEdge && (selectedEdge.s === node || selectedEdge.t === node);
        const opacity = dimmed && !dimmed.nodes.has(node) && !active ? .29 : 1;
        target('circle', {cx:node.x,cy:node.y,r:node.r,fill:this.paintNodeColor(node),stroke:active ? p.accent : p.canvas,
          'stroke-width':active ? 2.7 : .8,opacity});
        if (node.pinned && this.isForce) target('circle', {cx:node.x,cy:node.y,r:2,fill:p.canvas,opacity});
      }
      for (const node of ordered) {
        const active = node === selectedNode || node === this.hover || selectedEdge && (selectedEdge.s === node || selectedEdge.t === node);
        if (this.isForce && !exporting && !compact && !active && !dimmed?.nodes.has(node) &&
          (scale < .31 ? node.degree < 13 : scale < .65 ? node.degree < 7 : node.degree < 2)) continue;
        const color = active ? p.accent : p.ink;
        const size = this.isForce ? clamp(12 / Math.max(scale, .42), 9, 18) : 13;
        const x = node.x + node.r + 4, y = node.y + size * .32;
        const width = this.measureLabel(node.name, size, active ? 700 : 500);
        if (this.mode === 'compare') {
          const key = node.x + ':' + node.y + ':' + node.key;
          if (seenNames.has(key)) continue;
          seenNames.add(key);
        }
        const box = {x,y:y-size,w:width,h:size+3,node};
        if (this.isForce && !active && placed.some(other => box.x < other.x + other.w + 3 && box.x + box.w + 3 > other.x &&
          box.y < other.y + other.h && box.y + box.h > other.y)) continue;
        placed.push(box);
        drawText(node.name, x, y, color, size, active ? 700 : 500, dimmed && !dimmed.nodes.has(node) && !active ? .4 : 1);
      }
      if (!exporting) this.labelHits = placed;
    }

    paintNodeColor(node) {
      if (!this.sideColors.has(node)) return this.nodeColor(node);
      const sides = this.night ? ['#7bbcf4', '#f1c875', '#f29283'] : ['#285f8c', '#8b620e', '#9b3e33'];
      return sides[this.sideColors.get(node)];
    }

    measureLabel(text, size, weight) {
      const font = weight + ' ' + size + 'px "Microsoft JhengHei", "Microsoft YaHei", sans-serif';
      if (this.ctx.font !== font) this.ctx.font = font;
      return this.ctx.measureText(text).width;
    }

    canvasPaint(tag, a, text) {
      const ctx = this.ctx;
      ctx.globalAlpha = a.opacity ?? 1;
      ctx.beginPath();
      if (tag === 'text') {
        this.measureLabel(text, a['font-size'], a['font-weight']);
        ctx.fillStyle = a.fill;
        ctx.fillText(text, a.x, a.y);
        return;
      }
      if (tag === 'rect') ctx.roundRect(a.x, a.y, a.width, a.height, a.rx ?? 0);
      if (tag === 'circle') ctx.arc(a.cx, a.cy, a.r, 0, Math.PI * 2);
      if (tag === 'ellipse') ctx.ellipse(a.cx, a.cy, a.rx, a.ry, 0, 0, Math.PI * 2);
      const shape = tag === 'path' ? new Path2D(a.d) : null;
      if (a.fill && a.fill !== 'none') { ctx.fillStyle = a.fill; if (shape) ctx.fill(shape); else ctx.fill(); }
      if (a.stroke) {
        ctx.strokeStyle = a.stroke; ctx.lineWidth = a['stroke-width'];
        if (a['stroke-dasharray'] === '5 4') ctx.setLineDash([5, 4]);
        if (shape) ctx.stroke(shape); else ctx.stroke();
        if (a['stroke-dasharray'] === '5 4') ctx.setLineDash([]);
      }
    }

    draw() {
      if (!this.width || !this.height || !this.visibleNodes) return;
      const ctx = this.ctx, {x,y,k} = this.camera, p = this.palette();
      ctx.setTransform(this.dpr,0,0,this.dpr,0,0);
      ctx.globalAlpha = 1;
      ctx.fillStyle = p.canvas;
      ctx.fillRect(0,0,this.width,this.height);
      ctx.globalAlpha = .8;
      ctx.fillStyle = p.grid;
      const step = 24;
      for (let i = (x % step + step) % step; i < this.width; i += step) for (let j = (y % step + step) % step; j < this.height; j += step) ctx.fillRect(i,j,1.1,1.1);
      ctx.globalAlpha = 1;
      if (!this.visibleNodes.length) {
        ctx.fillStyle = p.muted;
        ctx.font = '14px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(this.isPair && !this.pair ? '請選擇兩個端點' : '目前沒有可顯示的關係或實體', this.width/2, this.height/2);
        ctx.textAlign = 'start';
      } else {
        ctx.translate(x,y); ctx.scale(k,k);
        this.paintScene((...args) => this.canvasPaint(...args), this.visibleNodes, this.visibleEdges, k);
      }
      this.drawMap(p);
    }

    drawMap(p) {
      const map = this.refs.map, ctx = this.mctx;
      map.hidden = this.visibleNodes.length === 0;
      if (map.hidden) return;
      const b = this.graphBounds(), k = Math.min((map.width - 16)/b.w, (map.height - 16)/b.h);
      const x = (map.width - b.w*k)/2-b.x*k, y = (map.height - b.h*k)/2-b.y*k;
      this.mapViewport = {x,y,k};
      ctx.fillStyle = p.panel; ctx.fillRect(0,0,map.width,map.height);
      ctx.globalAlpha = .37;
      ctx.beginPath();
      for (const edge of this.visibleEdges) {
        ctx.moveTo(edge.s.x*k+x,edge.s.y*k+y); ctx.lineTo(edge.t.x*k+x,edge.t.y*k+y);
      }
      ctx.strokeStyle = p.rule; ctx.stroke();
      ctx.globalAlpha = .9;
      for (const node of this.visibleNodes) {
        ctx.fillStyle = this.paintNodeColor(node);
        ctx.fillRect(node.x*k+x-1,node.y*k+y-1,3,3);
      }
      const [wx,wy] = this.world(0,0);
      ctx.globalAlpha = .16; ctx.fillStyle = p.blue;
      const w = this.width/this.camera.k*k, h = this.height/this.camera.k*k;
      ctx.fillRect(wx*k+x,wy*k+y,w,h);
      ctx.globalAlpha = 1; ctx.lineWidth = 2; ctx.strokeStyle = p.blue;
      ctx.strokeRect(wx*k+x,wy*k+y,w,h);
    }

    async exportGraph(format) {
      if (!this.visibleNodes.length) return;
      const nodes = this.emphasis ? [...this.emphasis.nodes] : this.visibleNodes;
      const edges = this.emphasis ? [...this.emphasis.edges] : this.visibleEdges;
      const b = this.emphasis ? boundsOf(nodes) : this.graphBounds();
      b.y -= 44; b.h += 44;
      const max = Math.max(b.w,b.h), ratio = clamp(3200 / max, .25, 4);
      const width = Math.ceil(b.w * ratio), height = Math.ceil(b.h * ratio);
      const doc = svg('svg', {viewBox:[b.x,b.y,b.w,b.h].join(' '),width,height,
        'font-family':'Microsoft JhengHei, Microsoft YaHei, sans-serif'});
      const name = this.pair && this.isPair ? this.pair.map(node => node.name).join('／') :
        (this.focus || (this.selected && !this.selected.s ? this.selected : null) ||
          (this.emphasis ? this.lastTraceRoot : null))?.name || this.refs.mode.selectedOptions[0].textContent;
      doc.append(svg('title', {}, this.stageTitle + ' · ' + name));
      const p = this.palette();
      doc.append(svg('rect', {x:b.x,y:b.y,width:b.w,height:b.h,fill:p.canvas}));
      doc.append(svg('text', {x:b.x+30,y:b.y+35,fill:p.ink,'font-size':21,'font-weight':700}, this.stageTitle + ' · ' + name));
      this.paintScene((tag, attrs, value) => doc.append(svg(tag, attrs, value)), nodes, edges, 1, true);
      const markup = new XMLSerializer().serializeToString(doc);
      const blob = new Blob([markup], {type:'image/svg+xml;charset=utf-8'});
      const download = (file, suffix) => {
        const href = URL.createObjectURL(file);
        const a = element('a');
        a.href = href;
        a.download = (this.model.title + '－' + name).replace(/[<>:"/\\|?*]/g,'－') + '.' + suffix;
        this.root.append(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(href), 1000);
      };
      if (format === 'svg') { download(blob, format); return; }
      const url = URL.createObjectURL(blob);
      try {
        const image = new Image();
        image.src = url;
        await image.decode();
        const canvas = element('canvas'); canvas.width = width; canvas.height = height;
        canvas.getContext('2d').drawImage(image, 0, 0, width, height);
        canvas.toBlob(file => {
          if (file) download(file, format);
          else { this.note = 'PNG 匯出失敗。'; this.status(); }
        }, 'image/png');
      } catch {
        this.note = 'PNG 匯出失敗。'; this.status();
      } finally { URL.revokeObjectURL(url); }
    }


    renderDetails() {
      const r = this.refs, panel = r.detail;
      const onNode = this.selected === this.model.byId.get(this.history[this.cursor]);
      r.back.disabled = this.cursor < (onNode ? 1 : 0);
      r.forward.disabled = this.cursor >= this.history.length - 1;
      panel.replaceChildren();
      if (this.selected?.s) { this.edgeDetail(this.selected, panel); return; }
      if (this.selected) { this.nodeDetail(this.selected, panel); return; }
      if (this.isPair) {
        this.pairDetail(panel);
        return;
      }
      if (this.lineage) {
        panel.append(element('h2', '', '方劑源流'));
        panel.append(element('p', 'kgx-muted', '點開連線查閱母方、衍生方、條件加減或所本醫家。互見的方劑並列保留雙向關係。'));
        for (const edge of this.lineage.edges) this.appendEdgeRow(panel, edge);
        return;
      }
      panel.append(element('h2', '', '圖譜導覽'));
      panel.append(element('p', 'kgx-muted', '搜尋或點選實體以查看關係。雙擊實體聚焦子圖，點選連線查看引文。'));
      const actions = element('div', 'kgx-actions');
      for (const node of this.model.roots.filter(Boolean)) actions.append(this.button(node.name, () => this.jump(node)));
      if (!actions.childElementCount) for (const node of [...this.baseNodes].sort((a, b) => b.edges.length - a.edges.length).slice(0, 6)) {
        actions.append(this.button(node.name, () => this.jump(node)));
      }
      panel.append(actions);
      const pageId = this.scope || (this.options.showPageFilter === false ? this.model.pages.keys().next().value : '');
      const page = this.model.pages.get(pageId);
      if (page) panel.append(this.button('查閱 ' + page.label + ' 原圖', () => this.openSource({page_id:pageId})));
    }

    nodeDetail(node, panel) {
      panel.append(element('h2', '', node.name), element('p', 'kgx-muted', node.type + ' · ' + node.id));
      this.curationDetail(node, panel);
      if (node.aliases.length) panel.append(element('p', '', '別名　' + node.aliases.join('、')));
      if (node.note) panel.append(element('p', '', node.note));
      const actions = element('div', 'kgx-actions');
      if (this.mode === 'graph') actions.append(this.button(this.focus === node ? '退出局部子圖' : '聚焦局部子圖', () => this.toggleFocus(node)));
      actions.append(this.button('居中定位', () => this.jump(node)));
      if (node.pinned && this.isForce) actions.append(this.button('解除釘選', () => {
        node.pinned = false; this.heat = .5; this.renderDetails(); this.animate();
      }));
      if (this.isPair) {
        const label = [...this.pairNames].find(([, item]) => item === node)?.[0];
        if (label) for (const key of ['a','b']) actions.append(this.button(key === 'a' ? '設為甲' : '設為乙', () => {
          this.refs[key].value = label;
          if (this.refs.a.value && this.refs.b.value) this.runPair();
        }));
      }
      panel.append(actions);
      this.sourceList(node.sources, node, panel);
      const entries = node.edges.filter(edge => this.baseEdges.has(edge));
      if (entries.length) panel.append(element('h3', '', '關係 · ' + entries.length + ' 條'));
      for (const edge of entries) this.appendEdgeRow(panel, edge, node);
    }

    appendEdgeRow(panel, edge, node) {
      const row = element('div', 'kgx-entry');
      const text = node === edge.t ? edge.s.name + ' —' + edge.rel + '→' : node === edge.s ?
        '—' + edge.rel + '→ ' + edge.t.name : edge.s.name + ' —' + edge.rel + '→ ' + edge.t.name;
      const detail = this.button(text, () => {
        if (this.mode === 'graph' && !this.visibleEdges.includes(edge)) {
          this.focus = null;
          this.refs.chain.checked = false;
          this.updateView(true);
        }
        this.selectEdge(edge);
      }, 'kgx-link');
      row.append(detail);
      if (edge.curated) row.append(element('span', 'kgx-curated', '人工核定'));
      const other = node ? (node === edge.s ? edge.t : edge.s) : null;
      if (other && other !== node) {
        const jump = this.button('↗', () => this.jump(other), 'kgx-link');
        jump.setAttribute('aria-label', '前往' + other.name);
        row.append(jump);
      }
      const cite = edge.sources[0];
      if (cite) row.append(this.sourceButton(cite, edge, true));
      const quote = edge.quote || cite?.quote || '';
      if (quote) row.append(element('div', 'kgx-quote', quote));
      panel.append(row);
    }

    edgeDetail(edge, panel) {
      panel.append(element('h2', '', edge.rel + (edge.inferred ? '（依減味記載推得）' : '')));
      this.curationDetail(edge, panel);
      if (this.mode === 'graph' && !this.isForce) panel.append(element('p', 'kgx-muted', '下列順序保留原關係方向。'));
      const actions = element('div', 'kgx-actions');
      actions.append(this.button(edge.s.name, () => this.jump(edge.s)), element('span', '', '→'), this.button(edge.t.name, () => this.jump(edge.t)));
      panel.append(actions);
      if (edge.quote) panel.append(element('p', 'kgx-quote', edge.quote));
      if (edge.doses.length) panel.append(element('p', '', '原載劑量　' + edge.doses.join('、')));
      if (edge.processing) panel.append(element('p', '', '炮製　' + edge.processing));
      if (edge.conditions.length) panel.append(element('p', '', '加減／限定條件　' + edge.conditions.join('；')));
      if (this.lineage) {
        const family = this.lineage.family.find(item => item.edge === edge);
        if (family) this.showChange(family.from, family.to, panel);
      }
      this.sourceList(edge.sources, edge, panel);
      if (!edge.sources.length) panel.append(element('p', 'kgx-muted', '此條關係未載可定位的頁碼。'));
    }

    curationDetail(item, panel) {
      if (!item.curated) return;
      const detail = element('div', 'kgx-curation');
      detail.append(element('span', 'kgx-curated', '人工核定'));
      if (item.raw_ocr_values.length) detail.append(element('p', '', '原始 OCR：' + item.raw_ocr_values.join('、')));
      panel.append(detail);
    }

    showChange(parent, child, panel) {
      panel.append(element('h3', '', parent.name + ' → ' + child.name));
      const entries = (node, rel) => new Map(node.edges
        .filter(edge => edge.s === node && edge.rel === rel).map(edge => [edge.t.key, edge.t.name]));
      for (const [rel, labels] of [['組成', ['衍生方另載藥味', '母方另載藥味']], ['主治', ['衍生方另載主治', '母方另載主治']]]) {
        const a = entries(parent, rel), b = entries(child, rel);
        if (!a.size || !b.size) {
          panel.append(element('p', 'kgx-muted', '現有記載不足以比較' + (rel === '組成' ? '組成' : '主治') + '差異。'));
          continue;
        }
        const diff = (left, right) => [...left].filter(([key]) => !right.has(key)).map(([, label]) => label).join('、');
        const added = diff(b, a), removed = diff(a, b);
        if (added) panel.append(element('p', '', labels[0] + '　' + added));
        if (removed) panel.append(element('p', '', labels[1] + '　' + removed));
        if (!added && !removed) panel.append(element('p', 'kgx-muted', '已錄' + rel + '相同。'));
      }
    }

    pairDetail(panel) {
      panel.append(element('h2', '', this.mode === 'compare' ? '方劑對比' : '最短語義路徑'));
      if (!this.pair) {
        panel.append(element('p', 'kgx-muted', '在甲、乙欄輸入名稱或編號，也可從搜尋結果選取端點。'));
        return;
      }
      if (this.mode === 'path') {
        if (this.path) {
          panel.append(element('p', 'kgx-muted', this.path.edges.length + ' 跳 · 可沿入邊或出邊查找，箭頭保留原始關係方向。'));
          this.path.edges.forEach((edge, i) => this.appendEdgeRow(panel, edge, this.path.nodes[i]));
        }
        else panel.append(element('p', 'kgx-muted', '目前篩選範圍沒有連通路徑。'));
        return;
      }
      this.groups.forEach((group, i) => {
        panel.append(element('h3', '', [this.pair[0].name + '獨有', '兩方共有', this.pair[1].name + '獨有'][i]));
        if (!group.length) panel.append(element('p', 'kgx-muted', '目前篩選範圍無已錄項目。'));
        group.forEach(item => {
          const entry = element('details', 'kgx-entry');
          const inferred = item.sides.flat().some(edge => edge.inferred);
          entry.append(element('summary', '', item.node.name + ' · ' + item.rel + (inferred ? ' · 有推得配伍' : '')));
          item.sides.flat().forEach(edge => this.appendEdgeRow(entry, edge));
          panel.append(entry);
        });
      });
    }

    sourceList(sources, owner, panel) {
      if (!sources.length) return;
      panel.append(element('h3', '', '古籍出處'));
      for (const source of sources) {
        const row = element('div', 'kgx-entry');
        row.append(this.sourceButton(source, owner));
        if (source.quote) row.append(element('p', 'kgx-quote', source.quote));
        panel.append(row);
      }
    }

    sourceButton(source, owner, short = false) {
      const label = this.model.pages.get(source.page_id)?.label || source.page_id;
      return this.button(label + (short ? ' ↗' : '　查看原圖 ↗'), () => this.openSource(source, owner), 'kgx-link');
    }

    showSide(scan) {
      const r = this.refs;
      r.detail.hidden = scan;
      r.scan.hidden = !scan;
      r.detailsTab.setAttribute('aria-pressed', !scan);
      r.scanTab.setAttribute('aria-pressed', scan);
    }

    showScanMessage(message) {
      this.refs.scan.replaceChildren(element('p', 'kgx-muted', message));
    }

    async openSource(source, owner) {
      this.showSide(true);
      const token = ++this.scanRequest, r = this.refs;
      const page = this.model.pages.get(source.page_id);
      const norm = this.model.norm;
      this.showScanMessage('正在讀取掃描原圖…');
      try {
        const info = this.options.readScan ? await this.options.readScan(source.page_id) : page;
        if (token !== this.scanRequest) return;
        const label = page?.label || source.page_id;
        r.scan.replaceChildren(element('h3', '', label + ' · 古籍原圖'));
        r.scan.scrollTop = 0;
        if (source.quote) r.scan.append(element('p', 'kgx-quote', source.quote));
        if (!info?.image) {
          r.scan.append(element('p', 'kgx-muted', '此頁沒有可預覽的掃描圖。'));
          if (typeof this.options.openFull === 'function') {
            r.scan.append(this.button('前往工作台出處頁', () => this.options.openFull(source), 'kgx-link'));
          }
          return;
        }
        const imageLink = element('a', '', '開啟完整原圖 ↗');
        imageLink.href = info.image; imageLink.target = '_blank'; imageLink.rel = 'noopener';
        r.scan.append(imageLink);
        if (typeof this.options.openFull === 'function') {
          r.scan.append(this.button('前往工作台出處頁', () => this.options.openFull(source), 'kgx-link'));
        }
        const caption = element('p', 'kgx-muted', '此引文暫無可用座標，已開啟整頁。');
        const wrap = element('div', 'kgx-scan-wrap');
        const image = element('img'); image.alt = label + ' 的掃描原圖';
        wrap.append(image);
        r.scan.append(caption, wrap);

        const localMarks = info.marks || [];
        const scanMarks = [...localMarks, ...(this.model.marks.get(source.page_id) || [])];
        const expected = owner ? norm(owner.s ? owner.t.name : owner.name) : '';
        const suggested = expected ? localMarks.filter(mark => norm(mark.subject) === expected) : [];
        const reliable = suggested.length === 1 ? suggested[0] : null;
        const highlight = validBox(source.bbox) ? source.bbox : reliable?.bbox;
        image.onload = () => {
          if (token !== this.scanRequest) return;
          const width = info.width || image.naturalWidth, height = info.height || image.naturalHeight;
          const place = (box, text, action, active) => {
            if (!validBox(box) || box[2] > width || box[3] > height) return;
            const marker = action ? this.button('', action, 'kgx-box') : element('div', 'kgx-box');
            if (action) marker.setAttribute('aria-label', text);
            marker.title = text;
            marker.style.left = (box[0] / width * 100) + '%';
            marker.style.top = (box[1] / height * 100) + '%';
            marker.style.width = ((box[2]-box[0]) / width * 100) + '%';
            marker.style.height = ((box[3]-box[1]) / height * 100) + '%';
            if (active) marker.classList.add('is-active');
            wrap.append(marker);
            return marker;
          };
          const seen = new Set();
          for (const mark of scanMarks) {
            const key = JSON.stringify(mark.bbox);
            if (seen.has(key)) continue;
            let item = mark.owner;
            if (!item && mark.subject) {
              const matches = this.model.nodes.filter(node => node.key === norm(mark.subject) && node.type === '中藥');
              if (matches.length === 1) item = matches[0];
            }
            if (!item) continue;
            seen.add(key);
            place(mark.bbox, '定位圖譜 · ' + (item.s ? item.rel : item.name), () => {
              if (item.s && !this.visibleEdges.includes(item)) {
                this.mode = r.mode.value = 'graph'; this.focus = null; r.page.value = '';
                this.activeTypes.add(item.s.type); this.activeTypes.add(item.t.type); this.activeRels.add(item.rel);
                this.update();
              }
              if (item.s) this.selectEdge(item);
              else this.jump(item);
              this.openSource({...source, bbox:mark.bbox, quote:mark.quote || source.quote}, item);
            }, false);
          }
          const current = highlight && place(highlight, '目前引文位置', null, true);
          if (current) {
            caption.textContent = reliable && !validBox(source.bbox) ? '已標出同頁可核對的實體墨跡位置。' : '已標出引文坐標。';
            const position = (highlight[1] + highlight[3]) / (2 * height) * image.clientHeight;
            requestAnimationFrame(() => { if (token === this.scanRequest) r.scan.scrollTop = wrap.offsetTop - r.scan.offsetTop + position - r.scan.clientHeight / 2; });
          }
          if (!current && scanMarks.length) caption.textContent += ' 可點選頁內標框聯動圖譜。';
        };
        image.onerror = () => {
          wrap.remove();
          caption.textContent = '掃描原圖無法載入。';
        };
        image.src = info.image;
      } catch (error) {
        if (token === this.scanRequest) this.showScanMessage('讀取掃描原圖失敗：' + error.message);
      }
    }
  }

  window.KnowledgeExplorer = {
    normalizer,
    mount(root, data, options = {}) { return new Explorer(root, data, options); }
  };
})();
