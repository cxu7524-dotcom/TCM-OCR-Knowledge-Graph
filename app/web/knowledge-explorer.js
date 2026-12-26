
(() => {
  'use strict';

  const aliases = new Map(Object.entries({
    '方剂': '方劑', '药材': '中藥', '藥材': '中藥', '中药': '中藥', '症状': '症狀', '病证': '病證', '证候': '病證',
    '脉象': '脈象', '舌象': '舌象', '病因病机': '病因病機', '医家': '醫家', '著作': '著作',
    '剂型用法': '劑型用法', '用法': '劑型用法', '度量单位': '度量單位', '剂量': '度量單位', '劑量': '度量單位',
    '臟腑經絡': '臟腑經絡', '脏腑经络': '臟腑經絡', '部位': '部位',
    '归经': '歸經', '炮制': '炮製', '出处页': '出處頁', '实体': '實體',
    '醫案/患者': '醫案／患者', '医案/患者': '醫案／患者', '患者': '醫案／患者'
  }));

  // [dayColor, nightColor] — high-contrast semantic palette for both Xuan-paper and Dark-Ink modes
  const colors = {
    方劑: ['#245a8a', '#4dabf7'],
    中藥: ['#2e6b37', '#51cf66'],
    病證: ['#a3322a', '#ff6b6b'],
    症狀: ['#a65a18', '#ffa94d'],
    主治: ['#b0442d', '#ff8787'],
    功效: ['#0d7a74', '#22b8cf'],
    治法: ['#1b756b', '#38d9a9'],
    脈象: ['#8d6711', '#ffd43b'],
    舌象: ['#9c4267', '#f06595'],
    病因病機: ['#a84a20', '#ff922b'],
    臟腑經絡: ['#4b7a24', '#94d82d'],
    醫家: ['#6f3f8c', '#cc5de8'],
    '醫案／患者': ['#993c69', '#f783ac'],
    著作: ['#8a5432', '#e5b18b'],
    禁忌: ['#a62655', '#ff5c8a'],
    性味: ['#996318', '#fcc419'],
    歸經: ['#3a5ca6', '#748ffc'],
    炮製: ['#854f22', '#e8a86b'],
    部位: ['#3e5da8', '#748ffc'],
    劑型用法: ['#586375', '#adb5bd'],
    度量單位: ['#6e4db5', '#b197fc'],
    出處頁: ['#63548c', '#c6afea'],
    實體: ['#596485', '#94a3b8']
  };

  const typeOrder = [
    '方劑', '中藥', '病證', '症狀', '主治', '功效', '治法', '脈象', '舌象',
    '病因病機', '臟腑經絡', '部位', '炮製', '性味', '歸經', '禁忌',
    '醫家', '醫案／患者', '著作', '劑型用法', '度量單位', '出處頁', '實體'
  ];

  const clusters = ['中風', '中寒', '中惡', '暑風', '傷寒'];
  const clusterColors = [['#a14638', '#ef8877'], ['#376996', '#81b7e9'], ['#765185', '#bc95d8'], ['#926325', '#e9ba68'], ['#3c7466', '#7bc7b1']];
  const lanes = ['病因病機', '病證・症狀・脈象', '治法', '方劑', '中藥・劑型用法', '其他考據'];
  const clinicalLane = new Map([
    ['病因病機', 0], ['病因', 0], ['病機', 0], ['病證', 1], ['症狀', 1], ['脈象', 1], ['舌象', 1], ['主治', 1],
    ['治法', 2], ['功效', 2], ['功用', 2], ['禁忌', 2], ['方劑', 3], ['中藥', 4], ['劑型用法', 4],
    ['度量單位', 4], ['性味', 4], ['歸經', 4], ['炮製', 4], ['出處頁', 5], ['實體', 5]
  ]);
  const relationNames = {
    组成: '組成', 临床表现: '臨床表現', 所属门类: '所屬門類', 主脉: '主脈', 加减自: '加減自',
    加减用: '加減用', 导致: '導致', 传变: '傳變', 炮制: '炮製', 论述: '論述', 剂量: '劑量'
  };
  const dashed = edge => edge.inferred || ['review','shared_candidate'].includes(edge.state);
  function semanticColor(edge, night) {
    if (edge.state === 'shared_candidate') return night ? '#ffc466' : '#c2650d';
    if (edge.state === 'review') return night ? '#ff9585' : '#b34d38';
    if (['verified','published'].includes(edge.state)) return night ? '#5ed6ab' : '#1b7954';
    return '';
  }
  // Use the same depth cues in the live sphere and projected SVG.
  const sphereNodeOpacity = depth => .84 + .16 * depth;
  // Overlapping strokes accumulate quickly in full-book graphs. Keep small
  // subgraphs readable and tone down the brighter status colors separately.
  function idleEdgeOpacity(count, tint, depth = .5) {
    const density = clamp((count - 60) / 440, 0, 1);
    const alpha = .28 - .21 * density + .08 * depth;
    return tint ? alpha * .7 : alpha;
  }
  const idleEdgeWidth = .8;
  const fadedEdgeOpacity = .012;
  const sphereLabelOpacity = depth => .84 + .16 * depth;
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

  function shortLabel(text, max = 7) {
    const chars = Array.from(String(text || ''));
    return chars.length > max ? chars.slice(0, max - 1).join('') + '…' : text;
  }

  function hexToRgb(hex) {
    const h = String(hex || '#888888').replace('#', '');
    const full = h.length === 3 ? h.split('').map(c => c + c).join('') : h.padEnd(6, '0');
    const n = parseInt(full, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function rgba(hex, alpha) {
    const [r, g, b] = hexToRgb(hex);
    return `rgba(${r},${g},${b},${clamp(alpha, 0, 1).toFixed(3)})`;
  }

  function tintHex(hex, amount) {
    const [r, g, b] = hexToRgb(hex);
    const mix = c => amount >= 0 ? Math.round(c + (255 - c) * amount) : Math.round(c * (1 + amount));
    return `rgb(${mix(r)},${mix(g)},${mix(b)})`;
  }

  // ---- Unit Quaternion math for gimbal-lock-free 3D sphere orbit & SLERP fly-to ----
  function qNorm(q) {
    const l = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
  }
  function qMul(a, b) {
    return [
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
    ];
  }
  function qAxisAngle(ax, ay, az, angle) {
    const l = Math.hypot(ax, ay, az) || 1;
    const half = angle * 0.5, s = Math.sin(half) / l;
    return [Math.cos(half), ax * s, ay * s, az * s];
  }
  function qToMat(q) {
    const [w, x, y, z] = q;
    const xx = x * x, yy = y * y, zz = z * z;
    const xy = x * y, xz = x * z, yz = y * z;
    const wx = w * x, wy = w * y, wz = w * z;
    return [
      1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
      2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
      2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)
    ];
  }
  function matMulVec(m, x, y, z) {
    return [
      m[0] * x + m[1] * y + m[2] * z,
      m[3] * x + m[4] * y + m[5] * z,
      m[6] * x + m[7] * y + m[8] * z
    ];
  }
  function qFromTo(u, v) {
    const dot = clamp(u[0] * v[0] + u[1] * v[1] + u[2] * v[2], -1, 1);
    if (dot > 0.999999) return [1, 0, 0, 0];
    if (dot < -0.999999) {
      let ax = 0, ay = 1, az = 0;
      if (Math.abs(u[1]) > 0.9) { ax = 1; ay = 0; }
      const cx = u[1] * az - u[2] * ay, cy = u[2] * ax - u[0] * az, cz = u[0] * ay - u[1] * ax;
      const l = Math.hypot(cx, cy, cz) || 1;
      return [0, cx / l, cy / l, cz / l];
    }
    const cx = u[1] * v[2] - u[2] * v[1];
    const cy = u[2] * v[0] - u[0] * v[2];
    const cz = u[0] * v[1] - u[1] * v[0];
    return qNorm([1 + dot, cx, cy, cz]);
  }
  function qSlerp(a, b, t) {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    if (dot < 0) { dot = -dot; b0 = -b0; b1 = -b1; b2 = -b2; b3 = -b3; }
    if (dot > 0.9995) {
      return qNorm([a[0] + (b0 - a[0]) * t, a[1] + (b1 - a[1]) * t, a[2] + (b2 - a[2]) * t, a[3] + (b3 - a[3]) * t]);
    }
    const theta0 = Math.acos(clamp(dot, -1, 1));
    const sin0 = Math.sin(theta0);
    const s0 = Math.sin((1 - t) * theta0) / sin0;
    const s1 = Math.sin(t * theta0) / sin0;
    return [s0 * a[0] + s1 * b0, s0 * a[1] + s1 * b1, s0 * a[2] + s1 * b2, s0 * a[3] + s1 * b3];
  }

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
      let type = ['approved','semantic'].includes(graph.source) && typeName === '剂量' ? '劑量' : aliases.get(typeName) || typeName;
      if (['刘姓男子', '子妇', '子婦'].map(norm).includes(norm(name)) && type === '醫家') type = '醫案／患者';
      if (measurements.has(norm(name)) && ['劑量', '度量單位', '實體', '实体'].includes(type)) type = '度量單位';
      const names = Array.isArray(raw.aliases) ? raw.aliases : [raw.alias || ''];
      const spellings = new Map();
      const searchAliases = unique(names.flatMap(value => String(value).split(/[、，,；;／/]+/)).map(value => value.trim()));
      for (const variant of searchAliases) {
        const key = norm(variant);
        if (key && key !== norm(name) && !spellings.has(key)) spellings.set(key, variant);
      }
      const node = {
        id: String(raw.id), name, type, aliases: [...spellings.values()], note: raw.note || '',
        semanticKind: graph.source === 'semantic' ? typeName : '',
        entryId: graph.source === 'semantic' && graph.mode === 'occurrence' ? raw.entry_ids?.[0] : '',
        curated: !!raw.curated, curation_ids: unique(raw.curation_ids || []), raw_ocr_values: unique(raw.raw_ocr_values || []),
        sources: sources(raw), pages: legacyNodes.get(name) || raw.page_ids || [], edges: [],
        x: 0, y: 0, vx: 0, vy: 0, pinned: false, cluster: -1,
        sx: 0, sy: 0, sz: 1, srad: 1, px: 0, py: 0, pz: 0, sr: 5, _hl: 0.5
      };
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
      const legacyDose = !['approved','semantic'].includes(graph.source) && rel === '組成' && /[一二三四五六七八九十百半兩两0-9][斤兩两錢钱分厘毫枚鍾钟盞盏升合寸丸匙]/.test(parenthetical)
        ? parenthetical : '';
      const edge = {
        id: String(raw.id ?? 'link-' + edges.length), s, t, rel: relationNames[rel] || rel, quote,
        state: graph.source === 'semantic' ? raw.state : '', status: graph.source === 'semantic' ? raw.status : '',
        entryId: graph.source === 'semantic' ? raw.entry_id : '',
        formula: graph.source === 'semantic' ? raw.formula : '',
        curated: !!raw.curated, curation_ids: unique(raw.curation_ids || []), raw_ocr_values: unique(raw.raw_ocr_values || []),
        sources: sources({
          ...raw, page_ids: pageIds, evidences: [...(raw.evidences || []),
            ...recordDoses.flatMap(record => record.dose.evidences || []).filter(evidence => evidence.quote)]
        }),
        pages: pageIds,
        doses: unique([...recordDoses.map(record => record.dose.value), legacyDose]),
        conditions: unique([raw.qualifier, ...records.map(record => record.qualifier)]),
        processing: raw.processing || '', offset: 0
      };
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
      node.hub = ['度量單位', '劑型用法', '炮制', '炮製'].includes(node.type) ||
        (node.type === '中藥' && (relatedFormulas.size >= 5 ||
          ['甘草', '炙甘草', '生薑', '薑', '大棗'].map(norm).includes(node.key)));
    }
    const marks = new Map();
    for (const owner of [...edges, ...nodes]) {
      for (const source of owner.sources) if (validBox(source.bbox)) {
        if (!marks.has(source.page_id)) marks.set(source.page_id, []);
        marks.get(source.page_id).push({bbox: source.bbox, quote: source.quote, owner, source});
      }
    }
    for (const id of graph.page_ids || []) addPage(id);
    return {
      nodes, byId, edges, pages, marks, norm, roots,
      title: title || data.book?.title || [data.meta?.book, data.meta?.juan].filter(Boolean).join(' · ') || '知識圖譜'
    };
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
    return {nodes, edges, distances};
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
      if ((!edge.inferred && !pool.has(edge)) || edge.s !== formula || !['組成', '主治'].includes(edge.rel)) continue;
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
      return {
        label, x: Math.cos(angle) * spacing, y: Math.sin(angle) * spacing * .73,
        rx: 102 + Math.sqrt(counts[index]) * 17, ry: 86 + Math.sqrt(counts[index]) * 13,
        count: counts[index], color: clusterColors[index]
      };
    }).filter(anchor => anchor.count > 0);
  }

  function hash(id) {
    let result = 0;
    for (const char of String(id)) result = (Math.imul(31, result) + char.codePointAt(0)) >>> 0;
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
    return {
      a: [s.x + Math.cos(start) * s.r, s.y + Math.sin(start) * s.r], c: [cx, cy],
      b: [t.x - Math.cos(end) * (t.r + 2), t.y - Math.sin(end) * (t.r + 2)]
    };
  }

  function quadratic({a, c, b}, t) {
    const u = 1 - t;
    return [u * u * a[0] + 2 * u * t * c[0] + t * t * b[0], u * u * a[1] + 2 * u * t * c[1] + t * t * b[1]];
  }

  function distanceToLine(px, py, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const t = clamp(((px - a[0]) * dx + (py - a[1]) * dy) / (dx * dx + dy * dy || 1), 0, 1);
    return Math.hypot(px - a[0] - t * dx, py - a[1] - t * dy);
  }

  // Deterministic faint backdrop stars for Dark-Ink 3D cosmos aesthetic
  const ambientStars = Array.from({length: 54}, (_, i) => ({
    x: hash('sx' + i), y: hash('sy' + i),
    r: 0.6 + hash('sr' + i) * 1.15,
    a: 0.08 + hash('sa' + i) * 0.22
  }));

  class Explorer {
    constructor(root, data, options) {
      this.root = root;
      this.options = options;
      this.model = buildModel(data, options.mapping || {}, options);
      this.scopeLabel = options.scopeLabel || '全卷';
      this.types = [...new Set(this.model.nodes.map(node => node.type))].sort((a, b) => {
        const ia = typeOrder.indexOf(a), ib = typeOrder.indexOf(b);
        return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib) || collator.compare(a, b);
      });
      this.relations = [...new Set(this.model.edges.map(edge => edge.rel))];
      this.activeTypes = new Set(this.types.filter(type => options.approved || options.semantic || type !== '度量單位'));
      if (!this.activeTypes.size) this.types.forEach(type => this.activeTypes.add(type));
      this.activeRels = new Set(this.relations);
      this.showIsolated = Boolean(options.approved || options.semantic); // Keep standalone, approved titles visible.
      this.hiddenIsolatedCount = 0;
      this.autoFallbackIsolated = false;
      this.soloPrevTypes = null;
      this.sideCollapsed = false;

      this.history = [];
      this.cursor = -1;
      this.camera = {x: 0, y: 0, k: 1};
      this.mode = 'graph';
      this.selected = null;
      this.focus = null;
      this.hover = null;
      this.scanRequest = 0;
      this.centerVotes = options.semantic ? [] : anchors(this.model.nodes);
      this.stageTitle = [this.model.title, '知識圖譜'].join(' · ');

      // 3D sphere state (default view)
      this.sphere = {
        q: qNorm(qMul(qAxisAngle(1, 0, 0, -0.22), qAxisAngle(0, 1, 0, 0.35))),
        zoom: 1,
        targetZoom: 1,
        autoRotate: true,
        velX: 0,
        velY: 0,
        fly: null,
        lastTs: 0,
        ringAngles: [
          {axis: 'eq', tilt: 0},
          {axis: 'm1', tilt: 0},
          {axis: 'm2', tilt: Math.PI / 2}
        ]
      };
      this.sphereEdgeHits = [];
      this.sphereNeedsLoop = false;

      this.mount();
      this.resetPositions();
      this.update();
      this.setupLayout();
    }

    mount() {
      this.root.classList.add('kgx');
      try {
        const saved = localStorage.getItem('knowledge-explorer-theme-v2');
        this.root.dataset.theme = saved === 'day' ? 'day' : 'night';
      } catch {
        this.root.dataset.theme = 'night';
      }
      this.root.innerHTML = `
        <header class="kgx-header">
          <div class="kgx-title">
            <h1 data-ref="title"></h1>
            <div class="kgx-title-actions">
              <button type="button" data-ref="sideToggle" title="收起或展開右側詳情欄">收起詳情</button>
              <button type="button" data-ref="theme">日間宣紙</button>
            </div>
          </div>
          <div class="kgx-toolbar">
            <div class="kgx-search"><input data-ref="search" aria-label="搜尋實體" placeholder="搜尋實體、別名或編號" autocomplete="off" aria-expanded="false" role="combobox" aria-autocomplete="list"><div class="kgx-results" data-ref="results" role="listbox" hidden></div></div>
            <div class="kgx-pages" data-ref="pageFilter" role="group" aria-label="翻閱葉碼">
              <button type="button" data-ref="prevPage" aria-label="上一葉" title="上一葉">‹</button>
              <select aria-label="選擇葉碼" data-ref="page"><option value="">全卷</option></select>
              <button type="button" data-ref="nextPage" aria-label="下一葉" title="下一葉">›</button>
            </div>
            <select aria-label="圖譜視角" data-ref="mode"><option value="graph">知識圖譜</option><option value="compare">方劑對比</option><option value="path">最短語義路徑</option><option value="lineage">方劑源流</option></select>
            <select aria-label="圖譜佈局" data-ref="layout"><option value="sphere" selected>3D 環繞球體</option><option value="force">2D 力導向</option><option value="lr">辨證泳道（左 → 右）</option><option value="tb">辨證泳道（上 ↓ 下）</option></select>
            <label data-ref="chainLabel"><input type="checkbox" data-ref="chain">辨證全鏈</label>
            <select aria-label="追蹤跳數" data-ref="hops" hidden><option value="1">1 跳</option><option value="2">2 跳</option><option value="3" selected>3 跳</option></select>
            <label data-ref="hubLabel" hidden><input type="checkbox" data-ref="hubs" checked>阻隔通用樞紐</label>
            <details class="kgx-tools" data-ref="filters"><summary>篩選與導出</summary><div>
              <strong>關係類型</strong><div class="kgx-chips" data-ref="relations"></div>
              <div class="kgx-actions">
                <button type="button" data-ref="allRels">全選</button><button type="button" data-ref="noRels">清空</button>
                <button type="button" data-ref="clinicalRels">辨證診療</button><button type="button" data-ref="formulaRels">方藥配伍</button>
              </div>
              <label class="kgx-check"><input type="checkbox" data-ref="labels">常顯關係標籤</label>
              <div class="kgx-actions kgx-export-row">
                <button type="button" data-ref="png">匯出 PNG</button><button type="button" data-ref="svg">匯出 SVG</button>
              </div>
            </div></details>
            <button type="button" data-ref="reset">↺ 重置</button>
          </div>
          <div class="kgx-toolbar" data-ref="pairBar" hidden>
            <label>甲 <input data-ref="a" list="kgx-entities" aria-label="甲端實體" autocomplete="off"></label>
            <label>乙 <input data-ref="b" list="kgx-entities" aria-label="乙端實體" autocomplete="off"></label>
            <datalist id="kgx-entities" data-ref="entities"></datalist>
            <button type="button" data-ref="run">查看結果</button>
            <button type="button" data-ref="swap">交換甲乙</button>
          </div>
        </header>
        <div class="kgx-body" data-ref="body">
          <div class="kgx-stage" data-ref="stage">
            <canvas class="kgx-canvas" data-ref="canvas" tabindex="0" aria-label="知識圖譜畫布，支援拖拽旋轉球體、懸停高亮關聯、點擊查看古籍原圖溯源"></canvas>
            <div class="kgx-hud" data-ref="status" role="status"></div>
            <div class="kgx-tooltip" data-ref="tip" role="tooltip" hidden></div>
            <div class="kgx-typebar" data-ref="typebar" aria-label="節點類型圖例與顯示開關">
              <div class="kgx-typebar-list" data-ref="types"></div>
              <div class="kgx-typebar-ops">
                <button type="button" class="kgx-op-chip" data-ref="allTypes" title="開啟全部節點類型">全顯</button>
                <button type="button" class="kgx-op-chip" data-ref="isolatedToggle" aria-pressed="false" title="切換是否顯示無連線的孤立節點">孤立點</button>
              </div>
            </div>
            <div class="kgx-zoom">
              <button type="button" data-ref="autorotate" aria-pressed="true" title="開關 3D 球體緩慢自轉">自轉</button>
              <button type="button" data-ref="zin" aria-label="放大" title="放大">＋</button>
              <button type="button" data-ref="zout" aria-label="縮小" title="縮小">−</button>
              <button type="button" data-ref="fit" title="重置視角">回正</button>
              <button type="button" data-ref="pause" hidden>暫停</button>
            </div>
            <canvas class="kgx-map" data-ref="map" width="300" height="184" aria-label="小地圖，點擊移動畫布"></canvas>
          </div>
          <div class="kgx-side-wrap" data-ref="sideWrap"><aside class="kgx-side">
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
      this.buildTypeChips();
      this.buildRelChips();
      this.bind();
      this.showScanMessage('點選實體或關係的頁碼查閱掃描原圖。');
      this.resize = new ResizeObserver(() => {
        const width = r.stage.clientWidth, height = r.stage.clientHeight;
        const dpr = window.devicePixelRatio || 1;
        if (!width || !height || (this.width === width && this.height === height && this.dpr === dpr)) return;
        const first = !this.width;
        const fitted = this.arrangedFormula && this.fittedFormula &&
          ['x','y','k'].every(key => this.fittedFormula[key] === this.camera[key]);
        if (!first && !this.isSphere && !fitted) this.preserveCamera(width, height);
        this.width = width; this.height = height;
        this.dpr = dpr;
        r.canvas.width = Math.round(width * this.dpr); r.canvas.height = Math.round(height * this.dpr);
        if ((first || fitted) && !this.isSphere) this.fit();
        else this.draw();
      });
      this.resize.observe(r.stage);
    }

    // Keep the same map point at the centre. A selected node near the old edge
    // stays visible, unless the user already panned away from it.
    preserveCamera(width, height) {
      const node = this.selected;
      const {k} = this.camera;
      const translate = (axis, before, after) => {
        const origin = this.camera[axis];
        const delta = (after - before) / 2;
        if (!node || node.s) return origin + delta;
        const position = origin + node[axis] * k;
        if (!(position >= 0 && position <= before)) return origin + delta;
        const inset = Math.min(24, after / 2);
        return origin + clamp(position + delta, inset, after - inset) - position;
      };
      this.camera.x = translate('x', this.width, width);
      this.camera.y = translate('y', this.height, height);
    }

    buildTypeChips() {
      const parent = this.refs.types;
      parent.replaceChildren(...this.types.map(type => {
        const btn = element('button', 'kgx-type-chip');
        btn.type = 'button';
        btn.dataset.filter = type;
        btn.title = '單擊切換顯示／隱藏「' + type + '」；雙擊僅看此類';
        const dot = element('span', 'kgx-chip-dot');
        const label = element('span', 'kgx-chip-name', type);
        const count = element('span', 'kgx-chip-count', '0');
        btn.append(dot, label, count);
        btn.addEventListener('click', () => {
          this.soloPrevTypes = null;
          if (this.activeTypes.has(type)) this.activeTypes.delete(type);
          else this.activeTypes.add(type);
          this.update(false);
        });
        btn.addEventListener('dblclick', event => {
          event.preventDefault();
          const onlyThis = this.activeTypes.size === 1 && this.activeTypes.has(type);
          if (onlyThis && this.soloPrevTypes) {
            this.activeTypes = new Set(this.soloPrevTypes);
            this.soloPrevTypes = null;
          } else {
            this.soloPrevTypes = new Set(this.activeTypes);
            this.activeTypes = new Set([type]);
          }
          this.update(false);
        });
        return btn;
      }));
      this.syncTypeChipColors();
    }

    syncTypeChipColors() {
      for (const btn of this.refs.types.children) {
        const c = this.nodeColor({type: btn.dataset.filter});
        btn.style.setProperty('--kg-dot', c);
        btn.style.setProperty('--kg-dot-bg', rgba(c, this.night ? 0.16 : 0.13));
        btn.style.setProperty('--kg-dot-bd', rgba(c, this.night ? 0.48 : 0.42));
      }
    }

    buildRelChips() {
      const parent = this.refs.relations;
      parent.replaceChildren(...this.relations.map(rel => {
        const btn = this.button(rel, () => {
          if (this.activeRels.has(rel)) this.activeRels.delete(rel);
          else this.activeRels.add(rel);
          this.update(false);
        });
        btn.dataset.filter = rel;
        return btn;
      }));
    }

    get night() { return this.root.dataset.theme === 'night'; }
    get layout() { return this.refs.layout.value; }
    get isSphere() { return this.mode === 'graph' && this.layout === 'sphere'; }
    get isForce() { return this.mode === 'graph' && this.layout === 'force'; }
    get isPair() { return this.mode === 'compare' || this.mode === 'path'; }
    get scope() { return this.refs.page.value; }

    destroy() {
      this.resize.disconnect();
      this.layoutEvents.abort();
      this.restoreScope?.();
      cancelAnimationFrame(this.frame);
      this.frame = null;
      this.scanRequest++;
      this.root.replaceChildren();
    }

    button(label, action, className = '') {
      const btn = element('button', className, label);
      btn.type = 'button';
      btn.addEventListener('click', action);
      return btn;
    }

    nodeColor(node) { return (colors[node.type] || ['#596485', '#94a3b8'])[Number(this.night)]; }
    palette() {
      const style = getComputedStyle(this.root);
      return Object.fromEntries(['canvas', 'ink', 'muted', 'rule', 'accent', 'blue', 'panel', 'grid']
        .map(key => [key, style.getPropertyValue('--kg-' + key).trim()]));
    }

    setupLayout() {
      const r = this.refs;
      this.layoutEvents = new AbortController();
      const {signal} = this.layoutEvents;
      const narrow = matchMedia('(max-width: 760px)');
      const laptop = matchMedia('(max-width: 1480px)');
      const bar = r.filters.closest('.kgx-toolbar');
      const extra = element('div', 'kgx-actions kgx-extra');
      const menus = [r.filters];
      // Keep standalone exports independent of the workbench. Reuse the live
      // scope buttons so the page picker and export listeners are retained.
      const head = this.root.id === 'graphExplorer' ? this.root.closest('.frame-card')?.querySelector('.card-hd') : null;
      const controls = head?.querySelector('.hd-tools');
      if (controls) {
        const scope = element('details', 'kgx-tools kgx-scope');
        const summary = element('summary');
        summary.title = '切换图谱范围 · ' + this.model.title;
        const name = element('span', '', this.model.title);
        summary.append(element('b', '', this.scopeLabel), name);
        const panel = element('div');
        panel.append(element('strong', '', this.model.title), controls);
        scope.append(summary, panel);
        scope.addEventListener('click', event => {
          if (event.target.closest('button')) { scope.open = false; summary.focus(); }
        }, {signal});
        menus.push(scope);
        bar.prepend(scope);
        head.hidden = true;
        const exports = controls.querySelectorAll('#btnKgCollect, #btnKgJson');
        r.filters.querySelector('.kgx-export-row').append(...exports);
        this.restoreScope = () => {
          controls.append(...exports);
          head.append(controls);
          head.hidden = false;
        };
        r.title.closest('.kgx-title').hidden = true;
        r.filters.before(r.sideToggle);
        extra.append(r.chainLabel, r.hops, r.hubLabel, r.theme, r.reset);
        r.filters.querySelector('div').prepend(extra);
        r.filters.querySelector('summary').textContent = '工具';
        r.filters.querySelector('summary').title = '篩選、主題、收藏與匯出';
        r.page.options[0].textContent = '全部頁碼';
        const compact = matchMedia('(max-width: 880px)');
        const fitTools = () => {
          if (compact.matches) extra.prepend(r.pageFilter, r.mode, r.layout);
          else r.sideToggle.before(r.pageFilter, r.mode, r.layout);
        };
        fitTools();
        compact.addEventListener('change', fitTools, {signal});
      }
      r.sideWrap.id = 'kgx-detail-' + Explorer.serial;
      r.sideToggle.setAttribute('aria-controls', r.sideWrap.id);
      const adapt = () => {
        const tier = narrow.matches ? 'narrow' : laptop.matches ? 'compact' : 'wide';
        if (tier === this.sideTier) return;
        this.sideTier = tier;
        if (this.selected && !this.sideCollapsed) return;
        let preference;
        try { preference = localStorage.getItem('tcm.graph.side.v1.' + tier); } catch {}
        this.setSideCollapsed(preference ? preference === 'closed' : laptop.matches);
      };
      adapt();
      for (const media of [narrow, laptop]) media.addEventListener('change', adapt, {signal});
      const dismiss = event => {
        for (const menu of menus) if (!menu.contains(event.target)) menu.open = false;
      };
      document.addEventListener('pointerdown', dismiss, {signal});
      document.addEventListener('focusin', dismiss, {signal});
      this.root.addEventListener('keydown', event => {
        if (event.key !== 'Escape') return;
        const menu = menus.find(item => item.open);
        if (menu) {
          menu.open = false;
          menu.querySelector('summary').focus();
        } else if (narrow.matches && !this.sideCollapsed && event.target !== r.search) {
          this.setSideCollapsed(true);
        }
      }, {signal});
    }

    setSideCollapsed(collapsed) {
      this.sideCollapsed = !!collapsed;
      this.refs.body.classList.toggle('is-side-collapsed', this.sideCollapsed);
      this.refs.sideToggle.textContent = this.sideCollapsed ? '展開詳情' : '收起詳情';
      this.refs.sideToggle.setAttribute('aria-expanded', String(!this.sideCollapsed));
      if (collapsed && this.refs.sideWrap.contains(document.activeElement)) this.refs.sideToggle.focus();
      this.refs.sideWrap.inert = this.sideCollapsed;
    }

    bind() {
      const r = this.refs;
      r.theme.onclick = () => {
        this.root.dataset.theme = this.night ? 'day' : 'night';
        try { localStorage.setItem('knowledge-explorer-theme-v2', this.root.dataset.theme); } catch {}
        r.theme.textContent = this.night ? '日間宣紙' : '夜間墨硯';
        this.syncTypeChipColors();
        this.renderDetails();
        this.kickRender();
      };
      r.sideToggle.onclick = () => {
        this.setSideCollapsed(!this.sideCollapsed);
        // Opening a node is temporary, only an explicit toggle sets a preference.
        try { localStorage.setItem('tcm.graph.side.v1.' + this.sideTier, this.sideCollapsed ? 'closed' : 'open'); } catch {}
      };

      r.mode.onchange = () => {
        const wasForce = this.isForce;
        this.mode = r.mode.value;
        if (this.isForce && !wasForce) this.resetPositions();
        this.pair = null;
        r.a.value = ''; r.b.value = '';
        this.pairOptions();
        this.update(true);
        if (this.isPair) r.a.focus();
      };
      r.layout.onchange = () => {
        cancelAnimationFrame(this.frame);
        this.frame = null;
        if (this.isForce) this.resetPositions();
        this.update(true);
      };
      for (const ref of ['page', 'chain', 'hops', 'hubs']) r[ref].onchange = () => this.update(true);
      r.labels.onchange = () => this.kickRender();

      const chooseRelations = relations => {
        this.activeRels.clear();
        relations.filter(rel => this.relations.includes(rel)).forEach(rel => this.activeRels.add(rel));
        this.update(false);
      };
      r.allRels.onclick = () => chooseRelations(this.relations);
      r.noRels.onclick = () => chooseRelations([]);
      r.clinicalRels.onclick = () => chooseRelations(['臨床表現', '治以', '主治', '用方', '導致', '功用', '功效', '主脈', '傳變', '禁忌']);
      r.formulaRels.onclick = () => chooseRelations(['組成', '加減自', '加減用', '炮製', '用法', '劑量', '所本']);

      r.allTypes.onclick = () => {
        this.soloPrevTypes = null;
        const allOn = this.types.every(t => this.activeTypes.has(t));
        this.activeTypes.clear();
        if (allOn) {
          this.types.filter(t => t !== '度量單位').forEach(t => this.activeTypes.add(t));
          if (!this.activeTypes.size) this.types.forEach(t => this.activeTypes.add(t));
        } else {
          this.types.forEach(t => this.activeTypes.add(t));
        }
        this.update(false);
      };
      r.isolatedToggle.onclick = () => {
        this.showIsolated = !this.showIsolated;
        this.update(false);
      };

      const changePage = offset => { r.page.selectedIndex += offset; this.update(true); };
      r.prevPage.onclick = () => changePage(-1);
      r.nextPage.onclick = () => changePage(1);
      r.run.onclick = () => this.runPair();
      r.swap.onclick = () => { [r.a.value, r.b.value] = [r.b.value, r.a.value]; this.runPair(); };
      for (const input of [r.a, r.b]) input.onkeydown = event => { if (event.key === 'Enter') this.runPair(); };

      r.reset.onclick = () => {
        r.mode.value = 'graph'; r.page.value = ''; r.layout.value = 'sphere'; r.chain.checked = false;
        r.hops.value = '3'; r.hubs.checked = true; r.labels.checked = false;
        r.search.value = ''; this.hideResults();
        r.filters.open = false;
        this.mode = 'graph'; this.history = []; this.cursor = -1; this.pair = null; this.selected = null;
        this.focus = null; this.hover = null; this.paused = false; this.note = '';
        this.showIsolated = false; this.soloPrevTypes = null;
        this.activeTypes.clear();
        this.types.filter(type => type !== '度量單位').forEach(type => this.activeTypes.add(type));
        if (!this.activeTypes.size) this.types.forEach(type => this.activeTypes.add(type));
        this.relations.forEach(rel => this.activeRels.add(rel));
        this.sphere.q = qNorm(qMul(qAxisAngle(1, 0, 0, -0.22), qAxisAngle(0, 1, 0, 0.35)));
        this.sphere.zoom = this.sphere.targetZoom = 1;
        this.sphere.velX = this.sphere.velY = 0;
        this.sphere.fly = null;
        this.sphere.autoRotate = true;
        this.showScanMessage('點選實體或關係的頁碼查閱掃描原圖。'); this.showSide(false);
        this.resetPositions(); this.update(true);
      };

      r.back.onclick = () => this.stepHistory(-1);
      r.forward.onclick = () => this.stepHistory(1);
      r.detailsTab.onclick = () => this.showSide(false);
      r.scanTab.onclick = () => this.showSide(true);
      r.autorotate.onclick = () => {
        this.sphere.autoRotate = !this.sphere.autoRotate;
        r.autorotate.setAttribute('aria-pressed', String(this.sphere.autoRotate));
        r.autorotate.textContent = this.sphere.autoRotate ? '自轉中' : '自轉';
        this.kickRender();
      };
      r.zin.onclick = () => this.zoom(1.22);
      r.zout.onclick = () => this.zoom(0.82);
      r.fit.onclick = () => {
        if (this.isSphere) {
          this.sphere.targetZoom = 1;
          this.sphere.velX = this.sphere.velY = 0;
          this.sphere.fly = {
            from: [...this.sphere.q],
            to: qNorm(qMul(qAxisAngle(1, 0, 0, -0.22), qAxisAngle(0, 1, 0, 0.35))),
            t0: performance.now(),
            dur: 460
          };
          this.kickRender();
        } else {
          this.fit();
        }
      };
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
        if (this.isSphere) {
          this.sphere.fly = null;
          this.sphere.velX = 0; this.sphere.velY = 0;
          this.gesture = {sphere: true, x, y, lx: x, ly: y, moved: false};
        } else {
          this.gesture = {node: this.hit(x, y, true), x, y, camera: {...this.camera}, moved: false};
        }
        canvas.setPointerCapture(event.pointerId);
        canvas.classList.add('is-dragging');
      });

      canvas.addEventListener('pointermove', event => {
        const [x, y] = this.pointer(event);
        if (!this.gesture) {
          const node = this.hoveredNode(x, y);
          const changed = node !== this.hover;
          this.hover = node;
          if (node && this.isSphere) this.sphere.velX = this.sphere.velY = 0;
          canvas.style.cursor = node ? 'pointer' : 'grab';
          this.tooltip(node, x, y);
          if (changed) this.kickRender();
          return;
        }
        if (this.gesture.sphere) {
          if (Math.hypot(x - this.gesture.x, y - this.gesture.y) > 3.5) this.gesture.moved = true;
          if (!this.gesture.moved) return;
          this.hover = null;
          this.tooltip(null);
          const dx = x - this.gesture.lx, dy = y - this.gesture.ly;
          this.gesture.lx = x; this.gesture.ly = y;
          const sens = 0.0058 / Math.sqrt(clamp(this.sphere.zoom, 0.6, 2.5));
          const qY = qAxisAngle(0, 1, 0, dx * sens);
          const qX = qAxisAngle(1, 0, 0, -dy * sens);
          this.sphere.q = qNorm(qMul(qMul(qY, qX), this.sphere.q));
          this.sphere.velX = dx * sens * 0.65;
          this.sphere.velY = -dy * sens * 0.65;
          this.kickRender();
          return;
        }
        const {node, x: startX, y: startY, camera} = this.gesture;
        if (Math.hypot(x - startX, y - startY) > 4) this.gesture.moved = true;
        if (!this.gesture.moved) return;
        this.hover = null;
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
        if (!gesture || gesture.moved || event.type === 'pointercancel') {
          if (gesture?.sphere && this.isSphere) this.kickRender();
          return;
        }
        const [x, y] = this.pointer(event);
        const target = this.isSphere ? this.hitSphere(x, y) : this.hit(x, y);
        if (target?.s) {
          if (this.sideCollapsed) this.setSideCollapsed(false);
          this.selectEdge(target);
        } else if (target) {
          if (this.sideCollapsed) this.setSideCollapsed(false);
          this.selectNode(target);
          if (this.isSphere) this.flyToNode(target);
        } else {
          this.selected = null;
          this.updateView(false);
          this.renderDetails();
        }
      };
      canvas.addEventListener('pointerup', release);
      canvas.addEventListener('pointercancel', release);
      canvas.addEventListener('pointerleave', () => {
        canvas.style.cursor = 'grab';
        if (this.hover) { this.hover = null; this.tooltip(null); this.kickRender(); }
      });
      canvas.addEventListener('dblclick', event => {
        const [x, y] = this.pointer(event);
        const node = this.isSphere ? this.hitSphere(x, y, true) : this.hit(x, y, true);
        if (node && this.mode === 'graph') this.toggleFocus(node);
        else if (!node && this.isSphere) r.fit.click();
      });
      canvas.addEventListener('wheel', event => {
        event.preventDefault();
        this.zoom(event.deltaY < 0 ? 1.14 : 0.88, ...this.pointer(event));
      }, {passive: false});
      canvas.addEventListener('keydown', event => {
        if (event.key === '+' || event.key === '=') this.zoom(1.22);
        if (event.key === '-') this.zoom(0.82);
        if (event.key === '0') r.fit.click();
        if (event.key === ' ' && this.isSphere) { event.preventDefault(); r.autorotate.click(); }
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
        const badge = element('small', 'kgx-muted', node.type);
        badge.style.color = this.nodeColor(node);
        button.append(badge);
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
      this.update(true);
    }

    jump(node, history = true) {
      if (!node) return;
      if (this.sideCollapsed) this.setSideCollapsed(false);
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
      if (!this.showIsolated && node.edges.length === 0) this.showIsolated = true;
      this.selectNode(node, history, false);
      if (!this.visibleNodes.includes(node)) {
        this.showIsolated = true;
        this.selectNode(node, false, false);
      }
      if (this.visibleNodes.includes(node) && this.width) {
        if (this.isSphere) {
          this.flyToNode(node, Math.max(this.sphere.targetZoom, 1.18));
        } else if (!this.focus && !(this.refs.chain.checked && !this.isForce)) {
          const k = clamp(Math.max(this.camera.k, .95), .04, 6);
          this.camera = {x: this.width / 2 - node.x * k, y: this.height / 2 - node.y * k, k};
          this.draw();
        }
      }
    }

    flyToNode(node, targetZoom = null) {
      if (!node) return;
      const len = Math.hypot(node.sx, node.sy, node.sz) || 1;
      const u = [node.sx / len, node.sy / len, node.sz / len];
      const mat = qToMat(this.sphere.q);
      const cur = matMulVec(mat, u[0], u[1], u[2]);
      const curLen = Math.hypot(cur[0], cur[1], cur[2]) || 1;
      const curU = [cur[0] / curLen, cur[1] / curLen, cur[2] / curLen];
      const delta = qFromTo(curU, [0, 0, 1]);
      const target = qNorm(qMul(delta, this.sphere.q));
      this.sphere.velX = 0; this.sphere.velY = 0;
      this.sphere.fly = {from: [...this.sphere.q], to: target, t0: performance.now(), dur: 480};
      if (targetZoom != null) this.sphere.targetZoom = clamp(targetZoom, 0.45, 3.2);
      this.kickRender();
    }

    selectNode(node, history = true, fit = false) {
      if (history && this.history[this.cursor] !== node.id) {
        this.history.splice(this.cursor + 1);
        this.history.push(node.id);
        this.cursor = this.history.length - 1;
      }
      this.selected = node;
      this.showSide(false);
      this.update(fit || (this.mode === 'graph' && this.refs.chain.checked && !this.isForce && !this.isSphere));
    }

    selectEdge(edge) {
      this.selected = edge;
      this.showSide(false);
      this.kickRender();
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
      this.update(true);
    }

    onPage(item) {
      return item.pages.includes(this.scope) || item.sources.some(source => source.page_id === this.scope);
    }

    base() {
      const scopeNodes = this.model.nodes.filter(node => !this.scope || this.onPage(node));
      const scopeNodeSet = new Set(scopeNodes);
      const scopeEdges = this.model.edges.filter(edge => this.activeRels.has(edge.rel) && (!this.scope || this.onPage(edge)));
      for (const edge of scopeEdges) for (const node of [edge.s, edge.t]) if (!scopeNodeSet.has(node)) {
        scopeNodeSet.add(node); scopeNodes.push(node);
      }

      // Compute connectivity BEFORE activeTypes filter so toggling one type never vanishes linked nodes of other types
      const scopeDeg = new Map(scopeNodes.map(n => [n, 0]));
      for (const edge of scopeEdges) {
        if (scopeNodeSet.has(edge.s) && scopeNodeSet.has(edge.t)) {
          scopeDeg.set(edge.s, (scopeDeg.get(edge.s) || 0) + 1);
          scopeDeg.set(edge.t, (scopeDeg.get(edge.t) || 0) + 1);
        }
      }
      const hasAnyEdges = scopeEdges.length > 0;
      this.autoFallbackIsolated = !this.showIsolated && !hasAnyEdges && scopeNodes.length > 0;

      // Count per-type nodes & isolated counts for bottom chip bar
      const typeCounts = new Map(this.types.map(t => [t, 0]));
      let isolatedTotal = 0;
      for (const node of scopeNodes) {
        const isIso = (scopeDeg.get(node) || 0) === 0;
        if (isIso) isolatedTotal++;
        if (!isIso || this.showIsolated || this.autoFallbackIsolated) {
          typeCounts.set(node.type, (typeCounts.get(node.type) || 0) + 1);
        }
      }
      this.hiddenIsolatedCount = (!this.showIsolated && !this.autoFallbackIsolated) ? isolatedTotal : 0;
      this.totalIsolatedInScope = isolatedTotal;
      this.typeCounts = typeCounts;

      const nodes = scopeNodes.filter(node =>
        this.activeTypes.has(node.type) &&
        ((scopeDeg.get(node) || 0) > 0 || this.showIsolated || this.autoFallbackIsolated)
      );
      const nodeSet = new Set(nodes);
      const edges = new Set(scopeEdges.filter(edge => nodeSet.has(edge.s) && nodeSet.has(edge.t)));
      return {nodes, edges};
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
      r.autorotate.hidden = !this.isSphere;
      r.autorotate.setAttribute('aria-pressed', String(this.sphere.autoRotate));
      r.autorotate.textContent = this.sphere.autoRotate ? '自轉中' : '自轉';
      r.fit.textContent = this.isSphere ? '回正' : '全覽';
      r.typebar.hidden = this.isPair;

      const base = this.base();

      // Update bottom type chips & relation chips state + counts
      for (const button of r.types.children) {
        const type = button.dataset.filter;
        const on = this.activeTypes.has(type);
        const cnt = this.typeCounts?.get(type) ?? 0;
        button.setAttribute('aria-pressed', String(on));
        button.classList.toggle('is-off', !on);
        button.classList.toggle('is-zero', cnt === 0);
        const countEl = button.querySelector('.kgx-chip-count');
        if (countEl) countEl.textContent = String(cnt);
      }
      for (const button of r.relations.children) {
        button.setAttribute('aria-pressed', String(this.activeRels.has(button.dataset.filter)));
      }
      r.allTypes.textContent = this.types.every(t => this.activeTypes.has(t)) ? '精簡' : '全顯';
      const isoCount = this.totalIsolatedInScope || 0;
      r.isolatedToggle.hidden = isoCount === 0;
      r.isolatedToggle.setAttribute('aria-pressed', String(this.showIsolated || this.autoFallbackIsolated));
      r.isolatedToggle.textContent = (this.showIsolated || this.autoFallbackIsolated) ? `孤立點 ${isoCount}` : `隱藏孤立點 ${isoCount}`;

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
          // A formula's second hop owns the doses and processing. In the merged
          // view, following all edges of a shared herb would import other books' or formulas' doses.
          const localFormula = this.options.semantic && this.focus && root.type === '方劑';
          const result = localFormula ?
            trace(root, new Set([...base.edges].filter(edge => edge.entryId === root.id)), 2, false) :
            trace(root, base.edges, r.chain.checked ? Number(r.hops.value) : 1,
              r.chain.checked && r.hubs.checked, r.chain.checked);
          if (this.focus || (!this.isForce && !this.isSphere)) {
            this.visibleNodes = [...result.nodes];
            this.visibleEdges = [...result.edges];
          } else {
            this.emphasis = result;
          }
        } else if (selectedNode && base.nodes.includes(selectedNode)) {
          this.emphasis = trace(selectedNode, base.edges, 1, false);
        }
        if (!this.isForce && !this.isSphere) this.arrangeClinical();
        else if (this.isForce && !this.scope && !this.focus) this.activeAnchors = this.centerVotes;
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
        counts.set(edge.s, (counts.get(edge.s) || 0) + 1);
        counts.set(edge.t, (counts.get(edge.t) || 0) + 1);
      }
      for (const node of this.visibleNodes) {
        node.degree = counts.get(node) || 0;
        node.r = this.isSphere
          ? clamp(4.2 + Math.sqrt(node.degree) * 1.45, 4.2, 13.5)
          : this.isForce ? clamp(4.1 + Math.sqrt(node.degree) * 1.1, 4, 13) : 6.5;
        if (this.lineage && node.type !== '方劑') node.r = 5;
      }

      if (this.isSphere) {
        const sig = this.visibleNodes.map(n => n.id).join(',') + '|' + this.visibleEdges.length;
        if (sig !== this.sphereLayoutSig) {
          this.sphereLayoutSig = sig;
          this.arrangeSphere();
        }
      }

      const local = this.isForce && this.options.semantic && this.focus?.semanticKind === '方剂';
      if (local && (fit || this.arrangedFormula !== this.focus)) this.arrangeFormula();
      if (!local && this.arrangedFormula && this.isForce && !this.focus) this.resetPositions();
      this.arrangedFormula = local ? this.focus : null;
      this.heat = local ? 0 : this.isForce && fit ? .84 : this.heat;
      this.status();
      r.png.disabled = r.svg.disabled = !this.visibleNodes.length;
      if (this.isSphere) {
        this.kickRender();
      } else if (fit && this.width) {
        this.fit();
      } else {
        this.draw();
      }
      this.animate();
    }

    status() {
      const context = this.scope ? this.model.pages.get(this.scope) : null;
      const scopeName = context?.note || context?.label || this.scopeLabel;
      const count = `${this.visibleNodes.length} 實體 · ${this.visibleEdges.length} 關係`;
      const isoNote = this.hiddenIsolatedCount > 0 ? `已隱 ${this.hiddenIsolatedCount} 孤立點` :
        this.autoFallbackIsolated ? '本頁無關聯邊，顯示全部實體' : '';
      const focus = this.focus && this.mode === 'graph' ? '局部子圖 · ' + this.focus.name : '';
      const order = this.mode === 'graph' && !this.isForce && !this.isSphere ? '箭頭依辨證順序排列' : '';
      const main = this.note || [this.arrangedFormula ? '' : scopeName, count, isoNote, focus, order].filter(Boolean).join('　｜　');
      const hint = this.isSphere
        ? '左鍵拖拽旋轉 · 滾輪縮放 · 懸停實體高亮 · 點擊溯源'
        : '拖拽平移 · 滾輪縮放 · 懸停實體高亮 · 雙擊聚焦';
      this.refs.status.innerHTML = '';
      const line1 = element('div', 'kgx-hud-main', main);
      const line2 = element('div', 'kgx-hud-hint', hint);
      this.refs.status.append(line1, line2);
    }

    // ---- 3D Spherical Constellation Layout (Fibonacci Sphere + Type Bands + Spherical Relaxation) ----
    arrangeSphere() {
      const nodes = this.visibleNodes;
      const n = nodes.length;
      if (!n) return;

      // 1. Generate N uniformly distributed points on unit sphere (Fibonacci spiral)
      const goldenAngle = Math.PI * (3 - Math.sqrt(5));
      const slots = [];
      for (let i = 0; i < n; i++) {
        const y = (1 - (2 * (i + 0.5)) / n) * 0.93;
        const rr = Math.sqrt(Math.max(0, 1 - y * y));
        const phi = i * goldenAngle;
        const x = Math.cos(phi) * rr;
        const z = Math.sin(phi) * rr;
        slots.push({x, y, z, az: Math.atan2(z, x), absY: Math.abs(y)});
      }
      // Sweep slots cleanly by longitude so each entity type gets a contiguous constellation wedge
      slots.sort((a, b) => a.az - b.az);

      // 2. Group nodes by type in semantic order; within each type put high-degree hubs near the equator
      const byType = new Map();
      for (const node of nodes) {
        if (!byType.has(node.type)) byType.set(node.type, []);
        byType.get(node.type).push(node);
      }
      const orderedTypes = [...byType.keys()].sort((a, b) => {
        const ia = typeOrder.indexOf(a), ib = typeOrder.indexOf(b);
        return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib) || collator.compare(a, b);
      });

      const maxDeg = Math.max(1, ...nodes.map(node => node.degree));
      let offset = 0;
      for (const type of orderedTypes) {
        const group = byType.get(type);
        group.sort((a, b) => b.degree - a.degree || compareNames(a, b));
        const wedge = slots.slice(offset, offset + group.length);
        offset += group.length;
        // Put high-degree hubs closer to equator (small |y|) for clearer visibility
        wedge.sort((a, b) => a.absY - b.absY);
        for (let i = 0; i < group.length; i++) {
          const node = group[i], slot = wedge[i];
          const degNorm = Math.sqrt(node.degree / maxDeg);
          // Subtle multi-shell depth: hubs slightly proud on outer shell (0.98~1.05), leaves slightly inward (0.87~0.96)
          node.srad = n <= 24 ? 0.88 + 0.10 * degNorm : 0.87 + 0.18 * degNorm;
          node.sx = slot.x * node.srad;
          node.sy = slot.y * node.srad;
          node.sz = slot.z * node.srad;
        }
      }

      // 3. Gentle spherical relaxation: pull connected nodes softly closer along the globe surface
      //    while repelling very close neighbors, ALWAYS re-projecting onto target spherical shell so it never collapses.
      if (n > 2 && this.visibleEdges.length > 0) {
        const iters = n > 550 ? 14 : n > 250 ? 22 : 34;
        const minChord = clamp(2.15 / Math.sqrt(n), 0.065, 0.36);
        const minChord2 = minChord * minChord;
        const fx = new Float32Array(n);
        const fy = new Float32Array(n);
        const fz = new Float32Array(n);
        const idxMap = new Map(nodes.map((node, i) => [node, i]));

        for (let iter = 0; iter < iters; iter++) {
          const step = 0.24 * (1 - iter / (iters + 4));
          fx.fill(0); fy.fill(0); fz.fill(0);

          // Edge attraction along surface
          for (const edge of this.visibleEdges) {
            const ia = idxMap.get(edge.s), ib = idxMap.get(edge.t);
            if (ia == null || ib == null || ia === ib) continue;
            const a = nodes[ia], b = nodes[ib];
            const dx = b.sx - a.sx, dy = b.sy - a.sy, dz = b.sz - a.sz;
            const d = Math.hypot(dx, dy, dz) || 1;
            const ideal = edge.rel === '組成' ? minChord * 1.35 : minChord * 1.9;
            if (d > ideal) {
              const pull = Math.min(0.14, (d - ideal) * 0.055) / d;
              fx[ia] += dx * pull; fy[ia] += dy * pull; fz[ia] += dz * pull;
              fx[ib] -= dx * pull; fy[ib] -= dy * pull; fz[ib] -= dz * pull;
            }
          }

          // Local angular repulsion to preserve generous breathing room between nodes
          for (let i = 0; i < n; i++) {
            const a = nodes[i];
            for (let j = i + 1; j < n; j++) {
              const b = nodes[j];
              let dx = a.sx - b.sx, dy = a.sy - b.sy, dz = a.sz - b.sz;
              const d2 = dx * dx + dy * dy + dz * dz;
              if (d2 >= minChord2 * 2.1 || d2 < 1e-8) continue;
              const d = Math.sqrt(d2);
              const push = (minChord * 1.45 - d) * 0.28 / d;
              dx *= push; dy *= push; dz *= push;
              fx[i] += dx; fy[i] += dy; fz[i] += dz;
              fx[j] -= dx; fy[j] -= dy; fz[j] -= dz;
            }
          }

          // Apply tangential step and re-project firmly onto each node's spherical shell
          for (let i = 0; i < n; i++) {
            const node = nodes[i];
            const nx = node.sx + fx[i] * step;
            const ny = node.sy + fy[i] * step;
            const nz = node.sz + fz[i] * step;
            const len = Math.hypot(nx, ny, nz) || 1;
            const r = node.srad;
            node.sx = (nx / len) * r;
            node.sy = (ny / len) * r;
            node.sz = (nz / len) * r;
          }
        }
      }
    }

    resetPositions() {
      const anchorFor = new Map(this.centerVotes.map(anchor => [anchor.label, anchor]));
      // An occurrence graph consists of independent prescriptions. Start
      // them in separate cells; the merged graph retains a single force field.
      const formulas = this.model.nodes.filter(n => n.entryId && n.semanticKind === '方剂');
      const cols = Math.ceil(Math.sqrt(formulas.length * 1.18));
      const centers = new Map(formulas.map((n,i) => [n.id, {
        x: (i%cols - (cols-1)/2)*415, y: (Math.floor(i/cols) - (Math.ceil(formulas.length/cols)-1)/2)*348
      }]));
      this.model.nodes.forEach((node, index) => {
        node.entryCenter = centers.get(node.entryId);
        const anchor = node.entryCenter || anchorFor.get(clusters[node.cluster]);
        const angle = index * 2.399963;
        const radius = node.entryCenter && node.id === node.entryId ? 0 : .28 + .74 * Math.sqrt(hash(node.id + 'radius'));
        const spread = node.entryCenter ? 129 : Math.max(165, Math.sqrt(this.model.nodes.length) * 11);
        node.x = (anchor?.x || 0) + Math.cos(angle) * (anchor?.rx || spread) * radius;
        node.y = (anchor?.y || 0) + Math.sin(angle) * (anchor?.ry || spread) * radius;
        node.vx = 0; node.vy = 0; node.pinned = false;
      });
    }

    arrangeFormula() {
      // Preserve the source order of the herbs. A shared amount has one
      // target, aligned with its members, even when their names are merged.
      const root = this.focus, nodes = this.visibleNodes, edges = this.visibleEdges;
      const primary = new Set(edges.filter(e => e.s === root).map(e => e.t));
      const herbs = [...primary].filter(n => n.semanticKind === '药材');
      const attrs = [...primary].filter(n => n.semanticKind !== '药材');
      const put = (n,x,y) => {
        n.x=x; n.y=y; n.vx=n.vy=0; n.pinned=false;
      };
      const stack = (group,x,step) => group.forEach((n,i)=>put(n,x,(i-(group.length-1)/2)*step));
      put(root,0,0);
      stack(herbs,185,43);
      stack(attrs,-205,52);
      const hasModifiers=nodes.some(n => ['条件','加减'].includes(n.semanticKind));
      const sources = new Map();
      for (const e of edges) {
        if (!sources.has(e.t)) sources.set(e.t,[]);
        sources.get(e.t).push(e.s);
      }
      const columns = new Map();
      for (const n of nodes) {
        if (n === root || primary.has(n)) continue;
        const x = ({'药材':-380,'炮制':330,'条件':460,'加减':590,'剂量':hasModifiers ? 725 : 510})[n.semanticKind] ?? 330;
        const parents = sources.get(n) || [];
        const center = parents.reduce((sum,item)=>sum+item.y,0)/Math.max(1,parents.length);
        const y = center + (n.semanticKind==='炮制' ? -12 : n.semanticKind==='剂量' ? 12 : 0);
        if (!columns.has(x)) columns.set(x,[]);
        columns.get(x).push({n,y});
      }
      for (const [x,group] of columns) {
        group.sort((a,b)=>a.y-b.y);
        let last=-Infinity;
        for (const {n,y} of group) {
          put(n,x,Math.max(last+33,y));
          last=n.y;
        }
      }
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
        this.guides.push({
          x: i * columnWidth, y: 0, w: columnWidth - 10, h: 100 + max * 35,
          label: ['甲方獨有', '兩方共有', '乙方獨有'][i]
        });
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

    kickRender() {
      if (this.isSphere) {
        this.sphereNeedsLoop = true;
        this.animate();
      } else {
        this.draw();
      }
    }

    animate() {
      if (this.frame) return;
      if (this.isSphere) {
        this.sphere.lastTs = performance.now();
        const stepSphere = now => {
          this.frame = null;
          if (!this.isSphere) return;
          const dt = Math.min(48, Math.max(0, now - (this.sphere.lastTs || now)));
          this.sphere.lastTs = now;
          let keepRunning = false;

          // Smooth camera fly-to animation (SLERP)
          if (this.sphere.fly) {
            const p = clamp((now - this.sphere.fly.t0) / this.sphere.fly.dur, 0, 1);
            const ease = 1 - Math.pow(1 - p, 3);
            this.sphere.q = qSlerp(this.sphere.fly.from, this.sphere.fly.to, ease);
            if (p >= 1) this.sphere.fly = null;
            else keepRunning = true;
          } else if (!this.gesture) {
            // Drag inertia
            if (Math.hypot(this.sphere.velX, this.sphere.velY) > 0.00018) {
              const qY = qAxisAngle(0, 1, 0, this.sphere.velX);
              const qX = qAxisAngle(1, 0, 0, this.sphere.velY);
              this.sphere.q = qNorm(qMul(qMul(qY, qX), this.sphere.q));
              this.sphere.velX *= 0.91;
              this.sphere.velY *= 0.91;
              keepRunning = true;
            } else {
              this.sphere.velX = 0; this.sphere.velY = 0;
              // Pause the orbit only for a node or an explicit selection.
              if (this.sphere.autoRotate && !this.hover && !this.selected && this.visibleNodes.length > 0) {
                const rot = qAxisAngle(0, 1, 0, dt * 0.00017);
                this.sphere.q = qNorm(qMul(rot, this.sphere.q));
                keepRunning = true;
              }
            }
          }

          // Smooth zoom easing
          const zDiff = this.sphere.targetZoom - this.sphere.zoom;
          if (Math.abs(zDiff) > 0.001) {
            this.sphere.zoom += zDiff * 0.18;
            keepRunning = true;
          } else {
            this.sphere.zoom = this.sphere.targetZoom;
          }

          const hlMoving = this.drawSphere();
          if (keepRunning || hlMoving || this.sphereNeedsLoop) {
            this.sphereNeedsLoop = false;
            this.frame = requestAnimationFrame(stepSphere);
          }
        };
        this.frame = requestAnimationFrame(stepSphere);
        return;
      }

      if (!this.isForce || this.paused || this.heat < .025) return;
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
            const d2 = dx * dx + dy * dy;
            if (d2 >= cell * cell) continue;
            const force = Math.min(12, 1850 / Math.max(d2, 1)) * heat / Math.sqrt(d2);
            node.vx += dx * force; node.vy += dy * force;
          }
        }
        const anchor = (!this.focus && !this.scope && node.entryCenter) ||
          this.activeAnchors.find(item => item.label === clusters[node.cluster]);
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
      let top = 16, bottom = 48;
      if (this.arrangedFormula) {
        // The type controls sit above zoom on phones, and move to the top
        // in a short canvas. Reserve the space actually occupied by each.
        for (const bar of [this.refs.status, this.refs.typebar, this.refs.fit.parentElement]) {
          if (!bar.offsetHeight) continue;
          const end = bar.offsetTop + bar.offsetHeight;
          if (end <= this.height / 2) top = Math.max(top, end + 5);
          else bottom = Math.max(bottom, this.height - bar.offsetTop + 5);
        }
      }
      const k = clamp(Math.min((this.width - 36) / w, (this.height - top - bottom) / h), .035, 2);
      this.camera = {x: this.width / 2 - (x + w / 2) * k, y: (this.height + top - bottom) / 2 - (y + h / 2) * k, k};
      this.fittedFormula = this.arrangedFormula ? {...this.camera} : null;
      this.draw();
    }

    zoom(factor, x = this.width / 2, y = this.height / 2) {
      if (this.isSphere) {
        this.sphere.targetZoom = clamp(this.sphere.targetZoom * factor, 0.45, 3.2);
        this.kickRender();
        return;
      }
      const [wx, wy] = this.world(x, y);
      const k = clamp(this.camera.k * factor, .035, 6);
      this.camera = {x: x - wx * k, y: y - wy * k, k};
      this.draw();
    }

    // Hover uses the painted circles. Keep the larger hit area, text and
    // curve tests in hit()/hitSphere() for deliberate clicks and taps.
    hoveredNode(x, y) {
      const sphere = this.isSphere;
      const [px, py] = sphere ? [x, y] : this.world(x, y);
      let best = null, score = -Infinity;
      for (const node of this.visibleNodes || []) {
        const dx = px - (sphere ? node.px : node.x);
        const dy = py - (sphere ? node.py : node.y);
        const r = sphere ? node.sr : node.r;
        const d2 = dx * dx + dy * dy;
        const priority = sphere ? node.pz : -d2;
        if (d2 <= r * r && priority > score) {
          best = node;
          score = priority;
        }
      }
      return best;
    }

    computeActiveSpotlight() {
      if (!this.hover || this.hover.s) return null;
      const chain = this.refs.chain.checked;
      const hops = chain ? Number(this.refs.hops.value) : 1;
      const result = trace(this.hover, new Set(this.visibleEdges), hops, chain && this.refs.hubs.checked, chain);
      return {kind: 'node', primary: this.hover, ...result};
    }

    // ---- 3D Sphere Projection & Hit Testing (front-to-back depth priority) ----
    sphereGeom() {
      const W = this.width || 800, H = this.height || 500;
      const cx = W * 0.5;
      const cy = H * 0.445;
      const Rpx = Math.min(W, H) * 0.325 * this.sphere.zoom;
      const camD = 3.45;
      return {W, H, cx, cy, Rpx, camD};
    }

    project3D(x, y, z, mat, g) {
      const [rx, ry, rz] = matMulVec(mat, x, y, z);
      const persp = g.camD / Math.max(0.55, g.camD - rz);
      return [g.cx + rx * g.Rpx * persp, g.cy + ry * g.Rpx * persp, rz, persp];
    }

    hitSphere(px, py, onlyNodes = false) {
      if (!this.visibleNodes?.length) return null;
      // Front-to-back order (highest pz first) so foreground nodes always win over back-hemisphere nodes
      const frontFirst = [...this.visibleNodes].sort((a, b) => b.pz - a.pz);
      for (const node of frontFirst) {
        const hitR = Math.max(8, node.sr + 4.5);
        const d = Math.hypot(px - node.px, py - node.py);
        if (d <= hitR) return node;
      }
      for (const item of this.labelHits || []) {
        if (px >= item.x && py >= item.y && px <= item.x + item.w && py <= item.y + item.h) return item.node;
      }
      if (onlyNodes) return null;
      let bestEdge = null, bestDist = 7;
      for (const item of this.sphereEdgeHits || []) {
        const {edge, a, c, b} = item;
        if (px < Math.min(a[0], b[0], c[0]) - bestDist || px > Math.max(a[0], b[0], c[0]) + bestDist ||
          py < Math.min(a[1], b[1], c[1]) - bestDist || py > Math.max(a[1], b[1], c[1]) + bestDist) continue;
        let prev = a;
        for (let i = 1; i <= 10; i++) {
          const next = quadratic({a, c, b}, i / 10);
          const d = distanceToLine(px, py, prev, next);
          if (d < bestDist) { bestDist = d; bestEdge = edge; }
          prev = next;
        }
      }
      return bestEdge;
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
      const degText = item.degree > 0 ? ' · ' + item.degree + ' 條關聯' : ' · 孤立節點';
      tip.textContent = item.name + '\n' + item.type + degText + (item.aliases.length ? '\n別名：' + item.aliases.slice(0, 3).join('、') : '');
      const width = tip.offsetWidth, height = tip.offsetHeight;
      // Prefer the outer side of the graph so the tip leaves the center clear.
      const gap = Math.max(18, (this.isSphere ? item.sr : item.r * this.camera.k) + 8);
      const left = x - gap - width;
      const right = x + gap;
      const useLeft = left >= 6 && (x < this.width / 2 || right + width > this.width - 6);
      const top = y >= height + 16 ? y - height - 10 : y + gap;
      tip.style.left = clamp(useLeft ? left : right, 6, Math.max(6, this.width - width - 6)) + 'px';
      tip.style.top = clamp(top, 6, Math.max(6, this.height - height - 6)) + 'px';
    }

    // ---- 3D Sphere Renderer (Canvas 2D perspective + depth fog + celestial rings + smooth spotlight) ----
    drawSphere(targetCtx = null, customSize = null) {
      const W = customSize ? customSize.w : this.width;
      const H = customSize ? customSize.h : this.height;
      if (!W || !H || !this.visibleNodes) return false;

      const ctx = targetCtx || this.ctx;
      const dpr = targetCtx ? 1 : this.dpr;
      const night = this.night;
      const p = this.palette();
      const exporting = !!targetCtx;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalAlpha = 1;

      // 1. Atmospheric background gradient
      const g = customSize
        ? {W, H, cx: W * 0.5, cy: H * 0.49, Rpx: Math.min(W, H) * 0.36 * this.sphere.zoom, camD: 3.45}
        : this.sphereGeom();
      const bgGrad = ctx.createRadialGradient(g.cx, g.cy, g.Rpx * 0.1, g.cx, g.cy, Math.max(W, H) * 0.78);
      if (night) {
        bgGrad.addColorStop(0, '#162030');
        bgGrad.addColorStop(0.52, '#101620');
        bgGrad.addColorStop(1, '#090d14');
      } else {
        bgGrad.addColorStop(0, '#fdf9ef');
        bgGrad.addColorStop(0.65, '#f6eedb');
        bgGrad.addColorStop(1, '#ebe0c6');
      }
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, W, H);

      // Subtle ambient ink-cosmos particles in night mode
      if (night) {
        for (const s of ambientStars) {
          ctx.fillStyle = `rgba(170,205,245,${s.a})`;
          ctx.beginPath();
          ctx.arc(s.x * W, s.y * H, s.r, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (!exporting) this.refs.map.hidden = true;

      if (!this.visibleNodes.length) {
        ctx.fillStyle = p.muted;
        ctx.font = '14px "Microsoft JhengHei", "Microsoft YaHei", sans-serif';
        ctx.textAlign = 'center';
        const lines = ['目前沒有可顯示的節點', '請調整類型篩選或顯示孤立點'];
        lines.forEach((text, i) => ctx.fillText(text, W / 2, H / 2 + i * 23 - 10));
        ctx.textAlign = 'start';
        return false;
      }

      const mat = qToMat(this.sphere.q);
      const spotlight = exporting ? null : this.computeActiveSpotlight();
      const selection = !exporting && !spotlight ? this.selected : null;
      const chain = !exporting && !spotlight && this.refs.chain.checked ? this.emphasis : null;
      let hlMoving = false;

      // 2. Subtle celestial armillary guide rings (渾天儀經緯線)
      this.drawArmillaryRings(ctx, mat, g, night, spotlight ? 0.45 : 1);

      // 3. Project all visible nodes & smooth spotlight brightness lerp
      const zoomRScale = clamp(Math.pow(this.sphere.zoom, 0.32), 0.72, 1.55);
      for (const node of this.visibleNodes) {
        const [px, py, pz, persp] = this.project3D(node.sx, node.sy, node.sz, mat, g);
        node.px = px; node.py = py; node.pz = pz; node.persp = persp;
        const depth01 = clamp((pz + 1.12) / 2.24, 0, 1);
        node.depth01 = depth01;

        let targetHl = 0.5;
        if (spotlight) {
          if (node === spotlight.primary) targetHl = 1.35;
          else if (spotlight.nodes.has(node)) {
            const dist = spotlight.distances?.get(node) ?? 1;
            targetHl = dist <= 1 ? 1.0 : dist === 2 ? 0.78 : 0.62;
          } else {
            targetHl = 0.0;
          }
        } else if (node === selection || chain?.nodes.has(node)) {
          targetHl = 1;
        }
        if (!spotlight) {
          node._hl = targetHl;
        } else {
          const diff = targetHl - (node._hl ?? 0.5);
          if (Math.abs(diff) > 0.008) {
            node._hl = (node._hl ?? 0.5) + diff * 0.24;
            hlMoving = true;
          } else {
            node._hl = targetHl;
          }
        }
        const focusBoost = node._hl > 1.05 ? 1.38 : node._hl > 0.7 ? 1.12 : 1.0;
        node.sr = node.r * (0.48 + 0.68 * depth01) * zoomRScale * focusBoost;
      }

      // 4. Draw 3D inward-curved edges (split dimmed background edges first, bright focal edges on top)
      const edgeHits = [];
      const edgeLabels = [];
      const bgEdges = [], fgEdges = [];
      for (const edge of this.visibleEdges) {
        const isLit = spotlight ? spotlight.edges.has(edge) : edge === selection || chain?.edges.has(edge);
        if (isLit) fgEdges.push(edge);
        else bgEdges.push(edge);
      }

      const drawEdgeList = (list, isFg) => {
        const seenFgKey = isFg ? new Set() : null;
        for (const edge of list) {
          if (isFg) {
            const pairKey = edge.s.id + '|' + edge.t.id + '|' + edge.rel;
            if (seenFgKey.has(pairKey)) continue;
            seenFgKey.add(pairKey);
          }
          const s = edge.s, t = edge.t;
          const depthAvg = (s.depth01 + t.depth01) * 0.5;
          // 3D midpoint bent gently toward the sphere center so chords sweep gracefully inside the globe
          let mx = (s.sx + t.sx) * 0.5, my = (s.sy + t.sy) * 0.5, mz = (s.sz + t.sz) * 0.5;
          const mLen = Math.hypot(mx, my, mz);
          if (mLen < 0.12) {
            const ang = hash(edge.id) * Math.PI * 2;
            mx += Math.cos(ang) * 0.22; my += Math.sin(ang) * 0.22;
          }
          const bend = s === t ? 1.24 : 0.78;
          const [cx, cy] = this.project3D(mx * bend, my * bend, mz * bend, mat, g);
          const a = [s.px, s.py], c = [cx, cy], b = [t.px, t.py];

          const tint = semanticColor(edge, night);
          const isSelected = edge === selection;
          const alpha = isFg ? 1 : spotlight ? fadedEdgeOpacity : idleEdgeOpacity(this.visibleEdges.length, tint, depthAvg);
          const width = isSelected ? 2.8 : isFg ? 2.1 + .4 * depthAvg : idleEdgeWidth;
          const stroke = tint || (isSelected ? (night ? '#ff9b87' : '#a63620') :
            isFg ? (night ? '#74c0fc' : '#245a8a') : (night ? '#6f87a8' : '#7b6c5a'));
          if (!exporting) edgeHits.push({edge, a, c, b});
          ctx.save();
          ctx.globalAlpha = alpha;
          ctx.strokeStyle = stroke;
          ctx.lineWidth = width;
          if (dashed(edge)) ctx.setLineDash([5, 4]);
          if (isFg && night) {
            ctx.shadowColor = rgba(stroke, 0.48);
            ctx.shadowBlur = 5;
          }
          ctx.beginPath();
          ctx.moveTo(a[0], a[1]);
          ctx.quadraticCurveTo(c[0], c[1], b[0], b[1]);
          ctx.stroke();

          // Directional arrowhead on highlighted edges (or crisp front edges on compact graphs)
          const showArrow = isFg || (!spotlight && this.visibleEdges.length <= 80 && depthAvg > 0.52);
          if (showArrow && s !== t) {
            const ang = Math.atan2(b[1] - c[1], b[0] - c[0]);
            const tipX = b[0] - Math.cos(ang) * (t.sr + 2);
            const tipY = b[1] - Math.sin(ang) * (t.sr + 2);
            const sz = isFg ? 7.2 : 5.2;
            ctx.fillStyle = stroke;
            ctx.beginPath();
            ctx.moveTo(tipX, tipY);
            ctx.lineTo(tipX - Math.cos(ang + 0.48) * sz, tipY - Math.sin(ang + 0.48) * sz);
            ctx.lineTo(tipX - Math.cos(ang - 0.48) * sz, tipY - Math.sin(ang - 0.48) * sz);
            ctx.closePath();
            ctx.fill();
          }
          ctx.restore();

          if (isFg || (!spotlight && this.refs.labels.checked && depthAvg > 0.58)) {
            const [lx, ly] = quadratic({a, c, b}, 0.52);
            edgeLabels.push({x: lx, y: ly, label: edge.inferred ? '組成（推）' : edge.rel, stroke, strong: isFg});
          }
        }
      };

      drawEdgeList(bgEdges, false);
      drawEdgeList(fgEdges, true);
      if (!exporting) this.sphereEdgeHits = edgeHits;

      // 5. Draw 3D spheres back-to-front (Painter's algorithm by pz; focal primary node ALWAYS on top)
      const sortedNodes = [...this.visibleNodes].sort((a, b) => {
        const ta = (spotlight && a === spotlight.primary) ? 2 : a._hl > 0.7 ? 1 : 0;
        const tb = (spotlight && b === spotlight.primary) ? 2 : b._hl > 0.7 ? 1 : 0;
        if (ta !== tb) return ta - tb;
        return a.pz - b.pz;
      });

      for (const node of sortedNodes) {
        const col = this.nodeColor(node);
        const hl = node._hl;
        const depth01 = node.depth01;
        const isPrimary = spotlight && node === spotlight.primary;
        const isLit = spotlight ? spotlight.nodes.has(node) : hl > 0.65;
        const isDim = spotlight && !isLit;

        const alpha = isPrimary || isLit ? 1 : isDim ? .09 : sphereNodeOpacity(depth01);

        ctx.save();
        ctx.globalAlpha = clamp(alpha, 0.06, 1);

        // Outer soft glow for focal / highlighted nodes
        if (isPrimary || (isLit && night)) {
          ctx.shadowColor = isPrimary ? (night ? '#ffffff' : col) : rgba(col, 0.85);
          ctx.shadowBlur = isPrimary ? 18 : 10;
        }

        // 3D radial sphere shading for crisp front / highlighted beads; fast solid circle for tiny back/dim dots
        const r = node.sr;
        ctx.beginPath();
        ctx.arc(node.px, node.py, r, 0, Math.PI * 2);
        if (isDim) {
          ctx.fillStyle = night ? '#48556a' : '#b7aa97';
        } else if (r >= 4.2 && (depth01 > 0.38 || isLit)) {
          const grad = ctx.createRadialGradient(node.px - r * 0.32, node.py - r * 0.32, r * 0.12, node.px, node.py, r);
          grad.addColorStop(0, tintHex(col, night ? 0.58 : 0.45));
          grad.addColorStop(0.55, col);
          grad.addColorStop(1, tintHex(col, -0.35));
          ctx.fillStyle = grad;
        } else {
          ctx.fillStyle = col;
        }
        ctx.fill();

        // Crisp rim ring on focal & connected nodes
        if (isPrimary) {
          ctx.shadowBlur = 0;
          ctx.lineWidth = 2.4;
          ctx.strokeStyle = night ? '#ffffff' : '#24272b';
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(node.px, node.py, r + 4.2, 0, Math.PI * 2);
          ctx.lineWidth = 1.25;
          ctx.strokeStyle = rgba(col, 0.72);
          ctx.stroke();
        } else if (isLit) {
          ctx.shadowBlur = 0;
          ctx.lineWidth = 1.2;
          ctx.strokeStyle = night ? 'rgba(255,255,255,0.72)' : 'rgba(255,250,240,0.9)';
          ctx.stroke();
        }
        ctx.restore();
      }

      // 6. Edge relation pills (drawn above spheres, below node labels)
      if (edgeLabels.length && edgeLabels.length <= 42) {
        ctx.save();
        ctx.font = '600 10.5px "Microsoft JhengHei", "Microsoft YaHei", sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const placedE = [];
        for (const item of edgeLabels) {
          const w = ctx.measureText(item.label).width + 10;
          const h = 16;
          const bx = item.x - w / 2, by = item.y - h / 2;
          if (placedE.some(o => bx < o.x + o.w + 2 && bx + w + 2 > o.x && by < o.y + o.h + 2 && by + h + 2 > o.y)) continue;
          placedE.push({x: bx, y: by, w, h});
          ctx.fillStyle = night ? 'rgba(13,19,29,0.86)' : 'rgba(255,250,240,0.92)';
          ctx.strokeStyle = rgba(item.stroke, item.strong ? 0.65 : 0.35);
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(bx, by, w, h, 8);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = item.stroke;
          ctx.fillText(item.label, item.x, item.y + 0.5);
        }
        ctx.restore();
      }

      // 7. Smart anti-overlap labels (idle: front-hemisphere top hubs only; focused: focal + all connected neighbors!)
      const placed = [];
      const compact = this.visibleNodes.length <= 42;
      const maxIdleLabels = compact ? 42 : clamp(Math.round(18 + this.sphere.zoom * 10), 16, 36);
      let labelCandidates;
      if (spotlight) {
        labelCandidates = [...spotlight.nodes].filter(n => this.visibleNodes.includes(n)).sort((a, b) =>
          Number(b === spotlight.primary) - Number(a === spotlight.primary) ||
          (a.pz !== b.pz ? b.pz - a.pz : b.degree - a.degree)
        );
      } else {
        labelCandidates = this.visibleNodes
          .filter(n => compact ? n.pz > -0.15 : n.pz > 0.14)
          .sort((a, b) => (b.degree * 0.9 + b.depth01 * 8) - (a.degree * 0.9 + a.depth01 * 8));
      }

      ctx.save();
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      let drawnCount = 0;
      for (const node of labelCandidates) {
        const isPrimary = spotlight && node === spotlight.primary;
        const isLit = spotlight && spotlight.nodes.has(node);
        if (!spotlight && drawnCount >= maxIdleLabels) break;
        const text = isPrimary ? shortLabel(node.name, 14) : shortLabel(node.name, 7);
        const fs = isPrimary ? 13 : isLit ? 11.8 : clamp(10.5 + node.depth01 * 2, 10, 12.5);
        const weight = isPrimary ? 700 : isLit ? 600 : 500;
        ctx.font = `${weight} ${fs}px "Microsoft JhengHei", "Microsoft YaHei", sans-serif`;
        const tw = ctx.measureText(text).width;
        const padX = isPrimary ? 8 : 5;
        const bw = tw + padX * 2, bh = fs + 6;
        const bx = node.px - bw / 2;
        const by = node.py + node.sr + 4;

        // Avoid overlap (primary node always draws; neighbors get gentler tolerance)
        if (!isPrimary) {
          const margin = isLit ? 1 : 4;
          const overlaps = placed.some(o => bx < o.x + o.w + margin && bx + bw + margin > o.x && by < o.y + o.h + margin && by + bh + margin > o.y);
          if (overlaps) continue;
        }
        placed.push({x: bx, y: by, w: bw, h: bh, node});
        drawnCount++;

        const alpha = isPrimary || isLit ? 1 : sphereLabelOpacity(node.depth01);
        ctx.globalAlpha = alpha;
        if (isPrimary || isLit) {
          const col = this.nodeColor(node);
          ctx.fillStyle = night ? 'rgba(13,18,28,0.88)' : 'rgba(255,250,240,0.93)';
          ctx.strokeStyle = isPrimary ? col : rgba(col, 0.48);
          ctx.lineWidth = isPrimary ? 1.4 : 0.9;
          ctx.beginPath();
          ctx.roundRect(bx, by - 1, bw, bh, 6);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = night ? '#f4f8fc' : '#1f2328';
          ctx.fillText(text, node.px, by + 2);
        } else {
          ctx.shadowColor = night ? 'rgba(8,12,18,0.95)' : 'rgba(253,249,239,0.95)';
          ctx.shadowBlur = night ? 5 : 4;
          ctx.fillStyle = night ? 'rgba(226,236,248,0.92)' : 'rgba(38,34,29,0.88)';
          ctx.fillText(text, node.px, by + 1);
          ctx.shadowBlur = 0;
        }
      }
      ctx.restore();
      if (!exporting) this.labelHits = placed;
      return hlMoving;
    }

    drawArmillaryRings(ctx, mat, g, night, intensity = 1) {
      ctx.save();
      const baseColor = night ? '130,175,230' : '115,92,64';
      // Outer subtle celestial horizon halo
      const outerR = g.Rpx * (g.camD / Math.sqrt(g.camD * g.camD - 1)) * 1.03;
      ctx.beginPath();
      ctx.arc(g.cx, g.cy, outerR, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${baseColor},${(night ? 0.11 : 0.13) * intensity})`;
      ctx.lineWidth = 1;
      ctx.stroke();

      // 3 rotating great-circle wireframes (equator + 2 perpendicular meridians)
      const segs = 72;
      const rings = [
        t => [Math.cos(t), 0, Math.sin(t)],
        t => [Math.cos(t), Math.sin(t), 0],
        t => [0, Math.sin(t), Math.cos(t)]
      ];
      ctx.lineWidth = 0.85;
      for (const ringFn of rings) {
        ctx.beginPath();
        for (let i = 0; i <= segs; i++) {
          const ang = (i / segs) * Math.PI * 2;
          const [ux, uy, uz] = ringFn(ang);
          const [px, py] = this.project3D(ux * 1.03, uy * 1.03, uz * 1.03, mat, g);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.strokeStyle = `rgba(${baseColor},${(night ? 0.065 : 0.075) * intensity})`;
        ctx.stroke();
      }
      ctx.restore();
    }

    // ---- 2D Scene Renderer (2D force, clinical swimlanes, lineage, compare, path) ----
    paintScene(target, nodes, edges, scale, exporting = false) {
      const p = this.palette(), night = Number(this.night);
      const compact = nodes.length < 65;
      const spotlight = exporting ? null : this.computeActiveSpotlight();
      const dimmed = spotlight;
      const selection = !exporting && !spotlight ? this.selected : null;
      const selectedEdge = selection?.s ? selection : null;
      const selectedNode = selectedEdge ? null : selection;
      const chain = !exporting && !spotlight && this.refs.chain.checked ? this.emphasis : null;
      const drawText = (label, x, y, fill, size, weight = 400, opacity = 1) =>
        target('text', {x, y, fill, 'font-size': size, 'font-weight': weight, opacity}, label);
      const region = (x, y, w, h, label, tone) => {
        target('rect', {x, y, width: w, height: h, rx: 7, fill: tone, stroke: tone, opacity: .12, 'stroke-width': 1.5});
        drawText(label, x + 13, y + 22, tone, 15, 700);
      };
      if (!exporting || nodes === this.visibleNodes) {
        for (const anchor of this.activeAnchors) {
          const tone = anchor.color[night];
          target('ellipse', {cx: anchor.x, cy: anchor.y, rx: anchor.rx, ry: anchor.ry, fill: tone, stroke: tone, opacity: .095, 'stroke-width': 2});
          target('ellipse', {cx: anchor.x, cy: anchor.y, rx: anchor.rx, ry: anchor.ry, fill: 'none', stroke: tone, opacity: .21, 'stroke-width': 2});
          drawText(anchor.label, anchor.x - anchor.rx * .72, anchor.y - anchor.ry * .54, tone, 56, 700, .42);
        }
        for (const guide of this.guides) {
          const guideCols = this.night ? ['#7bbcf4', '#f1c875', '#f29283'] : ['#285f8c', '#8b620e', '#9b3e33'];
          const tone = this.mode === 'compare' ? guideCols[this.guides.indexOf(guide)] : p.blue;
          region(guide.x, guide.y, guide.w, guide.h, guide.label, tone);
        }
      }
      const alwaysEdgeLabels = this.mode === 'path' || (this.mode === 'lineage' && edges.length <= 28);
      const edgeLabels = [];
      for (const edge of edges) {
        const highlight = edge === selectedEdge;
        const strong = highlight || dimmed?.edges.has(edge) || chain?.edges.has(edge);
        const faded = dimmed ? !strong : false;
        const {a, c, b} = geometry(edge, this.reverse.has(edge));
        const tint = semanticColor(edge, this.night);
        const tone = tint || (highlight ? p.accent : this.mode === 'compare' ? this.paintNodeColor(edge.t) :
          this.mode === 'path' || strong ? p.blue : p.muted);
        const opacity = faded ? fadedEdgeOpacity : strong ? 1 : idleEdgeOpacity(edges.length, tint);
        target('path', {
          d: 'M ' + a.join(' ') + ' Q ' + c.join(' ') + ' ' + b.join(' '), fill: 'none',
          stroke: tone, opacity, 'stroke-dasharray': dashed(edge) || !edge.state && this.contextEdges.has(edge) ? '5 4' : 'none',
          'stroke-width': highlight ? 3 / Math.max(scale, .45) : strong ? 2.25 : idleEdgeWidth
        });
        if (strong || (!faded && !this.contextEdges.has(edge) && (compact || !this.isForce || scale > .95))) {
          const angle = Math.atan2(b[1] - c[1], b[0] - c[0]), size = strong ? 8 : 6;
          const pivot = spread => [b[0] - Math.cos(angle + spread) * size, b[1] - Math.sin(angle + spread) * size];
          target('path', {d: 'M ' + b.join(' ') + ' L ' + pivot(.51).join(' ') + ' L ' + pivot(-.51).join(' ') + ' Z', fill: tone, opacity});
        }
        const dense = this.options.semantic && edges.length > 24 && !this.refs.labels.checked;
        if (highlight || strong && spotlight?.kind === 'node' && !dense || (!faded && (alwaysEdgeLabels || this.refs.labels.checked))) {
          const [x, y] = quadratic({a, c, b}, .53);
          const excerpt = this.mode === 'lineage' && ['加減自', '加減用'].includes(edge.rel)
            ? edge.quote || edge.conditions[0] || '' : '';
          const label = excerpt.length > 16 ? excerpt.slice(0, 15) + '…' : excerpt || (edge.inferred ? '組成（推得）' : edge.rel);
          const size = 11, w = this.measureLabel(label, size, 600) + 7;
          edgeLabels.push({x, y, tone, label, size, w});
        }
      }
      if (edgeLabels.length <= 50 || exporting) {
        for (const item of edgeLabels) {
          target('rect', {x: item.x - item.w / 2, y: item.y - 11, width: item.w, height: 15, rx: 4, fill: p.canvas, opacity: .93});
          drawText(item.label, item.x - item.w / 2 + 3.5, item.y, item.tone, item.size, 600);
        }
      }
      const placed = [], seenNames = new Set();
      const ordered = [...nodes].sort((a, b) =>
        Number(b === spotlight?.primary || b === selectedNode) - Number(a === spotlight?.primary || a === selectedNode) ||
        Number(Boolean(dimmed?.nodes.has(b))) - Number(Boolean(dimmed?.nodes.has(a))) || b.degree - a.degree);
      if (!exporting) this.labelHits = [];
      for (const node of nodes) {
        const active = node === spotlight?.primary || node === selectedNode || node === this.hover || (selectedEdge && (selectedEdge.s === node || selectedEdge.t === node));
        const opacity = dimmed && !dimmed.nodes.has(node) && !active ? .10 : 1;
        target('circle', {
          cx: node.x, cy: node.y, r: node.r, fill: this.paintNodeColor(node), stroke: active ? p.accent : p.canvas,
          'stroke-width': active ? 2.7 : .8, opacity
        });
        if (node.pinned && this.isForce) target('circle', {cx: node.x, cy: node.y, r: 2, fill: p.canvas, opacity});
      }
      for (const node of ordered) {
        const active = node === spotlight?.primary || node === selectedNode || node === this.hover || (selectedEdge && (selectedEdge.s === node || selectedEdge.t === node));
        if (node.semanticKind !== '方剂' && this.isForce && !exporting && !compact && !active && !dimmed?.nodes.has(node) &&
          (scale < .31 ? node.degree < 13 : scale < .65 ? node.degree < 7 : node.degree < 2)) continue;
        const color = active ? p.accent : p.ink;
        const size = this.isForce ? clamp(12 / Math.max(scale, .42), 9, 18) : 13;
        const displayName = (this.isForce && !active && !exporting) ? shortLabel(node.name, 8) : node.name;
        const x = node.x + node.r + 4, y = node.y + size * .32;
        const width = this.measureLabel(displayName, size, active ? 700 : 500);
        if (this.mode === 'compare') {
          const key = node.x + ':' + node.y + ':' + node.key;
          if (seenNames.has(key)) continue;
          seenNames.add(key);
        }
        const box = {x, y: y - size, w: width, h: size + 3, node};
        if (this.isForce && !active && placed.some(other => box.x < other.x + other.w + 3 && box.x + box.w + 3 > other.x &&
          box.y < other.y + other.h && box.y + box.h > other.y)) continue;
        placed.push(box);
        if (this.arrangedFormula && !exporting) target('rect',{x:x-2,y:y-size,width:width+4,height:size+4,
          rx:3,fill:p.canvas,opacity:dimmed && !dimmed.nodes.has(node) ? .08 : .92});
        drawText(displayName, x, y, color, size, active ? 700 : 500, dimmed && !dimmed.nodes.has(node) && !active ? .12 : 1);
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
      if (this.isSphere) {
        this.drawSphere();
        return;
      }
      const ctx = this.ctx, {x, y, k} = this.camera, p = this.palette();
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.globalAlpha = 1;
      ctx.fillStyle = p.canvas;
      ctx.fillRect(0, 0, this.width, this.height);
      ctx.globalAlpha = .8;
      ctx.fillStyle = p.grid;
      const step = 24;
      for (let i = (x % step + step) % step; i < this.width; i += step) {
        for (let j = (y % step + step) % step; j < this.height; j += step) ctx.fillRect(i, j, 1.1, 1.1);
      }
      ctx.globalAlpha = 1;
      if (!this.visibleNodes.length) {
        ctx.fillStyle = p.muted;
        ctx.font = '14px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(this.isPair && !this.pair ? '請選擇兩個端點' : '目前沒有可顯示的關係或實體', this.width / 2, this.height / 2);
        ctx.textAlign = 'start';
      } else {
        ctx.translate(x, y); ctx.scale(k, k);
        this.paintScene((...args) => this.canvasPaint(...args), this.visibleNodes, this.visibleEdges, k);
      }
      this.drawMap(p);
    }

    drawMap(p) {
      const map = this.refs.map, ctx = this.mctx;
      map.hidden = this.isSphere || !!this.arrangedFormula || this.visibleNodes.length === 0;
      if (map.hidden) return;
      const b = this.graphBounds(), k = Math.min((map.width - 16) / b.w, (map.height - 16) / b.h);
      const x = (map.width - b.w * k) / 2 - b.x * k, y = (map.height - b.h * k) / 2 - b.y * k;
      this.mapViewport = {x, y, k};
      ctx.fillStyle = p.panel; ctx.fillRect(0, 0, map.width, map.height);
      ctx.globalAlpha = .37;
      ctx.beginPath();
      for (const edge of this.visibleEdges) {
        ctx.moveTo(edge.s.x * k + x, edge.s.y * k + y); ctx.lineTo(edge.t.x * k + x, edge.t.y * k + y);
      }
      ctx.strokeStyle = p.rule; ctx.stroke();
      ctx.globalAlpha = .9;
      for (const node of this.visibleNodes) {
        ctx.fillStyle = this.paintNodeColor(node);
        ctx.fillRect(node.x * k + x - 1, node.y * k + y - 1, 3, 3);
      }
      const [wx, wy] = this.world(0, 0);
      ctx.globalAlpha = .16; ctx.fillStyle = p.blue;
      const w = this.width / this.camera.k * k, h = this.height / this.camera.k * k;
      ctx.fillRect(wx * k + x, wy * k + y, w, h);
      ctx.globalAlpha = 1; ctx.lineWidth = 2; ctx.strokeStyle = p.blue;
      ctx.strokeRect(wx * k + x, wy * k + y, w, h);
    }

    async exportGraph(format) {
      if (!this.visibleNodes.length) return;
      const name = this.pair && this.isPair ? this.pair.map(node => node.name).join('／') :
        (this.focus || (this.selected && !this.selected.s ? this.selected : null) ||
          (this.emphasis ? this.lastTraceRoot : null))?.name || this.refs.mode.selectedOptions[0].textContent;
      const download = (file, suffix) => {
        const href = URL.createObjectURL(file);
        const a = element('a');
        a.href = href;
        a.download = (this.model.title + '－' + name).replace(/[<>:"/\\|?*]/g, '－') + '.' + suffix;
        this.root.append(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(href), 1000);
      };

      if (this.isSphere) {
        const W = 1920, H = 1200;
        if (format === 'png') {
          const canvas = element('canvas');
          canvas.width = W; canvas.height = H;
          const offCtx = canvas.getContext('2d');
          this.drawSphere(offCtx, {w: W, h: H});
          offCtx.fillStyle = this.night ? '#eef4fb' : '#24272b';
          offCtx.font = '700 28px "Microsoft JhengHei", "Microsoft YaHei", sans-serif';
          offCtx.fillText(this.stageTitle + ' · ' + name, 42, 54);
          canvas.toBlob(file => {
            if (file) download(file, 'png');
            else { this.note = 'PNG 匯出失敗。'; this.status(); }
          }, 'image/png');
          return;
        }
        // Projected 3D vector SVG export
        const mat = qToMat(this.sphere.q);
        const g = {W, H, cx: W * 0.5, cy: H * 0.51, Rpx: Math.min(W, H) * 0.36 * this.sphere.zoom, camD: 3.45};
        const p = this.palette();
        const doc = svg('svg', {viewBox: `0 0 ${W} ${H}`, width: W, height: H, 'font-family': 'Microsoft JhengHei, Microsoft YaHei, sans-serif'});
        doc.append(svg('title', {}, this.stageTitle + ' · ' + name));
        doc.append(svg('rect', {x: 0, y: 0, width: W, height: H, fill: this.night ? '#0e131b' : p.canvas}));
        doc.append(svg('text', {x: 40, y: 52, fill: p.ink, 'font-size': 26, 'font-weight': 700}, this.stageTitle + ' · ' + name));
        const proj = new Map();
        for (const node of this.visibleNodes) {
          const [px, py, pz] = this.project3D(node.sx, node.sy, node.sz, mat, g);
          const d01 = clamp((pz + 1.12) / 2.24, 0, 1);
          proj.set(node, {px, py, pz, d01, sr: node.r * (0.48 + 0.68 * d01)});
        }
        for (const edge of this.visibleEdges) {
          const a = proj.get(edge.s), b = proj.get(edge.t);
          if (!a || !b) continue;
          const [cx, cy] = this.project3D((edge.s.sx + edge.t.sx) * 0.39, (edge.s.sy + edge.t.sy) * 0.39, (edge.s.sz + edge.t.sz) * 0.39, mat, g);
          doc.append(svg('path', {
            d: `M ${a.px.toFixed(1)} ${a.py.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${b.px.toFixed(1)} ${b.py.toFixed(1)}`,
            fill: 'none', stroke: semanticColor(edge,this.night) || (this.night ? '#6f87a8' : '#7b6c5a'),
            'stroke-width': idleEdgeWidth, 'stroke-dasharray': dashed(edge) ? '5 4' : 'none',
            opacity: idleEdgeOpacity(this.visibleEdges.length, semanticColor(edge,this.night), (a.d01 + b.d01) * .5)
          }));
        }
        for (const node of [...this.visibleNodes].sort((x, y) => proj.get(x).pz - proj.get(y).pz)) {
          const v = proj.get(node);
          doc.append(svg('circle', {
            cx: v.px.toFixed(1), cy: v.py.toFixed(1), r: v.sr.toFixed(1),
            fill: this.nodeColor(node), opacity: sphereNodeOpacity(v.d01)
          }));
          if (v.pz > 0.12 && (node.degree >= 3 || this.visibleNodes.length <= 50)) {
            doc.append(svg('text', {
              x: v.px.toFixed(1), y: (v.py + v.sr + 13).toFixed(1), fill: p.ink,
              'font-size': 12, 'text-anchor': 'middle', opacity: sphereLabelOpacity(v.d01)
            }, shortLabel(node.name, 8)));
          }
        }
        const markup = new XMLSerializer().serializeToString(doc);
        download(new Blob([markup], {type: 'image/svg+xml;charset=utf-8'}), 'svg');
        return;
      }

      const nodes = this.emphasis ? [...this.emphasis.nodes] : this.visibleNodes;
      const edges = this.emphasis ? [...this.emphasis.edges] : this.visibleEdges;
      const b = this.emphasis ? boundsOf(nodes) : this.graphBounds();
      b.y -= 44; b.h += 44;
      const max = Math.max(b.w, b.h), ratio = clamp(3200 / max, .25, 4);
      const width = Math.ceil(b.w * ratio), height = Math.ceil(b.h * ratio);
      const doc = svg('svg', {
        viewBox: [b.x, b.y, b.w, b.h].join(' '), width, height,
        'font-family': 'Microsoft JhengHei, Microsoft YaHei, sans-serif'
      });
      doc.append(svg('title', {}, this.stageTitle + ' · ' + name));
      const p = this.palette();
      doc.append(svg('rect', {x: b.x, y: b.y, width: b.w, height: b.h, fill: p.canvas}));
      doc.append(svg('text', {x: b.x + 30, y: b.y + 35, fill: p.ink, 'font-size': 21, 'font-weight': 700}, this.stageTitle + ' · ' + name));
      this.paintScene((tag, attrs, value) => doc.append(svg(tag, attrs, value)), nodes, edges, 1, true);
      const markup = new XMLSerializer().serializeToString(doc);
      const blob = new Blob([markup], {type: 'image/svg+xml;charset=utf-8'});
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
      panel.append(element('p', 'kgx-muted', this.isSphere
        ? '拖拽旋轉 3D 球體。滑鼠停在實體上時，會突出顯示它與直接關聯，移開後恢復。點擊實體或連線可查閱古籍原圖。'
        : '搜尋或點選實體以查看關係。雙擊實體聚焦子圖，點選連線查看引文。'));
      const actions = element('div', 'kgx-actions');
      const hotNodes = this.model.roots.filter(Boolean);
      const picks = hotNodes.length
        ? hotNodes
        : [...this.visibleNodes].sort((a, b) => b.degree - a.degree).slice(0, 8);
      if (picks.length) {
        panel.append(element('h3', '', '核心樞紐快捷定位'));
        for (const node of picks) {
          const btn = this.button(node.name, () => this.jump(node));
          btn.style.borderColor = rgba(this.nodeColor(node), 0.5);
          actions.append(btn);
        }
        panel.append(actions);
      }
      const pageId = this.scope || (this.options.showPageFilter === false ? this.model.pages.keys().next().value : '');
      const page = this.model.pages.get(pageId);
      if (page) panel.append(this.button('查閱 ' + page.label + ' 原圖', () => this.openSource({page_id: pageId})));
    }

    nodeDetail(node, panel) {
      const col = this.nodeColor(node);
      panel.append(element('h2', '', node.name));
      const tagRow = element('div', 'kgx-tag-row');
      const tag = element('span', 'kgx-type-tag', node.type);
      tag.style.color = col;
      tag.style.background = rgba(col, 0.16);
      tag.style.borderColor = rgba(col, 0.45);
      tagRow.append(tag, element('span', 'kgx-muted', node.id));
      panel.append(tagRow);
      this.curationDetail(node, panel);
      if (node.aliases.length) panel.append(element('p', '', '別名　' + node.aliases.join('、')));
      if (node.note) panel.append(element('p', '', node.note));
      const actions = element('div', 'kgx-actions');
      if (this.mode === 'graph') actions.append(this.button(this.focus === node ? '退出局部子圖' : '聚焦局部子圖', () => this.toggleFocus(node)));
      actions.append(this.button(this.isSphere ? '轉至正前方' : '居中定位', () => this.jump(node)));
      if (node.pinned && this.isForce) actions.append(this.button('解除釘選', () => {
        node.pinned = false; this.heat = .5; this.renderDetails(); this.animate();
      }));
      if (this.isPair) {
        const label = [...this.pairNames].find(([, item]) => item === node)?.[0];
        if (label) for (const key of ['a', 'b']) actions.append(this.button(key === 'a' ? '設為甲' : '設為乙', () => {
          this.refs[key].value = label;
          if (this.refs.a.value && this.refs.b.value) this.runPair();
        }));
      }
      panel.append(actions);
      const entry = this.options.semantic && this.focus?.type === '方劑' ? this.focus.id : '';
      this.sourceList(entry ? node.sources.filter(s => s.formula_id === entry) : node.sources, node, panel);
      const entries = node.edges.filter(edge => this.baseEdges.has(edge) && (!entry || edge.entryId === entry));
      if (this.options.semantic && node.type === '方劑') {
        const amounts = new Map();
        for (const e of this.baseEdges) {
          if (e.entryId === node.id && e.sources[0]?.field === '共享剂量') amounts.set(e.t.id, e);
        }
        for (const e of amounts.values()) {
          const canEdit = typeof this.options.openFull === 'function';
          const button = this.button(e.t.name + ' · ' + e.status + (canEdit ? ' · 核对共享范围' : ' · 查看共享引文'),
            () => canEdit ? this.options.openFull(e.sources[0]) : this.openSource(e.sources[0], e), 'kgx-link');
          panel.append(button);
        }
      }
      const outEdges = entries.filter(edge => edge.s === node);
      const inEdges = entries.filter(edge => edge.t === node && edge.s !== node);
      if (outEdges.length) {
        panel.append(element('h3', '', `出邊關係 · ${outEdges.length} 條`));
        for (const edge of outEdges) this.appendEdgeRow(panel, edge, node);
      }
      if (inEdges.length) {
        panel.append(element('h3', '', `入邊關係 · ${inEdges.length} 條`));
        for (const edge of inEdges) this.appendEdgeRow(panel, edge, node);
      }
    }

    appendEdgeRow(panel, edge, node) {
      const row = element('div', 'kgx-entry');
      const text = node === edge.t ? edge.s.name + ' —' + edge.rel + '→' : node === edge.s
        ? '—' + edge.rel + '→ ' + edge.t.name : edge.s.name + ' —' + edge.rel + '→ ' + edge.t.name;
      const detail = this.button(text, () => {
        if (this.mode === 'graph' && !this.visibleEdges.includes(edge)) {
          this.focus = null;
          this.refs.chain.checked = false;
          this.updateView(true);
        }
        this.selectEdge(edge);
      }, 'kgx-link');
      row.append(detail);
      if (edge.status) row.append(element('span', 'kgx-sem-state '+edge.state,
        [edge.formula,edge.status].filter(Boolean).join(' · ')));
      if (edge.curated) row.append(element('span', 'kgx-curated', this.options.testOnly ? '測試審批' : '人工核定'));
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
      if (edge.status) panel.append(element('p', 'kgx-sem-state '+edge.state,
        [edge.formula, edge.status].filter(Boolean).join(' · ')));
      if (this.mode === 'graph' && !this.isForce && !this.isSphere) panel.append(element('p', 'kgx-muted', '下列順序保留原關係方向。'));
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
      detail.append(element('span', 'kgx-curated', this.options.testOnly ? '測試審批' : '人工核定'));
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
        } else {
          panel.append(element('p', 'kgx-muted', '目前篩選範圍沒有連通路徑。'));
        }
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
        if (this.options.semantic && source.formula && source.field !== '方题') {
          row.append(element('div', 'kgx-muted', [source.formula,source.field,source.status].filter(Boolean).join(' · ')));
        }
        row.append(this.sourceButton(source, owner));
        if (this.options.semantic && source.subject && this.options.openFull) {
          row.append(this.button(source.field === '共享剂量' ? '核对共享范围' : '核对或编辑',
            () => this.options.openFull(source), 'kgx-link'));
        }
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
      if (this.sideCollapsed) this.setSideCollapsed(false);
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
          if (typeof this.options.openFull === 'function' && (!this.options.approved || source.subject)) {
            r.scan.append(this.button('前往工作台出處頁', () => this.options.openFull(source), 'kgx-link'));
          }
          return;
        }
        const imageLink = element('a', '', '開啟完整原圖 ↗');
        imageLink.href = info.image; imageLink.target = '_blank'; imageLink.rel = 'noopener';
        r.scan.append(imageLink);
        if (typeof this.options.openFull === 'function' && (!this.options.approved || source.subject)) {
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
            marker.style.width = ((box[2] - box[0]) / width * 100) + '%';
            marker.style.height = ((box[3] - box[1]) / height * 100) + '%';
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
              this.openSource((this.options.approved || this.options.semantic) && mark.source ? mark.source :
                {...source, bbox: mark.bbox, quote: mark.quote || source.quote}, item);
            }, false);
          }
          const current = highlight && place(highlight, '目前引文位置', null, true);
          if (current) {
            caption.textContent = (this.options.approved || this.options.semantic) ?
              ({column:'列範圍', half:'半葉範圍', segment:'分段範圍', block:'正文塊範圍'}[source.precision] || '引文範圍') :
              reliable && !validBox(source.bbox) ? '已標出同頁可核對的實體墨跡位置。' : '已標出引文坐標。';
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
