window.CollationReview = (() => {
  function editorState(state) {
    const draft = state.draft;
    const saved = draft?.base_version === state.content_version ? draft?.payload?.changes || [] : [];
    if (!state.editor_blocks) return { rows: state.blocks || [], changes: saved };
    // Older drafts use a whole parent. Recover a unique single-column edit without
    // guessing where the boundaries of an ambiguous replacement should fall.
    const changes = saved.map(edit => {
      const columns = state.editor_blocks.filter(row => row.parent_block_ref === edit.block_ref);
      if (!columns.length) return edit;
      const parent = state.blocks.find(b => b.block_ref === edit.block_ref);
      const update = columnReplacement(parent, columns, edit.text ?? edit.after);
      return update ? { ...edit, block_ref: update.row.block_ref, text: update.text } : edit;
    });
    const whole = new Set(changes.map(c => c.block_ref));
    const rows = state.blocks.flatMap(parent => whole.has(parent.block_ref) ? [parent] :
      state.editor_blocks.filter(row => (row.parent_block_ref || row.block_ref) === parent.block_ref));
    return { rows, changes };
  }

  // A replacement spanning a column boundary is a suggestion to inspect, never a whole
  // half-page to paste into one editor. All offsets here are Unicode code points.
  function columnReplacement(parent, rows, proposed) {
    const before = Array.from(parent.text), after = Array.from(proposed);
    const found = rows.filter(row => {
      const [a, b] = row.source_range;
      const end = after.length - (before.length - b);
      return end > a && after.slice(0, a).join("") === before.slice(0, a).join("") &&
        after.slice(end).join("") === before.slice(b).join("");
    });
    if (found.length !== 1) return null;
    const row = found[0], [a, b] = row.source_range;
    return { row, text: after.slice(a, after.length - (before.length - b)).join("") };
  }

  function editorSuggestions(state, rows) {
    return (state.suggestions || []).map(item => {
      const columns = rows.filter(b => b.parent_block_ref === item.block_ref);
      if (!columns.length) return item;
      const source = state.blocks.find(b => b.block_ref === item.block_ref);
      const update = item.proposed_block_text && columnReplacement(source, columns, item.proposed_block_text);
      const row = update?.row || columns.find(b => b.source_range[1] > item.start) || columns[0];
      return { ...item, block_ref: row.block_ref, proposed_block_text: update?.text || "",
        ...(item.source === "vlm_review" && update ? { quote: row.text, suggested_text: update.text } : {}) };
    });
  }

  function sourceResolver(blocks) {
    const byRef = new Map(blocks.map(block => [block.block_ref, block.block_ref]));
    const byLine = new Map(blocks.map(block => [block.line_id, block.block_ref]));
    return refs => [...new Set(refs.map(ref => byRef.get(ref) || byLine.get(ref)).filter(Boolean))];
  }

  function structureItems(ocr, resolve) {
    const attach = (items, legacyFor) => (items || []).map(item => {
      const evidence = (item.evidence_refs || []).concat(
        ["subject_evidence", "relation_evidence", "condition_evidence", "object_evidence"]
          .flatMap(field => (item[field] || []).map(source => source.block_ref || source.line_id))
      );
      const refs = resolve([item.block_ref, item.line_id, ...evidence]);
      const legacyReviewKey = legacyFor(item);
      const reviewKey = JSON.stringify([legacyReviewKey, item.source_hash || "", refs, item.line_id || "",
        item.value || "", item.entry_id || ""]);
      return { ...item, refs, legacyReviewKey, reviewKey };
    });
    return {
      ents: attach(ocr.entities, item => "ent:" + item.name + ":" + (item.type || "")),
      tris: attach(ocr.triples, item => "tri:" + item.head + ":" + item.relation + ":" + item.tail),
      uns: attach(ocr.unresolved, item => "uns:" + (item.line_id || "") + ":" + (item.relation || "") + ":" + (item.tail || "")),
    };
  }

  function mark(reviews, legacyMarks, scope, key, legacy = key) {
    const marks = reviews[scope] || {};
    if (Object.hasOwn(marks, key)) return marks[key];
    if (Object.hasOwn(marks, legacy)) return { ...marks[legacy], revision: 0 };
    return Object.hasOwn(legacyMarks, legacy) ? legacyMarks[legacy] : {};
  }

  function auditLinkKey(record) {
    return JSON.stringify(["line_id", "relation", "tail", "reason", "source_hash"]
      .map(field => String(record[field] || "")));
  }

  function auditState(state, ocr) {
    const reviews = state.reviews || {};
    const legacy = state.draft?.payload?.marks || {};
    const pending = [];
    const history = [];
    const unresolvedMarks = new Map();
    const handledAuditKeys = new Set();
    for (const [scope, label, blocks] of [
      ["block", "正文", state.blocks || []], ["filtered", "入库前过滤", state.filtered_blocks || []],
      ["column", "逐列校勘", (state.editor_blocks || []).filter(b => b.column_id)],
    ]) {
      for (const record of blocks) {
        const key = record.block_ref;
        const review = mark(reviews, legacy, scope, key);
        if (review.status) (review.status === "pending" ? pending : history)
          .push({ scope, key, label, record, title: "", ...review });
      }
    }
    const resolve = sourceResolver(state.blocks || []);
    const structure = structureItems(ocr, resolve);
    const seen = new Set();
    for (const [group, label, titleFor] of [
      ["ents", "实体", item => item.name],
      ["tris", "关系", item => [item.head, item.relation, item.tail].filter(Boolean).join(" · ")],
      ["uns", "未确认归属", item => [item.relation, item.tail].filter(Boolean).join(" · ")],
    ]) {
      for (const record of structure[group]) {
        const key = record.reviewKey;
        const review = mark(reviews, legacy, "structure", key, record.legacyReviewKey);
        if (group === "uns") {
          unresolvedMarks.set(auditLinkKey(record), { scope: "structure", key, label, record,
            title: titleFor(record), ...review });
          // The block review covers the originating text. Other evidence may point to supporting lines.
          const origin = resolve([record.block_ref, record.line_id]);
          const originConfirmed = origin.length > 0 &&
            origin.every(ref => mark(reviews, legacy, "block", ref).status === "confirmed");
          if (review.status || originConfirmed) {
            handledAuditKeys.add(auditLinkKey(record));
          }
        }
        if (!review.status || seen.has(key)) continue;
        seen.add(key);
        (review.status === "pending" ? pending : history)
          .push({ scope: "structure", key, label, record, title: titleFor(record), ...review });
      }
    }
    return { pending, handledAuditKeys, unresolvedMarks, history };
  }

  return { editorState, editorSuggestions, columnReplacement, sourceResolver, structureItems, mark, auditLinkKey, auditState };
})();
