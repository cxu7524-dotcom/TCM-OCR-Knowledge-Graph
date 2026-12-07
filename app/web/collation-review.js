window.CollationReview = (() => {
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
    const handledAuditKeys = new Set();
    for (const [scope, label, blocks] of [
      ["block", "正文", state.blocks || []], ["filtered", "入库前过滤", state.filtered_blocks || []],
    ]) {
      for (const record of blocks) {
        const key = record.block_ref;
        const review = mark(reviews, legacy, scope, key);
        if (review.status === "pending") {
          pending.push({ scope, key, label, record, title: "", note: review.note || "" });
        }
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
          // The block review covers the originating text. Other evidence may point to supporting lines.
          const origin = resolve([record.block_ref, record.line_id]);
          const originConfirmed = origin.length > 0 &&
            origin.every(ref => mark(reviews, legacy, "block", ref).status === "confirmed");
          if (review.status === "pending" || review.status === "confirmed" || originConfirmed) {
            handledAuditKeys.add(auditLinkKey(record));
          }
        }
        if (review.status !== "pending" || seen.has(key)) continue;
        seen.add(key);
        pending.push({ scope: "structure", key, label, record, title: titleFor(record), note: review.note || "" });
      }
    }
    return { pending, handledAuditKeys };
  }

  return { sourceResolver, structureItems, mark, auditLinkKey, auditState };
})();
