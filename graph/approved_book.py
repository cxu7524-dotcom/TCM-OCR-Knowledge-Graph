"""Published occurrence graph. Keys are formula / mention IDs, never display names."""
from __future__ import annotations

from collections import Counter

from app.schemas import GraphData, GraphNode, GraphEdge, Triple, source_hash_of
from graph.export import to_vis_payload


def build_approved(formulas, book_id, *, test_only):
    nodes, edges, triples = {}, [], []
    node_info, edge_info, pages = {}, [], {}

    def node(fid, key, label, field):
        if key not in nodes:
            ev = field["evidence"]
            ids = list(dict.fromkeys(e["page_id"] for e in ev))
            for e in ev:
                pages[e["page_id"]] = e["page_no"]
            nodes[key] = GraphNode(id=key, label=field["value"], type=label, page_id=ids[0],
                                   entry_id=fid, is_demo=test_only, source_hash=source_hash_of(fid,key,ev))
            node_info[key] = dict(evidences=ev,page_ids=ids,curation_ids=[field["approval_id"]],
                                  subject=field["id"],curated=True)
        return key

    def connect(fid, source, target, relation, parent, field, oid=None):
        ev, head = field["evidence"], parent["evidence"]
        p = ev[0]
        source_hash = source_hash_of(fid,oid,relation,ev,head,field["approval_id"])
        qualifier = field.get("marker", "")
        links = dict(page_id=p["page_id"],evidence_refs=[e["block_ref"] for e in ev],
                     source_hash=source_hash,is_demo=test_only,entry_id=fid,qualifier=qualifier,
                     subject_evidence=head,relation_evidence=ev,relation=relation)
        triple = Triple(head=parent["value"],tail=field["value"],line_id=p["line_id"],
                        quote="".join(e["quote"] for e in ev),bbox=p["bbox"],**links)
        edges.append(GraphEdge(source=source,target=target,**links))
        for key in (source,target):
            nodes[key].weight += 1
        extra = dict(id="approved-"+source_hash, occurrence_id=oid, subject=field["id"],
                     page_ids=list(dict.fromkeys(e["page_id"] for e in ev+head)),
                     quote=triple.quote, evidences=ev+head, curated=True, book_id=book_id,
                     curation_ids=[parent["approval_id"],field["approval_id"]], approval=field["approval"],
                     shared_members=field.get("members", []))
        triples.append({**triple.to_dict(), **extra})
        edge_info.append(extra)

    for f in formulas:
        fid, title = f["entry_id"], f["title"]
        node(fid, fid, "方剂", title)
        for r in f["rows"]:
            oid, herb = r["occurrence_id"], r["herb"]
            node(fid, oid, "药材", herb)
            connect(fid, fid, oid, r["relation"], title, herb, oid)
            for key, label in [("dose","剂量"), ("processing","炮制"), ("operation","加减"), ("condition","条件")]:
                if key in r:
                    value = r[key]
                    tid = node(fid, value["id"], label, value)
                    connect(fid, oid, tid, label, herb, value, oid)
        for a in f["attributes"]:
            tid = node(fid, a["id"], a["label"], a)
            connect(fid, fid, tid, a["label"], title, a)
    badge = "已审核知识" + (" · 隔离库测试审批" if test_only else "")
    model = GraphData(nodes=list(nodes.values()),edges=edges,is_demo=test_only,
                      stats=dict(node_count=len(nodes),edge_count=len(edges),note=badge,
                                 relations=dict(Counter(e.relation for e in edges))))
    graph = to_vis_payload(model,badge=badge)
    for n in graph["nodes"]:
        n.update(node_info[n["id"]])
    for e, extra in zip(graph["links"],edge_info,strict=True):
        e.update(extra)
    graph.update(page_ids=list(pages),source="approved",book_id=book_id,test_only=test_only)
    return graph, triples
