"""Closed-world lookups. Takes the publication projection only, never OCR, RAG or chat history."""
from __future__ import annotations

import re
from ocr.normalize import search_mapping

EMPTY = "当前已审核知识中暂无足够依据。"
_MODES = [("dose",r"(?:的|之)?(?:剂量|用量|份量|分量|计量|重量)(?:各)?(?:是|为|有)?(?:多少|几何|几两)?"),
          ("processing",r"(?:的|是|应)?(?:怎样|怎么|如何)?(?:炮制|制备|处理|加工)(?:方法)?(?:是|为)?(?:什么|怎样|如何|的)?"),
          ("condition",r"(?:的)?(?:条件|加减条件)(?:是什么|如何)?"),
          ("operation",r"(?:的)?(?:加减|增减)(?:是什么|如何)?")]
_ATTRS = [("主治",r"(?:所载|记载|原文)?(?:的)?(?:主治|主治病证|主治证候|适应证)(?:是|为|有)?(?:什么|哪些|哪些病证)?"),
          ("功效",r"(?:有|的)?(?:什么|哪些)?(?:功效|作用)(?:是|为|有)?(?:什么|哪些)?"),
          ("制法",r"(?:的)?制法(?:如何|是什么)?"),("禁忌",r"(?:的|有何)?禁忌(?:是什么|有哪些)?")]
_COMPOSITION = r"(?:的)?(?:由|包括|含有|有|包含)?(?:哪些|什么|哪几味)?(?:药材|药物|药味|中药|药)?(?:组成|构成|组方|组成药材)?(?:是|有)?(?:哪些药材|什么药材|什么|哪些|哪几味药)?"
_SOURCE = r"(?:的)?(?:出自|来自|见于|载于|来源|出处)(?:是|在)?(?:哪一?本(?:古籍|书))?(?:第?哪一?页|第几页)?"
_REPLACEMENTS = str.maketrans("劑藥組劑處稱麼製為載證來於問頁書見幾與應夢參薑乾條減",
                              "剂药组剂处称么制为载证来于问页书见几与应梦参姜干条减")


def _norm(s, mapping):
    folded = "".join(mapping.get(c,c) for c in s).translate(_REPLACEMENTS)
    return re.sub(r"[\s《》〈〉「」『』“”‘’、？?，,。：:！!]", "", folded)


def answer(question, knowledge):
    meta = dict(scope="approved",book_id=knowledge["book"]["book_id"],test_only=knowledge["test_only"],
                version=knowledge["version"],source="approved")
    empty = dict(meta,answer=EMPTY,evidence=[],answered=False)
    if not isinstance(question,str) or not 1 <= len(question.strip()) <= 300:
        return empty
    mapping = search_mapping()
    q = re.sub(r"^(?:请问|请查|请查询|请说明|查询)", "", _norm(question,mapping))
    matches = [(f,_norm(f["name"],mapping)) for f in knowledge["formulas"]]
    matches = [(f,name) for f,name in matches if name and q.startswith(name)]
    if not matches:
        return empty
    length = max(len(name) for _,name in matches)
    lines, evidence = [], []
    for f, name in matches:
        if len(name) != length:
            continue
        rest = re.sub(r"^(?:方中|其中|中的|中|里面的|里|内)", "", q[length:])
        rest = re.sub(r"(?:呢|吗)$","",rest)
        origin = re.search(_SOURCE+r"$",rest)
        if origin:
            rest = rest[:origin.start()]
        used = []

        def cite(field):
            used.append(field)
            return field["value"]

        statement = ""
        if not rest and origin:
            cite(f["title"])
            statement = "方题出处"
        elif rest and re.fullmatch(_COMPOSITION,rest) and re.search("药|组成|组方|构成",rest):
            names = [cite(r["herb"]) for r in f["rows"] if r["relation"] == "组成"]
            if names:
                statement = "已审核组成有" + "、".join(names)
        else:
            attr = next((label for label,regex in _ATTRS if re.fullmatch(regex,rest)),None)
            if attr:
                values = [cite(a) for a in f["attributes"] if a["label"] == attr]
                if values:
                    statement = attr + "记为「" + "、".join(values) + "」"
            else:
                parts = []
                for r in f["rows"]:
                    if r["relation"] != "组成":
                        continue
                    herb = _norm(r["herb"]["value"],mapping)
                    tail = rest.removeprefix("的")
                    if not herb or not tail.startswith(herb):
                        continue
                    detail = tail[len(herb):]
                    key = next((k for k,regex in _MODES if re.fullmatch(regex,detail)),None)
                    if key in r:
                        v = r[key]
                        parts.append(cite(r["herb"])+"的"+("共享" if v.get("members") else "")+
                                     v["label"].removeprefix("共享")+"记为「"+cite(v)+"」")
                    elif not detail and origin:
                        parts.append(cite(r["herb"])+"的组成出处")
                statement = "。".join(parts)
        if not statement:
            continue
        if not any(v["id"] == f["title"]["id"] for v in used):
            used.append(f["title"])
        refs = []
        for field in used:
            for e in field["evidence"]:
                refs.append(dict(e,book_title=knowledge["book"]["title"],formula=f["name"],entry_id=f["entry_id"]))
        scan = "、".join(str(n) for n in sorted({e["page_no"] for e in refs}))
        lines.append("《"+f["name"]+"》"+statement+"。见《"+knowledge["book"]["title"]+"》第"+scan+"页。")
        evidence.extend(refs)
    if not lines:
        return empty
    return dict(meta,answered=True,evidence=evidence,
                answer="\n".join(lines)+"\n仅列本书已批准的项目，不代表完整处方。仅供古籍核对。")
