"""Exact-source, zero-based Unicode edit evidence for OCR review."""
from difflib import SequenceMatcher


def describe_operations(before, after):
    if not isinstance(after, str):
        return []
    return [{"type": tag, "start": i, "end": j, "original": before[i:j],
             "proposed": after[k:l]}
            for tag,i,j,k,l in SequenceMatcher(None,before,after,autojunk=False).get_opcodes()
            if tag != "equal"]


def intrinsic_edit_risk(before, after, herb_forms):
    """Use normalized glyphs for risk only; audit offsets stay in raw OCR text."""
    from collections import Counter
    from .normalize import normalize_text, search_mapping
    variants = str.maketrans({k:v for k,v in search_mapping().items()
                              if len(k)==1 and len(v)==1})
    def visible(text):
        return "".join(c for c in normalize_text(text).translate(variants)
                       if "\u3400" <= c <= "\u9fff" or "\uf900" <= c <= "\ufaff"
                       or "\U00020000" <= c <= "\U000323af")
    old,new=visible(before),visible(after)
    if old==new or not old or not new:
        return None
    changes=[op for op in SequenceMatcher(None,old,new,autojunk=False).get_opcodes()
             if op[0]!="equal"]
    removed=[old[i:j] for _,i,j,_,_ in changes if j>i]
    inserted=[new[k:l] for _,_,_,k,l in changes if l>k]
    if (len(old)==len(new) and Counter(old)==Counter(new)) or (
        len(changes)>1 and any(SequenceMatcher(None,a,b,autojunk=False)
            .find_longest_match().size>=2 for a in removed for b in inserted)):
        return "text_reordered_requires_review"
    vocabulary={}
    for form in herb_forms:
        norm=visible(form)
        if len(norm)>1 and (norm in old or norm in new):
            vocabulary.setdefault(norm[0],set()).add(norm)
    by_initial={c:sorted(names,key=lambda n:(-len(n),n)) for c,names in vocabulary.items()}
    def herbs(text):
        result=Counter()
        i=0
        while i<len(text):
            name=next((n for n in by_initial.get(text[i],()) if text.startswith(n,i)),None)
            if name is None:
                i+=1
            else:
                result[name]+=1
                i+=len(name)
        return result
    old_herbs,new_herbs=herbs(old),herbs(new)
    if old_herbs-new_herbs:
        return ("herb_identity_changed_requires_review" if new_herbs-old_herbs
                else "herb_deleted_requires_review")
    for tag,i,j,k,l in changes:
        if tag=="delete" or tag=="replace" and j-i>l-k:
            if i==0:
                return "head_cjk_deletion_requires_review"
            if j==len(old):
                return "tail_cjk_deletion_requires_review"
            return "interior_cjk_deletion_requires_review"
    return None


def render_operations(before, operations, *, focus_span=None):
    if not isinstance(operations,list) or not operations or len(operations)>32:
        raise ValueError("operation list missing or too large")
    previous_end = 0
    previous_start = -1
    out = []
    for op in operations:
        if not isinstance(op,dict):
            raise ValueError("invalid operation")
        start,end = op.get("start"),op.get("end")
        original,proposed = op.get("original"),op.get("proposed")
        if type(start) is not int or type(end) is not int or not (0 <= start <= end <= len(before)):
            raise ValueError("invalid span")
        if start < previous_end or start <= previous_start or before[start:end] != original:
            raise ValueError("overlap, duplicate, or mismatched source")
        if focus_span is not None and not (focus_span[0] <= start <= end <= focus_span[1]):
            raise ValueError("outside focus")
        if not isinstance(proposed,str) or any(c in proposed for c in "\r\n\x00"):
            raise ValueError("invalid replacement")
        expected = ("insert" if start == end else "delete" if not proposed else "replace")
        if op.get("type") != expected or original == proposed:
            raise ValueError("invalid operation type")
        out.extend((before[previous_end:start],proposed))
        previous_start,previous_end = start,end
    return "".join(out) + before[previous_end:]


def audit_operations(before, proposed, outcome):
    """Derive status against the actual working text, not model intentions."""
    suggested = describe_operations(before,proposed)
    accepted = describe_operations(before,outcome.get("applied_ocr")) if outcome.get("applied") else []
    return [{**op,"applied":op in accepted,"reason":
             "guard_accepted" if op in accepted else outcome.get("fallback_reason") or "not_in_applied_text"}
            for op in suggested]
