"""Opt-in DeepSeek-primary research path. No provider, filesystem or credential defaults."""
from __future__ import annotations

from copy import deepcopy
from typing import Callable

from ..semantic_card.layout import Layout
from ..semantic_card.execution import RecoveryPlan
from ..semantic_card.protocol import SCHEMA_VERSION, Cards, fingerprint
from .protocol import SINGLE, SingleCards
from .requests import check_windows,collect
from .validate import adjudicate
from .groups import check_bindings, isolate_groups
from .projection import before_title, build
from .title_review import protect_titles
from .verification import apply_regions
from .runs import adapt_response, RunCards, RUNS


def replay(item, responses, *, stage='A6', single=False, compiler_version='1.0', fallback: Callable | None=None,
           reviews=(),pending_only=True,dose_only=True,verified_regions=(),verify_region=None,
           legacy_grounding=False,column_attributes=False,regions_only=False):
    """Compile authenticated results without querying the network or a rule predictor.

    A fallback receives only a failed target slice, never the successful neighboring
    windows. It is kept separate from every model field and cannot write to the graph.
    """
    if compiler_version == '2.0' and stage != 'A6':
        raise ValueError('compiler 2.0 is only available for A6')
    layout = Layout(item, compiler_version=compiler_version, legacy_grounding=legacy_grounding,
                    column_attributes=column_attributes)
    if regions_only:
        # The caller has already recompiled and checked the sealed receipt.
        # Only the original layout, windows and trusted auditor can attest glyphs.
        if stage!='A6' or not callable(verify_region) or reviews or fallback:
            raise ValueError('a source verifier is required for region replay')
        check_windows(layout,[tuple(w) if w else (0,0,len(layout.blocks),len(layout.blocks)) for w,_ in responses])
        apply_regions(layout,item,verified_regions,verify_region)
        return dict(source_version=layout.source_version, verified_regions=layout.check_log,
                    rejected_verifications=layout.rejected)
    pairs = [(tuple(w) if w else (0,0,len(layout.blocks),len(layout.blocks)),deepcopy(v))
             for w,v in responses]
    check_windows(layout,[w for w,v in pairs])
    clean = []
    for window,v in pairs:
        if ('usable' in v and not v['usable']) or v.get('status','ok') not in ('ok','schema_error'):
            # Retain originals for provenance, never treat a failed response as a prediction.
            clean.append((window,dict(v,document=None)))
        else:
            clean.append((window,v))
    # Explicit diagnostic control: how much is lost by rejecting OCR confidence
    # flags? Preserve the flags in the returned provenance, mark the entire result
    # non-publishable. The default policy continues to honor review regions.
    text_control = stage=='A6T'
    flags = list(layout.uncertain_regions)
    if text_control:
        layout.uncertain_regions = []
    apply_regions(layout,item,verified_regions if stage=='A6' else (),verify_region)
    post = {}
    cards = adjudicate(layout,clean,stage='A6' if text_control else stage,single=single,post=post)
    if text_control:
        from .anchors import intersects,warn
        for c in cards:
            for r in c['rows']:
                for k,ev in dict(r['fields'],t=c['title']).items():
                    if any(intersects(ev['pos'],ab) for ab in flags):
                        warn(r,'unverified_ocr_'+k)
    review_log = []
    if reviews:
        from .review import apply_reviews
        review_log = apply_reviews(item,layout,cards,reviews,pending_only=pending_only,
                                   dose_only=dose_only)
        if stage!='A4':
            check_bindings(cards)
            isolate_groups(cards)
    preposed = set()
    if stage == 'A6':
        if compiler_version == '1.0':
            protect_titles(layout,cards)
        preposed = before_title(layout,cards,strict=True)
    doc = build(layout,cards,pairs,stage=stage,single=single,preposed=preposed,post=post)
    if reviews:
        doc['review_log'] = review_log
        doc['review_policy'] = 'pending_only' if pending_only else 'experimental_replacement'
        doc['review_fields'] = ['dose'] if dose_only else ['dose','processing']
        doc['strategy'] += '+review'
    if any('wire_document' in result for w,result in pairs):
        doc['schema'] = RUNS
        for raw,(_,value) in zip(doc['raw_responses'],pairs,strict=True):
            if 'wire_document' in value:
                raw.update(wire_document=value['wire_document'],lineage=value['lineage'],
                           wire_hash=value['wire_hash'])
    if layout.ocr:
        doc['image_review_required'] = True
        doc['unverified_regions'] = flags if text_control else list(layout.uncertain_regions)
        doc['graph']['stats']['note'] = 'OCR 字流研究图，未经影像复核，不可作为确认知识发布'
    if text_control:
        doc['status'] = 'diagnostic_text_only'
    doc['degraded'] = []
    for (window,v),(_,original) in zip(clean,pairs,strict=True):
        if v.get('document') is not None:
            continue
        _,a,b,_ = window
        note = dict(window=window,span=layout.bounds((a,b)),source='unresolved_window',
                    reason=v.get('status','unusable'),status='review')
        if fallback is not None:
            snippet = deepcopy(item['blocks'][a:b])
            offset = 0
            for block in snippet:
                block['offset'] = offset
                offset += len(block['text'])
            scoped = dict(item,blocks=snippet,open_end=True)
            note['source'] = 'independent_fallback'
            try:
                note['suggestions'] = fallback(scoped)
            except (LookupError,TypeError,ValueError,RuntimeError,OSError) as ex:
                note['error'] = type(ex).__name__
        doc['degraded'].append(note)
    return doc


def execute(client,item,*,settings,experiment='primary',stage='A6',
            plan=RecoveryPlan(mode='W0'),trial='',formal=False,fallback=None,
            verified_regions=(),verify_region=None):
    """Use an injected metered and journaled client, with an explicit extraction policy."""
    layout = Layout(item)
    if client is None:
        responses = [(w,dict(status='client_unavailable',usable=False)) for w in layout.windows(
                      plan.max_chars,plan.context_chars)]
        run = None
    else:
        if settings.prompt not in ('p1','p2_primary','single','primary','runs'):
            raise ValueError('unregistered extraction prompt')
        single = settings.prompt in ('single','primary')
        is_runs = settings.prompt=='runs'
        run = collect(client,layout,settings=settings,experiment=experiment,plan=plan,
                      trial=trial,formal=formal,schema=RunCards if is_runs else SingleCards if single else Cards,
                      protocol=RUNS if is_runs else SINGLE if single else SCHEMA_VERSION)
        responses = [(w,adapt_response(v)) for w,v in run.leaves] if is_runs else run.leaves
    result = replay(item,responses,stage=stage,single=getattr(settings,'prompt','') in ('single','primary','runs'),
                    fallback=fallback,verified_regions=verified_regions,verify_region=verify_region)
    result['run'] = dict(trace=run.trace,roots=run.roots,stopped=run.stopped) if run else dict(
                         stopped='client_unavailable',trace=[],roots=[])
    return result
