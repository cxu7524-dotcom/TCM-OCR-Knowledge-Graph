"""Relative, local ink evidence. No character boxes or semantic labels."""
import statistics

import cv2
import numpy as np


def _track_window(z, pitch):
    h, w = z.shape
    if w < 10 or h < 12:
        return None
    # Allow a small lateral registration error. A large glyph may have a
    # central valley too, so count connected strokes crossing the valley.
    proj = z.mean(0)
    mid = min(range(round(.38*w), round(.62*w)+1), key=lambda j: proj[j-1:j+2].sum())
    left, right = z[:, :mid-1], z[:, mid+2:]
    if min(left.shape[1], right.shape[1]) < 3:
        return None
    a, b = [side.sum(1) >= 2 for side in (left, right)]
    common, union = np.count_nonzero(a & b), np.count_nonzero(a | b)
    if common < max(6, h*.14) or union < h*.35:
        return None
    lo, hi = [np.flatnonzero(s)[[0,-1]] for s in (a,b)]
    iou = max(0,min(lo[1],hi[1])-max(lo[0],hi[0])+1)/(max(lo[1],hi[1])-min(lo[0],hi[0])+1)
    center = z[:,mid-1:mid+2]
    cut = float(np.mean(center.sum(1)[a | b]==0))
    # Both peaks must exceed the valley across multiple vertical sections.
    bands = np.array_split(z,4)
    contrasts = []
    for band in bands:
        profile = band.mean(0)
        peak = min(profile[:mid-1].max(), profile[mid+2:].max())
        contrasts.append(max(0.,1.-profile[mid-1:mid+2].mean()/max(.01,peak)))
    cc = cv2.connectedComponentsWithStats(z,connectivity=8)[2][1:]
    cc = cc[cc[:,4]>=max(3,pitch*pitch*.002)]
    if not len(cc):
        return None
    crossing = (cc[:,0]<mid-1) & (cc[:,0]+cc[:,2]>mid+2)
    bridge = cc[crossing,4].sum()/max(1,cc[:,4].sum())
    groups = min(int(sum(cc[:,0]+cc[:,2]<=mid+1)),int(sum(cc[:,0]>=mid)))
    if groups < 2:
        return None
    strength = min(1.,groups/5)*min(1.,common/(.33*h))
    score = strength*(.25*common/union+.15*iou+.28*cut+.32*np.mean(contrasts))*(1.-.8*bridge)
    # A local periodicity estimate is used only if BOTH side projections
    # have a positive peak at about the same spacing.
    periods=[]
    for side in (left,right):
        v = side.sum(1,dtype=float)
        v -= v.mean()
        cor = np.correlate(v,v,'full')[h-1:]/max(1.,v@v)
        peaks = [j for j in range(max(4,round(.22*pitch)),min(h//3,round(.8*pitch)))
                 if cor[j]>.19 and cor[j-1]<cor[j]>=cor[j+1]]
        if peaks:
            periods.append(max(peaks,key=lambda j:cor[j]))
    distance = None
    if len(periods)==2 and max(periods)<=1.2*min(periods):
        distance = statistics.mean(periods)
    return dict(score=round(float(score),4), overlap=round(common/union,4),
                span_iou=round(float(iou),4), separation=round(cut,4),
                peaks=round(float(np.mean(contrasts)),4), bridge=round(float(bridge),4),
                groups=groups, distance=distance)


def tracks(mask, box, pitch):
    x,y,r,b = map(round,box)
    d = max(1,round(.08*(r-x)))
    crop = mask[y:b,x+d:r-d]
    size = max(12,round(2.5*pitch))
    windows = []
    for start in range(0,len(crop),max(4,round(.85*pitch))):
        z = crop[start:start+size]
        if len(z)<.75*size:
            continue
        v = _track_window(z,pitch)
        if v:
            windows.append(dict(offset=start,**v))
    best = max(windows,key=lambda v:v['score'],default={})
    return dict(score=best.get('score',0.),best=best,windows=windows)
